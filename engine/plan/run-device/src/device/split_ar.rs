//! Split-phase async `AllReduce` and `GatherRows` on lane 0.

use super::Runner;
use super::fuse_ar::{DirectPlan, fusable_next, match_add_norm_pair};
use crate::lanes::LaneSync;
use std::collections::HashMap;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::kernels::{AllReduce, GatherRows};
use tessera_lower::{Slot, Step};
use tessera_run::fuse::{
    check_narrow_step, check_plain_add_with, io_bf16, rs_aligned, slot_overlaps, slot_same, wire,
};
use tessera_run::marks::{self, Stamps};
use tessera_run::rank::{Capture, SliceOp, Sum};
use tessera_run::{AddNorm, Error, SplitSum};
use tessera_steps::hazard::COMM_LANE;

/// Split-phase send kind recorded at each rewritten `COMM_LANE` step.
#[derive(Clone, Copy)]
enum SplitSend {
    Sum,
    GatherRows,
}

/// Split-phase collective send positions paired with their lane-0 wait sites.
#[derive(Default)]
pub(super) struct SplitPlan {
    sends: HashMap<usize, SplitSend>,
    waits: HashMap<usize, usize>,
}

impl SplitPlan {
    pub(super) fn is_send(&self, at: usize) -> bool {
        self.sends.contains_key(&at)
    }

    pub(super) fn wait_for(&self, at: usize) -> Option<usize> {
        self.waits.get(&at).copied()
    }

    pub(super) fn lane_of(&self, at: usize, step: &Step) -> u8 {
        if self.is_send(at) { 0 } else { step.lane }
    }
}

fn gather_rows_op<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    step: &Step,
    from: Option<u64>,
) -> Option<SliceOp> {
    if step.kernel.name() != GatherRows::NAME || step.reads.len() != 1 || !step.also.is_empty() {
        return None;
    }
    let (src, dst) = (step.reads[0], step.write);
    if from.is_none() && slot_overlaps(src, dst) {
        return None;
    }
    let bf16 = match (src.form.name(), dst.form.name()) {
        ("f32", "f32") | ("u32", "u32") => false,
        ("bf16", "bf16") => true,
        _ => return None,
    };
    let start = *step.kernel.sizes().first()?;
    Some(SliceOp {
        from: from.unwrap_or_else(|| runner.slot_ptr(src)),
        to: runner.slot_ptr(dst),
        start,
        len: src.len,
        total: dst.len,
        wire: wire(step),
        bf16,
    })
}

fn step_blocks_split(step: &Step, comm: &Step) -> bool {
    let touches_out = step.reads.iter().any(|&r| slot_overlaps(r, comm.write))
        || slot_overlaps(step.write, comm.write)
        || step.also.iter().any(|&w| slot_overlaps(w, comm.write));
    let clobbers_in = slot_overlaps(step.write, comm.reads[0])
        || step.also.iter().any(|&w| slot_overlaps(w, comm.reads[0]));
    touches_out || clobbers_in
}

fn scan_join<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    start: usize,
    comm: &Step,
) -> usize {
    let mut join = start;
    while join < order.len() {
        let (_, Some(ki), s) = order[join] else {
            break;
        };
        if s.lane != 0
            || s.kernel.crosses()
            || s.kernel.staged().is_some()
            || runner.resident[ki]
            || runner.step_marked[ki]
            || step_blocks_split(s, comm)
        {
            break;
        }
        join += 1;
    }
    join
}

fn split_kind<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    comm: &Step,
    grid: &dyn Sum,
) -> Option<SplitSend> {
    if let Some(op) = gather_rows_op(runner, comm, None) {
        return grid
            .supports_split_gather_rows(op)
            .then_some(SplitSend::GatherRows);
    }
    if comm.kernel.name() != AllReduce::NAME
        || comm.reads.len() != 1
        || !comm.also.is_empty()
        || (slot_overlaps(comm.reads[0], comm.write) && !slot_same(comm.reads[0], comm.write))
    {
        return None;
    }
    let io_bf16 = io_bf16(comm.reads[0], comm.write)?;
    let (from_p, to_p) = (runner.slot_ptr(comm.reads[0]), runner.slot_ptr(comm.write));
    let bytes = comm.write.bytes() as u64;
    if (from_p < to_p && to_p - from_p < bytes)
        || !grid.supports_split_sum(comm.write.len, wire(comm), io_bf16)
    {
        return None;
    }
    Some(SplitSend::Sum)
}

/// Finds overlappable `AllReduce` and `GatherRows` windows on lane 0.
pub(super) fn plan_split<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    turns: bool,
    grid: Option<&dyn Sum>,
) -> SplitPlan {
    let Some(grid) = grid else {
        return SplitPlan::default();
    };
    if turns {
        return SplitPlan::default();
    }
    let mut plan = SplitPlan::default();
    let mut at = 0usize;
    while at < order.len() {
        let (_, Some(ci), comm) = order[at] else {
            at += 1;
            continue;
        };
        if comm.lane != COMM_LANE || runner.resident[ci] || runner.step_marked[ci] {
            at += 1;
            continue;
        }
        let Some(kind) = split_kind(runner, comm, grid) else {
            at += 1;
            continue;
        };
        let join = scan_join(runner, order, at + 1, comm);
        let valid = join > at + 1
            && join < order.len()
            && matches!(order[join], (_, Some(_), js) if js.lane == 0 || js.lane == COMM_LANE)
            && !plan.waits.contains_key(&join);
        if valid {
            plan.sends.insert(at, kind);
            plan.waits.insert(join, at);
            at = join;
        } else {
            at += 1;
        }
    }
    // Drop any split whose join remained off lane 0.
    loop {
        let bad: Vec<usize> = plan
            .waits
            .keys()
            .copied()
            .filter(|&j| plan.lane_of(j, order[j].2) != 0)
            .collect();
        if bad.is_empty() {
            break;
        }
        for j in bad {
            if let Some(s) = plan.waits.remove(&j) {
                plan.sends.remove(&s);
            }
        }
    }
    plan
}

fn split_op<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    direct: &DirectPlan,
    send_at: usize,
) -> (usize, SplitSum) {
    let (_, Some(ar_i), ar) = order[send_at] else {
        unreachable!("split send position always names an AllReduce step");
    };
    let addr = |s: Slot| runner.slot_ptr(s);
    let from = direct.ar_from(send_at).unwrap_or_else(|| addr(ar.reads[0]));
    let op = SplitSum {
        from,
        to: addr(ar.write),
        len: ar.write.len,
        wire: wire(ar),
        bf16: ar.reads[0].form.name() == "bf16",
    };
    (ar_i, op)
}

fn run_send<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    split: &SplitPlan,
    direct: &DirectPlan,
    at: usize,
    grid: &mut dyn Sum,
) -> Result<(), Capture> {
    match split.sends.get(&at).copied() {
        Some(SplitSend::Sum) => {
            let (_, op) = split_op(runner, order, direct, at);
            if !grid.sum_send(op)? {
                return Err(Capture::Err(Error::Grid(
                    "split all-reduce send declined".into(),
                )));
            }
        }
        Some(SplitSend::GatherRows) => {
            let (_, Some(_), step) = order[at] else {
                unreachable!("split send position always names a GatherRows step");
            };
            let op = gather_rows_op(runner, step, direct.ar_from(at)).ok_or_else(|| {
                Capture::Err(Error::Grid("split gather-rows send missing op".into()))
            })?;
            if !grid.gather_rows_send(op)? {
                return Err(Capture::Err(Error::Grid(
                    "split gather-rows send declined".into(),
                )));
            }
        }
        None => {}
    }
    Ok(())
}

fn run_wait<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    split: &SplitPlan,
    direct: &DirectPlan,
    (send_at, at): (usize, usize),
    grid: &mut dyn Sum,
) -> Result<bool, Capture> {
    match split.sends.get(&send_at).copied() {
        Some(SplitSend::Sum) => {
            if !sync.has_wait(at)
                && direct.write_subst(at).is_none()
                && let Some((_, mut args)) = match_add_norm_pair(runner, order, send_at, at, true)?
            {
                if let Some(p) = direct.ar_from(send_at) {
                    args.from = p;
                }
                if grid.sum_wait_add_norm(args)? {
                    return Ok(true);
                }
            }
            let (_, op) = split_op(runner, order, direct, send_at);
            if !grid.sum_wait(op)? {
                return Err(Capture::Err(Error::Grid(
                    "split all-reduce wait declined".into(),
                )));
            }
        }
        Some(SplitSend::GatherRows) => {
            let (_, Some(_), step) = order[send_at] else {
                unreachable!("split wait position always names a GatherRows step");
            };
            let op = gather_rows_op(runner, step, direct.ar_from(send_at)).ok_or_else(|| {
                Capture::Err(Error::Grid("split gather-rows wait missing op".into()))
            })?;
            if !grid.gather_rows_wait(op)? {
                return Err(Capture::Err(Error::Grid(
                    "split gather-rows wait declined".into(),
                )));
            }
        }
        None => {}
    }
    Ok(false)
}

/// Outcome of launching one non-staged step.
pub(super) type StepOutcome = (bool, Option<(usize, usize)>, bool);

/// Runs one non-staged step with split-phase send/wait and AR fusion.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_step<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    ordered: &[&Step],
    sync: &LaneSync,
    split: &SplitPlan,
    direct: &mut DirectPlan,
    waves: &mut tessera_steps::hazard::Waves,
    stamps: Option<&Stamps<D>>,
    at: usize,
    i: usize,
    mut sums: Option<&mut (dyn Sum + 'static)>,
) -> Result<StepOutcome, Capture> {
    let (rel, _, step) = order[at];
    let bar = |ok: bool| if ok { runner.ctx.barrier() } else { Ok(()) };
    let sp = step.kernel.crosses()
        || step.kernel.staged().is_some()
        || runner.resident[i]
        || split.wait_for(at).is_some();
    bar(waves.before(ordered, at, sp))?;
    let mut fused_next: Option<(usize, usize)> = None;
    let mut wait_fused = false;
    if let Some(send_at) = split.wait_for(at)
        && let Some(grid) = sums.as_deref_mut()
    {
        let send_rel = order[send_at].0;
        if let Some(st) = stamps.filter(|_| sync.active) {
            st.emit(runner.ctx, send_rel, marks::LANE_BEGIN)?;
        }
        grid.set_pdl(runner.launching.pdl && runner.overlaps);
        wait_fused = run_wait(runner, order, sync, split, direct, (send_at, at), grid)?;
        if let Some(st) = stamps {
            let mode = if sync.active {
                marks::LANE_END
            } else {
                marks::STEP
            };
            st.emit(runner.ctx, send_rel, mode)?;
        }
        if !wait_fused {
            bar(waves.reset(at))?;
        }
    }
    if wait_fused {
        return Ok((sp, None, true));
    }
    if let Some(st) = stamps.filter(|_| sync.active) {
        st.emit(runner.ctx, rel, marks::LANE_BEGIN)?;
    }
    if split.is_send(at)
        && let Some(grid) = sums.as_deref_mut()
    {
        grid.set_pdl(runner.launching.pdl && runner.overlaps);
        run_send(runner, order, split, direct, at, grid)?;
    } else if step.kernel.crosses()
        && let Some(grid) = sums
    {
        grid.set_pdl(runner.launching.pdl && runner.overlaps);
        fused_next = super::fuse_ar::run_cross(runner, order, sync, split, direct, at, grid)?;
    } else {
        let subst = direct.write_subst(at);
        for (k, launch) in runner.base.launches(i)?.iter().enumerate() {
            bar(k > 0 && waves.reset(at))?;
            runner.launch_with(i, k, launch, subst)?;
        }
    }
    Ok((sp, fused_next, false))
}

/// Records the step-end stamp for `rel`.
pub(super) fn stamp_end<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    ctx: &D,
    stamps: Option<&Stamps<D>>,
    sync_active: bool,
    wait_fused: bool,
    fused_next: Option<usize>,
    rel: usize,
    len: usize,
) -> Result<(), Capture> {
    let Some(st) = stamps else {
        return Ok(());
    };
    if wait_fused {
        if !sync_active && rel + 1 == len {
            st.emit(ctx, len, marks::END)?;
        }
        return Ok(());
    }
    let mode = match (sync_active, rel + 1 == len) {
        (true, _) => marks::LANE_END,
        (false, true) => marks::LAST_STEP,
        (false, false) => marks::STEP,
    };
    st.emit(ctx, rel, mode)?;
    if !sync_active && fused_next.is_some_and(|n| n + 1 == len) {
        st.emit(ctx, len, marks::END)?;
    }
    Ok(())
}

/// Matches a crossing step followed by a plain `Add` map.
pub(super) fn match_cross_add<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    r: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    direct: &DirectPlan,
    at: usize,
    is_rs: bool,
) -> Option<(usize, usize, AddNorm)> {
    let (_, Some(_), step) = order[at] else {
        return None;
    };
    let plan = &r.base.plan;
    if (is_rs && !rs_aligned(plan, step))
        || (!is_rs && (step.kernel.name() != AllReduce::NAME || step.reads.len() != 1))
    {
        return None;
    }
    let ptr = |s: Slot| r.slot_ptr(s);
    if !sync.has_wait(at + 1)
        && direct.write_subst(at + 1).is_none()
        && let Some(&(nr, Some(ni), n)) = order.get(at + 1)
        && fusable_next(r, step, n, ni, false)
        && let Some(a) = check_plain_add_with(plan, step, (step.write, false), ni, is_rs, ptr)
    {
        return Some((1, nr, a));
    }
    if !sync.has_wait(at + 1)
        && !sync.has_wait(at + 2)
        && direct.write_subst(at + 1).is_none()
        && direct.write_subst(at + 2).is_none()
        && let Some(&(_, Some(ai), an)) = order.get(at + 1)
        && let Some(&(nr, Some(ni), n)) = order.get(at + 2)
        && fusable_next(r, step, an, ai, false)
        && fusable_next(r, step, n, ni, false)
        && let Some(nar) = check_narrow_step(plan, step, ai)
        && let Some(a) = check_plain_add_with(plan, step, (nar, true), ni, is_rs, ptr)
    {
        return Some((2, nr, a));
    }
    None
}
