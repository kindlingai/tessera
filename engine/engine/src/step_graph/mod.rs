//! Multi-slot runner for step graphs with kept state.

#[cfg(test)]
mod step_graph_test;

use crate::Error;
use tessera_engine_hooks::{context_bucket, lanes, resolve_engine, row_bucket, stored_device};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, DimName, EntryKind, Graph};
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Recipe, Settings, Slot, Wants, Weight};
use tessera_run::{Error as RunError, Run, TapStageOp, TapStageOut, open};

const VARY: [DimName; 2] = [Context, Segments];
type PlanSizes = (Vec<(DimName, u64)>, &'static [DimName], usize);

/// Input tensor source for a [`StepRunner`] launch.
pub enum StepInput<'a> {
    /// Host tensor uploaded to device before launch.
    Host(&'a Tensor),
    /// Device-resident F32 buffer copied D2D (`[rows, width]`).
    Device { addr: u64, width: usize },
}

fn init_sizes(graph: &Graph, slots: usize) -> Vec<(DimName, u64)> {
    let mut s = vec![(Seqs, slots as u64), (Rows, 1), (Context, 1), (Segments, 1)];
    if graph.dims.iter().any(|d| d.name == Picks) {
        s.push((Picks, 1));
    }
    s
}

fn pad_host(tensor: &Tensor, rows: usize, filled: usize, at: usize) -> Result<Tensor, Error> {
    if rows == 0 || !tensor.len().is_multiple_of(rows) {
        return Err(RunError::InputShape(at).into());
    }
    let stride = tensor.len() / rows;
    let row_bytes = stride * tensor.dtype().bytes();
    let src = tensor.bytes();
    let tail = &src[(rows - 1) * row_bytes..rows * row_bytes];
    let mut out = Vec::with_capacity(filled * row_bytes);
    out.extend_from_slice(&src[..rows * row_bytes]);
    for _ in rows..filled {
        out.extend_from_slice(tail);
    }
    let mut shape = tensor.shape.clone();
    if let Some(first) = shape.first_mut()
        && *first == rows
    {
        *first = filled;
    } else {
        shape = vec![filled * stride];
    }
    Ok(Tensor::from_bytes(shape, tensor.dtype(), &out))
}

fn plain_f32(slot: Slot) -> bool {
    slot.form.dtype() == DType::F32 && slot.form.block() == 1 && slot.form.bytes(1) == 4
}

fn fill_d2d(
    runner: &mut dyn Run,
    slot: Slot,
    addr: u64,
    width: usize,
    rows: usize,
    filled: usize,
) -> Result<(), Error> {
    let row_bytes = width * 4;
    runner.copy_from(slot, 0, addr, rows * row_bytes)?;
    if filled > rows {
        let base = runner.address(slot).ok_or(RunError::Unaddressed(0))?;
        let (tail, mut have) = (rows - 1, 1usize);
        let tail_addr = base + (tail * row_bytes) as u64;
        while tail + have < filled {
            let chunk = have.min(filled - (tail + have));
            runner.copy_from(
                slot,
                (tail + have) * row_bytes,
                tail_addr,
                chunk * row_bytes,
            )?;
            have += chunk;
        }
    }
    Ok(())
}

/// Runs arbitrary multi-slot step graphs while keeping KV/recurrent state.
pub struct StepRunner {
    graph: Graph,
    runner: Box<dyn Run>,
    device: Device,
    plans: Cache,
    context: usize,
    slots: usize,
    max_rows: usize,
    lanes: Option<lanes::Lanes>,
    min_pool_pages: usize,
    max_pool_pages: usize,
}

impl StepRunner {
    /// Opens `graph` with kept state up to `context` positions.
    pub fn open(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        let slots = graph
            .dims
            .iter()
            .find(|d| d.name == Seqs)
            .map_or(1, |d| d.size.max() as usize);
        let max_rows = graph
            .dims
            .iter()
            .find(|d| d.name == Rows)
            .map_or(context, |d| (d.size.max() as usize).min(context))
            .max(1);
        let device = Device::guess(settings).with(recipe);
        let (alloc_rows, min_pool_pages, max_pool_pages) =
            lanes::dynamic_kv_bounds(recipe, slots, context, &device);
        let device = match alloc_rows {
            Some(r) => device.with_kept_alloc(Some(r)),
            None => device,
        };
        let mut plans = Cache::default();
        let first = init_sizes(&graph, slots);
        let mut probe = first.clone();
        for (d, n) in &mut probe {
            if *d == Context {
                *n = context_bucket(1, context);
            }
        }
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        let (plan, _) = plans.wanting_shared(&graph, 0, Wants::ALL, &first, &VARY, &device)?;
        let pool = plan.pool_pages;
        let lanes = plan.table.zip(recipe.kept.page()).map(|(t, page)| {
            lanes::Lanes::new(page, t.len, slots, if pool > 0 { pool } else { t.len })
        });
        let mut runner = open((*plan).clone(), settings)?;
        let device = stored_device(runner.as_mut(), recipe, settings, None, true)?
            .with_kept_alloc(alloc_rows);
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        Ok(Self {
            graph,
            runner,
            device,
            plans,
            context,
            slots,
            max_rows,
            lanes,
            min_pool_pages,
            max_pool_pages,
        })
    }

    /// Loads weight `w` at index `at`.
    pub fn load_one(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        self.runner.load_weight(at, w).map_err(Error::from)
    }

    /// The underlying traced graph.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Bucketed launch row count for `rows`.
    pub fn bucket_rows(&self, rows: usize) -> usize {
        row_bucket(rows).min(self.max_rows).max(rows)
    }

    /// Device address of `slot`, when GPU F32-backed.
    pub fn output_addr(&self, slot: Slot) -> Option<u64> {
        plain_f32(slot).then(|| self.runner.address(slot)).flatten()
    }

    /// Resizes single-slot paged KV pool when context grows.
    fn ensure_pool(&mut self, ctx: usize) -> Result<(), Error> {
        let Some(lanes) = &self.lanes else {
            return Ok(());
        };
        let (cur, page) = (lanes.pages(), lanes.page);
        if self.slots != 1 || cur >= self.max_pool_pages {
            return Ok(());
        }
        let need = ctx.div_ceil(page);
        if need <= cur {
            return Ok(());
        }
        let target = (cur * 2)
            .max(need)
            .clamp(self.min_pool_pages, self.max_pool_pages);
        let old = self.device.clone();
        self.device = old.clone().with_kept_alloc(Some(target * page));
        self.plans.clear();
        let first = init_sizes(&self.graph, self.slots);
        let res = self
            .plans
            .wanting_shared(&self.graph, 0, Wants::ALL, &first, &VARY, &self.device)
            .map(|(p, _)| p)
            .map_err(Error::from)
            .and_then(|p| Ok(self.runner.replan_shared(p)?));
        if let Err(e) = res {
            self.device = old;
            self.plans.clear();
            return Err(e);
        }
        if let Some(lanes) = &mut self.lanes {
            lanes.set_pool(target);
        }
        Ok(())
    }

    fn plan_sizes(
        &mut self,
        entry: usize,
        rows: usize,
        furthest_pos: usize,
        segments: usize,
    ) -> Result<PlanSizes, Error> {
        if self.graph.entries[entry].kind == EntryKind::Forward {
            return Ok((vec![(Rows, rows as u64)], &[], rows));
        }
        let filled = self.bucket_rows(rows);
        let ctx = context_bucket(furthest_pos + 1, self.context);
        self.ensure_pool(ctx as usize)?;
        Ok((
            vec![
                (Seqs, self.slots as u64),
                (Rows, filled as u64),
                (Context, ctx),
                (Segments, segments.max(1) as u64),
            ],
            &VARY,
            filled,
        ))
    }

    /// Lowers and compiles a bucketed step plan without running it.
    pub fn warm_step(
        &mut self,
        entry: usize,
        rows: usize,
        segments: usize,
        wants: Wants,
    ) -> Result<(), Error> {
        let (sizes, vary, _) = self.plan_sizes(entry, rows, 0, segments)?;
        let (plan, _) =
            self.plans
                .wanting_shared(&self.graph, entry, wants, &sizes, vary, &self.device)?;
        self.runner.replan_shared(plan)?;
        Ok(())
    }

    /// Launches `entry` on host or device inputs, returning output slots.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_step(
        &mut self,
        entry: usize,
        inputs: &[StepInput<'_>],
        rows: usize,
        furthest_pos: usize,
        segments: usize,
        wants: Wants,
        wait: bool,
    ) -> Result<(Vec<Slot>, usize), Error> {
        let (sizes, vary, filled) = self.plan_sizes(entry, rows, furthest_pos, segments)?;
        let (plan, bound) =
            self.plans
                .wanting_shared(&self.graph, entry, wants, &sizes, vary, &self.device)?;
        let outputs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
        let plan_in = plan.inputs.clone();
        let table = plan.table;
        self.runner.replan_shared(plan)?;
        if let (Some(table), Some(lanes)) = (table, self.lanes.as_mut()) {
            for (offset, bytes) in lanes.take_dirty() {
                self.runner.held_mut().upload_at(table, offset, &bytes)?;
            }
        }
        self.runner.bind_all(&bound);
        if inputs.len() != plan_in.len() {
            return Err(RunError::InputCount.into());
        }
        // Upload host inputs before queuing device copies.
        for (at, (slot, inp)) in plan_in.iter().copied().zip(inputs).enumerate() {
            if let StepInput::Host(tensor) = *inp {
                if tensor.dtype() != slot.form.dtype() {
                    return Err(RunError::InputShape(at).into());
                }
                if filled == rows {
                    if tensor.len() != slot.len {
                        return Err(RunError::InputShape(at).into());
                    }
                    self.runner.write(slot, tensor.view())?;
                } else {
                    let padded = pad_host(tensor, rows, filled, at)?;
                    if padded.len() != slot.len {
                        return Err(RunError::InputShape(at).into());
                    }
                    self.runner.write(slot, padded.view())?;
                }
            }
        }
        for (at, (slot, inp)) in plan_in.iter().copied().zip(inputs).enumerate() {
            if let StepInput::Device { addr, width } = *inp {
                let plain = slot.form.dtype() == DType::F32
                    && slot.form.block() == 1
                    && slot.form.bytes(1) == 4;
                if !plain || rows == 0 || slot.len != filled * width {
                    return Err(RunError::InputShape(at).into());
                }
                fill_d2d(&mut *self.runner, slot, addr, width, rows, filled)?;
            }
        }
        let steps = self.runner.plan().steps.len();
        if wait {
            self.runner.submit(0..steps)?;
        } else {
            self.runner.queue(0..steps)?;
        }
        Ok((outputs, filled))
    }

    /// Reads `rows` leading rows from output `slot` padded to `filled`.
    pub fn read_rows(&self, slot: Slot, rows: usize, filled: usize) -> Result<Tensor, Error> {
        let raw = self.runner.read(slot)?;
        if filled == rows {
            return Ok(raw);
        }
        if filled == 0 || !raw.len().is_multiple_of(filled) {
            return Err(RunError::InputShape(0).into());
        }
        let take = rows * (raw.len() / filled);
        let bytes = take * raw.dtype().bytes();
        Ok(Tensor::from_bytes(
            vec![take],
            raw.dtype(),
            &raw.bytes()[..bytes],
        ))
    }

    /// Stages `rows` leading F32 rows of `slot` on device.
    pub fn stage_rows(
        &mut self,
        slot: Slot,
        stage_id: u32,
        rows: usize,
        filled: usize,
    ) -> Result<Option<(u64, usize)>, Error> {
        let plain =
            slot.form.dtype() == DType::F32 && slot.form.block() == 1 && slot.form.bytes(1) == 4;
        if !plain || rows == 0 || filled == 0 || !slot.len.is_multiple_of(filled) {
            return Ok(None);
        }
        let Some(src_addr) = self.runner.address(slot) else {
            return Ok(None);
        };
        let width = slot.len / filled;
        let bytes = rows * width * 4;
        let TapStageOut::Addr { ptr, epoch } = self.runner.tap_stage(TapStageOp::Alloc {
            slot: stage_id,
            bytes,
        })?
        else {
            return Ok(None);
        };
        self.runner.tap_stage(TapStageOp::Copy {
            slot: stage_id,
            epoch,
            dst_off: 0,
            src_addr,
            bytes,
        })?;
        Ok(Some((ptr, width)))
    }

    /// Draws one token per row from F32 logits on device.
    pub fn sample_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[tessera_run::SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        Ok(self.runner.sample_rows(slot, vocab, rows)?)
    }

    /// Executes `entry` on `inputs`, returning every output in `wants`.
    pub fn run_step(
        &mut self,
        entry: usize,
        inputs: &[Tensor],
        rows: usize,
        furthest_pos: usize,
        segments: usize,
        wants: Wants,
    ) -> Result<Vec<Tensor>, Error> {
        let feeds: Vec<StepInput<'_>> = inputs.iter().map(StepInput::Host).collect();
        let (outputs, filled) =
            self.launch_step(entry, &feeds, rows, furthest_pos, segments, wants, true)?;
        outputs
            .into_iter()
            .map(|slot| self.read_rows(slot, rows, filled))
            .collect()
    }
}
