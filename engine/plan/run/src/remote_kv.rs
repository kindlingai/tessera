//! Active RoCEv2 remote KV tier with dense and sparse fetch.

use crate::Error;
use crate::held::Held;
use crate::host_layout::{ArgSub, RemoteKvOp, RemoteStep, host_layout};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use tessera_gpukit::device::Device;
use tessera_graph::DimName;
use tessera_kv::remote::{ReadTicket, RemoteMr, RemotePool};
use tessera_kv::{Move, RemoteLayout, SparseQuery, SparseRowPlan, SparseVis};
use tessera_lower::{Extent, Plan, Slot};
use tessera_steps::remote::{RemoteGroup, SparseSite, chunk_spans, copy_layers, remote_groups};

const XFER_CAP: usize = 64 << 20;
const EV_BASE: usize = 250;
const SPARSE_MIN: usize = 16 << 20;
const SPARSE_GAP: usize = 0;

fn io_err(e: impl std::fmt::Display) -> Error {
    Error::Sums(Box::new(std::io::Error::other(e.to_string())))
}

fn dl_u32<D: Device>(ctx: &D, ptr: u64, n: usize, dst: &mut Vec<u32>) -> Result<(), Error> {
    dst.resize(n, 0);
    // SAFETY: `dst` has `n * 4` writable bytes.
    let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), n * 4) };
    Ok(ctx.download(ptr, raw)?)
}

struct PinnedMr<D: Device> {
    mr: Option<Arc<RemoteMr>>,
    ctx: &'static D,
    host: u64,
    dev: u64,
    bytes: usize,
}

impl<D: Device> Drop for PinnedMr<D> {
    fn drop(&mut self) {
        self.mr = None;
        self.ctx.unpin(self.host);
    }
}

impl<D: Device> PinnedMr<D> {
    fn ensure<'a>(
        slot: &'a mut Option<Self>,
        ctx: &'static D,
        pool: &RemotePool,
        need: usize,
    ) -> Result<&'a Self, Error> {
        if slot.as_ref().is_none_or(|b| b.bytes < need) {
            *slot = None;
            let len = need.max(4096);
            let (host, dev) = ctx.pin_fallback(len)?;
            // SAFETY: `host` stays pinned until `Drop` drops `mr` first.
            let mr = unsafe { pool.register(host as *mut u8, len) }.map_err(|e| {
                ctx.unpin(host);
                io_err(e)
            })?;
            *slot = Some(Self {
                mr: Some(mr),
                ctx,
                host,
                dev,
                bytes: len,
            });
        }
        Ok(slot.as_ref().expect("allocated"))
    }

    fn mr(&self) -> &Arc<RemoteMr> {
        self.mr.as_ref().expect("live MR")
    }
}

type MetaKey = ((Slot, usize), (Slot, usize), Option<(Slot, usize)>);

struct RemoteRt<D: Device> {
    mrs: [Option<PinnedMr<D>>; 3],
    active_ptrs: HashMap<(u32, usize), u64>,
    arg_subs: Vec<(usize, ArgSub)>,
    pending: Option<(usize, usize, ReadTicket)>,
    bound_group: Option<(usize, usize)>,
    sparse_step: Option<usize>,
    ev_busy: [bool; 2],
    double_buf: bool,
    meta_key: Option<MetaKey>,
    bufs: [Vec<u32>; 4],
}

/// Remote RoCEv2-backed KV pool for active mid-step tiering.
pub struct RemoteKv<D: Device> {
    ctx: &'static D,
    layout: RemoteLayout,
    page_rows: usize,
    sparse_min: usize,
    sparse_gap: usize,
    by_slot: HashMap<(u32, usize), u32>,
    groups: Vec<RemoteGroup>,
    step_group: HashMap<usize, usize>,
    bound_id: u64,
    xfer: Option<PinnedMr<D>>,
    xfer_busy: bool,
    step_ids: Option<Vec<u32>>,
    step_pt: Vec<(u32, Vec<u32>)>,
    rt: RefCell<RemoteRt<D>>,
    pool: Arc<RemotePool>,
}

impl<D: Device> Drop for RemoteKv<D> {
    fn drop(&mut self) {
        let _ = self.settle();
        self.drain_step();
        let rt = self.rt.get_mut();
        (self.xfer, rt.mrs) = (None, [None, None, None]);
    }
}

impl<D: Device> RemoteKv<D> {
    pub fn open(
        ctx: &'static D,
        plan: &Plan,
        pool: Arc<RemotePool>,
        pages: usize,
        page_rows: usize,
    ) -> Option<Self> {
        let (spans, _, _) = host_layout(plan, pages, page_rows)?;
        let layers: Vec<_> = spans.into_iter().map(|(i, (_, pb))| (i, pb)).collect();
        let layout =
            RemoteLayout::build(&layers, pages, pool.segment_span(), pool.capacity_bytes())?;
        let mut out = Self {
            ctx,
            layout,
            page_rows,
            sparse_min: SPARSE_MIN,
            sparse_gap: SPARSE_GAP,
            by_slot: HashMap::new(),
            groups: Vec::new(),
            step_group: HashMap::new(),
            bound_id: 0,
            xfer: None,
            xfer_busy: false,
            step_ids: None,
            step_pt: Vec::new(),
            rt: RefCell::new(RemoteRt {
                mrs: [None, None, None],
                active_ptrs: HashMap::new(),
                arg_subs: Vec::new(),
                pending: None,
                bound_group: None,
                sparse_step: None,
                ev_busy: [false, false],
                double_buf: false,
                meta_key: None,
                bufs: Default::default(),
            }),
            pool,
        };
        out.bind(plan);
        Some(out)
    }

    pub fn bind(&mut self, plan: &Plan) {
        if plan.kept.is_empty() || (plan.id != 0 && self.bound_id == plan.id) {
            return;
        }
        self.drain_step();
        self.by_slot.clear();
        for &(i, slot) in &plan.kept {
            if self.layout.pbytes(i).is_some() {
                self.by_slot.insert((slot.buffer, slot.offset), i);
            }
        }
        self.groups = remote_groups(plan, &self.by_slot, |i| self.layout.pbytes(i));
        self.step_group.clear();
        for (gi, g) in self.groups.iter().enumerate() {
            for s in g.first_at..=g.last_at {
                self.step_group.insert(s, gi);
            }
        }
        self.bound_id = plan.id;
    }

    fn sync_ev(&self, buf: usize) -> Result<(), Error> {
        if std::mem::take(&mut self.rt.borrow_mut().ev_busy[buf]) {
            self.ctx.sync_lane(EV_BASE + buf)?;
        }
        Ok(())
    }

    fn prefetch(&self, g: usize, buf: usize, n: usize) -> Result<(), Error> {
        if g < self.groups.len() && !self.use_sparse(g, n) {
            self.sync_ev(buf)?;
            let tk = self.start_group(buf, &self.groups[g])?;
            self.rt.borrow_mut().pending = Some((g, buf, tk));
        }
        Ok(())
    }

    fn drain_step(&self) {
        if let Some((_, _, tk)) = self.rt.borrow_mut().pending.take() {
            let _ = tk.wait();
        }
        let _ = (self.sync_ev(0), self.sync_ev(1));
        self.end_step();
        let mut rt = self.rt.borrow_mut();
        (rt.bound_group, rt.meta_key) = (None, None);
    }

    fn use_sparse(&self, g: usize, n: usize) -> bool {
        let grp = &self.groups[g];
        grp.sparse.is_some() && !self.step_pt.is_empty() && grp.stage_bytes * n >= self.sparse_min
    }

    pub fn set_step(&mut self, step: Option<RemoteStep>) -> Result<(), Error> {
        self.drain_step();
        let Some((ids, pt)) = step.filter(|(v, _)| !v.is_empty()) else {
            (self.step_ids, self.step_pt) = (None, Vec::new());
            return Ok(());
        };
        let n = ids.len();
        (self.step_ids, self.step_pt) = (Some(ids), pt);
        let need = self
            .groups
            .iter()
            .enumerate()
            .filter(|&(gi, _)| !self.use_sparse(gi, n))
            .map(|(_, g)| g.stage_bytes * n)
            .max()
            .unwrap_or(0);
        if need == 0 {
            return Ok(());
        }
        {
            let mut rt = self.rt.borrow_mut();
            PinnedMr::ensure(&mut rt.mrs[0], self.ctx, &self.pool, need)?;
            let multi = self.groups.len() > 1;
            let _ = multi.then(|| PinnedMr::ensure(&mut rt.mrs[1], self.ctx, &self.pool, need));
            rt.double_buf = multi && rt.mrs[1].is_some();
        }
        self.prefetch(0, 0, n)
    }

    pub fn step_active(&self) -> bool {
        self.step_ids.is_some()
    }
    pub fn ptr(&self, slot: Slot) -> u64 {
        self.rt
            .borrow()
            .active_ptrs
            .get(&(slot.buffer, slot.offset))
            .copied()
            .unwrap_or(0)
    }
    pub fn arg_sub(&self, pos: usize) -> Option<ArgSub> {
        self.rt
            .borrow()
            .arg_subs
            .iter()
            .find(|&&(p, _)| p == pos)
            .map(|&(_, v)| v)
    }
    fn settle(&mut self) -> Result<(), Error> {
        if std::mem::take(&mut self.xfer_busy) {
            self.pool.settle().map_err(io_err)?;
        }
        Ok(())
    }

    /// Moves `(vram_phys, remote_phys)` KV page pairs over `RemotePool`.
    pub fn copy(
        &mut self,
        held: &Held,
        plan: &Plan,
        kind: Move,
        pairs: &[(u32, u32)],
        dev_ptr: impl Fn(Slot) -> u64,
    ) -> Result<bool, Error> {
        self.settle()?;
        if kind == Move::Settle || pairs.is_empty() {
            return Ok(true);
        }
        let (layers, sum) = copy_layers(
            plan,
            self.page_rows,
            |i| self.layout.pbytes(i),
            dev_ptr,
            |s| held.span(s),
        );
        if layers.is_empty() || sum == 0 {
            return Ok(false);
        }
        let cp = (XFER_CAP / sum).max(1).min(pairs.len());
        let xfer = PinnedMr::ensure(&mut self.xfer, self.ctx, &self.pool, cp * sum)?;
        let (xfer_host, xfer_mr) = (xfer.host, Arc::clone(xfer.mr()));
        let chunks: Vec<_> = pairs.chunks(cp).collect();
        for (ci, chunk) in chunks.iter().enumerate() {
            let Some((spans, per_layer)) = chunk_spans(&layers, chunk, xfer_host) else {
                return Ok(false);
            };
            let mut ops = Vec::new();
            for (index, lp) in per_layer {
                let Some(lops) = self.layout.coalesced_ops(index, &lp) else {
                    return Ok(false);
                };
                ops.extend(lops);
            }
            // SAFETY: Each span is a disjoint slice of `self.xfer`.
            let sl =
                |s: &(u64, *mut u8, usize)| unsafe { std::slice::from_raw_parts_mut(s.1, s.2) };
            match kind {
                Move::Promote => {
                    self.pool.read_sync(&xfer_mr, ops).map_err(io_err)?;
                    let up: Vec<_> = spans.iter().map(|s| (s.0, &*sl(s))).collect();
                    self.ctx.upload_batch(&up)?;
                }
                Move::Demote | Move::Depart => {
                    let mut dn: Vec<_> = spans.iter().map(|s| (s.0, sl(s))).collect();
                    self.ctx.download_batch(&mut dn)?;
                    if kind == Move::Depart && ci + 1 == chunks.len() {
                        self.pool.write_async(&xfer_mr, ops);
                        self.xfer_busy = true;
                    } else {
                        self.pool.write_sync(&xfer_mr, ops).map_err(io_err)?;
                    }
                }
                Move::Settle => {}
            }
        }
        Ok(true)
    }

    fn start_group(&self, buf: usize, group: &RemoteGroup) -> Result<ReadTicket, Error> {
        let ids = self.step_ids.as_ref().expect("active remote step");
        let n = ids.len();
        let mut ops = Vec::new();
        for &(ki, _, uo, pb) in &group.tensors {
            let p: Vec<_> = ids
                .iter()
                .enumerate()
                .map(|(j, &rp)| (uo * n + j * pb, rp))
                .collect();
            ops.extend(
                self.layout
                    .coalesced_ops(ki, &p)
                    .ok_or_else(|| io_err("remote OOB"))?,
            );
        }
        let rt = self.rt.borrow();
        let mr = rt.mrs[buf].as_ref().expect("stage").mr();
        self.pool.read_async(mr, ops).map_err(io_err)
    }

    fn sparse_before(
        &self,
        site: &SparseSite,
        dev_ptr: impl Fn(Slot) -> u64,
        bound_dim: impl Fn(DimName) -> usize,
    ) -> Result<(), Error> {
        self.ctx.finish()?;
        let addr = |(s, skip): (Slot, usize)| dev_ptr(s) + s.at(skip) as u64;
        let mut rt = self.rt.borrow_mut();
        rt.active_ptrs.clear();
        rt.arg_subs.clear();
        let mkey = (site.slots, site.positions, site.meta);
        if rt.meta_key != Some(mkey) {
            dl_u32(self.ctx, addr(site.slots), site.rows, &mut rt.bufs[0])?;
            dl_u32(self.ctx, addr(site.positions), site.rows, &mut rt.bufs[1])?;
            if let Some(ms) = site.meta {
                dl_u32(self.ctx, addr(ms), site.rows * 3, &mut rt.bufs[2])?;
            }
            rt.meta_key = Some(mkey);
        }
        let n_ids = site.rows * site.picks;
        dl_u32(self.ctx, addr(site.ids), n_ids, &mut rt.bufs[3])?;
        let keys = match site.keys {
            Extent::Fixed(v) => v as u32,
            Extent::Dim { name, mul, add, .. } => {
                ((bound_dim(name) * mul) as i64 + add).max(0) as u32
            }
        };
        let kv_words = n_ids.next_multiple_of(4) + if site.tree { 0 } else { 4 };
        let kv_off = kv_words * 4;
        let vis = if site.tree {
            SparseVis::Tree {
                back_win: site.before,
                keys,
                meta: &rt.bufs[2],
            }
        } else {
            SparseVis::Window {
                before: site.before,
                after: site.after,
                keys,
            }
        };
        let plan: SparseRowPlan = self
            .layout
            .plan_sparse(&SparseQuery {
                index: site.ki,
                page_rows: self.page_rows,
                rows: site.rows,
                picks: site.picks,
                ids: &rt.bufs[3],
                slots: &rt.bufs[0],
                positions: &rt.bufs[1],
                vis,
                pt: &self.step_pt,
                kv_base: kv_off,
                max_gap: self.sparse_gap,
            })
            .ok_or_else(|| io_err("sparse plan failed"))?;
        if plan.stage_rows == 0 {
            rt.sparse_step = Some(site.step_idx);
            return Ok(());
        }
        let need = (kv_off + plan.stage_rows * plan.row_bytes).next_power_of_two();
        let mr = PinnedMr::ensure(&mut rt.mrs[2], self.ctx, &self.pool, need)?;
        let (host, dev, mr_arc) = (mr.host, mr.dev, Arc::clone(mr.mr()));
        // SAFETY: `host` spans `need` pinned bytes, idle after `ctx.finish()`.
        unsafe {
            let base = host as *mut u32;
            let dst = if site.tree {
                base
            } else {
                base.write(1);
                base.add(4)
            };
            std::ptr::copy_nonoverlapping(plan.stage_ids.as_ptr(), dst, plan.stage_ids.len());
        }
        self.pool.read_sync(&mr_arc, plan.ops).map_err(io_err)?;
        rt.active_ptrs.insert(site.kv_key, dev + kv_off as u64);
        if site.tree {
            rt.arg_subs.push((3, ArgSub::Ptr(dev)));
        } else {
            rt.arg_subs.extend([
                (21, ArgSub::Ptr(dev)),
                (22, ArgSub::U32(4)),
                (23, ArgSub::U32(kv_words as u32)),
            ]);
        }
        rt.sparse_step = Some(site.step_idx);
        Ok(())
    }

    pub fn before_step(
        &self,
        step_idx: usize,
        dev_ptr: impl Fn(Slot) -> u64,
        bound_dim: impl Fn(DimName) -> usize,
    ) -> Result<(), Error> {
        let Some(ids) = self.step_ids.as_ref() else {
            return Ok(());
        };
        let Some(&g) = self.step_group.get(&step_idx) else {
            return Ok(());
        };
        if self.use_sparse(g, ids.len()) {
            let site = self.groups[g].sparse.as_ref().expect("sparse");
            return if step_idx == site.step_idx {
                self.sparse_before(site, dev_ptr, bound_dim)
            } else {
                Ok(())
            };
        }
        let (db, want, pend) = {
            let mut rt = self.rt.borrow_mut();
            if rt.bound_group.is_some_and(|(bg, _)| bg == g) {
                return Ok(());
            }
            let db = rt.double_buf;
            (db, if db { g & 1 } else { 0 }, rt.pending.take())
        };
        let buf = match pend {
            Some((pg, pb, tk)) if pg == g => {
                tk.wait().map_err(io_err)?;
                pb
            }
            other => {
                if let Some((_, _, tk)) = other {
                    let _ = tk.wait();
                }
                self.sync_ev(want)?;
                self.start_group(want, &self.groups[g])?
                    .wait()
                    .map_err(io_err)?;
                want
            }
        };
        let n = ids.len();
        {
            let mut rt = self.rt.borrow_mut();
            let base = rt.mrs[buf].as_ref().expect("stage").dev;
            rt.active_ptrs.clear();
            for &(_, key, uo, _) in &self.groups[g].tensors {
                rt.active_ptrs.insert(key, base + (uo * n) as u64);
            }
            rt.bound_group = Some((g, buf));
        }
        if db {
            self.prefetch(g + 1, buf ^ 1, n)?;
        }
        Ok(())
    }

    pub fn after_step(&self, step_idx: usize) -> Result<(), Error> {
        if self.rt.borrow().sparse_step == Some(step_idx) {
            self.end_step();
            return Ok(());
        }
        let Some((g, buf, db)) = ({
            let rt = self.rt.borrow();
            rt.bound_group
                .filter(|&(bg, _)| step_idx == self.groups[bg].last_at)
                .map(|(bg, b)| (bg, b, rt.double_buf))
        }) else {
            return Ok(());
        };
        self.ctx
            .record_lane(self.ctx.active_lane(), EV_BASE + buf)?;
        {
            let mut rt = self.rt.borrow_mut();
            (rt.ev_busy[buf], rt.bound_group) = (true, None);
            rt.active_ptrs.clear();
        }
        let n = self.step_ids.as_ref().map_or(0, Vec::len);
        if !db {
            self.prefetch(g + 1, 0, n)?;
        }
        Ok(())
    }

    pub fn end_step(&self) {
        let mut rt = self.rt.borrow_mut();
        rt.active_ptrs.clear();
        rt.arg_subs.clear();
        rt.sparse_step = None;
    }

    /// Applies `op` to an optional `RemoteKv`. Returns `(active, clear_graphs)`.
    pub fn apply(
        slot: &mut Option<Self>,
        ctx: &'static D,
        plan: &Plan,
        op: RemoteKvOp,
    ) -> Result<(bool, bool), Error> {
        match op {
            RemoteKvOp::Open { pool, pages, page } => {
                *slot = Self::open(ctx, plan, pool, pages, page);
                Ok((slot.is_some(), true))
            }
            RemoteKvOp::SetStep(step) => {
                if let Some(r) = slot.as_mut() {
                    r.set_step(step)?;
                }
                Ok((true, false))
            }
            RemoteKvOp::Active => Ok((slot.is_some(), false)),
        }
    }
}
