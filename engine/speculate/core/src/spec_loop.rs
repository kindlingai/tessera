//! Shared SPMD speculative entry macro and re-exports.

use crate::spec_len::{DFlashState, DFlashTiming, DraftAction, SpecLen, TapAccum};
use crate::speculate::{Drafter, SpecStats, TapJob};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;
use tessera_engine_comm::{Error as CommError, Transport};
pub(crate) use tessera_engine_hooks::dfly::DflyCopy as D2dCopy;
pub(crate) use tessera_engine_hooks::spec_wire::run_speculate_timed;
pub use tessera_engine_hooks::spec_wire::{SpecReq, follow_loop, start_req};
use tessera_engine_hooks::{
    Error, Hooks, PleRowFormat, PleStore, Request, TapsBuf, TapsIn, context_bucket,
};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs, Vocab};
use tessera_graph::{Bf16, DType, E4M3, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::form::writable;
use tessera_lower::{Device, Slot, Wants};
use tessera_run::{AddNorm, Error as RunError, Run, SliceOp, Sum};

/// Copies `rows` at `dst_row` and pads tail to `pad_to`.
pub(crate) fn fill_d2d(runner: &mut dyn Run, dst: Slot, copy: D2dCopy) -> Result<(), Error> {
    let row_bytes = copy.width * 4;
    if copy.rows > 0 {
        runner.copy_from(
            dst,
            copy.dst_row * row_bytes,
            copy.src,
            copy.rows * row_bytes,
        )?;
    }
    let end = copy.dst_row + copy.rows;
    if copy.pad_to > end {
        let base = runner.address(dst).ok_or(RunError::Unaddressed(0))?;
        let tail = end - 1;
        let tail_addr = base + (tail * row_bytes) as u64;
        let mut have = 1usize;
        while tail + have < copy.pad_to {
            let chunk = have.min(copy.pad_to - (tail + have));
            runner.copy_from(dst, (tail + have) * row_bytes, tail_addr, chunk * row_bytes)?;
            have += chunk;
        }
    }
    Ok(())
}

/// Expected `(vocab, hidden)` for a graph with a `Role::Ple` input.
pub(crate) fn ple_shape(graph: &Graph) -> Result<Option<(usize, usize)>, Error> {
    let Some(port) = graph.entries[0].inputs.iter().find(|p| p.role == Role::Ple) else {
        return Ok(None);
    };
    let hidden = port
        .ty
        .shape
        .0
        .last()
        .and_then(|d| d.value(&graph.dims, &|_| None))
        .map(|n| n as usize)
        .ok_or(Error::Taps)?;
    let vocab = graph
        .dims
        .iter()
        .find(|d| d.name == Vocab)
        .map(|d| d.size.max() as usize)
        .ok_or(Error::Taps)?;
    Ok(Some((vocab, hidden)))
}

/// Validates a direct `PleStore` against `want = (vocab, hidden)`.
pub(crate) fn validate_ple(
    want: Option<(usize, usize)>,
    tp_attached: bool,
    store: &mut PleStore,
) -> Result<(), Error> {
    let bad = |msg: String| Error::Ple(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg));
    if tp_attached {
        return Err(bad("dflash TP PLE store cannot be replaced".into()));
    }
    let Some((want_vocab, want_hidden)) = want else {
        return Err(Error::Port {
            entry: 0,
            role: Role::Ple,
        });
    };
    let Some((vocab, hidden, _)) = store.direct_spec() else {
        return Err(bad(
            "dflash requires an unmapped single direct PLE table".into()
        ));
    };
    if vocab != want_vocab || hidden != want_hidden {
        return Err(bad(format!(
            "dflash PLE shape [{vocab}, {hidden}] does not match [{want_vocab}, {want_hidden}]"
        )));
    }
    store.check_extent()?;
    Ok(())
}

/// Host `Role::Ple` activation rounding mode matching device `Gather`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleRound {
    None,
    Bf16Hw,
    Bf16Cuda,
    Bf16Soft,
    Fp8Hw,
    Fp8Soft,
}

/// Resolves the `head`-scope gather output rounding mode once on open.
pub(crate) fn ple_round(device: &Device) -> PleRound {
    let act = writable(device.pins.at("head").activations).name();
    let backend = device.platform.backend.as_str();
    let sm = device
        .platform
        .arch
        .strip_prefix("sm_")
        .and_then(|s| s.parse::<u32>().ok());
    match act {
        "bf16" => match backend {
            "host" => PleRound::Bf16Hw,
            "metal" if device.platform.limits.msl_bfloat => PleRound::Bf16Hw,
            "cuda" if sm.is_some_and(|v| v >= 80) => PleRound::Bf16Cuda,
            _ => PleRound::Bf16Soft,
        },
        "fp8" => match backend {
            "host" => PleRound::Fp8Hw,
            "cuda" if sm.is_some_and(|v| v >= 89) => PleRound::Fp8Hw,
            _ => PleRound::Fp8Soft,
        },
        _ => PleRound::None,
    }
}

/// Rounds host `Role::Ple` floats to match device gather output form.
pub(crate) fn round_ple(ple: Tensor, fmt: PleRowFormat, mode: PleRound) -> Tensor {
    if mode == PleRound::None || (mode == PleRound::Bf16Soft && fmt == PleRowFormat::Bf16) {
        return ple;
    }
    let Ok(src) = ple.floats() else {
        return ple;
    };
    if fmt == PleRowFormat::Bf16
        && matches!(mode, PleRound::Bf16Hw | PleRound::Bf16Cuda)
        && !src.iter().any(|v| v.is_nan())
    {
        return ple;
    }
    let out: Vec<f32> = match mode {
        PleRound::Bf16Hw => src.iter().map(|&v| f32::from(Bf16::from(v))).collect(),
        PleRound::Bf16Cuda => src
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    f32::from(Bf16(0x7fff))
                } else {
                    f32::from(Bf16::from(v))
                }
            })
            .collect(),
        PleRound::Bf16Soft => src
            .iter()
            .map(|&v| {
                let b = v.to_bits();
                let h = (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16;
                f32::from(Bf16(h))
            })
            .collect(),
        PleRound::Fp8Hw => src.iter().map(|&v| f32::from(E4M3::from(v))).collect(),
        PleRound::Fp8Soft => src
            .iter()
            .map(|&v| {
                let b = E4M3::from(v).0;
                if (b & 0x7f) == 0x7f {
                    if b & 0x80 != 0 { -480.0 } else { 480.0 }
                } else {
                    f32::from(E4M3(b))
                }
            })
            .collect(),
        PleRound::None => return ple,
    };
    Tensor::f32(ple.shape, out)
}

const PLE_HASH: u64 = 0x9E37_79B9_7F4A_7C15;

fn ple_slot(row: u64, mask: usize) -> usize {
    (row.wrapping_mul(PLE_HASH) as usize) & mask
}

fn ple_all_cached(tags: &[u64], vocab: usize, tokens: &[u32]) -> bool {
    if tags.is_empty() {
        return false;
    }
    let mask = tags.len() - 1;
    tokens.iter().all(|&t| {
        let id = u64::from(t);
        id >= vocab as u64 || tags[ple_slot(id, mask)] == id
    })
}

fn ple_mark_cached(
    tags: &mut Vec<u64>,
    seen: &mut Vec<u32>,
    epoch: &mut u32,
    cache_len: usize,
    vocab: usize,
    tokens: &[u32],
) {
    if tags.len() != cache_len {
        tags.clear();
        tags.resize(cache_len, u64::MAX);
        seen.clear();
        seen.resize(cache_len, 0);
        *epoch = 0;
    }
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        seen.fill(0);
        *epoch = 1;
    }
    let mask = cache_len - 1;
    for &t in tokens {
        let id = u64::from(t);
        if id >= vocab as u64 {
            continue;
        }
        let slot = ple_slot(id, mask);
        if seen[slot] != *epoch {
            seen[slot] = *epoch;
            tags[slot] = id;
        } else if tags[slot] != id {
            tags[slot] = u64::MAX;
        }
    }
}

/// Verifies all TP ranks agree on host vs device embedding.
pub(crate) fn agree_ple_mode(
    comm: Option<&mut Box<dyn Transport>>,
    has_ple: bool,
) -> Result<(), Error> {
    let Some(comm) = comm else {
        return Ok(());
    };
    let mine = [u8::from(has_ple)];
    let votes = comm.exchange(&mine).map_err(RunError::from)?;
    if votes.iter().all(|v| v.as_slice() == mine) {
        Ok(())
    } else {
        Err(RunError::OutputsDisagree.into())
    }
}

/// Coordinates host PLE lookup success and cache size on misses.
fn agree_ple(
    comm: Option<&mut Box<dyn Transport>>,
    cache_len: usize,
    res: Result<Tensor, Error>,
) -> Result<Tensor, Error> {
    let Some(comm) = comm else {
        return res;
    };
    let mut msg = [0u8; 9];
    msg[0] = u8::from(res.is_ok());
    msg[1..].copy_from_slice(&(cache_len as u64).to_le_bytes());
    let votes = comm.exchange(&msg).map_err(RunError::from)?;
    let same = votes
        .iter()
        .all(|v| v.len() == 9 && v[0] == 1 && v[1..] == msg[1..]);
    if same && cache_len > 0 {
        res
    } else {
        Err(res
            .err()
            .unwrap_or_else(|| RunError::OutputsDisagree.into()))
    }
}

/// Host `Role::Ple` state attached to a `Drafter`.
pub(crate) struct PleState {
    shape: Option<(usize, usize)>,
    round: PleRound,
    store: Option<PleStore>,
    tags: Vec<u64>,
    seen: Vec<u32>,
    epoch: u32,
}

impl PleState {
    pub(crate) fn new(graph: &Graph, device: &Device) -> Result<Self, Error> {
        Ok(Self {
            shape: ple_shape(graph)?,
            round: ple_round(device),
            store: None,
            tags: Vec::new(),
            seen: Vec::new(),
            epoch: 0,
        })
    }

    pub(crate) fn active(&self) -> bool {
        self.shape.is_some()
    }

    pub(crate) fn attach(&mut self, mut store: PleStore, ranked: bool) -> Result<(), Error> {
        validate_ple(self.shape, ranked && self.store.is_some(), &mut store)?;
        self.tags.clear();
        self.seen.clear();
        self.epoch = 0;
        self.store = Some(store);
        Ok(())
    }

    pub(crate) fn fill(
        &mut self,
        comm: Option<&mut Box<dyn Transport>>,
        tokens: &[u32],
        filled: usize,
    ) -> Result<Option<Tensor>, Error> {
        let Some((vocab, _)) = self.shape else {
            return Ok(None);
        };
        let warm = comm.is_some() && ple_all_cached(&self.tags, vocab, tokens);
        let (cache_len, res) = match self.store.as_mut() {
            Some(store) => {
                let fmt = store.direct_spec().map_or(PleRowFormat::F32, |(_, _, f)| f);
                let len = store.cache_len();
                let out = store
                    .fill_tokens(tokens, filled)
                    .map(|t| round_ple(t, fmt, self.round))
                    .map_err(Error::from);
                (len, out)
            }
            None => (
                0,
                Err(Error::Port {
                    entry: 0,
                    role: Role::Ple,
                }),
            ),
        };
        if warm {
            return res.map(Some);
        }
        let has_comm = comm.is_some();
        let out = match agree_ple(comm, cache_len, res) {
            Ok(t) => t,
            Err(e) => {
                self.tags.clear();
                return Err(e);
            }
        };
        if has_comm {
            ple_mark_cached(
                &mut self.tags,
                &mut self.seen,
                &mut self.epoch,
                cache_len,
                vocab,
                tokens,
            );
        }
        Ok(Some(out))
    }
}

/// On-device tap staging state inside the drafter's input buffer.
pub(crate) struct StagedTaps {
    filled: usize,
    slot: Slot,
    addr: u64,
    plan_id: u64,
    rows: usize,
    cap_ctx: u64,
    wants: Wants,
}

impl Drafter {
    #[doc(hidden)]
    pub fn has_staged(&self) -> bool {
        self.staged.is_some()
    }

    #[doc(hidden)]
    pub fn clear_staged(&mut self) {
        self.staged = None;
    }

    fn begin_stage(&mut self, filled: usize, max_end: usize) -> Result<bool, Error> {
        let cap_ctx = context_bucket(max_end.min(self.core.context), self.core.context);
        if self.core.slots == 1
            && let Some(lanes) = &self.core.lanes
            && lanes.pages() < self.core.max_pool_pages
        {
            let need = (cap_ctx as usize).div_ceil(lanes.page);
            if need > lanes.pages() {
                let target = (lanes.pages() * 2).max(need).min(self.core.max_pool_pages);
                self.core.resize_kv_pool(target)?;
            }
        }
        let sizes = [
            (Seqs, self.core.slots as u64),
            (Rows, filled as u64),
            (Context, cap_ctx),
            (Segments, 1),
            (Picks, 1),
        ];
        let wants = self.draft_wants();
        let (plan, _) = self.core.plans.wanting(
            &self.core.graph,
            0,
            wants,
            &sizes,
            &[Context, Segments],
            &self.core.device,
        )?;
        let plan_id = plan.id;
        let Some(&slot) = plan.inputs.get(4) else {
            return Ok(false);
        };
        let plain4 = slot.form.block() == 1
            && slot.form.bytes(1) == 4
            && filled * self.tap_width <= slot.len;
        if !plain4 {
            return Ok(false);
        }
        self.core.runner.replan(plan)?;
        let Some(addr) = self.core.runner.address(slot) else {
            return Ok(false);
        };
        self.staged = Some(StagedTaps {
            filled,
            slot,
            addr,
            plan_id,
            rows: 0,
            cap_ctx,
            wants,
        });
        Ok(true)
    }

    #[doc(hidden)]
    pub fn stage_taps(
        &mut self,
        taps: TapsIn<'_>,
        cap_rows: usize,
        max_end: usize,
    ) -> Result<bool, Error> {
        let TapsIn::Device { addr, rows, stride } = taps else {
            return Ok(false);
        };
        if rows == 0 {
            return Ok(true);
        }
        if stride > self.tap_width {
            return Ok(false);
        }
        let end_ctx = context_bucket(max_end.min(self.core.context), self.core.context);
        if self.staged.is_none() {
            let max_rows = self.core.context.max(self.core.slots * self.block);
            let filled = Self::tap_bucket(self.block, cap_rows.max(rows), max_rows);
            if rows > filled || !self.begin_stage(filled, max_end)? {
                return Ok(false);
            }
        }
        let Some(st) = self.staged.as_mut() else {
            return Ok(false);
        };
        if st.rows + rows > st.filled
            || end_ctx > st.cap_ctx
            || self.core.runner.plan().id != st.plan_id
            || self.core.runner.address(st.slot) != Some(st.addr)
        {
            return Ok(false);
        }
        let row_bytes = self.tap_width * 4;
        self.core
            .runner
            .copy_from(st.slot, st.rows * row_bytes, addr, rows * row_bytes)?;
        st.rows += rows;
        Ok(true)
    }

    fn read_staged(&self, st: &StagedTaps) -> Result<Vec<f32>, Error> {
        if st.rows == 0 {
            return Ok(Vec::new());
        }
        let raw = self.core.runner.read(st.slot)?;
        let floats = raw.floats().map_err(RunError::from)?;
        Ok(floats[..st.rows * self.tap_width].to_vec())
    }

    #[doc(hidden)]
    pub fn drain_staged(&mut self) -> Result<Option<Vec<f32>>, Error> {
        let Some(st) = self.staged.take() else {
            return Ok(None);
        };
        Ok(Some(self.read_staged(&st)?))
    }

    fn staged_flush_ready(
        &mut self,
        st: &StagedTaps,
        start: usize,
        wants: Wants,
    ) -> Result<bool, Error> {
        let need_ctx = context_bucket(start + self.block, self.core.context);
        if wants != st.wants || need_ctx > st.cap_ctx {
            return Ok(false);
        }
        if self.core.slots == 1
            && let Some(lanes) = &self.core.lanes
            && lanes.pages() < self.core.max_pool_pages
            && (st.cap_ctx as usize).div_ceil(lanes.page) > lanes.pages()
        {
            return Ok(false);
        }
        if self.core.runner.plan().id != st.plan_id
            || self.core.runner.address(st.slot) != Some(st.addr)
        {
            return Ok(false);
        }
        let sizes = [
            (Seqs, self.core.slots as u64),
            (Rows, st.filled as u64),
            (Context, st.cap_ctx),
            (Segments, 1),
            (Picks, 1),
        ];
        let (plan, _) = self.core.plans.wanting(
            &self.core.graph,
            0,
            wants,
            &sizes,
            &[Context, Segments],
            &self.core.device,
        )?;
        Ok(plan.id == st.plan_id && plan.inputs.get(4) == Some(&st.slot))
    }

    #[doc(hidden)]
    pub fn flush_staged(
        &mut self,
        slot: u32,
        anchor: u32,
        start: usize,
        ctx_pos: usize,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        let st = self.staged.take().ok_or(Error::Rows)?;
        let n_new = start.checked_sub(ctx_pos).ok_or(Error::RowPlace)?;
        if n_new == 0
            || n_new != st.rows
            || n_new > st.filled
            || slot as usize >= self.core.slots
            || start + self.block > self.core.context
        {
            return Err(Error::RowPlace);
        }
        if !self.staged_flush_ready(&st, start, wants)? {
            let host = self.read_staged(&st)?;
            return self.run_taps(slot, anchor, start, ctx_pos, TapsIn::Host(&host), wants);
        }
        let job = TapJob {
            slot,
            anchor,
            start,
            ctx_pos,
            taps: TapsIn::Host(&[]),
        };
        let pad = D2dCopy {
            input: 4,
            src: 0,
            dst_row: st.rows,
            rows: 0,
            pad_to: st.filled,
            width: self.tap_width,
        };
        self.exec_taps(&[job], st.filled, Some(st.cap_ctx), None, &[pad], wants)
    }
}

/// One transport shared by target and drafter in alternation.
pub(crate) struct SharedTransport(pub(crate) Rc<RefCell<Box<dyn Transport>>>);

impl Transport for SharedTransport {
    fn rank(&self) -> u32 {
        self.0.borrow().rank()
    }

    fn ranks(&self) -> u32 {
        self.0.borrow().ranks()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.0.borrow_mut().exchange(mine)
    }
}

/// One persistent sum grid shared by target and drafter.
pub(crate) struct SharedSum(pub(crate) Rc<RefCell<Box<dyn Sum>>>);

impl Sum for SharedSum {
    fn sum(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<(), RunError> {
        self.0.borrow_mut().sum(from, to, len, wire)
    }

    fn sum_bf16(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<bool, RunError> {
        self.0.borrow_mut().sum_bf16(from, to, len, wire)
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, RunError> {
        self.0.borrow_mut().sum_add_norm(args)
    }

    fn wire(&self) -> DType {
        self.0.borrow().wire()
    }

    fn carries(&self, wire: DType) -> bool {
        self.0.borrow().carries(wire)
    }

    fn shares_bus(&self) -> bool {
        self.0.borrow().shares_bus()
    }

    fn gather(&mut self, f: u64, t: u64, p: usize, n: usize, r: usize) -> Result<bool, RunError> {
        self.0.borrow_mut().gather(f, t, p, n, r)
    }

    fn gather_bf16(
        &mut self,
        f: u64,
        t: u64,
        p: usize,
        n: usize,
        r: usize,
    ) -> Result<bool, RunError> {
        self.0.borrow_mut().gather_bf16(f, t, p, n, r)
    }

    fn reduce_scatter(&mut self, op: SliceOp) -> Result<bool, RunError> {
        self.0.borrow_mut().reduce_scatter(op)
    }

    fn gather_rows(&mut self, op: SliceOp) -> Result<bool, RunError> {
        self.0.borrow_mut().gather_rows(op)
    }

    fn capturable(&self) -> bool {
        self.0.borrow().capturable()
    }

    fn pause(&mut self) -> Result<(), RunError> {
        self.0.borrow_mut().pause()
    }

    fn check(&mut self) -> Result<(), RunError> {
        self.0.borrow_mut().check()
    }

    fn timing(&mut self, on: bool) {
        self.0.borrow_mut().timing(on);
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, RunError> {
        self.0.borrow_mut().spent()
    }
}

#[doc(hidden)]
#[macro_export]
macro_rules! spec_entry {
    (
        $ty:ty,
        $policy:ty,
        $field:ident $(=> $setter:ident)?,
        |$this:ident, $target:ident, $req:ident, $p:ident, $emit:ident| $body:expr
    ) => {
        impl<'a> $ty {
            $(
                /// Configures adaptive or truncated draft length selection.
                pub fn $setter(mut self, $field: $policy) -> Self {
                    self.$field = $field;
                    self
                }
            )?

            /// Sets the maximum prompt rows per prefill step.
            pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
                self.prefill_chunk = Some(rows.max(1));
                self
            }

            /// Starts or flushes dynamic profiling on the target engine.
            pub fn settle(&mut self) -> Result<(), Error> {
                self.target.settle()
            }

            /// Follows rank 0's speculative requests until dismissed.
            pub fn follow(&mut self) -> Result<(), Error> {
                let $this = self;
                $crate::spec_loop::follow_loop(
                    $this.target,
                    <$policy>::decode,
                    |$target, $req, $p| {
                        let $emit: &mut dyn FnMut(Event) -> bool = &mut |_| true;
                        $body?;
                        Ok(())
                    },
                )
            }

            /// Greedy speculative decoding matching target output token-for-token.
            pub fn generate(
                &mut self,
                request: Request,
                emit: &mut dyn FnMut(Event) -> bool,
            ) -> Result<$crate::SpecStats, Error> {
                let $this = self;
                let $p = $this.$field.fresh();
                let mut $req = $crate::spec_loop::SpecReq {
                    request,
                    chunk: $this.prefill_chunk,
                };
                $this.target.settle()?;
                if !$crate::spec_loop::start_req($this.target, &mut $req, emit, |w| $p.encode(w))? {
                    $this.target.settle()?;
                    return Ok($crate::SpecStats::default());
                }
                let ($target, $emit) = (&mut *$this.target, emit);
                let stats = $body;
                $target.clear_slot_visual_local(0);
                $target.settle()?;
                stats
            }
        }
    };
}

/// Request context for DFlash skip-drafting and split timing.
pub(crate) struct DFlashCtx {
    block: usize,
    tap_width: usize,
    max_ctx: usize,
    d_ctx: usize,
    drop_before: usize,
    timing: DFlashTiming,
}

impl DFlashCtx {
    pub(crate) fn new(
        target: &dyn Hooks,
        drafter: &Drafter,
        policy: &SpecLen,
        request: &Request,
    ) -> Self {
        let win = drafter.sliding_window();
        Self {
            block: drafter.block(),
            tap_width: drafter.tap_width(),
            max_ctx: target.context(),
            d_ctx: drafter.context(),
            drop_before: win.map_or(0, |w| request.tokens.len().saturating_sub(w)),
            timing: DFlashTiming::new(target.rank(), request.guide.is_some(), policy),
        }
    }

    pub(crate) fn on_chunk(
        &self,
        drafter: &mut Drafter,
        pos: usize,
        prompt: &[u32],
        len: usize,
        taps: TapsBuf,
    ) -> Result<(), Error> {
        let end = pos + len;
        if end > self.drop_before && (prompt.len() - self.drop_before) + self.block <= self.d_ctx {
            let skip = self.drop_before.saturating_sub(pos);
            let (d_end, d_pos) = (end - self.drop_before, pos + skip - self.drop_before);
            let (in_t, w) = (taps.as_in_from(skip, self.tap_width), drafter.draft_wants());
            drafter.run_taps(0, prompt[end], d_end, d_pos, in_t, w)?;
        }
        Ok(())
    }

    pub(crate) fn init(&self, pos: usize, taps: TapsBuf, spec: SpecLen) -> DFlashState {
        let skip = self.drop_before.saturating_sub(pos);
        DFlashState::new(pos + skip - self.drop_before, skip, taps, spec)
    }

    pub(crate) fn draft(
        &self,
        target: &dyn Hooks,
        drafter: &mut Drafter,
        st: &mut DFlashState,
        start: usize,
        anchor: u32,
        remaining: usize,
    ) -> Result<Option<Vec<u32>>, Error> {
        let d_start = start - self.drop_before;
        let fits = start + self.block <= self.max_ctx && d_start + self.block <= self.d_ctx;
        if remaining == 0 {
            if d_start > st.taps.ctx_pos() && fits {
                let _ = flush_dflash_taps(target, drafter, &mut st.taps, anchor, d_start)?;
            } else if !fits {
                drafter.clear_staged();
                st.taps.clear();
            }
            st.last_lp = None;
            st.last_action = DraftAction::Skip;
            return Ok(None);
        }
        let avail = drafter
            .draft_k()
            .min(remaining.saturating_sub(1))
            .min(self.max_ctx.saturating_sub(start + 1));
        if remaining == 1 || !fits || avail == 0 {
            st.last_lp = None;
            st.last_action = DraftAction::Skip;
            drafter.clear_staged();
            st.taps.clear();
            return Ok(None);
        }
        let action = st.cooldown.decide(&st.spec, avail);
        st.last_action = action;
        if action == DraftAction::Skip {
            if let Some((in_t, live_rows)) = st.taps.live_in(self.tap_width) {
                let cap_rows = live_rows + st.cooldown.remaining() + 1;
                let max_end = (d_start + st.cooldown.remaining() + 1 + self.block).min(self.d_ctx);
                if drafter.stage_taps(in_t, cap_rows, max_end)? {
                    st.taps.drop_live();
                } else {
                    st.taps.materialize(target.runner(), self.tap_width)?;
                }
            }
            st.last_lp = None;
            return Ok(None);
        }
        let draft_t0 = Instant::now();
        let (out, flushed) = flush_dflash_taps(target, drafter, &mut st.taps, anchor, d_start)?;
        let (drafts, lp) = drafter.read_draft(&out)?;
        if flushed <= self.block {
            let draft_ms = draft_t0.elapsed().as_secs_f64() * 1e3;
            self.timing.observe_draft(&mut st.spec, draft_ms);
        }
        Ok(st.pick_draft(drafts, lp, avail))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance(
        &self,
        target: &dyn Hooks,
        drafter: &mut Drafter,
        st: &mut DFlashState,
        start: usize,
        spec_acc: (usize, usize),
        commit: usize,
        mut block_taps: TapsBuf,
        stats: &mut SpecStats,
        verify_ms: f64,
    ) -> Result<(), Error> {
        let next_start = start + commit;
        let next_avail = drafter
            .draft_k()
            .min(self.max_ctx.saturating_sub(next_start + 1));
        let next_d = next_start.saturating_sub(self.drop_before);
        let fits = next_start + self.block <= self.max_ctx && next_d + self.block <= self.d_ctx;
        let pass_taps = if !fits {
            drafter.clear_staged();
            None
        } else if drafter.has_staged() {
            block_taps.keep_rows(commit, self.tap_width);
            let max_end = (next_d + self.block).min(self.d_ctx);
            if drafter.stage_taps(block_taps.as_in(), 0, max_end)? {
                None
            } else {
                if let Some(host) = drafter.drain_staged()? {
                    st.taps.extend_pending(&host);
                }
                Some(block_taps)
            }
        } else {
            Some(block_taps)
        };
        st.advance(
            target.runner(),
            &self.timing,
            self.tap_width,
            spec_acc,
            commit,
            verify_ms,
            next_avail,
            fits,
            pass_taps,
            stats,
        )
    }

    pub(crate) fn finish(&self, policy: &mut SpecLen) {
        self.timing.finish(policy);
    }
}

fn flush_dflash_taps(
    target: &dyn Hooks,
    drafter: &mut Drafter,
    taps: &mut TapAccum,
    anchor: u32,
    d_start: usize,
) -> Result<(Vec<Slot>, usize), Error> {
    let (w, tap_width, ctx_pos) = (drafter.draft_wants(), drafter.tap_width(), taps.ctx_pos());
    let n_new = d_start.checked_sub(ctx_pos).ok_or(Error::RowPlace)?;
    if drafter.has_staged() {
        let out = drafter.flush_staged(0, anchor, d_start, ctx_pos, w)?;
        taps.finish_flush(d_start);
        return Ok((out, n_new));
    }
    if taps.is_live_only() {
        let (live, skip) = taps.take_live().expect("live taps");
        let in_t = live.as_in_from(skip, tap_width);
        let out = drafter.run_taps(0, anchor, d_start, ctx_pos, in_t, w)?;
        taps.finish_flush(d_start);
        return Ok((out, n_new));
    }
    taps.materialize(target.runner(), tap_width)?;
    let buf = taps.pending();
    if buf.len() != n_new * tap_width {
        return Err(Error::Rows);
    }
    let out = drafter.run_taps(0, anchor, d_start, ctx_pos, TapsIn::Host(buf), w)?;
    taps.finish_flush(d_start);
    Ok((out, n_new))
}
