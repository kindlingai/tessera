//! Fused multi-stream wide-residual CUDA and ROCm lowering rules.

use crate::mhc_post_rms::strip_broadcast_views;
use crate::{
    bf16_mask, flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target, with_cuda_define,
};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::module::Ported;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, knob_table,
    load_key,
};

const KERNEL: &str = include_str!("wide_residual.cu");
const MAX_STREAMS: usize = 8;
const THREADS: usize = 256;
const CACHE_SLOTS: usize = 3;

tessera_lower::knob_table! {
    kernel "wide_residual";
    warps = 8, knob 1..=16;
    cache_slots = CACHE_SLOTS, knob 1..=4;
    vectors = 1, knob 1..=4;
}

tessera_device::device_module!(rocm_wr_source = Rocm("wide_residual.kernel", KERNEL));

knob_table! {
    kernel "rocm_wide_residual" as RocmTune;
    waves64 = 4, knob 1..=16;
    cache_slots = CACHE_SLOTS, knob 1..=8;
    waves_per_eu, knob 1..=16, unset;
}

#[derive(Clone, Copy, Debug)]
enum WideKind {
    Read,
    ReadNorm(f32),
    Write {
        w_scale: f32,
        max_forget: f32,
    },
    WriteReadNorm {
        w_scale: f32,
        max_forget: f32,
        eps: f32,
        emit_streams: bool,
    },
}

#[derive(Clone, Copy, Debug)]
struct WideSpec {
    kind: WideKind,
    rows: usize,
    streams: usize,
    dim: usize,
    bf16: u8,
    threads: usize,
    cache_slots: usize,
    vectors: usize,
    mix_bf16: bool,
}

impl WideSpec {
    fn kind_idx(&self) -> usize {
        match self.kind {
            WideKind::Read => 0,
            WideKind::ReadNorm(_) => 1,
            WideKind::Write { .. } => 2,
            WideKind::WriteReadNorm { .. } => 3,
        }
    }

    fn work(&self) -> usize {
        let base = self.rows * self.streams * self.dim;
        match self.kind {
            WideKind::Read => base * 2,
            WideKind::ReadNorm(_) => base * 2 + self.rows * self.dim * 3,
            WideKind::Write { .. } => base * 3,
            WideKind::WriteReadNorm { .. } => base * 5 + self.rows * self.dim * 3,
        }
    }

    fn guess(&self) -> f64 {
        match self.kind {
            WideKind::WriteReadNorm { .. } => GUESS * 0.04,
            _ => GUESS * 0.1,
        }
    }

    fn base(kind: WideKind, rows: usize, streams: usize, dim: usize, bf16: u8) -> Self {
        Self {
            kind,
            rows,
            streams,
            dim,
            bf16,
            threads: THREADS,
            cache_slots: CACHE_SLOTS,
            vectors: 1,
            mix_bf16: false,
        }
    }

    fn base_key(&self) -> (u8, usize, usize, usize, u8, bool, usize, usize) {
        (
            self.kind_idx() as u8,
            self.rows,
            self.streams,
            self.dim,
            self.bf16,
            self.emit_streams(),
            self.threads,
            self.cache_slots,
        )
    }

    fn tu_smem(&self) -> usize {
        (self.threads / 32 + MAX_STREAMS * 3 + self.cache_slots * 4 * self.threads) * 4
    }

    fn norm(&self) -> bool {
        matches!(
            self.kind,
            WideKind::ReadNorm(_) | WideKind::WriteReadNorm { .. }
        )
    }

    fn vec_blocks(&self) -> usize {
        (self.dim / 4).div_ceil(self.threads * self.vectors)
    }

    fn smem(&self) -> usize {
        match self.kind {
            WideKind::Read => MAX_STREAMS * 4,
            WideKind::ReadNorm(_) => (self.threads / 32 + MAX_STREAMS) * 4,
            WideKind::Write { .. } => MAX_STREAMS * 2 * 4,
            WideKind::WriteReadNorm { .. } => (self.threads / 32 + MAX_STREAMS * 3) * 4,
        }
    }

    fn emit_streams(&self) -> bool {
        matches!(
            self.kind,
            WideKind::WriteReadNorm {
                emit_streams: true,
                ..
            }
        )
    }

    const IN_COUNT: [usize; 4] = [2, 3, 4, 6];

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        let n = Self::IN_COUNT[self.kind_idx()];
        input < n && form_bf16(form) == Some(flag_bf16(self.bf16, input as u8))
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        let bit = Self::IN_COUNT[self.kind_idx()] as u8;
        form_bf16(form) == Some(flag_bf16(self.bf16, bit))
    }

    fn emits_at(&self, output: usize, form: &dyn Stored) -> bool {
        match (self.kind, output) {
            (_, 0) => self.emits(form),
            (
                WideKind::WriteReadNorm {
                    emit_streams: true, ..
                },
                1,
            ) => form_bf16(form) == Some(flag_bf16(self.bf16, 7)),
            _ => false,
        }
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let c = Arg::count;
        let v = Arg::value::<f32>;
        let vec_blocks = self.vec_blocks();
        let (args, shape) = match self.kind {
            WideKind::Read => (
                vec![
                    step.read(0),
                    step.read(1),
                    step.out(),
                    c(self.rows),
                    c(self.streams),
                    c(self.dim),
                    c(usize::from(self.bf16)),
                ],
                Shape::grid((vec_blocks, self.rows), self.threads),
            ),
            WideKind::ReadNorm(eps) => (
                vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.out(),
                    c(self.rows),
                    c(self.streams),
                    c(self.dim),
                    v(&eps),
                    c(usize::from(self.bf16)),
                ],
                Shape::grid((self.rows, 1), self.threads),
            ),
            WideKind::Write {
                w_scale,
                max_forget,
            } => (
                vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.read(3),
                    step.out(),
                    c(self.rows),
                    c(self.streams),
                    c(self.dim),
                    v(&w_scale),
                    v(&max_forget),
                    c(usize::from(self.bf16)),
                ],
                Shape::grid((vec_blocks, self.rows), self.threads),
            ),
            WideKind::WriteReadNorm {
                w_scale,
                max_forget,
                eps,
                emit_streams,
            } => {
                let s_out = if emit_streams {
                    step.out_at(1)
                } else {
                    step.out_at(0)
                };
                (
                    vec![
                        step.read(0),
                        step.read(1),
                        step.read(2),
                        step.read(3),
                        step.read(4),
                        step.read(5),
                        step.out_at(0),
                        s_out,
                        c(self.rows),
                        c(self.streams),
                        c(self.dim),
                        v(&w_scale),
                        v(&max_forget),
                        v(&eps),
                        c(usize::from(emit_streams)),
                        c(usize::from(self.bf16)),
                    ],
                    Shape::grid((self.rows, 1), self.threads),
                )
            }
        };
        vec![Launch { args, shape }]
    }

    fn load(&self) -> Option<Load> {
        let n = self.rows * self.dim;
        let streams = self.streams;
        let bytes = |bit, len| flag_bytes(self.bf16, bit, len);
        let rd_s = bytes(0, n * streams);
        let norm = self.norm();
        let write = matches!(
            self.kind,
            WideKind::Write { .. } | WideKind::WriteReadNorm { .. }
        );
        let mut reads = vec![rd_s];
        if write {
            reads.extend([bytes(1, n), bytes(2, streams), bytes(3, streams)]);
        }
        if norm || !write {
            reads.push(bytes(if write { 4 } else { 1 }, streams));
        }
        if norm {
            reads.push(bytes(if write { 5 } else { 2 }, self.dim));
        }
        let out = Self::IN_COUNT[self.kind_idx()] as u8;
        let written = bytes(out, if write && !norm { n * streams } else { n })
            + bytes(7, usize::from(self.emit_streams()) * n * streams);
        let blocks = self.rows * if norm { 1 } else { self.vec_blocks() };
        let passes = (self.dim / 4).div_ceil(self.threads);
        let reread = norm && passes > self.cache_slots;
        let again = usize::from(reread);
        let updates = usize::from(write) * (1 + again * usize::from(!self.emit_streams()));
        let loads = streams * (1 + again) + updates + usize::from(norm);
        let stores = usize::from(norm || !write)
            + streams * usize::from(write && (!norm || self.emit_streams()));
        let mut flight = bytes(0, streams * 4) + bytes(1, usize::from(write) * 4);
        let mut loaded = flight;
        if reread {
            loaded += if self.emit_streams() {
                bytes(7, streams * 4)
            } else {
                flight
            };
        }
        if norm {
            loaded += bytes(if write { 5 } else { 2 }, 4);
        } else {
            flight *= self.vectors as f64;
        }
        Some(Load {
            threads: blocks * self.threads,
            group: self.threads,
            trips: if norm {
                passes
            } else {
                self.vectors.min(passes)
            } as f64,
            trip: Ops {
                float: (4 * streams * (2 * updates + usize::from(norm || !write) * (1 + again))
                    + 12 * usize::from(norm)) as f64,
                loads: loads as f64,
                width: loaded / loads as f64,
                fresh: 1.0,
                stores: stores as f64,
                ..Ops::default()
            },
            reads,
            written,
            flight,
            group_bytes: self.smem() as f64,
        })
    }
}

trait HasWideSpec {
    fn spec(&self) -> WideSpec;
}

fn spec_accepts<K: HasWideSpec>(k: &K, i: usize, f: &dyn Stored) -> bool {
    k.spec().accepts(i, f)
}
fn spec_emits<K: HasWideSpec>(k: &K, f: &dyn Stored) -> bool {
    k.spec().emits(f)
}
fn spec_emits_at<K: HasWideSpec>(k: &K, o: usize, f: &dyn Stored) -> bool {
    k.spec().emits_at(o, f)
}
fn spec_launches<K: HasWideSpec>(k: &K, s: &Step) -> Vec<Launch> {
    k.spec().launches(s)
}
fn spec_load<K: HasWideSpec>(k: &K, _: usize) -> Option<Load> {
    k.spec().load()
}

/// Fused CUDA wide-residual stream read, write, and RMSNorm kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = WideResidual::META[self.0.spec.kind_idx()].0,
    sizes = [self.0.spec.rows, self.0.spec.streams, self.0.spec.dim],
    work = self.0.spec.work(),
    guess = self.0.spec.guess(),
    order = Order::PerConfig,
    accepts = spec_accepts,
    emits = spec_emits,
    emits_at = spec_emits_at,
    needs = needs(Backend::Cuda, self.0.spec.smem(), self.0.spec.threads),
    source = self.cuda_source(),
    launches = spec_launches,
    load = spec_load,
    load_key = self.key(),
    pdl,
)]
struct WideResidual(Ported<WideSpec, base::Port, base::Tune>);

impl HasWideSpec for WideResidual {
    fn spec(&self) -> WideSpec {
        self.0.spec
    }
}

impl WideResidual {
    const META: [(&'static str, &'static str); 4] = [
        ("cuda_wide_read", "tessera_wide_read_v2"),
        ("cuda_wide_read_norm", "tessera_wide_read_norm_v2"),
        ("cuda_wide_write", "tessera_wide_write_v2"),
        (
            "cuda_wide_write_read_norm",
            "tessera_wide_write_read_norm_v2",
        ),
    ];

    fn key(&self) -> u64 {
        let s = self.0.spec;
        load_key((s.base_key(), s.vectors, s.mix_bf16, self.0.tune))
    }

    fn cuda_source(&self) -> Source {
        let s = self.0.spec;
        let src = self.0.port.source(
            (self.0.tune, Some(("WR_THREADS", s.threads))),
            Self::META[s.kind_idx()].1,
        );
        let src = with_cuda_define(src, "WR_CACHE_SLOTS", s.cache_slots);
        let src = with_cuda_define(src, "WR_VECTORS", s.vectors);
        let src = with_cuda_define(src, "WR_STREAMS", s.streams);
        with_cuda_define(src, "WR_MIX_BF16", usize::from(s.mix_bf16))
    }
}

/// Fused ROCm wide-residual stream read, write, and RMSNorm kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = RocmWideResidual::META[self.spec.kind_idx()].0,
    sizes = [self.spec.rows, self.spec.streams, self.spec.dim],
    work = self.spec.work(),
    guess = self.spec.guess(),
    order = Order::PerConfig,
    accepts = spec_accepts,
    emits = spec_emits,
    emits_at = spec_emits_at,
    needs = needs(Backend::Rocm, self.spec.tu_smem(), self.spec.threads),
    source = self.source(),
    launches = spec_launches,
    load = spec_load,
    load_key = self.key(),
)]
struct RocmWideResidual {
    spec: WideSpec,
    waves_per_eu: Option<usize>,
}

impl HasWideSpec for RocmWideResidual {
    fn spec(&self) -> WideSpec {
        self.spec
    }
}

impl RocmWideResidual {
    const META: [(&'static str, &'static str); 4] = [
        ("rocm_wide_read", "rocm_wide_read"),
        ("rocm_wide_read_norm", "rocm_wide_read_norm"),
        ("rocm_wide_write", "rocm_wide_write"),
        ("rocm_wide_write_read_norm", "rocm_wide_wr_norm"),
    ];

    fn key(&self) -> u64 {
        load_key(("rocm", self.spec.base_key(), self.waves_per_eu))
    }

    fn source(&self) -> Source {
        let mut defs: Vec<(&'static str, usize)> = Vec::new();
        if self.spec.threads != THREADS {
            defs.push(("WR_THREADS", self.spec.threads));
        }
        if self.spec.cache_slots != CACHE_SLOTS {
            defs.push(("WR_CACHE_SLOTS", self.spec.cache_slots));
        }
        if let Some(w) = self.waves_per_eu {
            defs.push(("ROCM_WR_WAVES", w));
        }
        Source::rocm(
            cuda_prefixed(rocm_wr_source(), defs),
            Self::META[self.spec.kind_idx()].1,
        )
    }
}

fn valid_shape(shape: &[usize]) -> Option<(usize, usize, usize)> {
    let rank = shape.len();
    if rank < 2 {
        return None;
    }
    let (streams, dim) = (shape[rank - 2], shape[rank - 1]);
    let rows = shape[..rank - 2]
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)?;
    rows.checked_mul(streams)?
        .checked_mul(dim)?
        .checked_mul(8)?;
    let ok = (2..=MAX_STREAMS).contains(&streams)
        && dim > 0
        && dim.is_multiple_of(4)
        && rows > 0
        && i32::try_from(rows).is_ok()
        && u32::try_from(dim).is_ok();
    ok.then_some((rows, streams, dim))
}

/// Matches `expand_lead(sigmoid(read_logit))` over `[.., S, D]`.
struct WideReadMatch {
    streams_in: T,
    read_logit: T,
    mix_bf16: bool,
    rows: usize,
    streams: usize,
    dim: usize,
}

fn match_wide_read(tree: &Tree, at: T) -> Option<WideReadMatch> {
    let n = tree.node(at);
    let Term::Op(Op::Mix(axis)) = n.term else {
        return None;
    };
    let [streams_in, weights] = n.args[..] else {
        return None;
    };
    let sh = &tree.node(streams_in).shape;
    let (rows, streams, dim) = valid_shape(sh)?;
    if axis as usize != sh.len() - 2 || tree.root(weights) {
        return None;
    }
    let sig = strip_broadcast_views(tree, weights);
    if tree.root(sig) || tree.node(sig).shape != [streams] {
        return None;
    }
    let Term::Stage(Stage::Act(Act::Sigmoid)) = tree.node(sig).term else {
        return None;
    };
    let read_logit = tree.node(sig).args[0];
    (tree.node(read_logit).shape == [streams]).then_some(WideReadMatch {
        streams_in,
        read_logit,
        mix_bf16: form_bf16(writable(n.form))?,
        rows,
        streams,
        dim,
    })
}

/// Matched wide-residual write operands and gate scalars.
struct WideWriteMatch {
    streams_in: T,
    update: T,
    write_logit: T,
    retention_logit: T,
    rows: usize,
    streams: usize,
    dim: usize,
    w_scale: f32,
    max_forget: f32,
}

fn peel_retention(tree: &Tree, t: T, streams: usize) -> Option<(T, f32)> {
    let n0 = strip_broadcast_views(tree, t);
    if tree.root(n0) || tree.node(n0).shape != [streams] {
        return None;
    }
    let Term::Stage(Stage::Shift(one)) = tree.node(n0).term else {
        return None;
    };
    if (one - 1.0).abs() > 1e-6 {
        return None;
    }
    let n1 = tree.node(n0).args[0];
    if tree.root(n1) {
        return None;
    }
    let Term::Stage(Stage::Scale(neg_mf)) = tree.node(n1).term else {
        return None;
    };
    let n2 = tree.node(n1).args[0];
    if tree.root(n2) || tree.node(n2).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let n3 = tree.node(n2).args[0];
    if tree.root(n3) {
        return None;
    }
    let Term::Stage(Stage::Scale(neg_one)) = tree.node(n3).term else {
        return None;
    };
    if (neg_one + 1.0).abs() > 1e-6 {
        return None;
    }
    let logit = tree.node(n3).args[0];
    (tree.node(logit).shape == [streams]).then_some((logit, -neg_mf))
}

fn peel_write_gate(tree: &Tree, t: T, streams: usize) -> Option<(T, f32)> {
    let n0 = strip_broadcast_views(tree, t);
    if tree.root(n0) || tree.node(n0).shape != [streams] {
        return None;
    }
    let Term::Stage(Stage::Scale(w_scale)) = tree.node(n0).term else {
        return None;
    };
    let n1 = tree.node(n0).args[0];
    if tree.root(n1) || tree.node(n1).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let logit = tree.node(n1).args[0];
    (tree.node(logit).shape == [streams]).then_some((logit, w_scale))
}

fn peel_expanded_update(tree: &Tree, t: T, rank: usize, rows: usize, dim: usize) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let Term::Op(Op::View(View::Expand { axis, .. })) = tree.node(t).term else {
        return None;
    };
    if axis as usize != rank - 2 {
        return None;
    }
    let r = tree.node(t).args[0];
    if tree.root(r) {
        return None;
    }
    let Term::Op(Op::View(View::Reshape(_))) = tree.node(r).term else {
        return None;
    };
    let u = tree.node(r).args[0];
    (tree.elements(u) == rows * dim && tree.node(u).shape.last() == Some(&dim)).then_some(u)
}

fn match_wide_write(tree: &Tree, at: T) -> Option<WideWriteMatch> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Add) {
        return None;
    }
    let (rows, streams, dim) = valid_shape(&end.shape)?;
    let rank = end.shape.len();
    let parse_ret = |t: T| -> Option<(T, T, f32)> {
        if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [a, b] = tree.node(t).args[..] else {
            return None;
        };
        let one = |s: T, r: T| {
            let (logit, mf) = peel_retention(tree, r, streams)?;
            (tree.node(s).shape == end.shape).then_some((s, logit, mf))
        };
        one(a, b).or_else(|| one(b, a))
    };
    let parse_upd = |t: T| -> Option<(T, T, f32)> {
        if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [a, b] = tree.node(t).args[..] else {
            return None;
        };
        let one = |u: T, w: T| {
            let (logit, sc) = peel_write_gate(tree, w, streams)?;
            let upd = peel_expanded_update(tree, u, rank, rows, dim)?;
            Some((upd, logit, sc))
        };
        one(a, b).or_else(|| one(b, a))
    };
    let pair = |a: T, b: T| Some((parse_ret(a)?, parse_upd(b)?));
    let ((streams_in, retention_logit, max_forget), (update, write_logit, w_scale)) =
        pair(end.args[0], end.args[1]).or_else(|| pair(end.args[1], end.args[0]))?;
    Some(WideWriteMatch {
        streams_in,
        update,
        write_logit,
        retention_logit,
        rows,
        streams,
        dim,
        w_scale,
        max_forget,
    })
}

fn propose_wide_write<K: Kernel + 'static>(
    tree: &Tree,
    at: T,
    mk: &impl Fn(WideSpec) -> K,
) -> Option<Vec<Draft>> {
    let wm = match_wide_write(tree, at)?;
    u16::try_from(wm.rows).ok()?;
    let mask = bf16_mask(&[
        form_bf16(tree.node(wm.streams_in).form)?,
        form_bf16(tree.node(wm.update).form)?,
        form_bf16(tree.node(wm.write_logit).form)?,
        form_bf16(tree.node(wm.retention_logit).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    let kind = WideKind::Write {
        w_scale: wm.w_scale,
        max_forget: wm.max_forget,
    };
    let k = mk(WideSpec::base(kind, wm.rows, wm.streams, wm.dim, mask));
    let reads = [wm.streams_in, wm.update, wm.write_logit, wm.retention_logit];
    Some(vec![Draft::new(k, reads, wm.rows * wm.streams * wm.dim)])
}

fn propose_fused_norm<K: Kernel + 'static>(
    tree: &Tree,
    at: T,
    rm: &WideReadMatch,
    gain: T,
    eps: f32,
    mk: &impl Fn(WideSpec) -> K,
) -> Option<Draft> {
    let write_id = rm.streams_in;
    let wm = match_wide_write(tree, write_id)?;
    if wm.rows != rm.rows || wm.streams != rm.streams || wm.dim != rm.dim {
        return None;
    }
    let emit_streams = tree.root(write_id);
    let s_out_bf16 = form_bf16(writable(tree.node(write_id).form))?;
    let mask = bf16_mask(&[
        form_bf16(tree.node(wm.streams_in).form)?,
        form_bf16(tree.node(wm.update).form)?,
        form_bf16(tree.node(wm.write_logit).form)?,
        form_bf16(tree.node(wm.retention_logit).form)?,
        form_bf16(tree.node(rm.read_logit).form)?,
        form_bf16(tree.node(gain).form)?,
        form_bf16(writable(tree.node(at).form))?,
        s_out_bf16,
    ]);
    let kind = WideKind::WriteReadNorm {
        w_scale: wm.w_scale,
        max_forget: wm.max_forget,
        eps,
        emit_streams,
    };
    let mut spec = WideSpec::base(kind, rm.rows, rm.streams, rm.dim, mask);
    spec.mix_bf16 = rm.mix_bf16;
    let k = mk(spec);
    let reads = [
        wm.streams_in,
        wm.update,
        wm.write_logit,
        wm.retention_logit,
        rm.read_logit,
        gain,
    ];
    let mut draft = Draft::new(k, reads, rm.rows * rm.dim).choice(1);
    if emit_streams {
        draft = draft.also(write_id, rm.rows * rm.streams * rm.dim);
    }
    Some(draft)
}

fn propose_wide_read<K: Kernel + 'static>(
    tree: &Tree,
    at: T,
    mk: &impl Fn(WideSpec) -> K,
) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let (mix_t, norm) = match end.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            if tree.root(end.args[0]) {
                return None;
            }
            (
                end.args[0],
                Some((strip_broadcast_views(tree, end.args[1]), eps)),
            )
        }
        _ => (at, None),
    };
    let rm = match_wide_read(tree, mix_t)?;
    let mut drafts = Vec::with_capacity(2);
    if let Some((gain, eps)) = norm {
        if tree.node(gain).shape != [rm.dim] {
            return None;
        }
        if let Some(fused) = propose_fused_norm(tree, at, &rm, gain, eps, mk) {
            drafts.push(fused);
        }
        let mask = bf16_mask(&[
            form_bf16(tree.node(rm.streams_in).form)?,
            form_bf16(tree.node(rm.read_logit).form)?,
            form_bf16(tree.node(gain).form)?,
            form_bf16(writable(end.form))?,
        ]);
        let mut spec = WideSpec::base(WideKind::ReadNorm(eps), rm.rows, rm.streams, rm.dim, mask);
        spec.mix_bf16 = rm.mix_bf16;
        let k = mk(spec);
        drafts.push(Draft::new(
            k,
            [rm.streams_in, rm.read_logit, gain],
            rm.rows * rm.dim,
        ));
    } else {
        u16::try_from(rm.rows).ok()?;
        let mask = bf16_mask(&[
            form_bf16(tree.node(rm.streams_in).form)?,
            form_bf16(tree.node(rm.read_logit).form)?,
            form_bf16(writable(end.form))?,
        ]);
        let k = mk(WideSpec::base(
            WideKind::Read,
            rm.rows,
            rm.streams,
            rm.dim,
            mask,
        ));
        drafts.push(Draft::new(
            k,
            [rm.streams_in, rm.read_logit],
            rm.rows * rm.dim,
        ));
    }
    Some(drafts)
}

fn propose_with<K: Kernel + 'static>(
    tree: &Tree,
    at: T,
    mk: impl Fn(WideSpec) -> K,
) -> Option<Vec<Draft>> {
    propose_wide_read(tree, at, &mk).or_else(|| propose_wide_write(tree, at, &mk))
}

fn check(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    let drafts = propose_with(tree, at, |mut spec| {
        let target = plan_target(tree, spec.rows);
        let tune = port.tune(&tree.knobs, &target);
        let cfg = Tune::at(&tree.knobs, target);
        spec.threads = cfg.warps() * 32;
        spec.cache_slots = cfg.cache_slots();
        if !spec.norm() {
            spec.vectors = cfg.vectors();
        }
        WideResidual(Ported::new(spec, port, tune))
    })?;
    Some(Ok(drafts))
}

fn check_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, |mut spec| {
        let tune = RocmTune::at(&tree.knobs, plan_target(tree, spec.rows));
        spec.threads = tune.waves64() * 64;
        spec.cache_slots = tune.cache_slots();
        RocmWideResidual {
            spec,
            waves_per_eu: tune.waves_per_eu(),
        }
    })
}

kernel_file! {
    kernel = "wide_residual",
    file = "wide_residual.cu",
    rule = "cuda_wide_residual",
    check = check,
    concrete {
        max_streams: WR_MAX_STREAMS = 8;
    }
}

rocm_rule!("rocm_wide_residual", check_rocm);
