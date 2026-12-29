//! Grouped Metal MoE prefill and fused gate+up kernels.

use super::MoeTune;
use tessera_graph::Order;
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, load_key};
use tessera_metal_trellis::group_draft;

const TX_SOURCE: &str = concat!(
    include_str!("../../mxfp4.metal"),
    include_str!("moe_tensor.metal")
);
const BF16_BN: usize = 128;
const BF16_BK: usize = 64;
const BF16_STRIDE: usize = 72;
const MX4_BK: usize = 32;
const MX4_STRIDE: usize = 40;
const PF_STRIDE: usize = 36;
const GU_BN: usize = 32;
const GU_THREADS: usize = 128;
const TX_SPLIT_MIN_K: usize = 1024;
const TX_SPLIT_MIN_BLK: usize = 16;
const TX_SPLIT_MAX: usize = 4;
const GUESS: f64 = 1.0e-12;

/// Picked MoE matmul sizes, expert layout, and optional fused post-op.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct MoeTxShape {
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    pub(crate) post: u32,
    pub(crate) cap_bits: u32,
}

impl MoeTxShape {
    /// Inputs, output, sizes, layout, and optional post-op arguments.
    pub(crate) fn args(&self, step: &Step) -> Vec<Arg> {
        let cap = f32::from_bits(self.cap_bits);
        let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
        args.extend([self.rows, self.n, self.k, self.count].map(Arg::count));
        args.extend([self.stride, self.offset, self.repeat, self.first].map(Arg::count));
        args.extend([Arg::value(&self.post), Arg::value(&cap)]);
        args
    }
}

/// Fused grouped gate+up MXFP4 shape and clamp limit.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct MoeGuShape {
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) off_g: usize,
    pub(crate) off_u: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    pub(crate) lim_bits: u32,
}

/// Expected active tiles under Poisson routing.
fn active_tiles_f(rows: usize, count: usize, bm: usize) -> f64 {
    let c = count.max(1) as f64;
    let avg = rows as f64 / c;
    let unique = (c * (1.0 - (-avg).exp())).max(1.0);
    let passes = rows.div_ceil(count.max(1)).div_ceil(bm) as f64;
    (max_tiles(rows, count, bm) as f64).min((unique * passes).max(1.0))
}

/// Whether grouped MXFP4 prefill meets row and density floors.
fn grouped_ok(s_rows: usize, s_count: usize, form: &str, g17: bool, tune: MoeTune<'_>) -> bool {
    let min_rows = if form == "mxfp4" {
        tune.pf_min_rows(|| if g17 { 45 } else { 16 })
    } else {
        64
    };
    let min_rpe = tune.pf_min_rpe_x10(|| if g17 && form == "mxfp4" { 1 } else { 10 });
    s_count > 0
        && s_rows >= min_rows
        && s_rows.saturating_mul(10) >= s_count.saturating_mul(min_rpe)
}

/// Adaptive tile height for grouped MoE prefill.
fn pick_bm(
    rows: usize,
    count: usize,
    n: usize,
    min_bm: usize,
    max_bm: usize,
    t: MoeTune<'_>,
) -> usize {
    if let Some(forced) = t.force_bm() {
        let snapped = match forced {
            ..=8 => 8,
            9..=16 => 16,
            17..=32 => 32,
            _ => 64,
        };
        return snapped.clamp(min_bm, max_bm);
    }
    let avg = rows / count.max(1);
    let raw = if avg <= t.bm8_max_rpe() || rows < 16 {
        8
    } else if avg <= t.bm16_max_rpe() || rows < 32 {
        16
    } else if avg <= t.bm32_max_rpe() || rows < 64 || n < 128 {
        32
    } else {
        64
    };
    raw.clamp(min_bm, max_bm)
}

/// Split-K factor for low-occupancy grouped MXFP4 tiles.
fn tx_splits(
    s: MoeTxShape,
    bm: usize,
    bn: usize,
    g17: bool,
    units: usize,
    tune: MoeTune<'_>,
) -> usize {
    if let Some(forced) = tune.tx_splits() {
        return forced.max(1);
    }
    if !g17 || bm > 16 || s.k < TX_SPLIT_MIN_K {
        return 1;
    }
    let nblk = s.k / MX4_BK;
    let active_tgs = (active_tiles_f(s.rows, s.count, bm).ceil() as usize) * s.n.div_ceil(bn);
    let goal = tune.tx_split_goal(|| (crate::g17_units(units) * 10).clamp(128, 4096));
    if active_tgs >= goal || active_tgs == 0 {
        return 1;
    }
    goal.div_ceil(active_tgs)
        .min(TX_SPLIT_MAX)
        .min((nblk / TX_SPLIT_MIN_BLK).max(1))
        .max(1)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("moe_metal_tx"),
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = tx_accepts,
    emits = tessera_linear::f32_only,
    needs = tx_needs(self),
    order = Order::PerConfig,
    source = Source::metal(TX_SOURCE, self.entry),
    launches = tx_launches,
    load = tx_load,
    load_key = load_key((self.shape, self.bm, self.bn, self.splits, self.form.name(), self.entry)),
)]
struct MetalMoeTx {
    shape: MoeTxShape,
    bm: usize,
    bn: usize,
    bk: usize,
    threads: usize,
    splits: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn tx_accepts(k: &MetalMoeTx, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 2 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn tx_smem(k: &MetalMoeTx) -> usize {
    let out_rows = k.bm.min(16);
    let out_b = out_rows * k.bn * 4;
    let ab = if k.form.name() == "mxfp4" {
        let nbuf = if k.bm <= 32 { 2 } else { 1 };
        nbuf * (k.bm + k.bn) * MX4_STRIDE * 2
    } else {
        k.bm * BF16_STRIDE * 2
    };
    ab.max(out_b) + k.bm * 8
}

fn tx_needs(k: &MetalMoeTx) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(k.threads, tx_smem(k))
    }
}

/// Shared analytic load for grouped MoE kernels.
fn grouped_load(
    dims: [usize; 5],
    tile: [usize; 5],
    scale: (f64, f64),
    form: &'static dyn Stored,
) -> Load {
    let [rows, n, k, count, repeat] = dims;
    let [bm, bn, bk, threads, splits] = tile;
    let tiles = max_tiles(rows, count, bm);
    let active = active_tiles_f(rows, count, bm);
    let groups = n.div_ceil(bn) * splits * tiles;
    let mut load = Load {
        threads: groups * threads,
        group: threads,
        trips: k.div_ceil(bk * splits) as f64,
        reads: vec![
            scale.0 * form.bytes(n * k) as f64 * active,
            (4 * (rows / repeat.max(1)) * k) as f64,
            (4 * (1 + 3 * tiles + rows)) as f64,
        ],
        written: (4 * splits * rows * n) as f64,
        flight: scale.1,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load
}

fn tx_load(k: &MetalMoeTx, _: usize) -> Option<Load> {
    let s = k.shape;
    let dims = [s.rows, s.n, s.k, s.count, s.repeat];
    let mut load = grouped_load(
        dims,
        [k.bm, k.bn, k.bk, k.threads, k.splits],
        (1.0, 1024.0),
        k.form,
    );
    load.trip.tensor_flops = (2 * k.bm * k.bn * k.bk / k.threads) as f64;
    load.trip.shared = (k.bm * k.bk / 2 / k.threads) as f64;
    Some(load)
}

fn tx_launches(k: &MetalMoeTx, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let shape = Shape::grid((s.n.div_ceil(k.bn) * k.splits, tiles), k.threads);
    let mut args = s.args(step);
    if k.form.name() == "mxfp4" {
        args.push(Arg::count(k.splits));
    }
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "moe_metal_tx_gu_mxfp4",
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = 2 * self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = matches!((input, form.name()), (0 | 3, "f32") | (1 | 2, "mxfp4")),
    emits = tessera_linear::f32_only,
    needs = gu_needs(self.bm),
    order = Order::PerConfig,
    source = Source::metal(TX_SOURCE, self.entry),
    launches = gu_launches,
    load = gu_load,
    load_key = load_key((self.shape, self.bm, self.entry)),
)]
struct MetalMoeGuTx {
    shape: MoeGuShape,
    bm: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn gu_needs(bm: usize) -> Needs {
    let ab = 2 * (bm + 64) * MX4_STRIDE * 2;
    let out_b = bm.min(16) * 64 * 4;
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(GU_THREADS, ab.max(out_b) + bm * 8)
    }
}

fn gu_load(k: &MetalMoeGuTx, _: usize) -> Option<Load> {
    let s = k.shape;
    let dims = [s.rows, s.n, s.k, s.count, s.repeat];
    let mut load = grouped_load(
        dims,
        [k.bm, GU_BN, MX4_BK, GU_THREADS, 1],
        (2.0, 1024.0),
        k.form,
    );
    load.trip.tensor_flops = (2 * k.bm * 64 * MX4_BK / GU_THREADS) as f64;
    load.trip.shared = (k.bm * MX4_BK / 2 / GU_THREADS) as f64;
    Some(load)
}

fn gu_launches(k: &MetalMoeGuTx, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let lim = f32::from_bits(s.lim_bits);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
    ];
    args.extend(
        [
            s.rows, s.n, s.k, s.count, s.stride, s.off_g, s.off_u, s.repeat,
        ]
        .map(Arg::count),
    );
    args.push(Arg::value(&lim));
    vec![Launch {
        args,
        shape: Shape::grid((s.n.div_ceil(GU_BN), tiles), GU_THREADS),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "moe_metal_pf_mxfp4",
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = matches!((input, form.name()), (0 | 2, "f32") | (1, "mxfp4")),
    emits = tessera_linear::f32_only,
    needs = pf_needs(self.bm),
    order = Order::PerConfig,
    source = Source::metal(super::SOURCE, self.entry),
    launches = pf_launches,
    load = pf_load,
    load_key = load_key((self.shape, self.bm, self.entry)),
)]
struct MetalMoePf {
    shape: MoeTxShape,
    bm: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn pf_needs(bm: usize) -> Needs {
    let smem = (bm + 64) * PF_STRIDE * 4 + bm * 4;
    Needs {
        tile: true,
        ..Needs::metal(super::THREADS, smem)
    }
}

fn pf_load(k: &MetalMoePf, _: usize) -> Option<Load> {
    let s = k.shape;
    let dims = [s.rows, s.n, s.k, s.count, s.repeat];
    let mut load = grouped_load(
        dims,
        [k.bm, 64, MX4_BK, super::THREADS, 1],
        (1.0, 512.0),
        k.form,
    );
    load.trip.tile_flops = (2 * k.bm * 64 * MX4_BK / super::THREADS) as f64;
    load.trip.shared = ((k.bm + 64) * MX4_BK / super::THREADS) as f64;
    Some(load)
}

fn pf_launches(k: &MetalMoePf, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let shape = Shape::grid((s.n.div_ceil(64), tiles), super::THREADS);
    vec![Launch {
        args: s.args(step),
        shape,
    }]
}

/// Grouped `MetalPickGroup` + Metal 4 `matmul2d` drafts for MoE prefill.
pub(crate) fn tensor_way(
    s: MoeTxShape,
    form: &'static dyn Stored,
    reads: &[Read],
    tune: MoeTune<'_>,
    g17: bool,
    units: usize,
    choice: usize,
) -> Vec<Draft> {
    if !grouped_ok(s.rows, s.count, form.name(), g17, tune) {
        return Vec::new();
    }
    let (bm, bn, bk, threads, entry, splits) = if form.name() == "mxfp4" {
        let bm = pick_bm(s.rows, s.count, s.n, 8, 64, tune);
        let (bn, threads, entry) = match bm {
            8 => (64, 128, "pm_mxfp4_tx8"),
            16 => (64, 128, "pm_mxfp4_tx16"),
            32 => (64, 128, "pm_mxfp4_tx32"),
            _ => (128, 256, "pm_mxfp4_tx64"),
        };
        let splits = tx_splits(s, bm, bn, g17, units, tune);
        (bm, bn, MX4_BK, threads, entry, splits)
    } else {
        if s.k < BF16_BK || s.n < 64 || i32::try_from(BF16_BN.saturating_mul(s.k)).is_err() {
            return Vec::new();
        }
        (64, BF16_BN, BF16_BK, 128, "pm_bf16_tx", 1)
    };
    let tx_shape = if splits > 1 {
        MoeTxShape { post: 0, ..s }
    } else {
        s
    };
    let tx = MetalMoeTx {
        shape: tx_shape,
        bm,
        bn,
        bk,
        threads,
        splits,
        form,
        entry,
    };
    let mut drafts = vec![
        group_draft(s.rows, s.count, s.first, bm, reads[2]).choice(choice),
        Draft::new(
            tx,
            [reads[0], reads[1], Read::Draft(0)],
            splits * s.rows * s.n,
        )
        .choice(choice),
    ];
    if splits > 1 {
        drafts.push(
            crate::block_metal::reduce_post_draft(
                s.rows,
                s.n,
                splits,
                Read::Draft(1),
                s.post,
                f32::from_bits(s.cap_bits),
                false,
            )
            .choice(choice),
        );
    }
    drafts
}

/// Grouped fused gate+up MXFP4 + SwiGLU Metal 4 drafts.
pub(crate) fn gu_tensor_way(
    s: MoeGuShape,
    form: &'static dyn Stored,
    reads: [Read; 4],
    tune: MoeTune<'_>,
    g17: bool,
) -> Option<Vec<Draft>> {
    if tune.gu_fuse(|| usize::from(g17)) == 0
        || !grouped_ok(s.rows, s.count, form.name(), g17, tune)
    {
        return None;
    }
    let bm = pick_bm(s.rows, s.count, s.n, 8, 32, tune);
    let entry = match bm {
        8 => "pm_mxfp4_gu_tx8",
        16 => "pm_mxfp4_gu_tx16",
        _ => "pm_mxfp4_gu_tx32",
    };
    let kernel = MetalMoeGuTx {
        shape: s,
        bm,
        form,
        entry,
    };
    Some(vec![
        group_draft(s.rows, s.count, s.first, bm, reads[3]).choice(0),
        Draft::new(
            kernel,
            [reads[0], reads[1], reads[2], Read::Draft(0)],
            s.rows * s.n,
        )
        .choice(0),
    ])
}

/// Grouped `MetalPickGroup` + Metal 3 `simdgroup_float8x8` drafts for MXFP4.
pub(crate) fn mxfp4_pf_way(
    s: MoeTxShape,
    form: &'static dyn Stored,
    reads: &[Read],
    tune: MoeTune<'_>,
    g17: bool,
    choice: usize,
) -> Vec<Draft> {
    if !grouped_ok(s.rows, s.count, form.name(), g17, tune) {
        return Vec::new();
    }
    let bm = pick_bm(s.rows, s.count, s.n, 8, 32, tune);
    let entry = match bm {
        8 => "pm_mxfp4_pf8",
        16 => "pm_mxfp4_pf16",
        _ => "pm_mxfp4_pf32",
    };
    let pf = MetalMoePf {
        shape: s,
        bm,
        form,
        entry,
    };
    vec![
        group_draft(s.rows, s.count, s.first, bm, reads[2]).choice(choice),
        Draft::new(pf, [reads[0], reads[1], Read::Draft(0)], s.rows * s.n).choice(choice),
    ]
}
