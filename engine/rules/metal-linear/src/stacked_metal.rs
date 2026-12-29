//! Native Metal decode and simdgroup_matrix prefill kernels for stacked matmuls.

use tessera_graph::{Op, Order, View};
use tessera_linear::blocks;
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::names;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    plan_target,
};

const LACKS: &[Backend] = Backend::Metal.others();

fn act_fmt(form: &dyn Stored) -> Option<usize> {
    tessera_lower::form::metal_code(form, false)
}

fn weight_fmt(form: &dyn Stored) -> Option<usize> {
    tessera_lower::form::metal_code(form, true)
}

#[derive(Clone, Copy)]
struct Entry {
    name: &'static str,
    threads: usize,
    smem: usize,
    tile_m: usize,
    tile_n: usize,
    tile: bool,
}

macro_rules! st_row {
    ($p:literal) => {
        names!([$p] "_f32" "_bf16" "_f16" "_fp8")
    };
}

const ENTRIES: [[&str; 4]; 6] = [
    st_row!("st_dec_nt"),
    st_row!("st_dec_t"),
    st_row!("st_pf16_nt"),
    st_row!("st_pf16_t"),
    st_row!("st_pf32_nt"),
    st_row!("st_pf32_t"),
];

const MX_DIRECT_MAX_ROWS: usize = 48;
const I8_QUANT_THREADS: usize = 256;
const I8_MAX_K: usize = (i32::MAX as usize) / (127 * 127);
fn st_tx_source() -> &'static str {
    tessera_lower::metal_source!(concat!(
        include_str!("metal4.metal"),
        include_str!("mma.metal"),
        include_str!("mx8_metal.metal"),
        include_str!("mx8_tensor.metal"),
        include_str!("stacked_metal.metal")
    ))
}

fn st_source() -> &'static str {
    tessera_lower::metal_source!(concat!(
        include_str!("mma.metal"),
        include_str!("mx8_metal.metal"),
        include_str!("mx8_tensor.metal"),
        include_str!("stacked_metal.metal")
    ))
}
const I8_SOURCE: &str = concat!(
    include_str!("metal4.metal"),
    "\n",
    include_str!("mx8_metal.metal"),
    "\n",
    include_str!("stacked_i8.metal"),
);

tessera_lower::knob_table! {
    kernel "stacked_metal" as StackedTune;
    mx_direct_max_rows = MX_DIRECT_MAX_ROWS, knob 1..=256;
    mx_direct_max_rows = 4, chip "applegpu_g17d";
    mx_tx_max_rows = 0, knob 0..=256;
    mx_tx_max_rows = 96, chip "applegpu_g17d";
    mx_tx_splits, knob 1..=8, dynamic;
    mx_tx_pipe = 0, knob 0..=3;
    mx_tx_pipe = 2, chip "applegpu_g17d";
    tx_short_max_rows = 48, knob 1..=256;
    tx_short_max_rows = 32, chip "applegpu_g17d";
    tx_tile_mode = 0, knob 0..=2;
    tx_tile_mode = 2, chip "applegpu_g17d";
    a8 = 0, knob 0..=1;
    a8_min_rows = 128, knob 1..=65536;
    a8_tile = 0, knob 0..=2;
}

impl Entry {
    const fn tx(
        name: &'static str,
        threads: usize,
        smem: usize,
        tile_m: usize,
        tile_n: usize,
    ) -> Self {
        Self {
            name,
            threads,
            smem,
            tile_m,
            tile_n,
            tile: false,
        }
    }
}

const ST_MX: [&str; 8] =
    names!(["st_mx_m"] "1_c2" "2_c2" "3_c2" "4_c2" "5_c2" "6_c2" "7_c2" "8_c2");
const TX_BF: [[&str; 2]; 4] = [
    ["st_tx_nt_bf16_128x128_8sg", "st_tx_t_bf16_128x128_8sg"],
    ["st_tx_nt_bf16_64x128", "st_tx_t_bf16_64x128"],
    ["st_tx_nt_bf16_32x64", "st_tx_t_bf16_32x64"],
    ["st_tx_nt_bf16", "st_tx_t_bf16"],
];

fn mx_b32_tile(rows: usize, long_k: bool) -> Entry {
    let (name, tm, sm) = match rows {
        ..=8 => ("st_tx_nt_mx8_8x64_b32s", 8, 11_520),
        9..=16 => ("st_tx_nt_mx8_16x64_b32s", 16, 10_240),
        17..=24 => ("st_tx_nt_mx8_24x64_b32s", 24, 11_264),
        25..=32 => ("st_tx_nt_mx8_32x64_b32", 32, 10_240),
        33..=40 if long_k => ("st_tx_nt_mx8_40x64_b32_4sg", 40, 10_240),
        33..=40 => ("st_tx_nt_mx8_40x64_b32", 40, 8_192),
        41..=48 if long_k => ("st_tx_nt_mx8_48x64_b32_4sg", 48, 10_240),
        41..=48 => ("st_tx_nt_mx8_48x64_b32", 48, 8_192),
        49..=64 => ("st_tx_nt_mx8_64x64_b32", 64, 10_240),
        65..=72 => ("st_tx_nt_mx8_72x64_b32", 72, 10_240),
        73..=80 => ("st_tx_nt_mx8_80x64_b32", 80, 10_240),
        _ => ("st_tx_nt_mx8_96x64_b32", 96, 10_240),
    };
    Entry::tx(name, 128, sm, tm, 64)
}

fn tx_wide(k: &MetalStacked) -> bool {
    k.x_form.name() == "bf16"
        && k.rows >= 64
        && k.n >= 128
        && k.batches * k.rows.div_ceil(64) * k.n.div_ceil(128) >= 128
}

/// The F32-input tile, if full tiles alone fill the GPU.
fn tx_full(k: &MetalStacked) -> Option<Entry> {
    let (tile_m, tile_n) = (128usize, 256usize);
    let spans = [
        tile_m.saturating_mul(k.x_stride[1]),
        tile_m.saturating_mul(k.o_stride[1]),
        tile_n.saturating_mul(k.step),
    ];
    (k.tx_tile_mode == 2
        && k.x_form.name() == "f32"
        && k.w_form.name() == "bf16"
        && !k.swapped
        && k.rows.is_multiple_of(tile_m)
        && k.n.is_multiple_of(tile_n)
        && k.batches * (k.rows / tile_m) * (k.n / tile_n) >= 128
        && spans.iter().all(|&s| i32::try_from(s).is_ok()))
    .then_some(Entry::tx("st_tx_nt_f32x_128x256", 512, 0, tile_m, tile_n))
}

fn tx_wide_128(k: &MetalStacked) -> bool {
    k.tx_tile_mode >= 1
        && k.x_form.name() == "bf16"
        && k.rows >= 128
        && k.n >= 128
        && k.batches * k.rows.div_ceil(128) * k.n.div_ceil(128) >= 128
        && i32::try_from(128usize.saturating_mul(k.x_stride[1])).is_ok()
        && i32::try_from(128usize.saturating_mul(k.o_stride[1])).is_ok()
}

fn mx_b64_tile(rows: usize) -> Entry {
    let (name, th, sm, tm) = match rows {
        ..=8 => ("st_tx_nt_mx8_8x32_b64s", 128, 10_240, 8),
        9..=16 => ("st_tx_nt_mx8_16x32_b64s", 128, 12_288, 16),
        17..=24 => ("st_tx_nt_mx8_24x32_b64s", 128, 14_336, 24),
        25..=32 => ("st_tx_nt_mx8_32x32_b64s", 128, 16_384, 32),
        33..=40 => ("st_tx_nt_mx8_40x32_b64", 64, 8_192, 40),
        41..=48 => ("st_tx_nt_mx8_48x32_b64", 64, 8_192, 48),
        49..=64 => ("st_tx_nt_mx8_64x32_b64", 64, 8_192, 64),
        65..=72 => ("st_tx_nt_mx8_72x32_b64", 64, 8_192, 72),
        73..=80 => ("st_tx_nt_mx8_80x32_b64", 64, 8_192, 80),
        _ => ("st_tx_nt_mx8_96x32_b64", 64, 8_192, 96),
    };
    Entry::tx(name, th, sm, tm, 32)
}

fn pick_entry(k: &MetalStacked) -> Entry {
    if k.w_form.name() == "mxfp8" {
        if k.tensor {
            if k.mx_tx_pipe >= 3 {
                return mx_b64_tile(k.rows);
            }
            if k.mx_tx_pipe >= 2 {
                return mx_b32_tile(k.rows, (k.k / 32).div_ceil(k.splits) > 64);
            }
            if k.mx_tx_pipe != 0 && k.splits > 1 && (33..=48).contains(&k.rows) {
                return Entry::tx("st_tx_nt_mx8_48x64_ks2_se", 128, 16_384, 48, 64);
            }
            let short = k.rows <= 32;
            let name = match (short, k.splits > 1) {
                (true, true) => "st_tx_nt_mx8_32x64_ks2",
                (true, false) => "st_tx_nt_mx8_32x64",
                (false, true) => "st_tx_nt_mx8_64x64_ks2",
                (false, false) => "st_tx_nt_mx8_64x64",
            };
            return Entry::tx(name, 128, 16_384, if short { 32 } else { 64 }, 64);
        }
        let mt = k.rows.min(8);
        let (name, nc) = if mt == 1 && k.batches * k.n < 2048 {
            ("st_mx_m1_c1", 1)
        } else {
            (ST_MX[mt - 1], 2)
        };
        return Entry::tx(name, 128, 0, mt, 4 * nc);
    }
    let sw = usize::from(k.swapped);
    if k.tensor {
        if let Some(full) = tx_full(k) {
            return full;
        }
        let (i, tm, tn, th) = if tx_wide_128(k) {
            (0, 128, 128, 256)
        } else if tx_wide(k) {
            (1, 64, 128, 128)
        } else if k.rows <= k.tx_short_max_rows {
            (2, 32, 64, 128)
        } else {
            (3, 64, 64, 128)
        };
        return Entry::tx(TX_BF[i][sw], th, 0, tm, tn);
    }
    let fi = weight_fmt(k.w_form).expect("verified weight form");
    if k.rows <= 4 {
        let (smem, tile_n) = if k.swapped { (2_048, 256) } else { (0, 8) };
        return Entry::tx(ENTRIES[sw][fi], 128, smem, k.rows, tile_n);
    }
    let big = k.rows > 16;
    let family = if big { 4 } else { 2 } + sw;
    Entry {
        name: ENTRIES[family][fi],
        threads: if big { 256 } else { 128 },
        smem: if big { 13_824 } else { 6_912 },
        tile_m: if big { 32 } else { 16 },
        tile_n: if big { 64 } else { 32 },
        tile: true,
    }
}

/// Native Metal decode and MMA kernel for stacked matmuls.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.swapped { "stacked_metal_t" } else { "stacked_metal" }),
    order = Order::PerConfig,
    sizes = [
        self.batches, self.rows, self.n, self.k, self.x_stride[0], self.x_stride[1],
        self.o_stride[0], self.o_stride[1], usize::from(self.tensor) + 1, self.splits,
    ],
    work = self.batches * self.rows * self.n * self.k,
    needs = metal_needs(self),
    accepts = metal_accepts,
    emits = metal_emits,
    source = metal_source(self),
    launches = metal_launches,
    load = metal_load,
    load_key = tessera_lower::load_key((
        self.batches, self.rows, self.n, self.k, self.x_stride, self.o_stride,
        (self.swapped, self.tensor, self.raw_x_bf16, self.raw_bf16, self.tx_tile_mode, self.tx_short_max_rows, self.splits, self.mx_tx_pipe),
        (self.x_form.name(), self.w_form.name(), self.out_form.name()),
    )),
    unproven,
)]
struct MetalStacked {
    batches: usize,
    rows: usize,
    n: usize,
    k: usize,
    block: usize,
    first: usize,
    step: usize,
    x_stride: [usize; 2],
    o_stride: [usize; 2],
    swapped: bool,
    tensor: bool,
    raw_x_bf16: bool,
    raw_bf16: bool,
    tx_tile_mode: usize,
    tx_short_max_rows: usize,
    splits: usize,
    mx_tx_pipe: usize,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

fn metal_needs(k: &MetalStacked) -> Needs {
    let e = pick_entry(k);
    Needs {
        tile: e.tile,
        msl_bfloat: k.tensor,
        tensor_ops: k.tensor,
        ..Needs::metal(e.threads, e.smem)
    }
}

fn metal_accepts(k: &MetalStacked, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => (k.raw_x_bf16 && form.name() == "f32") || form.name() == k.x_form.name(),
        1 => (k.raw_bf16 && form.name() == "f32") || form.name() == k.w_form.name(),
        _ => false,
    }
}

fn metal_emits(k: &MetalStacked, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn metal_source(k: &MetalStacked) -> Source {
    Source::metal(
        if k.tensor {
            st_tx_source()
        } else {
            st_source()
        },
        pick_entry(k).name,
    )
}

fn metal_load(k: &MetalStacked, _: usize) -> Option<Load> {
    let e = pick_entry(k);
    let r_tiles = k.rows.div_ceil(e.tile_m);
    let n_tiles = k.n.div_ceil(e.tile_n);
    let groups = k.batches * r_tiles * n_tiles * k.splits;
    let mx = k.w_form.name() == "mxfp8";
    let mx_direct = mx && !k.tensor;
    let mx_bf = mx && k.tensor && k.mx_tx_pipe >= 2;
    let k_step = if mx_direct {
        256
    } else if mx_bf && k.mx_tx_pipe == 2 {
        32
    } else if k.tensor {
        64
    } else {
        32
    };
    let w_reads = if mx_direct {
        k.w_form.bytes(k.batches * k.n * k.k) * r_tiles
    } else {
        k.w_form.bytes(k.batches * k.n * k.k)
    };
    let x_reads = if mx && k.tensor && k.raw_x_bf16 {
        2 * k.batches * k.rows * k.k
    } else {
        k.x_form.bytes(k.batches * k.rows * k.k)
    };
    let mut load = Load {
        threads: groups * e.threads,
        group: e.threads,
        trips: k.k.div_ceil(k_step).div_ceil(k.splits) as f64,
        reads: vec![x_reads as f64, w_reads as f64],
        written: k.out_form.bytes(k.batches * k.rows * k.n * k.splits) as f64,
        flight: 512.0,
        group_bytes: e.smem as f64,
        ..Load::default()
    };
    if mx_direct {
        load.trip.fresh = 1.0;
    }
    if k.tensor {
        let flops = (2 * e.tile_m * e.tile_n * k_step / e.threads) as f64;
        // Narrow mixed F32 tiles run below the native BF16 rate.
        load.trip.tensor_flops = if !mx_bf && k.x_form.name() == "f32" && e.tile_n < 256 {
            1.44 * flops
        } else {
            flops
        };
    } else if e.tile {
        load.trip.tile_flops = (2 * e.tile_m * e.tile_n * 32 / e.threads) as f64;
        load.trip.shared = (2 * (e.tile_m + e.tile_n) * 32 / e.threads) as f64;
    }
    Some(load)
}

fn metal_launches(k: &MetalStacked, step: &Step) -> Vec<Launch> {
    let e = pick_entry(k);
    let r_tiles = k.rows.div_ceil(e.tile_m);
    let n_tiles = k.n.div_ceil(e.tile_n);
    let x_fmt = act_fmt(k.x_form).expect("verified x_form");
    let o_fmt = act_fmt(k.out_form).expect("verified out_form");
    let flags = x_fmt | (o_fmt << 2);
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([k.batches, k.rows, k.n, k.k].map(Arg::count));
    args.extend([k.block, k.first, k.step, flags].map(Arg::count));
    args.extend(k.x_stride.into_iter().chain(k.o_stride).map(Arg::count));
    let shape = Shape::grid((n_tiles, k.batches * r_tiles * k.splits), e.threads);
    vec![Launch { args, shape }]
}

fn i8_tile(mode: usize) -> Entry {
    match mode {
        1 => Entry::tx("st_tx_nt_i8_64x128", 128, (64 + 128) * 4, 64, 128),
        2 => Entry::tx("st_tx_nt_i8_128x128", 256, (128 + 128) * 4, 128, 128),
        _ => Entry::tx("st_tx_nt_i8_64x64", 128, (64 + 64) * 4, 64, 64),
    }
}

/// Casts strided F32 stacked activations to padded contiguous BF16.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "st_cast_bf16_pad", order = Order::PerConfig,
    sizes = [self.batches, self.rows, self.pad_m, self.k, self.x_stride[0], self.x_stride[1]],
    work = self.batches * self.pad_m * self.k,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(128, 0) },
    accepts = form.name() == "f32", emits = tessera_linear::f32_only,
    source = Source::metal(st_tx_source(), "st_cast_bf16_pad"),
    launches = st_cast_launches, load = st_cast_load,
    load_key = tessera_lower::load_key((self.batches, self.rows, self.pad_m, self.k, self.x_stride)),
    shared, unproven,
)]
struct StackedCastPad {
    batches: usize,
    rows: usize,
    pad_m: usize,
    k: usize,
    x_stride: [usize; 2],
}

fn st_cast_load(c: &StackedCastPad, _: usize) -> Option<Load> {
    let rows = c.batches * c.pad_m;
    Some(Load {
        threads: c.k.div_ceil(1024).max(1) * rows * 128,
        group: 128,
        trips: 2.0,
        reads: vec![(4 * c.batches * c.rows * c.k) as f64],
        written: (2 * rows * c.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn st_cast_launches(c: &StackedCastPad, step: &Step) -> Vec<Launch> {
    let ([s0, s1], mut args) = (c.x_stride, vec![step.read(0), step.out()]);
    args.extend([c.batches, c.rows, c.pad_m, c.k, s0, s1].map(Arg::count));
    let shape = Shape::grid((c.k.div_ceil(1024).max(1), c.batches * c.pad_m), 128);
    vec![Launch { args, shape }]
}

/// Quantizes strided activations into contiguous row-scaled int8.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "st_quant_x_i8",
    order = Order::PerConfig,
    sizes = [self.batches, self.rows, self.k, self.x_stride[0], self.x_stride[1]],
    work = self.batches * self.rows * self.k,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(I8_QUANT_THREADS, 32) },
    accepts = form.name() == self.x_form.name(),
    emits = tessera_linear::f32_only,
    source = Source::metal(I8_SOURCE, "st_quant_x_i8"),
    launches = i8_qx_launches,
    load = i8_qx_load,
    load_key = tessera_lower::load_key((self.batches, self.rows, self.k, self.x_stride, self.x_form.name())),
    shared,
    unproven,
)]
struct StackedQuantX {
    batches: usize,
    rows: usize,
    k: usize,
    x_stride: [usize; 2],
    x_form: &'static dyn Stored,
}

fn i8_qx_load(c: &StackedQuantX, _: usize) -> Option<Load> {
    let total = c.batches * c.rows;
    let passes = if c.k <= 4096 { 1.0 } else { 2.0 };
    Some(Load {
        threads: total * I8_QUANT_THREADS,
        group: I8_QUANT_THREADS,
        trips: (c.k.div_ceil(I8_QUANT_THREADS * 4) as f64) * passes,
        reads: vec![(c.x_form.bytes(total * c.k) as f64) * passes],
        written: (total * c.k + 4 * total) as f64,
        flight: 512.0,
        group_bytes: 32.0,
        ..Load::default()
    })
}

fn i8_qx_launches(c: &StackedQuantX, step: &Step) -> Vec<Launch> {
    let x_fmt = act_fmt(c.x_form).expect("verified x_form");
    let mut args = vec![step.read(0), step.out()];
    args.extend([c.batches, c.rows, c.k, c.x_stride[0], c.x_stride[1], x_fmt].map(Arg::count));
    let shape = Shape::grid((1, c.batches * c.rows), I8_QUANT_THREADS);
    vec![Launch { args, shape }]
}

fn i8_qw_name(w: &dyn Stored) -> &'static str {
    if w.name() == "mxfp8" {
        "st_deq_mxfp8_i8"
    } else {
        "st_quant_bf16_i8"
    }
}

/// Quantizes stacked MXFP8 or BF16 weights to row-scaled int8.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = i8_qw_name(self.w_form),
    order = Order::PerConfig,
    sizes = [self.batches, self.n, self.k, self.block, self.first, self.step],
    work = self.batches * self.n * self.k,
    needs = Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(I8_QUANT_THREADS, if self.w_form.name() == "mxfp8" { 544 } else { 32 })
    },
    accepts = form.name() == self.w_form.name(),
    emits = tessera_linear::f32_only,
    source = Source::metal(I8_SOURCE, i8_qw_name(self.w_form)),
    launches = i8_qw_launches,
    load = i8_qw_load,
    load_key = tessera_lower::load_key((
        self.batches, self.n, self.k, self.block, self.first, self.step, self.w_form.name(),
    )),
    unproven,
)]
struct StackedQuantW {
    batches: usize,
    n: usize,
    k: usize,
    block: usize,
    first: usize,
    step: usize,
    w_form: &'static dyn Stored,
}

fn i8_qw_load(c: &StackedQuantW, _: usize) -> Option<Load> {
    let total = c.batches * c.n;
    let passes = if c.k <= 4096 { 1.0 } else { 2.0 };
    let smem = if c.w_form.name() == "mxfp8" {
        544.0
    } else {
        32.0
    };
    Some(Load {
        threads: total * I8_QUANT_THREADS,
        group: I8_QUANT_THREADS,
        trips: (c.k.div_ceil(I8_QUANT_THREADS * 4) as f64) * passes,
        reads: vec![(c.w_form.bytes(total * c.k) as f64) * passes],
        written: (total * c.k + 4 * total) as f64,
        flight: 512.0,
        group_bytes: smem,
        ..Load::default()
    })
}

fn i8_qw_launches(c: &StackedQuantW, step: &Step) -> Vec<Launch> {
    let total = c.batches * c.n;
    let mut args = vec![step.read(0), step.out()];
    if c.w_form.name() == "mxfp8" {
        args.extend([total, c.k].map(Arg::count));
    } else {
        args.extend([c.batches, c.n, c.k, c.block, c.first, c.step].map(Arg::count));
    }
    let shape = Shape::grid((1, total), I8_QUANT_THREADS);
    vec![Launch { args, shape }]
}

/// Metal 4 W8A8 INT8 stacked matmul with cooperative output store.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed("stacked_metal_i8"),
    order = Order::PerConfig,
    sizes = [
        self.batches, self.rows, self.n, self.k, self.o_stride[0], self.o_stride[1], self.tile,
    ],
    work = self.batches * self.rows * self.n * self.k,
    needs = i8_mm_needs(self),
    accepts = input <= 1 && form.name() == "f32",
    emits = tessera_linear::f32_only,
    source = Source::metal(I8_SOURCE, i8_tile(self.tile).name),
    launches = i8_mm_launches,
    load = i8_mm_load,
    load_key = tessera_lower::load_key((
        self.batches, self.rows, self.n, self.k, self.o_stride, self.tile, self.w_form.name(),
    )),
    unproven,
)]
struct StackedI8 {
    batches: usize,
    rows: usize,
    n: usize,
    k: usize,
    o_stride: [usize; 2],
    tile: usize,
    w_form: &'static dyn Stored,
}

fn i8_mm_needs(k: &StackedI8) -> Needs {
    let e = i8_tile(k.tile);
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(e.threads, e.smem)
    }
}

fn i8_mm_load(k: &StackedI8, _: usize) -> Option<Load> {
    let e = i8_tile(k.tile);
    let groups = k.batches * k.rows.div_ceil(e.tile_m) * k.n.div_ceil(e.tile_n);
    let x_rows = k.batches * k.rows;
    let w_rows = k.batches * k.n;
    let mut load = Load {
        threads: groups * e.threads,
        group: e.threads,
        trips: k.k.div_ceil(64) as f64,
        reads: vec![
            (x_rows * k.k + 4 * x_rows) as f64,
            (w_rows * k.k + 4 * w_rows) as f64,
        ],
        written: (4 * k.batches * k.rows * k.n) as f64,
        flight: 512.0,
        group_bytes: e.smem as f64,
        ..Load::default()
    };
    // INT8 matmul2d runs at ~2x BF16 tensor rate.
    load.trip.tensor_flops = 0.5 * (2 * e.tile_m * e.tile_n * 64 / e.threads) as f64;
    Some(load)
}

fn i8_mm_launches(k: &StackedI8, step: &Step) -> Vec<Launch> {
    let e = i8_tile(k.tile);
    let r_tiles = k.rows.div_ceil(e.tile_m);
    let n_tiles = k.n.div_ceil(e.tile_n);
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([k.batches, k.rows, k.n, k.k, k.o_stride[0], k.o_stride[1]].map(Arg::count));
    let shape = Shape::grid((n_tiles, k.batches * r_tiles), e.threads);
    vec![Launch { args, shape }]
}

/// Peels input swap permute and optional leading last-axis slice.
fn peel_input(tree: &Tree, x: T, batches: usize, rows: usize, k: usize) -> (T, [usize; 2]) {
    let is_swap = |t: T| matches!(&tree.node(t).term, Term::Op(Op::View(View::Permute(p))) if p[..] == [1, 0, 2]);
    if !is_swap(x) || tree.root(x) || act_fmt(tree.node(tree.node(x).args[0]).form).is_none() {
        return (x, [rows * k, k]);
    }
    let inner = tree.node(x).args[0];
    let slice_zero = matches!(
        &tree.node(inner).term,
        Term::Op(Op::View(View::Slice { axis: 2, start, .. }))
            if start.value(&tree.g.dims, &|d| tree.size(d)) == Some(0)
    );
    if slice_zero && !tree.root(inner) {
        let base = tree.node(inner).args[0];
        let base_node = tree.node(base);
        if let &[r, b, fk] = base_node.shape.as_slice()
            && (r, b) == (rows, batches)
            && act_fmt(base_node.form).is_some()
            && !matches!(base_node.term, Term::Op(Op::Attend(_)))
        {
            return (base, [fk, batches * fk]);
        }
    }
    (inner, [k, batches * k])
}

/// Proposes a Metal draft when the stacked site fits.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let outer = tree.node(at);
    let (mm_t, node, out_swap) = match &outer.term {
        Term::Op(Op::View(View::Permute(p))) if p[..] == [1, 0, 2] => {
            let inner = outer.args[0];
            if tree.root(inner) || tree.node(inner).term != Term::Op(Op::Matmul) {
                return None;
            }
            (inner, tree.node(inner), true)
        }
        Term::Op(Op::Matmul) => (at, outer, false),
        _ => return None,
    };
    let (x, w) = (node.args[0], node.args[1]);
    let b = blocks(tree, w)?;
    let (&[batches, n, k], xs) = (&tree.node(w).shape[..], &tree.node(x).shape[..]) else {
        return None;
    };
    if xs.len() != 3
        || xs[0] != batches
        || xs[2] != k
        || batches == 0
        || xs[1] == 0
        || n == 0
        || k == 0
    {
        return None;
    }
    let rows = xs[1];
    let (x, x_stride) = peel_input(tree, x, batches, rows, k);
    let o_stride = if out_swap {
        [n, batches * n]
    } else {
        [rows * n, n]
    };
    let x_form = plain(tree.node(x).form);
    let leaf_form = tree.node(b.leaf).form;
    let out_form = writable(outer.form);
    let mx = leaf_form.name() == "mxfp8";
    let w_form = if mx { leaf_form } else { plain(leaf_form) };
    if act_fmt(x_form).is_none() || act_fmt(out_form).is_none() {
        return None;
    }
    let tune = StackedTune::at(&tree.knobs, plan_target(tree, rows));
    let out_len = tree.elements(at);
    let x_is_f32 = x_form.name() == F32_FORM.name();
    let x_is_bf16 = x_form.name() == BF16_FORM.name();
    let a8_w_ok = (mx && b.first == 0 && b.rows == n && b.width == k)
        || (!mx && w_form.name() == BF16_FORM.name());
    if tune.a8() != 0
        && tree.tensor_ops
        && tree.compute_at(mm_t) == Compute::Bf16
        && rows >= tune.a8_min_rows()
        && !b.swapped
        && k.is_multiple_of(32)
        && k <= I8_MAX_K
        && out_form.name() == F32_FORM.name()
        && (x_is_f32 || x_is_bf16)
        && a8_w_ok
    {
        let tile = tune.a8_tile();
        let e = i8_tile(tile);
        let fits = u32::try_from(batches.saturating_mul(rows)).is_ok()
            && u32::try_from(batches.saturating_mul(n)).is_ok()
            && u32::try_from(b.rows.saturating_mul(b.width)).is_ok()
            && u32::try_from(x_stride[0]).is_ok()
            && u32::try_from(x_stride[1]).is_ok()
            && u32::try_from(o_stride[0]).is_ok()
            && u32::try_from(o_stride[1]).is_ok()
            && i32::try_from(e.tile_m.max(e.tile_n).saturating_mul(k)).is_ok()
            && i32::try_from(e.tile_m.saturating_mul(o_stride[1])).is_ok();
        if fits {
            let qx = StackedQuantX {
                batches,
                rows,
                k,
                x_stride,
                x_form,
            };
            let qw = StackedQuantW {
                batches,
                n,
                k,
                block: b.rows * b.width,
                first: b.first * b.width,
                step: b.width,
                w_form,
            };
            let mm = StackedI8 {
                batches,
                rows,
                n,
                k,
                o_stride,
                tile,
                w_form,
            };
            let qx_len = (batches * rows * k) / 4 + batches * rows;
            let qw_len = (batches * n * k) / 4 + batches * n;
            return Some(vec![
                Draft::new(qx, [x], qx_len).choice(0),
                Draft::new(qw, [b.leaf], qw_len).choice(0),
                Draft::new(mm, [Read::Draft(0), Read::Draft(1)], out_len).choice(0),
            ]);
        }
    }
    if mx {
        if b.swapped || x_form.name() != "f32" || out_form.name() != "f32" || !k.is_multiple_of(32)
        {
            return None;
        }
    } else if weight_fmt(w_form).is_none() {
        return None;
    }
    let kernel = MetalStacked {
        batches,
        rows,
        n,
        k,
        block: b.rows * b.width,
        first: b.first * b.width,
        step: b.width,
        x_stride,
        o_stride,
        swapped: b.swapped,
        tensor: false,
        raw_x_bf16: false,
        raw_bf16: false,
        tx_tile_mode: tune.tx_tile_mode(),
        tx_short_max_rows: tune.tx_short_max_rows(),
        splits: 1,
        mx_tx_pipe: tune.mx_tx_pipe(),
        x_form,
        w_form,
        out_form,
    };
    let x_elems = tree.elements(x);
    let x_rows = batches * rows;
    let x_cast_ok = x_elems.is_multiple_of(x_rows) && u32::try_from(x_elems).is_ok();
    let tx_strides = i32::try_from(96usize.saturating_mul(x_stride[1])).is_ok()
        && i32::try_from(k.max(128).saturating_mul(b.width)).is_ok()
        && i32::try_from(96usize.saturating_mul(o_stride[1])).is_ok();
    if mx {
        let mut drafts = Vec::new();
        let mut choice = 0usize;
        let pipe3 = tune.mx_tx_pipe() >= 3;
        let wide_mx = batches.saturating_mul(n.div_ceil(64)) >= 4 * tree.units.max(1);
        let big_mx = tune.mx_tx_pipe() >= 2
            && (rows <= 64 || k >= 512)
            && ((k >= if pipe3 { 512 } else { 1024 }
                && batches.saturating_mul(n).saturating_mul(k) >= 1_048_576)
                || (k >= 128 && wide_mx));
        let tx_mx_fit = rows > tune.mx_direct_max_rows()
            && rows <= tune.mx_tx_max_rows()
            && ((9..=64).contains(&rows) || big_mx)
            && tree.compute_at(mm_t) == Compute::Bf16
            && k.is_multiple_of(64)
            && b.width.is_multiple_of(32)
            && n >= 16
            && tx_strides;
        if rows <= tune.mx_direct_max_rows() || (rows <= 8 && !tx_mx_fit) {
            drafts.push(Draft::new(kernel, [x, b.leaf], out_len).choice(choice));
            choice += 1;
        }
        if tx_mx_fit {
            let f32s = big_mx && rows <= if pipe3 { 32 } else { 24 };
            let bf_pad = !f32s && big_mx && rows <= 96;
            let e = if pipe3 {
                mx_b64_tile(rows)
            } else {
                mx_b32_tile(rows, false)
            };
            let tile_m = e.tile_m;
            let splits = if f32s || bf_pad {
                let tiles = batches * rows.div_ceil(tile_m) * n.div_ceil(e.tile_n);
                let t = tiles.max(1);
                let goal = 512 * 128 / e.threads;
                let raw = if rows <= 8 && tiles <= 320 {
                    goal.div_ceil(t)
                } else {
                    goal / t
                };
                let (k_step, min_st) = if pipe3 { (64, 4) } else { (32, 8) };
                let def = raw.min((k / k_step) / min_st).clamp(1, 8);
                tune.mx_tx_splits(|| def).min(8).min(k / k_step).max(1)
            } else if k >= 128 {
                tune.mx_tx_splits(|| 2).min(2).min(k / 64).max(1)
            } else {
                1
            };
            let mut tx_mx = MetalStacked {
                tensor: true,
                raw_x_bf16: bf_pad,
                mx_tx_pipe: if f32s || bf_pad {
                    tune.mx_tx_pipe()
                } else {
                    tune.mx_tx_pipe().min(1)
                },
                splits,
                ..kernel
            };
            let mm_reads = if bf_pad {
                let pad_m = rows.next_multiple_of(tile_m);
                let cast = StackedCastPad {
                    batches,
                    rows,
                    pad_m,
                    k,
                    x_stride,
                };
                tx_mx.x_stride = [pad_m * k, k];
                drafts.push(Draft::new(cast, [x], (batches * pad_m * k) / 2).choice(choice));
                [Read::Draft(0), Read::Node(b.leaf)]
            } else {
                [Read::Node(x), Read::Node(b.leaf)]
            };
            drafts.push(Draft::new(tx_mx, mm_reads, splits * out_len).choice(choice));
            if splits > 1 {
                let src = Read::Draft(usize::from(bf_pad));
                drafts.push(
                    crate::block_metal::reduce_draft(batches * rows, n, splits, src).choice(choice),
                );
            }
            choice += 1;
        }
        let fit = rows > 8
            && !tx_mx_fit
            && tree.compute_at(mm_t) == Compute::Bf16
            && b.first == 0
            && b.rows == n
            && b.width == k
            && n >= 16
            && x_cast_ok
            && tx_strides
            && u32::try_from(batches.saturating_mul(n).saturating_mul(k) / 4).is_ok();
        if fit {
            let tx = MetalStacked {
                tensor: true,
                raw_x_bf16: true,
                raw_bf16: true,
                x_form: BF16_FORM,
                w_form: BF16_FORM,
                block: n * k,
                first: 0,
                step: k,
                ..kernel
            };
            let direct = MetalStacked {
                raw_x_bf16: false,
                x_form,
                ..tx
            };
            if tx_full(&direct).is_some() {
                drafts.push(
                    crate::mm_metal::dequant_mxfp8_bf16_draft(batches * n, k, leaf_form, b.leaf)
                        .choice(choice),
                );
                let reads = [Read::Node(x), Read::Draft(0)];
                drafts.push(Draft::new(direct, reads, out_len).choice(choice));
                return Some(drafts);
            }
            drafts.push(
                crate::tensor_mm_metal::cast_draft(x_rows, x_elems / x_rows, 1, Read::Node(x))
                    .choice(choice),
            );
            drafts.push(
                crate::mm_metal::dequant_mxfp8_bf16_draft(batches * n, k, leaf_form, b.leaf)
                    .choice(choice),
            );
            drafts.push(Draft::new(tx, [Read::Draft(0), Read::Draft(1)], out_len).choice(choice));
        }
        return (!drafts.is_empty()).then_some(drafts);
    }
    let mut drafts = vec![Draft::new(kernel, [x, b.leaf], out_len).choice(0)];
    let tx_ok = tree.compute_at(mm_t) == Compute::Bf16
        && rows >= 32
        && n >= 16
        && k >= 32
        && k.is_multiple_of(8)
        && (x_is_f32 || x_is_bf16)
        && w_form.name() == BF16_FORM.name()
        && out_form.name() == F32_FORM.name()
        && tx_strides;
    if tx_ok {
        let tx = MetalStacked {
            tensor: true,
            ..kernel
        };
        drafts.push(Draft::new(tx, [Read::Node(x), Read::Node(b.leaf)], out_len).choice(1));
        if x_is_f32 && x_cast_ok {
            let tx_bf = MetalStacked {
                tensor: true,
                raw_x_bf16: true,
                x_form: BF16_FORM,
                ..kernel
            };
            drafts.push(
                crate::tensor_mm_metal::cast_draft(x_rows, x_elems / x_rows, 1, Read::Node(x))
                    .choice(2),
            );
            drafts.push(Draft::new(tx_bf, [Read::Draft(0), Read::Node(b.leaf)], out_len).choice(2));
        }
    }
    Some(drafts)
}

tessera_lower::rule!("stacked_metal", propose, lacks = LACKS);
