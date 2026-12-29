//! Fast Metal 4 NAX kernels for `int4_g32` wide projections.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, load_key, sites,
};

const SOURCE: &str = concat!(
    include_str!("metal4.metal"),
    "\n",
    include_str!("dense.metal"),
    "\n",
    include_str!("mxfp4.metal"),
    "\n",
    include_str!("mm_metal_int4.metal")
);
const THREADS: usize = 128;
const BN: usize = 64;
const BK: usize = 32;
const STRIDE: usize = 40;
const CAST_ELEMS: usize = 128 * 4 * 4;
const GUESS: f64 = 1.0e-12;
const EPI_RELU2: u32 = 64;
const EPI_CLAMPED_RELU2: u32 = 128;
const EPI_Y_BF16: u32 = 512;

/// Casts F32 activations to packed BF16 for `int4_g32` NAX.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_int4_cast_bf16",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS,
    accepts = form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(THREADS, 0) },
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "mm_int4_cast_bf16"),
    launches = cast_launches,
    load = cast_load,
    load_key = load_key((self.m, self.k)),
    shared,
)]
struct MmInt4Cast {
    m: usize,
    k: usize,
}

fn cast_groups(c: &MmInt4Cast) -> usize {
    (c.m * c.k).div_ceil(CAST_ELEMS).max(1)
}

fn cast_load(c: &MmInt4Cast, _: usize) -> Option<Load> {
    let total = c.m * c.k;
    let mut load = Load {
        threads: cast_groups(c) * THREADS,
        group: THREADS,
        trips: 4.0,
        reads: vec![(4 * total) as f64],
        written: (2 * total) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn cast_launches(c: &MmInt4Cast, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((cast_groups(c), 1), THREADS);
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(c.m * c.k)],
        shape,
    }]
}

/// Pipelined sub-16KB Metal 4 NAX matmul for `int4_g32`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_metal",
    source = Source::metal(SOURCE, self.entry),
    order = Order::PerConfig,
    sizes = [self.m, self.n, self.k, 2],
    work = self.m * self.n * self.k,
    guess = GUESS,
    emits = form.name() == if self.y_bf16 { "bf16" } else { "f32" },
    accepts = nax_accepts,
    needs = nax_needs(self.bm),
    launches = nax_launches,
    load = nax_load,
    load_key = load_key((
        self.m, self.n, self.k, self.bm, self.splits, self.epi, self.cap_bits,
        self.x_bf16, self.y_bf16, self.entry,
    )),
)]
struct MetalMmInt4Nax {
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    splits: usize,
    epi: u32,
    cap_bits: u32,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn nax_accepts(k: &MetalMmInt4Nax, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == if k.x_bf16 { "bf16" } else { "f32" },
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn nax_smem(bm: usize) -> usize {
    let rows = if bm == 8 { 8 + BN } else { BN };
    2 * rows * STRIDE * 2
}

fn nax_needs(bm: usize) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(THREADS, nax_smem(bm))
    }
}

fn nax_load(k: &MetalMmInt4Nax, _: usize) -> Option<Load> {
    let (gm, gn) = (k.m.div_ceil(k.bm), k.n.div_ceil(BN));
    let x_b = if k.bm == 8 && !k.x_bf16 { 4 } else { 2 };
    let y_b = if k.y_bf16 { 2 } else { 4 };
    let mut load = Load {
        threads: gm * gn * k.splits * THREADS,
        group: THREADS,
        trips: k.k.div_ceil(BK * k.splits) as f64,
        reads: vec![
            (x_b * k.m * k.k) as f64,
            (gm.div_ceil(16) * k.form.bytes(k.n * k.k)) as f64,
        ],
        written: (y_b * k.splits * k.m * k.n) as f64,
        flight: 512.0,
        group_bytes: nax_smem(k.bm) as f64,
        ..Load::default()
    };
    load.trip.tensor_flops = (2 * k.bm * BN * BK / THREADS) as f64;
    load.trip.shared = (BN * BK / THREADS) as f64;
    load.trip.held = (k.bm * BN / THREADS) as f64;
    load.trip.fresh = 1.0;
    Some(load)
}

fn nax_launches(k: &MetalMmInt4Nax, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((k.m.div_ceil(k.bm) * k.n.div_ceil(BN), k.splits), THREADS);
    let cap = f32::from_bits(k.cap_bits);
    let epi = k.epi | if k.y_bf16 { EPI_Y_BF16 } else { 0 };
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([k.m, k.n, k.k, k.splits].map(Arg::count));
    args.extend([Arg::value(&epi), Arg::value(&cap)]);
    vec![Launch { args, shape }]
}

/// Epilogue and I/O flags for `int4_g32` NAX drafts.
#[derive(Clone, Copy)]
pub(crate) struct Int4Epi {
    pub(crate) epi: u32,
    pub(crate) cap: f32,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
}

/// Fast `int4_g32` NAX drafts on `applegpu_g17+`.
pub(crate) fn int4_nax_drafts(
    site: &sites::Matmul,
    reads: &[Read],
    io: Int4Epi,
    splits: impl Fn(usize) -> usize,
    choice: usize,
) -> Option<Vec<Draft>> {
    if site.m < 4 || (site.m <= 8 && site.k > 512) || (io.x_bf16 && site.m > 64) {
        return None;
    }
    let (bm, entry): (usize, &'static str) = match site.m {
        4..=8 => (
            8,
            if io.x_bf16 {
                "mm_int4_nax8_xbf"
            } else {
                "mm_int4_nax8"
            },
        ),
        9..=16 => (16, "mm_int4_nax16"),
        17..=32 => (32, "mm_int4_nax32"),
        33..=48 => (48, "mm_int4_nax48"),
        _ => (64, "mm_int4_nax64"),
    };
    if u32::try_from(site.m.saturating_mul(site.k)).is_err()
        || i32::try_from(bm.saturating_mul(site.k)).is_err()
        || i32::try_from(site.m.min(bm).saturating_mul(site.n)).is_err()
    {
        return None;
    }
    let ks = splits(bm);
    let cast_x = bm > 8 && !io.x_bf16;
    let mut out = Vec::with_capacity(3);
    let mut mm_reads = reads.to_vec();
    if cast_x {
        out.push(
            Draft::new(
                MmInt4Cast {
                    m: site.m,
                    k: site.k,
                },
                [reads[0]],
                (site.m * site.k).div_ceil(2),
            )
            .choice(choice),
        );
        mm_reads[0] = Read::Draft(0);
    }
    let k_idx = out.len();
    let kernel = MetalMmInt4Nax {
        m: site.m,
        n: site.n,
        k: site.k,
        bm,
        splits: ks,
        epi: if ks > 1 { 0 } else { io.epi },
        cap_bits: io.cap.to_bits(),
        x_bf16: io.x_bf16 && !cast_x,
        y_bf16: if ks > 1 { false } else { io.y_bf16 },
        form: site.form,
        entry,
    };
    out.push(Draft::new(kernel, mm_reads, ks * site.m * site.n).choice(choice));
    if ks > 1 {
        let post = match io.epi {
            EPI_RELU2 => 1,
            EPI_CLAMPED_RELU2 => 2,
            _ => 0,
        };
        out.push(
            crate::block_metal::reduce_post_draft(
                site.m,
                site.n,
                ks,
                Read::Draft(k_idx),
                post,
                io.cap,
                io.y_bf16,
            )
            .choice(choice),
        );
    }
    Some(out)
}
