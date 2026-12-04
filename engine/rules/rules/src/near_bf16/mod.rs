//! Pipelined CUDA BF16 Tensor-Core 3x3 convolution over gathered neighbours.

use tessera_device::epilogue::{self, EPI_ROW_SCALE_ADD, has_bias2, has_other};
use tessera_graph::Order;
use tessera_linear::io::{THREADS, cuda_needs, epi_accepts, push_epi_reads, x_accepts};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_cuda_scaled_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites::Near;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree};

tessera_lower::knob_table! {
    kernel "fast_mm_bf16_near" as NearTune;
    min_blocks = 2, knob 1..=8;
    swizzle = 8, knob 1..=64;
    store_cs = 1, knob 0..=1;
    min_n = 64, knob 16..=512;
    min_m = 1, knob 1..=4096;
}

const TAPS: usize = 9;
const SMEM: usize = 48 * 1024;
const MAX_M: usize = (u32::MAX as usize) - 128;
const MAX_N: usize = (u32::MAX as usize) - 128;
const MAX_K: usize = (u32::MAX as usize) - 32;
const NEAR_BF16: &str = include_str!("near.cu");

tessera_device::device_module!(
    near_bf16_src,
    near_bf16_with = Cuda("near_bf16.kernel", NEAR_BF16, &[])
);

/// 3-stage pipelined BF16 Tensor-Core 3x3 conv, 128x128 per block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_bf16_near",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = near_accepts,
    emits = near_emits,
    needs = near_needs(),
    order = Order::PerConfig,
    source = near_source(self),
    launches = near_launches,
    shape = Shape::grid(near_grid(self.m, self.n), THREADS),
    load = near_load,
    load_key = tessera_lower::load_key((
        self.m,
        self.n,
        self.k,
        self.pixels,
        self.cin,
        self.mode,
        self.y_bf16,
        self.o_bf16,
        self.min_blocks,
        self.swizzle,
        self.store_cs,
    )),
    unproven,
)]
struct FastMmNear {
    m: usize,
    n: usize,
    k: usize,
    pixels: usize,
    cin: usize,
    mode: u32,
    y_bf16: bool,
    o_bf16: bool,
    min_blocks: usize,
    swizzle: usize,
    store_cs: bool,
}

fn near_grid(m: usize, n: usize) -> (usize, usize) {
    (n.div_ceil(128), m.div_ceil(128))
}

fn near_accepts(k: &FastMmNear, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => form.name() == "bf16",
        2 => !form.narrow(),
        _ => epi_accepts(k.mode, input, 3, k.o_bf16, form),
    }
}

fn near_emits(k: &FastMmNear, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn near_needs() -> Needs {
    Needs {
        bf16_tile: true,
        ..cuda_needs(SMEM)
    }
}

fn near_source(k: &FastMmNear) -> tessera_lower::Source {
    let mut defs = vec![
        ("X_BF16", 1usize),
        ("MM_NEAR_BLK", k.min_blocks),
        ("MM_NEAR_SWIZZLE", k.swizzle),
        ("MM_NEAR_STORE_CS", usize::from(k.store_cs)),
    ];
    if k.y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    if k.o_bf16 {
        defs.push(("O_BF16", 1));
    }
    near_bf16_with("tessera_mm_bf128x128_near", defs)
}

fn near_load(k: &FastMmNear, _: usize) -> Option<Load> {
    let (across, down) = near_grid(k.m, k.n);
    let mut reads = vec![
        (2 * k.n * k.k) as f64,
        (2 * k.m * k.cin) as f64,
        (4 * k.pixels * TAPS) as f64,
    ];
    push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    let mut load = Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: k.k as f64 / 32.0,
        reads,
        written: (if k.y_bf16 { 2 } else { 4 } * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    let t = &mut load.trip;
    (t.fresh, t.bf16_flops, t.loads, t.width) = (1.0, 4096.0, 4.0, 16.0);
    Some(load)
}

fn near_launches(k: &FastMmNear, step: &Step) -> Vec<Launch> {
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        pick(has_other(k.mode), 3),
        pick(has_bias2(k.mode), 4),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(k.pixels),
        Arg::count(k.cin),
        Arg::value(&k.mode),
    ];
    vec![Launch {
        args,
        shape: Shape::grid(near_grid(k.m, k.n), THREADS),
    }]
}

struct NearSite {
    src: T,
    w: T,
    ids: T,
    m: usize,
    n: usize,
    k: usize,
    pixels: usize,
    cin: usize,
}

impl MmDims for NearSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

fn near_site(tree: &Tree, mat: T) -> Option<NearSite> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        form,
        ..
    } = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if form.name() != "bf16" || !n.is_multiple_of(16) || m > MAX_M || n > MAX_N || k > MAX_K {
        return None;
    }
    let near: Near = tree.site(x)?;
    if near.taps != TAPS
        || near.pixels == 0
        || near.cin == 0
        || !near.cin.is_multiple_of(32)
        || k != TAPS * near.cin
        || tree.node(near.src).form.name() != "bf16"
        || m.checked_mul(n).is_none()
        || u32::try_from(near.pixels).is_err()
        || u32::try_from(near.cin).is_err()
    {
        return None;
    }
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let tune = NearTune::at(&tree.knobs, target);
    if m < tune.min_m() || n < tune.min_n() {
        return None;
    }
    Some(NearSite {
        src: near.src,
        w,
        ids: near.ids,
        m,
        n,
        k,
        pixels: near.pixels,
        cin: near.cin,
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_scaled_site(tree, at, near_site)?;
    if epilogue::code(epi.mode) == EPI_ROW_SCALE_ADD {
        return None;
    }
    let target = Target {
        rows: site.m as u64,
        chip: &tree.chip,
    };
    let tune = NearTune::at(&tree.knobs, target);
    let mm = FastMmNear {
        m: site.m,
        n: site.n,
        k: site.k,
        pixels: site.pixels,
        cin: site.cin,
        mode: epi.mode,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
        min_blocks: tune.min_blocks(),
        swizzle: tune.swizzle(),
        store_cs: tune.store_cs() != 0,
    };
    let reads = [site.src, site.w, site.ids]
        .into_iter()
        .chain(epi.other)
        .chain(epi.bias2);
    Some(vec![Draft::new(mm, reads, site.m * site.n)])
}

tessera_device::cuda_rule!("fast_mm_near", propose);
