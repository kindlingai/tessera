//! Multi-output CUDA/ROCm BF16 decode GEMV sharing one activation row.

mod cuda_prefill;
mod prefill;
mod site;

pub(crate) use site::{
    MAX_OUTS, MultiGroup, MultiPf, Site, bf16_accepts, find_group_for, match_site,
    match_swiglu_site, multi_draft, plain_bf16,
};

use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key,
};

const SRC: &str = include_str!("multi.cu");
const MAX_ROWS: usize = 8;
const MAX_NARROW_ROWS: usize = 16;
const MAX_K: usize = (u32::MAX as usize) - 8192;
const MAX_N: usize = (u32::MAX as usize) - 131_072;

pub(super) const ACT_LOCAL: &[(&str, &str)] = &[("act.cuh", include_str!("act.cuh"))];

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("bf16_multi.kernel", SRC, ACT_LOCAL)
);
tessera_device::device_module!(rocm_text = Rocm("bf16_multi.kernel", SRC, ACT_LOCAL));

tessera_lower::knob_table! {
    kernel "cuda_bf16_multi" as MultiTune;
    warps = 8, knob 1..=16;
    warps = 4, chip "sm_120";
    warps = 4, chip "sm_121";
    narrow_warps = 4, knob 1..=16;
    narrow_warps = 8, chip "sm_120";
    narrow_warps = 8, chip "sm_121";
    narrow_max_n = 512, knob 0..=(u32::MAX as u64);
    narrow_max_n = 1024, chip "sm_70";
    narrow_max_n = 8192, chip "sm_120";
    narrow_max_n = u32::MAX as usize, chip "sm_121";
    swiglu_narrow_max_n = 0, knob 0..=(u32::MAX as u64);
    swiglu_narrow_max_n = 1024, chip "sm_70";
    swiglu_narrow_max_n = 8192, chip "sm_120";
    swiglu_narrow_max_n = u32::MAX as usize, chip "sm_121";
    narrow_min_k = 1024, knob 256..=131072;
    narrow_min_trips = 1, knob 1..=16;
    narrow_min_trips = 3, chip "sm_121";
    narrow_x_kib = 0, knob 0..=256;
    narrow_x_kib = 32, chip "sm_121";
    min_blocks = 2, knob 1..=16;
    unroll_max_rows = 4, knob 1..=8;
    unroll_max_rows = 8, chip "sm_121";
    f32_unroll_max_rows = 4, knob 1..=8;
}

fn narrow_warps(t: &MultiTune<'_>, rows: usize, k: usize, x_bf16: bool) -> usize {
    let max_k = (k / 256).max(1);
    let mut w = t.narrow_warps().min(max_k);
    if t.narrow_min_trips() > 1 {
        let by_k = (k / (t.narrow_min_trips() * 256)).max(1);
        let p2 = 1usize << by_k.ilog2();
        w = w.min(p2.max(2).min(max_k));
    }
    let x_kib = t.narrow_x_kib();
    if x_kib > 0 {
        let x_bytes = if x_bf16 { 2 } else { 4 };
        let by_x = ((x_kib * 1024) / (rows * 256 * x_bytes)).max(1);
        w = w.min(1usize << by_x.ilog2());
    }
    w
}

tessera_lower::knob_table! {
    kernel "rocm_bf16_multi" as RocmMultiTune;
    warps = 8, knob 1..=16;
    narrow_warps = 4, knob 1..=16;
    narrow_max_n = 512, knob 0..=1024;
    narrow_min_k = 1024, knob 256..=131072;
    narrow_sk_goal = 40, knob 0..=256;
    narrow_sk_max = 16, knob 1..=32;
    coop_min_k = 1024, knob 256..=131072;
    coop_max_n = 16384, knob 0..=131072;
    max_groups = 65535, knob 40..=65535;
    swiglu_max_groups = 120, knob 40..=65535;
    waves_per_eu, knob 1..=16, unset;
}

/// Fused sibling BF16 decode GEMVs sharing one input.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match (self.rocm, self.swiglu, self.narrow) {
        (true, true, _) => "rocm_bf16_swiglu",
        (true, false, true) => "rocm_bf16_multi_narrow",
        (true, false, false) => "rocm_bf16_multi",
        (false, true, _) => "cuda_bf16_swiglu",
        (false, false, true) => "cuda_bf16_multi_narrow",
        (false, false, false) => "cuda_bf16_multi",
    },
    sizes = [self.rows, self.total_n(), self.k],
    work = self
        .rows
        .saturating_mul(self.total_n())
        .saturating_mul(self.k)
        .saturating_mul(if self.swiglu { 2 } else { 1 }),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = multi_needs(self),
    accepts = multi_accepts,
    emits = multi_emits,
    emits_at = multi_emits_at,
    source = multi_source(self),
    launches = multi_launches,
    shape = multi_shape(self),
    load = multi_load,
    load_key = load_key((
        (self.rows, self.count, self.ns, self.k, self.narrow, self.swiglu),
        (self.x_bf16, self.y_mask, self.warps, self.min_blocks, self.rocm),
        (self.coop, self.max_groups, self.rocm_waves, self.unroll2, self.narrow_cols, self.ks),
    )),
)]
struct Bf16Multi {
    rows: usize,
    count: u8,
    ns: [usize; MAX_OUTS],
    modes: [u32; MAX_OUTS],
    a: [f32; MAX_OUTS],
    b: [f32; MAX_OUTS],
    k: usize,
    narrow: bool,
    swiglu: bool,
    x_bf16: bool,
    y_mask: u32,
    warps: usize,
    min_blocks: usize,
    rocm: bool,
    coop: bool,
    max_groups: usize,
    rocm_waves: Option<usize>,
    unroll2: bool,
    narrow_cols: usize,
    ks: usize,
}

impl Bf16Multi {
    fn total_n(self) -> usize {
        if self.swiglu {
            self.ns[0]
        } else {
            self.ns[..self.count as usize].iter().sum()
        }
    }

    fn y_bf16(self, idx: usize) -> bool {
        ((self.y_mask >> idx) & 1) != 0
    }
}

fn multi_needs(k: &Bf16Multi) -> Needs {
    let (smem, threads) = if k.coop {
        (if k.swiglu { 64 } else { 32 }, 256)
    } else {
        (
            if k.narrow {
                k.warps * k.rows * k.narrow_cols * if k.swiglu { 8 } else { 4 }
                    + if !k.swiglu && k.rows > 8 && k.narrow_cols == 1 && k.ks == 1 {
                        32
                    } else {
                        0
                    }
                    + if k.ks > 1 { 4 } else { 0 }
            } else {
                0
            },
            k.warps * 32,
        )
    };
    let backend = if k.rocm { Backend::Rocm } else { Backend::Cuda };
    needs(backend, smem, threads)
}

fn multi_accepts(k: &Bf16Multi, input: usize, form: &dyn Stored) -> bool {
    bf16_accepts(k.x_bf16, k.count as usize, input, form)
}

fn multi_emits(k: &Bf16Multi, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16(0))
}

fn multi_emits_at(k: &Bf16Multi, output: usize, form: &dyn Stored) -> bool {
    if output < k.count as usize {
        plain_bf16(form) == Some(k.y_bf16(output))
    } else {
        true
    }
}

fn multi_source(k: &Bf16Multi) -> Source {
    if k.coop {
        let entry = match (k.swiglu, k.x_bf16) {
            (true, false) => "bm_swiglu_c_f32_v2",
            (true, true) => "bm_swiglu_c_bf16_v2",
            (false, false) => "bm_coop_f32_v2",
            (false, true) => "bm_coop_bf16_v2",
        };
        let text = cuda_prefixed(rocm_text(), k.rocm_waves.map(|v| ("BM_WAVES", v)));
        return Source::rocm(text, entry);
    }
    let entry = match (k.swiglu, k.narrow, k.x_bf16) {
        (true, false, false) => "bm_swiglu_f32_v2",
        (true, false, true) => "bm_swiglu_bf16_v2",
        (true, true, false) => "bm_swiglu_narrow_f32_v2",
        (true, true, true) => "bm_swiglu_narrow_bf16_v2",
        (false, false, false) => "bm_wide_f32_v2",
        (false, false, true) => "bm_wide_bf16_v2",
        (false, true, false) if k.ks > 1 => "bm_narrow_sk_f32_v2",
        (false, true, true) if k.ks > 1 => "bm_narrow_sk_bf16_v2",
        (false, true, false) => "bm_narrow_f32_v2",
        (false, true, true) => "bm_narrow_bf16_v2",
    };
    let w_def = (
        if k.narrow {
            "BM_NARROW_WARPS"
        } else {
            "BM_WARPS"
        },
        k.warps,
    );
    if k.rocm {
        let mut defs = vec![w_def];
        defs.extend((k.rows != 1).then_some(("BM_ROWS", k.rows)));
        defs.extend((k.narrow && k.narrow_cols > 1).then_some(("BM_NARROW_COLS", k.narrow_cols)));
        defs.extend(k.rocm_waves.map(|w| ("BM_WAVES", w)));
        Source::rocm(cuda_prefixed(rocm_text(), defs), entry)
    } else {
        let mut defs = Vec::with_capacity(4);
        defs.push(w_def);
        defs.push(("BM_BLK", k.min_blocks));
        if k.rows != 1 {
            defs.push(("BM_ROWS", k.rows));
        }
        if k.unroll2 {
            defs.push(("BM_UNROLL2", 1));
        }
        cuda_source_with(entry, defs)
    }
}

fn multi_shape(k: &Bf16Multi) -> Shape {
    if k.coop {
        return Shape::Grid {
            across: k.total_n().div_ceil(2).min(k.max_groups),
            down: 1,
            threads: 256,
        };
    }
    let across = if k.narrow {
        k.total_n().div_ceil(k.narrow_cols)
    } else {
        k.total_n().div_ceil(k.warps)
    };
    Shape::Grid {
        across,
        down: k.ks,
        threads: k.warps * 32,
    }
}

fn valid_grid(k: &Bf16Multi) -> bool {
    let Shape::Grid {
        across: a,
        down: d,
        threads: t,
    } = multi_shape(k)
    else {
        return false;
    };
    a > 0
        && d > 0
        && a <= i32::MAX as usize
        && d <= u16::MAX as usize
        && (!k.rocm || a.checked_mul(t).is_some_and(|w| w <= u32::MAX as usize))
}

fn multi_launches(k: &Bf16Multi, step: &Step) -> Vec<Launch> {
    if k.swiglu {
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(k.ns[0]),
            Arg::count(k.k),
            Arg::count(k.y_mask as usize),
        ];
        return vec![Launch {
            args,
            shape: multi_shape(k),
        }];
    }
    let c = k.count as usize;
    let mut args = Vec::with_capacity(3 + 6 * MAX_OUTS);
    args.push(step.read(0));
    for i in 0..MAX_OUTS {
        args.push(step.read(1 + i.min(c - 1)));
    }
    for i in 0..MAX_OUTS {
        args.push(step.out_at(i.min(c - 1)));
    }
    for i in 0..MAX_OUTS {
        args.push(Arg::count(if i < c { k.ns[i] } else { 0 }));
    }
    args.push(Arg::count(k.k));
    for i in 0..MAX_OUTS {
        args.push(Arg::count(k.modes[i] as usize));
        args.push(Arg::value(&k.a[i]));
        args.push(Arg::value(&k.b[i]));
    }
    args.push(Arg::count(k.y_mask as usize));
    if k.ks > 1 {
        args.push(step.out_at(c));
        args.push(step.out_at(c + 1));
        args.push(Arg::count(k.ks));
    }
    vec![Launch {
        args,
        shape: multi_shape(k),
    }]
}

fn multi_load(k: &Bf16Multi, _: usize) -> Option<Load> {
    let c = k.count as usize;
    let total_n = k.total_n();
    let threads = k.warps * 32;
    let groups = if k.narrow {
        total_n.div_ceil(k.narrow_cols) * k.ks
    } else {
        total_n.div_ceil(k.warps)
    };
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let mut reads = Vec::with_capacity(1 + c);
    reads.push((k.rows * k.k * x_w) as f64);
    let mut written = 0.0;
    if k.swiglu {
        let wb = (2 * k.ns[0] * k.k) as f64;
        reads.push(wb);
        reads.push(wb);
        let y_w = if k.y_bf16(0) { 2 } else { 4 };
        written = (k.rows * k.ns[0] * y_w) as f64;
    } else {
        for i in 0..c {
            reads.push((2 * k.ns[i] * k.k) as f64);
            let y_w = if k.y_bf16(i) { 2 } else { 4 };
            written += (k.rows * k.ns[i] * y_w) as f64;
        }
    }
    let trips = if k.narrow {
        (k.k as f64 / (k.warps * 256 * k.ks) as f64).max(1.0)
    } else {
        k.k.div_ceil(256) as f64
    };
    let r = k.rows as f64;
    let dual = if k.swiglu { 2.0 } else { 1.0 };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips,
        trip: Ops {
            float: 4.0 * dual * r,
            int: 4.0 + r,
            loads: dual + 1.0 + 0.25 * r,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written,
        flight: 512.0 * dual,
        group_bytes: if k.narrow {
            (k.warps * k.rows * k.narrow_cols * if k.swiglu { 8 } else { 4 }) as f64
        } else {
            0.0
        },
    })
}

fn find_group(tree: &Tree, at: T) -> Option<Vec<Site>> {
    find_group_for(tree, at, BF16_FORM.name(), 8, MAX_NARROW_ROWS, false)
}

fn match_swiglu(tree: &Tree, at: T, rocm: bool) -> Option<Draft> {
    let s = match_swiglu_site(tree, at, MAX_N, MAX_K)?;
    let min_rows = if rocm || !s.smlp_ok { 1 } else { 2 };
    let max_rows = if rocm { MAX_ROWS } else { MAX_NARROW_ROWS };
    if !(min_rows..=max_rows).contains(&s.rows) {
        return None;
    }
    let (rows, gn, gk, x_bf16) = (s.rows, s.n, s.k, s.x_bf16);
    let target = crate::plan_target(tree, rows);
    let (narrow, warps, min_blocks, coop, max_groups, rocm_waves, unroll2) = if rocm {
        let rt = RocmMultiTune::at(&tree.knobs, target);
        let c = rows == 1 && gk >= rt.coop_min_k() && gn <= rt.coop_max_n();
        let w = rt.warps().min(if gn <= 1024 { 2 } else { 4 });
        (
            false,
            w,
            0,
            c,
            rt.swiglu_max_groups(),
            rt.waves_per_eu(),
            false,
        )
    } else {
        let tune = MultiTune::at(&tree.knobs, target);
        let narrow = gn <= tune.swiglu_narrow_max_n() && gk >= tune.narrow_min_k();
        let w = if narrow {
            narrow_warps(&tune, rows, gk, x_bf16)
        } else {
            tune.warps().min(if gn <= 1024 { 2 } else { 4 })
        };
        let step = if narrow { w * 256 } else { 256 };
        let max_u = tune.unroll_max_rows().min(4);
        let u2 = rows > 1
            && rows <= max_u
            && if narrow {
                gk > 2 * step
            } else {
                gk >= 2 * step
            };
        (narrow, w, tune.min_blocks(), false, usize::MAX, None, u2)
    };
    let kernel = Bf16Multi {
        rows,
        count: 2,
        ns: [gn, 0, 0, 0, 0, 0],
        modes: [0; MAX_OUTS],
        a: [1.0; MAX_OUTS],
        b: [1.0; MAX_OUTS],
        k: gk,
        narrow,
        swiglu: true,
        x_bf16,
        y_mask: s.y_mask,
        warps,
        min_blocks,
        rocm,
        coop,
        max_groups,
        rocm_waves,
        unroll2,
        narrow_cols: 1,
        ks: 1,
    };
    if !valid_grid(&kernel) {
        return None;
    }
    let reads = vec![Read::Node(s.x), Read::Node(s.wg), Read::Node(s.wu)];
    Some(Draft::new(kernel, reads, rows * gn))
}

fn propose_with(tree: &Tree, at: T, rocm: bool) -> Option<Vec<Draft>> {
    if let Some(d) = match_swiglu(tree, at, rocm) {
        return Some(vec![d]);
    }
    let group = match find_group(tree, at) {
        Some(g) => g,
        None if rocm => {
            let s = match_site(tree, at, None, BF16_FORM.name(), 8, 1, false)?;
            let rt = RocmMultiTune::at(&tree.knobs, crate::plan_target(tree, s.rows));
            if s.rows == 1 && s.n < rt.narrow_sk_goal() && s.k >= rt.narrow_min_k() {
                vec![s]
            } else {
                return None;
            }
        }
        None => return None,
    };
    let total_n = group
        .iter()
        .try_fold(0usize, |acc, s| acc.checked_add(s.n))?;
    let (rows, k) = (group[0].rows, group[0].k);
    if total_n == 0
        || total_n > MAX_N
        || k > MAX_K
        || group
            .iter()
            .any(|s| s.n.checked_mul(k).and_then(|v| v.checked_mul(2)).is_none())
    {
        return None;
    }
    let target = crate::plan_target(tree, rows);
    let (narrow, warps, min_blocks, coop, max_groups, rocm_waves, unroll2) = if rocm {
        let rt = RocmMultiTune::at(&tree.knobs, target);
        let narrow = total_n <= rt.narrow_max_n() && k >= rt.narrow_min_k();
        let w = if narrow {
            rt.narrow_warps()
        } else {
            rt.warps()
        };
        let c = rows == 1 && !narrow && k >= rt.coop_min_k() && total_n <= rt.coop_max_n();
        (narrow, w, 0, c, rt.max_groups(), rt.waves_per_eu(), false)
    } else {
        let t = MultiTune::at(&tree.knobs, target);
        let narrow = total_n <= t.narrow_max_n() && k >= t.narrow_min_k();
        let x_bf16 = group[0].x_bf16;
        let w = if narrow {
            narrow_warps(&t, rows, k, x_bf16)
        } else {
            t.warps()
        };
        let step = if narrow { w * 256 } else { 256 };
        let max_u = if x_bf16 && narrow {
            t.unroll_max_rows()
        } else {
            t.unroll_max_rows().min(t.f32_unroll_max_rows())
        };
        let u2 = rows > 1 && rows <= max_u && if narrow { k > 2 * step } else { k >= 2 * step };
        (narrow, w, t.min_blocks(), false, usize::MAX, None, u2)
    };
    if rows > MAX_ROWS && (!narrow || group.len() < 2) {
        return None;
    }
    let (mg, reads) = MultiGroup::from_sites(&group);
    let (ns, mut modes, a, b, y_mask) = (mg.ns, mg.modes, mg.a, mg.b, mg.y_mask);
    for (m, s) in modes.iter_mut().zip(&group) {
        *m |= s.epi_round;
    }
    let narrow_cols = if rocm
        && narrow
        && !coop
        && tree.chip.starts_with("gfx12")
        && (2..=8).contains(&rows)
        && total_n >= 128
    {
        2
    } else {
        1
    };
    let ks = if rocm && narrow && !coop && narrow_cols == 1 {
        let rt = RocmMultiTune::at(&tree.knobs, target);
        let goal = rt.narrow_sk_goal();
        let max_ks = (k / (warps * 256)).min(rt.narrow_sk_max());
        if max_ks >= 2 && total_n < goal {
            goal.div_ceil(total_n).min(max_ks)
        } else {
            1
        }
    } else {
        1
    };
    if group.len() == 1 && rows == 1 && ks <= 1 {
        return None;
    }
    let kernel = Bf16Multi {
        rows,
        count: group.len() as u8,
        ns,
        modes,
        a,
        b,
        k,
        narrow,
        swiglu: false,
        x_bf16: group[0].x_bf16,
        y_mask,
        warps,
        min_blocks,
        rocm,
        coop,
        max_groups,
        rocm_waves,
        unroll2,
        narrow_cols,
        ks,
    };
    if !valid_grid(&kernel) {
        return None;
    }
    let mut draft = multi_draft(kernel, reads, &group);
    if ks > 1 {
        draft = draft.scratch(ks * rows * total_n).counters(total_n);
    }
    Some(vec![draft])
}

fn propose_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, true)
}

cuda_rule!("cuda_bf16_multi", propose_multi);
rocm_rule!("rocm_bf16_multi", propose_rocm);
