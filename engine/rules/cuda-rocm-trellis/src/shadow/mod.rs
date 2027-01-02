//! Opt-in Blackwell boot-time NVFP4 shadow prefill kernels and eligibility.

use crate::{Backend, needs, plan_target, sm_arch};
use std::fmt;
use tessera_device::nvfp4_shadow::{LargeMCfg, pack_dyn_smem};
use tessera_graph::{Op, Order, Stage, View};
use tessera_linear::io::x_accepts;
use tessera_linear::trellis_form::dense_pick_cuda_pre;
use tessera_linear::{Dense, Epi, match_trellis_site};
use tessera_lower::form::{ActDtype, Load as Stored, PrefillShadow};
use tessera_lower::{
    Arg, Compute, Draft, Fp4ShadowArg, GUESS, Kernel, Launch, Load, Needs, Read, ShadowFormat,
    Shape, SignSide, Source, Step, T, Term, Tree, load_key,
};

const SM121_INT8_MIN_ROWS: usize = 1536;

tessera_lower::knob_table! {
    kernel "trellis_nvfp4_shadow" as ShadowDenseTune;
    enabled = 1, knob 0..=1;
    min_rows = 256, knob 65..=65536;
    a4 = 2, knob 0..=2;
    large_m = 1, knob 0..=1;
}

/// Compact `Debug` wrapper for CUDA NVFP4 source text.
#[derive(Clone, Copy)]
pub struct Nv4Text(pub &'static str);

impl fmt::Debug for Nv4Text {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("nvfp4.cu")
    }
}

fn nvfp4_text() -> Option<Nv4Text> {
    let m = tessera_lower::module::MODULES
        .iter()
        .find(|m| m.krate == "cuda-matmul" && m.file == "nvfp4.cu")?;
    Some(Nv4Text(tessera_device::module_text(m)))
}

fn nv4_source(text: Nv4Text, entry: &'static str, mode: usize, a4: usize) -> Source {
    tessera_device::cuda_source_with(
        text.0,
        entry,
        [("NV4_MULTI", 0), ("NV4_A4", a4), ("NV4_MODE", mode)],
    )
}

fn scale_ok(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "f16" | "b128_f16")
}

/// Finds `Op::Matmul` for `weight` under `at`, skipping `skip`.
pub fn shadow_weight_matmul(
    tree: &Tree,
    at: T,
    weight: T,
    skip: Option<T>,
    depth: usize,
) -> Option<T> {
    if Some(at) == skip || depth == 0 {
        return None;
    }
    let node = tree.node(at);
    if node.term == Term::Op(Op::Matmul) {
        return (node.args.get(1) == Some(&weight)).then_some(at);
    }
    if tree.leaf(at) || matches!(node.term, Term::Op(Op::Select(_))) {
        return None;
    }
    for &arg in &node.args {
        if let Some(mm) = shadow_weight_matmul(tree, arg, weight, skip, depth - 1) {
            return Some(mm);
        }
    }
    None
}

fn shadow_words(m: usize, k: usize, a4: bool) -> Option<usize> {
    let w = if a4 {
        let ns = k.div_ceil(128);
        let m_blk = m.div_ceil(256).checked_mul(2)?;
        m_blk
            .checked_mul(ns)?
            .checked_mul(2304)?
            .checked_add(m_blk.checked_mul(128)?)?
    } else {
        let nc = k / 64;
        let m_blk = m.div_ceil(128);
        m_blk.checked_mul(nc)?.checked_mul(4096)?
    };
    w.checked_mul(4)?;
    Some(w)
}

fn pack_grid_x(m: usize, k: usize, a4: bool) -> Option<usize> {
    if a4 {
        m.div_ceil(256).checked_mul(256)
    } else {
        let nc = k / 64;
        let m_pad = m.div_ceil(128).checked_mul(128)?;
        Some(m_pad.checked_mul(nc)?.checked_mul(8)?.div_ceil(256))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_nvfp4_shadow_pack",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS * 0.08,
    order = Order::PerConfig,
    needs = Needs {
        dynamic_shared: pack_dyn_smem(self.k, self.x_bf16, self.a4),
        ..needs(Backend::Cuda, if self.a4 { 32 } else { 0 }, 256)
    },
    accepts = x_accepts(self.x_bf16, form),
    emits = x_accepts(false, form),
    source = nv4_source(self.text, if self.a4 { "tessera_nvfp4_pack_dyn" } else { "tessera_nvfp4_pack_bf16" }, if self.a4 { 4 } else { 5 }, if self.a4 { 2 } else { 0 }),
    launches = pack_launches,
    load = Some(pack_load(self)),
    load_key = load_key((self.m, self.k, self.words, self.x_bf16, self.a4)),
    shared,
)]
struct Nv4ShadowPack {
    m: usize,
    k: usize,
    words: usize,
    x_bf16: bool,
    a4: bool,
    text: Nv4Text,
}

fn pack_launches(k: &Nv4ShadowPack, step: &Step) -> Vec<Launch> {
    let gx = pack_grid_x(k.m, k.k, k.a4).unwrap_or(1);
    vec![Launch::plain(
        step,
        &[k.m, k.k, usize::from(k.x_bf16)],
        Shape::grid((gx, 1), 256),
    )]
}

fn pack_load(k: &Nv4ShadowPack) -> Load {
    let ex = if k.x_bf16 { 2 } else { 4 };
    let ctas = pack_grid_x(k.m, k.k, k.a4).unwrap_or(1);
    let smem = if k.a4 {
        32 + pack_dyn_smem(k.k, k.x_bf16, true)
    } else {
        0
    };
    Load {
        group: 256,
        threads: ctas * 256,
        group_bytes: smem as f64,
        trips: 1.0,
        reads: vec![(k.m * k.k * ex) as f64],
        written: (k.words * 4) as f64,
        flight: 512.0,
        ..Load::default()
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = mm_name(self),
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = if self.lm.is_some() { GUESS * 0.11 } else { GUESS * 0.12 },
    order = Order::PerConfig,
    needs = mm_needs(self),
    accepts = mm_accepts,
    emits = x_accepts(self.y_bf16, form),
    source = mm_source(self),
    launches = mm_launches,
    load = Some(mm_load(self)),
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.x_bf16,
        self.y_bf16,
        self.a4,
        self.lm,
        self.turned,
        self.form.name(),
    )),
)]
struct Nv4ShadowMm {
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    a4: bool,
    lm: Option<LargeMCfg>,
    turned: bool,
    form: &'static dyn Stored,
    text: Nv4Text,
}

fn mm_name(k: &Nv4ShadowMm) -> &'static str {
    if k.lm.is_some() {
        "trellis_nvfp4_shadow_mm_lm"
    } else {
        "trellis_nvfp4_shadow_mm"
    }
}

fn mm_source(k: &Nv4ShadowMm) -> Source {
    if let Some(cfg) = k.lm {
        return cfg.source_from(k.text.0, false);
    }
    nv4_source(
        k.text,
        if k.a4 {
            "tessera_nvfp4_a4"
        } else {
            "tessera_nvfp4_mma"
        },
        if k.a4 { 3 } else { 5 },
        if k.a4 { 2 } else { 0 },
    )
}

fn mm_accepts(k: &Nv4ShadowMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        2 | 3 if k.turned => scale_ok(form),
        _ => false,
    }
}

fn mm_needs(k: &Nv4ShadowMm) -> Needs {
    if let Some(cfg) = k.lm {
        return cfg.needs();
    }
    if k.a4 {
        Needs {
            bf16_tile: true,
            mxfp8_tile: true,
            dynamic_shared: 84_096,
            ..needs(Backend::Cuda, 0, 256)
        }
    } else {
        Needs {
            bf16_tile: true,
            ..needs(Backend::Cuda, 45_072, 256)
        }
    }
}

fn mm_launches(k: &Nv4ShadowMm, step: &Step) -> Vec<Launch> {
    let shadow = Arg::Fp4Shadow(Box::new(Fp4ShadowArg {
        format: ShadowFormat::Nvfp4,
        weight: step.reads[1],
        su: k.turned.then(|| step.reads[2]),
        sv: k.turned.then(|| step.reads[3]),
        signs: None,
        su_first: 0,
        sv_first: 0,
        sign_side: SignSide::None,
    }));
    let flags = u32::from(k.x_bf16) | (u32::from(k.y_bf16) << 1);
    let mut args = vec![
        step.read(0),
        shadow,
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(flags as usize),
    ];
    if k.a4 {
        args.push(Arg::value(&0.0f32));
    }
    let grid = if let Some(cfg) = k.lm {
        cfg.grid()
    } else if k.a4 {
        Shape::grid((k.n.div_ceil(128), k.m.div_ceil(256)), 256)
    } else {
        Shape::grid((k.n.div_ceil(128), k.m.div_ceil(128)), 256)
    };
    vec![Launch { args, shape: grid }]
}

fn mm_load(k: &Nv4ShadowMm) -> Load {
    let w_bytes = 4 + k.n * (k.k / 16) * 9;
    if let Some(cfg) = k.lm {
        return cfg.traffic(k.m, k.n, k.k, k.y_bf16, w_bytes);
    }
    let (gx, gy, k_step, smem) = if k.a4 {
        (k.n.div_ceil(128), k.m.div_ceil(256), 128, 84_096.0)
    } else {
        (k.n.div_ceil(128), k.m.div_ceil(128), 64, 45_072.0)
    };
    let x_bytes = if k.a4 {
        k.m * (k.k / 16) * 9
    } else {
        k.m * k.k * 2
    };
    let y_bpe = if k.y_bf16 { 2 } else { 4 };
    Load {
        group: 256,
        threads: gx * gy * 256,
        group_bytes: smem,
        trips: k.k.div_ceil(k_step) as f64,
        reads: vec![w_bytes as f64, x_bytes as f64],
        written: (y_bpe * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    }
}

/// Planned dense NVFP4 shadow configuration.
pub struct ShadowPlan {
    pub text: Nv4Text,
    pub a4: bool,
    pub large_m: bool,
    pub lm: Option<LargeMCfg>,
    pub words: usize,
}

/// Checks whether `d` can run on NVFP4 shadows.
pub fn shadow_eligible_dense(tree: &Tree, at: T, d: &Dense, skip: Option<T>) -> Option<ShadowPlan> {
    if tree.prefill_shadow != PrefillShadow::All
        || !sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || d.pre_rotated
        || !d.k.is_multiple_of(128)
        || !d.n.is_multiple_of(128)
        || d.m > u32::MAX as usize
        || d.n > u32::MAX as usize
        || d.k > u32::MAX as usize
    {
        return None;
    }
    let mm = shadow_weight_matmul(tree, at, d.w, skip, 12)?;
    if tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    let tgt = plan_target(tree, d.m);
    let tune = ShadowDenseTune::at(&tree.knobs, tgt);
    let a4 = tune.a4() != 0;
    // Defer sm_121 INT8 dense shadows below 1536 rows.
    let no_min = tree
        .knobs
        .lookup_at("trellis_nvfp4_shadow", "min_rows", &tgt)
        .is_none();
    let min_rows = if sm_arch(&tree.chip) == Some(121)
        && tree.act_dtypes.dense == ActDtype::Int8
        && a4
        && no_min
    {
        tune.min_rows().max(SM121_INT8_MIN_ROWS)
    } else {
        tune.min_rows()
    };
    if tune.enabled() == 0 || d.m < min_rows {
        return None;
    }
    let large_m = tune.large_m() != 0;
    let use_lm = a4 && large_m && !tree.bars("trellis_nvfp4_shadow_mm_lm");
    let lm = use_lm
        .then(|| LargeMCfg::plan_shadow(&tree.chip, tree.units, d.m, d.n, d.k))
        .flatten();
    let pack_gx = pack_grid_x(d.m, d.k, a4)?;
    if pack_gx > i32::MAX as usize {
        return None;
    }
    if lm.is_none() {
        let gy = d.m.div_ceil(if a4 { 256 } else { 128 });
        if gy > 65_535 || d.n.div_ceil(128) > i32::MAX as usize {
            return None;
        }
    }
    let words = shadow_words(d.m, d.k, a4)?;
    Some(ShadowPlan {
        text: nvfp4_text()?,
        a4,
        large_m,
        lm,
        words,
    })
}

/// Checks whether dense NVFP4 shadow rules are barred.
pub fn shadow_barred(tree: &Tree) -> bool {
    tree.bars("trellis_nvfp4_shadow")
        || tree.bars("trellis_nvfp4_shadow_pack")
        || tree.bars("trellis_nvfp4_shadow_mm")
}

/// Yields dense trellis rules when `trellis_nvfp4_shadow` covers `d`.
pub(crate) fn yields(tree: &Tree, at: T, d: &Dense, epi: Epi, rule: &str) -> bool {
    if tree.favors(rule) || shadow_barred(tree) {
        return false;
    }
    shadow_eligible_dense(tree, at, d, epi.other).is_some()
}

/// Yields plain dense trellis rules when `trellis_nvfp4_shadow` covers `d`.
pub fn nvfp4_shadow_yields(tree: &Tree, at: T, d: &Dense, rule: &str) -> bool {
    yields(tree, at, d, Epi::default(), rule)
}

/// Builds the dense NVFP4 shadow activation pack draft.
pub fn shadow_pack_draft(d: &Dense, plan: &ShadowPlan) -> Draft {
    let pack = Nv4ShadowPack {
        m: d.m,
        k: d.k,
        words: plan.words,
        x_bf16: d.x_bf16,
        a4: plan.a4,
        text: plan.text,
    };
    Draft::new(pack, [Read::Node(d.x)], plan.words)
}

/// Builds the dense NVFP4 shadow matmul draft.
pub fn shadow_mm_draft(d: &Dense, plan: &ShadowPlan, src: Read, lm_text: &'static str) -> Draft {
    let mut reads = vec![src, Read::Node(d.w)];
    if let Some([su, sv]) = d.turn {
        reads.extend([Read::Node(su), Read::Node(sv)]);
    }
    let text = if plan.lm.is_some() {
        Nv4Text(lm_text)
    } else {
        plan.text
    };
    let mm_k = Nv4ShadowMm {
        m: d.m,
        n: d.n,
        k: d.k,
        x_bf16: d.x_bf16,
        y_bf16: d.y_bf16,
        a4: plan.a4,
        lm: plan.lm,
        turned: d.turned(),
        form: d.form,
        text,
    };
    Draft::new(mm_k, reads, d.m * d.n)
}

/// Checks whether `t` is a graph output.
pub fn shadow_is_output(tree: &Tree, t: T) -> bool {
    tree.outputs.iter().any(|(o, _)| *o == t)
}

fn direct_x_reader(tree: &Tree, at: T, x_t: T, depth: usize) -> Option<T> {
    if depth == 0 || at == x_t {
        return None;
    }
    let node = tree.node(at);
    if node.args.contains(&x_t) {
        return Some(at);
    }
    if tree.leaf(at) || matches!(node.term, Term::Op(Op::Select(_))) {
        return None;
    }
    for &arg in &node.args {
        if let Some(hit) = direct_x_reader(tree, arg, x_t, depth - 1) {
            return Some(hit);
        }
    }
    None
}

/// Lists nodes covered when fusing pack on `x_t`.
pub fn shadow_covered_for(tree: &Tree, raw_x: T, x_t: T, mm: T) -> Vec<T> {
    let mut out = vec![mm];
    if let Some(u) = direct_x_reader(tree, raw_x, x_t, 8)
        && u != mm
    {
        out.push(u);
    }
    out
}

/// Peels one single-user identity reshape below `limit`.
pub fn shadow_peel_reshape(tree: &Tree, node: T, limit: T) -> T {
    if shadow_is_output(tree, node) {
        return node;
    }
    let us = tree.users(node);
    if us.len() != 1 {
        return node;
    }
    let rs = us[0];
    if rs.0 >= limit.0 || !matches!(tree.node(rs).term, Term::Op(Op::View(View::Reshape(_)))) {
        return node;
    }
    if tree.node(rs).form.name() == tree.node(node).form.name()
        && tree.elements(rs) == tree.elements(node)
    {
        rs
    } else {
        node
    }
}

/// Resolves a direct or scaled dense trellis reader.
pub fn shadow_resolve_dense_reader(tree: &Tree, r: T, x_t: T) -> Option<T> {
    if let Some((d, epi)) = match_trellis_site(tree, r, dense_pick_cuda_pre)
        && epi.mode == 0
        && d.x == x_t
    {
        return Some(r);
    }
    if tree.node(r).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let mut cur = r;
    for _ in 0..4 {
        if shadow_is_output(tree, cur) {
            return None;
        }
        let us = tree.users(cur);
        if us.len() != 1 {
            return None;
        }
        cur = us[0];
        if let Some((d, epi)) = match_trellis_site(tree, cur, dense_pick_cuda_pre)
            && epi.mode == 0
            && d.x == x_t
        {
            return Some(cur);
        }
    }
    None
}

#[cfg(test)]
mod shadow_test;
