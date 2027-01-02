//! Opt-in Blackwell boot-time NVFP4 shadow prefill rules for dense trellis.

use crate::nvfp4::PackMode;
use crate::nvfp4_fuse::{PackCfg, try_fused_pack_covered};
use crate::nvfp4_large_m::{
    LargeMConvCfg, LargeMConvParams, accepts_conv_input, conv_fuse_fast_math, nv4_lm_cuda,
    plan_conv_cfg,
};
use tessera_cuda_rocm_trellis::{
    ShadowPlan, shadow_barred, shadow_covered_for, shadow_eligible_dense, shadow_is_output,
    shadow_mm_draft, shadow_pack_draft, shadow_peel_reshape, shadow_resolve_dense_reader,
    shadow_weight_matmul,
};
use tessera_device::cuda_rule;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_linear::io::x_accepts;
use tessera_linear::trellis_form::dense_pick_cuda_pre;
use tessera_linear::{Dense, match_trellis_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Fp4ShadowArg, GUESS, Kernel, Launch, Read, ShadowFormat, SignSide, Step, T, Term,
    Tree,
};
use tessera_sites::{ConvRaw, match_conv_raw};

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.cfg.rms_dim > 0 { "trellis_nvfp4_shadow_conv_rms" } else { "trellis_nvfp4_shadow_conv_silu" },
    sizes = [self.params.m, self.params.n, self.params.k, self.params.seqs],
    work = self.params.m as f64 * self.params.n as f64 * self.params.k as f64,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = self.cfg.needs(),
    accepts = accepts_conv_input(input, form, self.form, self.w_form, self.turned),
    emits = x_accepts(self.cfg.y_bf16, form),
    emits_at = output != 0 || x_accepts(self.cfg.y_bf16, form),
    source = self.cfg.source(),
    launches = self.make_launches(step),
    load = Some(self.cfg.traffic(
        self.params.m,
        self.params.n,
        self.params.k,
        4 + self.params.n * (self.params.k / 16) * 9,
        self.cw_bytes,
    )),
    load_key = self.params.key(self.cfg, self.form.name(), self.w_form.name(), self.turned),
)]
struct Nv4ShadowMmConv {
    params: LargeMConvParams,
    turned: bool,
    cw_bytes: usize,
    cfg: LargeMConvCfg,
    form: &'static dyn Stored,
    w_form: &'static dyn Stored,
}

impl Nv4ShadowMmConv {
    fn make_launches(&self, step: &Step) -> Vec<Launch> {
        let shadow = Arg::Fp4Shadow(Box::new(Fp4ShadowArg {
            format: ShadowFormat::Nvfp4,
            weight: step.reads[1],
            su: self.turned.then(|| step.reads[6]),
            sv: self.turned.then(|| step.reads[7]),
            signs: None,
            su_first: 0,
            sv_first: 0,
            sign_side: SignSide::None,
        }));
        self.cfg.launches(
            [
                step.read(0),
                shadow,
                step.read(2),
                step.read(3),
                step.read(4),
                step.read(5),
                step.out(),
                step.out_at(1),
            ],
            self.params,
        )
    }
}

fn shadow_pack_cfg(m: usize, k: usize, a4: bool, words: usize) -> PackCfg {
    PackCfg {
        m,
        k,
        mode: if a4 {
            PackMode::DynTiled
        } else {
            PackMode::Bf16Tiled
        },
        words,
        scale: None,
        shadow: true,
    }
}

struct ShadowConv {
    d: Dense,
    plan: ShadowPlan,
    raw: ConvRaw,
    mm: T,
    cfg: LargeMConvCfg,
    scratch: usize,
}

impl ShadowConv {
    fn draft(&self, src: Read) -> Draft {
        let mut reads = vec![
            src,
            Read::Node(self.d.w),
            Read::Node(self.raw.conv_w),
            Read::Node(self.raw.slots),
            Read::Node(self.raw.pos),
            Read::Kept(self.raw.st_idx),
        ];
        if let Some([su, sv]) = self.d.turn {
            reads.extend([Read::Node(su), Read::Node(sv)]);
        }
        let k = Nv4ShadowMmConv {
            params: LargeMConvParams {
                m: self.d.m,
                n: self.d.n,
                k: self.d.k,
                seqs: self.raw.seqs,
                io_flags: self.raw.io_flags,
                scale: 0.0f32,
                eps: self.raw.eps,
                conv_scale: self.raw.conv_scale,
            },
            turned: self.d.turned(),
            cw_bytes: self.raw.w_form.bytes(self.d.n * 4),
            cfg: self.cfg,
            form: self.d.form,
            w_form: self.raw.w_form,
        };
        Draft::new(k, reads, self.d.m * self.d.n).scratch(self.scratch)
    }
}

fn match_shadow_conv(tree: &Tree, at: T) -> Option<ShadowConv> {
    if shadow_barred(tree)
        || tree.bars("trellis_nvfp4_shadow_conv")
        || tree.bars("trellis_nvfp4_shadow_mm_lm")
    {
        return None;
    }
    let raw = match_conv_raw(tree, at)?;
    let (d, epi) = match_trellis_site(tree, raw.raw_x, dense_pick_cuda_pre)?;
    if epi.mode != 0 || !d.y_bf16 {
        return None;
    }
    let plan = shadow_eligible_dense(tree, raw.raw_x, &d, None)?;
    if !plan.a4 || !plan.large_m {
        return None;
    }
    let fast_math = conv_fuse_fast_math(tree, d.m)?;
    let mm = shadow_weight_matmul(tree, raw.raw_x, d.w, None, 12)?;
    let (cfg, scratch) = plan_conv_cfg(&raw, tree, d.m, d.n, d.k, 0.0f32, fast_math)?;
    Some(ShadowConv {
        d,
        plan,
        raw,
        mm,
        cfg,
        scratch,
    })
}

fn find_conv_end(tree: &Tree, raw_x: T) -> Option<T> {
    if shadow_is_output(tree, raw_x) {
        return None;
    }
    let us = tree.users(raw_x);
    if us.len() != 1 {
        return None;
    }
    let mut cur = us[0];
    if !matches!(tree.node(cur).term, Term::Op(Op::Conv(_))) {
        return None;
    }
    let mut best = None;
    for _ in 0..6 {
        if shadow_is_output(tree, cur) {
            break;
        }
        let nexts = tree.users(cur);
        if nexts.len() != 1 {
            break;
        }
        let nxt = nexts[0];
        let step_ok = matches!(
            tree.node(nxt).term,
            Term::Stage(Stage::Act(Act::Silu) | Stage::Rms { .. } | Stage::Scale(_))
                | Term::Op(Op::View(View::Reshape(_)))
        );
        if !step_ok {
            break;
        }
        cur = nxt;
        if match_shadow_conv(tree, cur).is_some() {
            best = Some(cur);
        }
    }
    best
}

enum SiblingKind {
    Dense(Dense, ShadowPlan),
    Conv(ShadowConv),
}

struct Sibling {
    target: T,
    kind: SiblingKind,
    covered: Vec<T>,
}

impl Sibling {
    fn draft(&self, src: Read) -> Draft {
        match &self.kind {
            SiblingKind::Dense(d, plan) => shadow_mm_draft(d, plan, src, nv4_lm_cuda()),
            SiblingKind::Conv(sc) => sc.draft(src),
        }
    }
}

fn try_sibling_cover(
    tree: &Tree,
    at: T,
    x_t: T,
    pack_cfg: PackCfg,
    choice: usize,
) -> Option<Vec<Draft>> {
    let a4 = pack_cfg.mode == PackMode::DynTiled;
    let mut sibs: Vec<Sibling> = Vec::new();
    for r in tree.readers_of(x_t) {
        let Some(raw_x) = shadow_resolve_dense_reader(tree, r, x_t) else {
            continue;
        };
        if let Some(cend) = find_conv_end(tree, raw_x)
            && let Some(sc) = match_shadow_conv(tree, cend)
        {
            let target = if cend == at {
                at
            } else {
                shadow_peel_reshape(tree, cend, at)
            };
            if target.0 > at.0 {
                return None;
            }
            if target != at && tree.users(target).iter().any(|&u| u.0 < at.0) {
                continue;
            }
            if (sc.d.m, sc.d.k, sc.plan.a4, sc.plan.words)
                != (pack_cfg.m, pack_cfg.k, a4, pack_cfg.words)
            {
                continue;
            }
            if sibs.iter().any(|s| s.target == target) {
                continue;
            }
            let covered = shadow_covered_for(tree, raw_x, x_t, sc.mm);
            sibs.push(Sibling {
                target,
                kind: SiblingKind::Conv(sc),
                covered,
            });
            continue;
        }
        let Some((sd, sepi)) = match_trellis_site(tree, raw_x, dense_pick_cuda_pre) else {
            continue;
        };
        if sepi.mode != 0 || sd.x != x_t {
            continue;
        }
        let Some(splan) = shadow_eligible_dense(tree, raw_x, &sd, None) else {
            continue;
        };
        let Some(mm) = shadow_weight_matmul(tree, raw_x, sd.w, None, 12) else {
            continue;
        };
        let target = if raw_x == at {
            at
        } else {
            shadow_peel_reshape(tree, raw_x, at)
        };
        if target.0 > at.0 {
            return None;
        }
        if target != at && tree.users(target).iter().any(|&u| u.0 < at.0) {
            continue;
        }
        if (sd.m, sd.k, splan.a4, splan.words) != (pack_cfg.m, pack_cfg.k, a4, pack_cfg.words) {
            continue;
        }
        if sibs.iter().any(|s| s.target == target) {
            continue;
        }
        let covered = shadow_covered_for(tree, raw_x, x_t, mm);
        sibs.push(Sibling {
            target,
            kind: SiblingKind::Dense(sd, splan),
            covered,
        });
    }
    if sibs.len() < 2 || !sibs.iter().any(|s| s.target == at) {
        return None;
    }
    let mut covered = Vec::new();
    for s in &sibs {
        for &u in &s.covered {
            if !covered.contains(&u) {
                covered.push(u);
            }
        }
    }
    let fused = try_fused_pack_covered(tree, at, x_t, &covered, pack_cfg)?;
    let root_idx = sibs.iter().position(|s| s.target == at)?;
    let root = sibs.swap_remove(root_idx);
    sibs.sort_by_key(|s| s.target.0);
    let mut drafts = Vec::with_capacity(sibs.len() + 2);
    drafts.push(fused.choice(choice));
    for s in &sibs {
        let mut d = s.draft(Read::Draft(0)).choice(choice);
        d.writes = Some(s.target);
        drafts.push(d);
    }
    drafts.push(root.draft(Read::Draft(0)).choice(choice));
    Some(drafts)
}

/// Lowers dense trellis prefill onto boot-time `nvfp4` shadows.
fn eval_shadow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if shadow_barred(tree) {
        return None;
    }
    let (d, epi) = match_trellis_site(tree, at, dense_pick_cuda_pre)?;
    if epi.mode != 0 {
        return None;
    }
    let plan = shadow_eligible_dense(tree, at, &d, None)?;
    let mm = shadow_weight_matmul(tree, at, d.w, None, 12)?;
    let pack_cfg = shadow_pack_cfg(d.m, d.k, plan.a4, plan.words);
    let lm_text = nv4_lm_cuda();
    let mut drafts = vec![
        shadow_pack_draft(&d, &plan).choice(0),
        shadow_mm_draft(&d, &plan, Read::Draft(0), lm_text).choice(0),
    ];
    let covered = shadow_covered_for(tree, at, d.x, mm);
    if let Some(fused) = try_fused_pack_covered(tree, at, d.x, &covered, pack_cfg) {
        drafts.push(fused.choice(1));
        drafts.push(shadow_mm_draft(&d, &plan, Read::Draft(0), lm_text).choice(1));
    }
    if let Some(extra) = try_sibling_cover(tree, at, d.x, pack_cfg, 2) {
        drafts.extend(extra);
    }
    Some(drafts)
}

/// Fuses 4-tap conv post-ops into dense NVFP4 shadow prefill.
fn eval_shadow_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sc = match_shadow_conv(tree, at)?;
    let pack_cfg = shadow_pack_cfg(sc.d.m, sc.d.k, sc.plan.a4, sc.plan.words);
    let mut drafts = vec![
        shadow_pack_draft(&sc.d, &sc.plan).choice(0),
        sc.draft(Read::Draft(0)).choice(0),
    ];
    let covered = shadow_covered_for(tree, sc.raw.raw_x, sc.d.x, sc.mm);
    if let Some(fused) = try_fused_pack_covered(tree, at, sc.d.x, &covered, pack_cfg) {
        drafts.push(fused.choice(1));
        drafts.push(sc.draft(Read::Draft(0)).choice(1));
    }
    if let Some(extra) = try_sibling_cover(tree, at, sc.d.x, pack_cfg, 2) {
        drafts.extend(extra);
    }
    Some(drafts)
}

cuda_rule!("trellis_nvfp4_shadow", eval_shadow);
cuda_rule!("trellis_nvfp4_shadow_conv", eval_shadow_conv);
