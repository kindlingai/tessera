//! Native Metal coalesced matmul for picked MoE experts.

mod tensor;

use tensor::{MoeGuShape, MoeTxShape, gu_tensor_way, mxfp4_pf_way, tensor_way};
use tessera_graph::{Act, Order, Stage};
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::sites::{Matmul, Picked};
use tessera_lower::{
    Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree, load_key,
    plan_target,
};

pub(crate) const THREADS: usize = 128;
const COLS_PER_TG: usize = 16;
const BLOCK: usize = 32;
const LACKS: &[Backend] = Backend::Metal.others();
pub(crate) const SOURCE: &str = concat!(
    include_str!("../rocmfpx.metal"),
    include_str!("../mxfp4.metal"),
    include_str!("../mma.metal"),
    include_str!("moe_metal.metal")
);
/// Low default guess so Metal prefers coalesced MoE matmul.
const GUESS: f64 = 1.0e-12;

tessera_lower::knob_table! {
    kernel "moe_metal" as MoeTune;
    pf_min_rows, knob 4..=4096, dynamic;
    pf_min_rpe_x10, knob 1..=1000, dynamic;
    bm8_max_rpe = 6, knob 1..=64;
    bm16_max_rpe = 14, knob 1..=128;
    bm32_max_rpe = 28, knob 1..=256;
    force_bm, knob 8..=64, unset;
    gu_fuse, knob 0..=1, dynamic;
    tx_splits, knob 1..=16, unset;
    tx_split_goal, knob 1..=4096, dynamic;
}

const ENTRIES: &[(&str, &str, bool)] = &[
    ("f32", "pm_f32", false),
    ("bf16", "pm_bf16", false),
    ("f16", "pm_f16", false),
    ("fp8", "pm_fp8", false),
    ("mxfp8", "pm_mxfp8", true),
    ("mxfp4", "pm_mxfp4", true),
    ("q8_0", "pm_q8_0", true),
    ("int4_g32", "pm_int4_g32", true),
    ("q4_0", "pm_q4_0", true),
    ("rocmfp4", "pm_rocmfp4", true),
    ("rocmfp4_fast", "pm_rocmfp4_fast", true),
    ("rocmfp2", "pm_rocmfp2", true),
];

fn lookup(form: &str) -> Option<(&'static str, bool)> {
    ENTRIES
        .iter()
        .find(|(name, _, _)| *name == form)
        .map(|(_, entry, block)| (*entry, *block))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("moe_metal"),
    sizes = [self.shape.rows, self.shape.n, self.shape.k],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = moe_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, self.entry),
    launches = moe_launches,
    load = moe_load,
    load_key = load_key((self.shape, self.form.name(), self.entry)),
)]
struct MetalMoe {
    shape: MoeTxShape,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn moe_accepts(k: &MetalMoe, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        2 => !form.narrow(),
        _ => false,
    }
}

fn moe_load(k: &MetalMoe, _: usize) -> Option<Load> {
    let s = k.shape;
    let groups = s.n.div_ceil(COLS_PER_TG) * s.rows;
    let mut l = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: s.k.div_ceil(128) as f64,
        reads: vec![
            k.form.bytes(s.rows * s.n * s.k) as f64,
            (4 * s.rows * s.k) as f64,
        ],
        written: (4 * s.rows * s.n) as f64,
        flight: 512.0,
        ..Load::default()
    };
    // Thirty-two lanes read contiguous stretches along `k`.
    l.trip.fresh = 1.0;
    Some(l)
}

fn moe_launches(k: &MetalMoe, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let shape = Shape::grid((s.n.div_ceil(COLS_PER_TG), s.rows), THREADS);
    let args = s.args(step);
    vec![Launch { args, shape }]
}

/// Peels symmetric `clamp(x, -lim, lim)` in either order.
fn peel_up_clamp(tree: &Tree, node: T, lim: f32) -> Option<T> {
    let n1 = tree.node(node);
    let (hi_first, mid) = match n1.term {
        Term::Stage(Stage::Max(lo)) if (lo + lim).abs() <= 1e-6 => (true, *n1.args.first()?),
        Term::Stage(Stage::Min(hi)) if (hi - lim).abs() <= 1e-6 => (false, *n1.args.first()?),
        _ => return None,
    };
    if tree.root(mid) || n1.form.name() != "f32" {
        return None;
    }
    let mnode = tree.node(mid);
    let ok = match (hi_first, &mnode.term) {
        (true, Term::Stage(Stage::Min(hi))) => (*hi - lim).abs() <= 1e-6,
        (false, Term::Stage(Stage::Max(lo))) => (*lo + lim).abs() <= 1e-6,
        _ => false,
    };
    (ok && mnode.form.name() == "f32")
        .then(|| mnode.args.first().copied())
        .flatten()
}

/// Matches `(silu_arg, other)` as picked MXFP4 pair.
fn try_swiglu_pair(
    tree: &Tree,
    silu_node: T,
    up_side: T,
) -> Option<(MoeGuShape, &'static dyn Stored, [Read; 4])> {
    let snode = tree.node(silu_node);
    if silu_node == up_side
        || tree.root(silu_node)
        || tree.root(up_side)
        || snode.term != Term::Stage(Stage::Act(Act::Silu))
        || snode.form.name() != "f32"
        || tree.node(up_side).form.name() != "f32"
    {
        return None;
    }
    let g_in = *snode.args.first()?;
    if tree.root(g_in) {
        return None;
    }
    let (gate_mat, up_mat, lim) = match tree.node(g_in).term {
        Term::Stage(Stage::Min(hi)) if hi > 0.0 && tree.node(g_in).form.name() == "f32" => (
            *tree.node(g_in).args.first()?,
            peel_up_clamp(tree, up_side, hi)?,
            hi,
        ),
        _ => (g_in, up_side, 0.0f32),
    };
    if tree.root(gate_mat)
        || tree.root(up_mat)
        || tree.compute_at(gate_mat) != Compute::Bf16
        || tree.compute_at(up_mat) != Compute::Bf16
    {
        return None;
    }
    let (gs, us) = (tree.site::<Matmul>(gate_mat)?, tree.site::<Matmul>(up_mat)?);
    let (gp, up) = (gs.picked?, us.picked?);
    let same = gs.form.name() == "mxfp4"
        && us.form.name() == "mxfp4"
        && gs.x == us.x
        && gp.ids == up.ids
        && (gs.m, gs.n, gs.k) == (us.m, us.n, us.k)
        && (gp.count, gp.stride, gp.repeat, gp.first) == (up.count, up.stride, up.repeat, up.first)
        && gs.m > 0
        && gs.n > 0
        && gs.k > 0
        && gs.k.is_multiple_of(BLOCK)
        && [gs.x, gate_mat, up_mat]
            .into_iter()
            .all(|n| tree.node(n).form.name() == "f32");
    if !same {
        return None;
    }
    let shape = MoeGuShape {
        rows: gs.m,
        n: gs.n,
        k: gs.k,
        count: gp.count,
        stride: gp.stride,
        off_g: gp.offset,
        off_u: up.offset,
        repeat: gp.repeat,
        first: gp.first.unwrap_or(0),
        lim_bits: lim.to_bits(),
    };
    let reads = [
        Read::Node(gs.x),
        Read::Node(gs.w),
        Read::Node(us.w),
        Read::Node(gp.ids),
    ];
    Some((shape, gs.form, reads))
}

/// Matches picked MXFP4 `silu(gate) * up` with optional clamp.
fn match_swiglu_moe(tree: &Tree, at: T) -> Option<(MoeGuShape, &'static dyn Stored, [Read; 4])> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    try_swiglu_pair(tree, a, b).or_else(|| try_swiglu_pair(tree, b, a))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    let g17 = crate::is_g17_plus(&tree.chip);
    if let Some((shape, form, reads)) = match_swiglu_moe(tree, at) {
        let tune = MoeTune::at(
            &tree.knobs,
            plan_target(tree, shape.rows / shape.repeat.max(1)),
        );
        if let Some(drafts) = gu_tensor_way(shape, form, reads, tune, g17) {
            return Some(drafts);
        }
    }
    let (mat, post, cap) = crate::post::match_relu2(tree, at).unwrap_or((at, 0, 0.0));
    let site: Matmul = tree.site(mat)?;
    let Picked {
        count,
        stride,
        offset,
        repeat,
        first,
        ..
    } = site.picked?;
    if site.m == 0 || site.n == 0 || site.k == 0 {
        return None;
    }
    if tree.node(site.x).form.name() != "f32" || tree.node(mat).form.name() != "f32" {
        return None;
    }
    let (entry, block) = lookup(site.form.name())?;
    if block && !site.k.is_multiple_of(BLOCK) {
        return None;
    }
    let shape = MoeTxShape {
        rows: site.m,
        n: site.n,
        k: site.k,
        count,
        stride,
        offset,
        repeat,
        first: first.unwrap_or(0),
        post,
        cap_bits: cap.to_bits(),
    };
    let kernel = MetalMoe {
        shape,
        form: site.form,
        entry,
    };
    let reads = site.reads();
    let tune = MoeTune::at(&tree.knobs, plan_target(tree, site.m / repeat.max(1)));
    let mut drafts = vec![Draft::new(kernel, reads.clone(), site.m * site.n).choice(0)];
    let compute = tree.compute_at(mat);
    if site.form.name() == "mxfp4" {
        drafts.extend(mxfp4_pf_way(shape, site.form, &reads, tune, false, 1));
        if compute == Compute::Bf16 {
            drafts.extend(tensor_way(
                shape, site.form, &reads, tune, g17, tree.units, 2,
            ));
        }
    } else if site.form.name() == BF16_FORM.name() && compute == Compute::Bf16 {
        drafts.extend(tensor_way(
            shape, site.form, &reads, tune, g17, tree.units, 1,
        ));
    }
    Some(drafts)
}

tessera_lower::rule!("moe_metal", propose, lacks = LACKS);
