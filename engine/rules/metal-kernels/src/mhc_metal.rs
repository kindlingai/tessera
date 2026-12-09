//! Fused Metal 4-stream mHC Sinkhorn, post-mix, and scale-bias kernels.

use crate::form_bf16;
use tessera_graph::{DimExpr, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree, load_key,
    plan_target,
};

const SINKHORN_THREADS: usize = 128;
const MIX_THREADS: usize = 256;

crate::metal_module! {
    file = "mhc_metal.metal",
    rule = "metal_mhc",
    check = propose,
    define = threads: MHC_THREADS = 256,
}

fn is_form(bf16: bool, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(bf16)
}

fn swaps_tail(order: &[u32], rank: usize) -> bool {
    rank >= 2
        && order.len() == rank
        && order[rank - 2] as usize == rank - 1
        && order[rank - 1] as usize == rank - 2
        && order[..rank - 2]
            .iter()
            .enumerate()
            .all(|(i, &ax)| ax as usize == i)
}

fn peel_views(tree: &Tree, mut id: T, allow_expand: bool) -> T {
    while !tree.root(id) {
        match tree.node(id).term {
            Term::Op(Op::View(View::Reshape(_))) => id = tree.node(id).args[0],
            Term::Op(Op::View(View::Expand { .. })) if allow_expand => id = tree.node(id).args[0],
            _ => break,
        }
    }
    id
}

fn pack_bf16(tree: &Tree, inputs: &[T], out: T) -> Option<u32> {
    let mut mask = 0u32;
    for (idx, &t) in inputs.iter().enumerate() {
        if form_bf16(tree.node(t).form)? {
            mask |= 1u32 << idx;
        }
    }
    if form_bf16(writable(tree.node(out).form))? {
        mask |= 1u32 << inputs.len();
    }
    Some(mask)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_mhc_sinkhorn",
    sizes = [self.rows, self.iters],
    work = self.rows * 16 * self.iters,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = sinkhorn_accepts,
    emits = sinkhorn_emits,
    needs = Needs::metal(SINKHORN_THREADS, 0),
    source = PORT.source(self.tune, "metal_mhc_sinkhorn"),
    launches = sinkhorn_launches,
    load = sinkhorn_load,
    load_key = load_key((self.rows, self.iters, self.mask, self.tune)),
)]
struct MetalSinkhorn {
    rows: usize,
    iters: usize,
    eps: f32,
    mask: u32,
    tune: base::Tune,
}

fn sinkhorn_accepts(k: &MetalSinkhorn, i: usize, f: &dyn Stored) -> bool {
    i == 0 && is_form((k.mask & 1) != 0, f)
}

fn sinkhorn_emits(k: &MetalSinkhorn, f: &dyn Stored) -> bool {
    is_form(((k.mask >> 1) & 1) != 0, f)
}

fn sinkhorn_load(k: &MetalSinkhorn, _: usize) -> Option<Load> {
    let b = |bit: u32| if ((k.mask >> bit) & 1) != 0 { 2.0 } else { 4.0 };
    let elems = (k.rows * 16) as f64;
    Some(Load {
        threads: k.rows.div_ceil(8) * SINKHORN_THREADS,
        group: SINKHORN_THREADS,
        trips: k.iters as f64,
        trip: Ops {
            float: 8.0,
            special: 2.0,
            ..Ops::default()
        },
        reads: vec![elems * b(0)],
        written: elems * b(1),
        flight: 16.0,
        ..Load::default()
    })
}

fn sinkhorn_launches(k: &MetalSinkhorn, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.iters),
            Arg::value(&k.eps),
            Arg::count((k.mask & 1) as usize),
            Arg::count(((k.mask >> 1) & 1) as usize),
        ],
        shape: Shape::Grid {
            across: k.rows.div_ceil(8).max(1),
            down: 1,
            threads: SINKHORN_THREADS,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_mhc_post_mix",
    sizes = [self.rows, self.dim],
    work = self.rows * 4 * self.dim,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = post_mix_accepts,
    emits = post_mix_emits,
    needs = Needs::metal(MIX_THREADS, 0),
    source = PORT.source(self.tune, "metal_mhc_post_mix"),
    launches = post_mix_launches,
    load = post_mix_load,
    load_key = load_key((self.rows, self.dim, self.mask, self.tune)),
)]
struct MetalPostMix {
    rows: usize,
    dim: usize,
    mask: u32,
    tune: base::Tune,
}

fn post_mix_accepts(k: &MetalPostMix, i: usize, f: &dyn Stored) -> bool {
    i < 4 && is_form(((k.mask >> i) & 1) != 0, f)
}

fn post_mix_emits(k: &MetalPostMix, f: &dyn Stored) -> bool {
    is_form(((k.mask >> 4) & 1) != 0, f)
}

fn post_mix_load(k: &MetalPostMix, _: usize) -> Option<Load> {
    let b = |bit: u32| if ((k.mask >> bit) & 1) != 0 { 2.0 } else { 4.0 };
    let rd = (k.rows * 4 * k.dim) as f64 * b(0) + (k.rows * k.dim) as f64 * b(1);
    let wr = (k.rows * 4 * k.dim) as f64 * b(4);
    Some(Load {
        threads: (k.rows * (k.dim / 4)).div_ceil(MIX_THREADS) * MIX_THREADS,
        group: MIX_THREADS,
        trips: 4.0,
        trip: Ops {
            loads: 2.0,
            stores: 1.0,
            float: 20.0,
            width: 4.0,
            ..Ops::default()
        },
        reads: vec![rd],
        written: wr,
        flight: 32.0,
        ..Load::default()
    })
}

fn post_mix_launches(k: &MetalPostMix, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.dim),
            Arg::count(k.mask as usize),
        ],
        shape: Shape::Grid {
            across: (k.rows * (k.dim / 4)).div_ceil(MIX_THREADS).max(1),
            down: 1,
            threads: MIX_THREADS,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_mhc_scale_bias",
    sizes = [self.rows, 24],
    work = self.rows * 48,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = scale_bias_accepts,
    emits = scale_bias_emits,
    needs = Needs::metal(MIX_THREADS, 0),
    source = PORT.source(self.tune, "metal_mhc_scale_bias"),
    launches = scale_bias_launches,
    load = scale_bias_load,
    load_key = load_key((self.rows, self.mask, self.tune)),
)]
struct MetalScaleBias {
    rows: usize,
    mask: u32,
    tune: base::Tune,
}

fn scale_bias_accepts(k: &MetalScaleBias, i: usize, f: &dyn Stored) -> bool {
    i < 3 && is_form(((k.mask >> i) & 1) != 0, f)
}

fn scale_bias_emits(k: &MetalScaleBias, f: &dyn Stored) -> bool {
    is_form(((k.mask >> 3) & 1) != 0, f)
}

fn scale_bias_load(k: &MetalScaleBias, _: usize) -> Option<Load> {
    let total = (k.rows * 24).max(1);
    let bytes = (total * 2) as f64;
    Some(Load {
        threads: total.div_ceil(MIX_THREADS) * MIX_THREADS,
        group: MIX_THREADS,
        trips: 1.0,
        trip: Ops {
            float: 2.0,
            ..Ops::default()
        },
        reads: vec![bytes],
        written: bytes,
        flight: 8.0,
        ..Load::default()
    })
}

fn scale_bias_launches(k: &MetalScaleBias, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.mask as usize),
        ],
        shape: Shape::Grid {
            across: (k.rows * 24).max(1).div_ceil(MIX_THREADS),
            down: 1,
            threads: MIX_THREADS,
        },
    }]
}

fn propose_sinkhorn(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::UnitSum) || rank < 2 || end.shape[rank - 2..] != [4, 4] {
        return None;
    }
    let (mut cur, mut steps) = (at, 0usize);
    while tree.node(cur).term == Term::Stage(Stage::UnitSum) {
        if cur != at && tree.root(cur) {
            return None;
        }
        let perm_id = tree.node(cur).args[0];
        let perm = tree.node(perm_id);
        let Term::Op(Op::View(View::Permute(ref order))) = perm.term else {
            return None;
        };
        if tree.root(perm_id) || !swaps_tail(order, rank) {
            return None;
        }
        cur = perm.args[0];
        steps += 1;
    }
    if steps == 0 || steps.is_multiple_of(2) || tree.root(cur) {
        return None;
    }
    let Term::Stage(Stage::Shift(eps)) = tree.node(cur).term else {
        return None;
    };
    let sm = tree.node(cur).args[0];
    if tree.root(sm) || tree.node(sm).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    let src = peel_views(tree, tree.node(sm).args[0], false);
    let mask = pack_bf16(tree, &[src], at)?;
    let rows: usize = end.shape[..rank - 2].iter().product();
    let k = MetalSinkhorn {
        rows,
        iters: steps.div_ceil(2),
        eps,
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, [src], rows * 16)])
}

fn expand_along(tree: &Tree, id: T, axis_want: usize) -> Option<T> {
    let n = (!tree.root(id)).then(|| tree.node(id))?;
    match n.term {
        Term::Op(Op::View(View::Expand { axis, .. })) if axis as usize == axis_want => {
            Some(peel_views(tree, n.args[0], false))
        }
        _ => None,
    }
}

fn propose_post_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 2] != 4 {
        return None;
    }
    let dim = end.shape[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = end.shape[..rank - 2].iter().product();
    let [a, b] = end.args[..] else { return None };
    let (hyper, comb_t, y, post) = [(a, b), (b, a)].into_iter().find_map(|(m_id, s_id)| {
        let mn = (!tree.root(m_id)).then(|| tree.node(m_id))?;
        let sn = (!tree.root(s_id)).then(|| tree.node(s_id))?;
        if mn.term != Term::Op(Op::Matmul) || sn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [comb_t, h_id] = mn.args[..] else {
            return None;
        };
        let cs = &tree.node(comb_t).shape;
        if cs.len() != rank || cs[rank - 2..] != [4, 4] || tree.elements(comb_t) != rows * 16 {
            return None;
        }
        let hn = (!tree.root(h_id)).then(|| tree.node(h_id))?;
        let Term::Op(Op::View(View::Permute(ref order))) = hn.term else {
            return None;
        };
        if !swaps_tail(order, rank) {
            return None;
        }
        let hyper = hn.args[0];
        let hs = &tree.node(hyper).shape;
        if hs.len() != rank || hs[rank - 2..] != [4, dim] || tree.elements(hyper) != rows * 4 * dim
        {
            return None;
        }
        let [sa, sb] = sn.args[..] else { return None };
        let (y, post) = [(sa, sb), (sb, sa)].into_iter().find_map(|(yc, pc)| {
            let y = expand_along(tree, yc, rank - 2)?;
            let p = expand_along(tree, pc, rank - 1)?;
            (tree.elements(y) == rows * dim && tree.elements(p) == rows * 4).then_some((y, p))
        })?;
        Some((hyper, comb_t, y, post))
    })?;
    let mask = pack_bf16(tree, &[hyper, y, post, comb_t], at)?;
    let k = MetalPostMix {
        rows,
        dim,
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(
        k,
        [hyper, y, post, comb_t],
        rows * 4 * dim,
    )])
}

fn slice_expanded_scale(tree: &Tree, id: T, want_idx: u64, want_len: usize) -> Option<T> {
    let exp = tree.node(id);
    if !matches!(exp.term, Term::Op(Op::View(View::Expand { axis: 0, .. })))
        || exp.shape != [want_len]
    {
        return None;
    }
    let sl = tree.node(exp.args[0]);
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = sl.term
    else {
        return None;
    };
    let sc = sl.args[0];
    if *start != DimExpr::Const(want_idx) || sl.shape != [1] || tree.node(sc).shape != [3] {
        return None;
    }
    let root = match tree.node(sc).term {
        Term::Stage(Stage::Scale(v)) if (v - 1.0).abs() < 1e-6 => tree.node(sc).args[0],
        _ => sc,
    };
    (tree.node(root).shape == [3]).then_some(root)
}

fn propose_scale_bias(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 1] != 24 {
        return None;
    }
    let rows: usize = end.shape[..rank - 1].iter().product();
    let [a, b] = end.args[..] else { return None };
    let (proj, scale, base) = [(a, b), (b, a)].into_iter().find_map(|(mul_id, bias_id)| {
        let base = peel_views(tree, bias_id, true);
        let mn = tree.node(mul_id);
        if tree.node(base).shape != [24] || mn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [ma, mb] = mn.args[..] else { return None };
        let (proj, scale) = [(ma, mb), (mb, ma)].into_iter().find_map(|(p_id, s_id)| {
            let n2 = tree.node(peel_views(tree, s_id, true));
            if !matches!(n2.term, Term::Op(Op::View(View::Concat))) || n2.shape != [24] {
                return None;
            }
            let n1 = tree.node(n2.args[0]);
            if !matches!(n1.term, Term::Op(Op::View(View::Concat))) || n1.shape != [8] {
                return None;
            }
            let s0 = slice_expanded_scale(tree, n1.args[0], 0, 4)?;
            let s1 = slice_expanded_scale(tree, n1.args[1], 1, 4)?;
            let s2 = slice_expanded_scale(tree, n2.args[1], 2, 16)?;
            (s0 == s1 && s1 == s2 && tree.elements(p_id) == rows * 24).then_some((p_id, s0))
        })?;
        Some((proj, scale, base))
    })?;
    let mask = pack_bf16(tree, &[proj, scale, base], at)?;
    let k = MetalScaleBias {
        rows,
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, [proj, scale, base], rows * 24)])
}

fn propose(tree: &Tree, at: T, _: &'static base::Port) -> Option<Vec<Draft>> {
    propose_sinkhorn(tree, at)
        .or_else(|| propose_post_mix(tree, at))
        .or_else(|| propose_scale_bias(tree, at))
}
