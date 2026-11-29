//! Native Metal Gated DeltaNet and causal conv1d over ragged rows.

use tessera_attention::hand::{DeltaKernels, propose_delta as propose_hand_delta};
use tessera_graph::{Op, Order, Stage};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Term, Tree,
};

const DM_THREADS: usize = 128;
const DM_DEC_THREADS: usize = 256;
const CM_THREADS: usize = 256;
const CM_DEC_THREADS: usize = 64;
const CM_BR: usize = 16;
const MAX_TAPS: usize = 16;
const LACKS: &[Backend] = &[Backend::Cuda, Backend::Rocm];
const SOURCE: &str = include_str!("delta_metal.metal");
/// Low default guess so Metal prefers native recurrence kernels.
const GUESS: f64 = 1.0e-13;

fn fixed(entry: &'static str) -> Source {
    Source::metal(SOURCE, entry)
}

fn f32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

static METAL_DELTA: DeltaKernels = DeltaKernels {
    name: "delta_metal_rows",
    source: fixed,
    lacks: LACKS,
    guess: GUESS,
    entries: ["dm_dec_128", "dm_delta_128", "dm_delta_64"],
    groups: [[DM_DEC_THREADS, 128], [DM_THREADS, 32]],
};

fn propose_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_hand_delta(&METAL_DELTA, tree, at)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "conv_metal_rows",
    source = fixed(self.entry),
    order = Order::PerConfig,
    sizes = [self.seqs, self.rows.most(), self.width, self.taps, self.dilation],
    work = self.rows.most() * self.width * self.taps * 2,
    guess = GUESS,
    emits = f32_only,
    accepts = conv_accepts,
    needs = conv_needs(self),
    launches = conv_launches,
    commit = conv_commit,
    no_spare,
)]
struct MetalConvRows {
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    w_bf16: bool,
    keeping: Keeping,
    entry: &'static str,
    post_mode: u32,
    post_scale: f32,
}

fn conv_accepts(k: &MetalConvRows, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == if k.w_bf16 { "bf16" } else { "f32" },
        2 | 3 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn conv_needs(k: &MetalConvRows) -> Needs {
    let threads = if k.rows.most() > 16 {
        CM_THREADS
    } else {
        CM_DEC_THREADS
    };
    Needs {
        lanes: 32,
        group_bytes: 64,
        group_threads: threads,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn conv_launches(k: &MetalConvRows, step: &Step) -> Vec<Launch> {
    let threads = if k.rows.most() > 16 {
        CM_THREADS
    } else {
        CM_DEC_THREADS
    };
    let gx = (k.width / 4).div_ceil(threads);
    let make = |mode: usize, down: usize| Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(5),
            step.read(4),
            step.out(),
            k.keeping.keep(step),
            Arg::count(k.seqs),
            Arg::count(k.width),
            Arg::count(k.taps),
            Arg::count(k.dilation),
            Arg::size(k.keeping.rows(k.rows)),
            Arg::count(mode),
            Arg::count(usize::from(k.w_bf16)),
            Arg::count(k.post_mode as usize),
            Arg::value(&k.post_scale),
            Arg::count(usize::from(k.keeping != Keeping::Peeks)),
        ],
        shape: Shape::Grid {
            across: gx,
            down,
            threads,
        },
    };
    if k.rows.most() > 16 {
        match k.keeping {
            Keeping::Commits => vec![make(1, k.seqs)],
            Keeping::Peeks => vec![make(0, k.rows.most().div_ceil(CM_BR))],
            Keeping::Stores => vec![make(0, k.rows.most().div_ceil(CM_BR)), make(1, k.seqs)],
        }
    } else {
        vec![make(2, k.seqs)]
    }
}

fn conv_commit(k: &MetalConvRows) -> Option<KernelRef> {
    k.keeping.twin(|keeping| MetalConvRows { keeping, ..*k })
}

/// Matches `Scale(scale, Add(x, Conv(x, ...)))` where intermediate add is unshared.
fn match_sconv(tree: &Tree, at: T) -> Option<(T, f32)> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    let Term::Stage(Stage::Scale(scale)) = node.term else {
        return None;
    };
    let add_id = node.args[0];
    let &[a, b] = tree.inner(add_id, &Term::Stage(Stage::Add))? else {
        return None;
    };
    if tree.node(add_id).form.name() != "f32" {
        return None;
    }
    for (x, conv_id) in [(a, b), (b, a)] {
        let cn = tree.node(conv_id);
        if matches!(cn.term, Term::Op(Op::Conv(c)) if c.state.is_some())
            && cn.args.first().copied() == Some(x)
        {
            return Some((conv_id, scale));
        }
    }
    None
}

fn propose_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (conv_id, post_mode, post_scale, res_id) = {
        let node = tree.node(at);
        if node.term == Term::Stage(Stage::Add) && node.form.name() == "f32" && node.args.len() == 2
        {
            let [a, b] = [node.args[0], node.args[1]];
            let mut found = None;
            for (res, s) in [(a, b), (b, a)] {
                if !tree.root(s)
                    && tree.node(res).form.name() == "f32"
                    && tree.elements(res) == tree.elements(at)
                    && let Some((cid, sc)) = match_sconv(tree, s)
                    && res != cid
                {
                    found = Some((cid, 2u32, sc, Some(res)));
                    break;
                }
            }
            found?
        } else if let Some((cid, sc)) = match_sconv(tree, at) {
            (cid, 1u32, sc, None)
        } else if matches!(node.term, Term::Op(Op::Conv(_))) {
            (at, 0u32, 1.0f32, None)
        } else {
            return None;
        }
    };
    let node = tree.node(conv_id);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let idx = c.state?;
    let [x, w, slots, positions] = node.args[..] else {
        return None;
    };
    let w_bf16 = match tree.node(w).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" {
        return None;
    }
    let rows = tree.node(x).extents[0];
    let width = *node.shape.last()?;
    if tree.node(w).shape.len() != 2 {
        return None;
    }
    let taps = tree.node(w).shape[1];
    let dilation = c.dilation as usize;
    let hist = taps.checked_sub(1)? * dilation;
    if width == 0 || !width.is_multiple_of(4) || hist == 0 || hist > MAX_TAPS || taps > MAX_TAPS {
        return None;
    }
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let entry = if taps <= 4 && hist <= 4 {
        "cm_conv_t4"
    } else {
        "cm_conv_rows"
    };
    let conv = MetalConvRows {
        seqs,
        rows,
        width,
        taps,
        dilation,
        w_bf16,
        keeping: tree.keeping(),
        entry,
        post_mode,
        post_scale,
    };
    let reads = [
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(res_id.unwrap_or(x)),
        Read::Kept(idx),
    ];
    Some(vec![Draft::new(conv, reads, rows.most() * width)])
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!("delta_metal", propose_delta, why = why, lacks = LACKS);
tessera_lower::rule!("conv_metal", propose_conv, why = why, lacks = LACKS);
