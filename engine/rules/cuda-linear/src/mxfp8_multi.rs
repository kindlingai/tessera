//! Multi-output streaming MXFP8 decode GEMV sharing one input activation.

use crate::mxfp8_narrow::mxfp8_source_with;
use crate::{MatmulSite, match_matmul, plain_bf16};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const MIN_TOTAL_N: usize = 512;

tessera_lower::knob_table! {
    kernel "mxfp8_multi" as Tune;
    warps = 8, knob 1..=8;
    min_blocks = 2, knob 1..=8;
    load_hint = 0, knob 0..=2;
    unroll = 4, knob 1..=8;
}

/// Multi-output MXFP8 decode GEMV for sibling projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_gemv_mxfp8_multi",
    sizes = [1, self.total_n(), self.k],
    work = self.total_n() * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = kernel_needs(self),
    accepts = kernel_accepts,
    emits = kernel_emits,
    emits_at = kernel_emits_at,
    source = kernel_source(self),
    launches = kernel_launches,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key((
        self.count,
        self.ns,
        self.k,
        self.x_bf16,
        self.y_bf16,
        self.warps,
        self.min_blocks,
        self.load_hint,
        self.unroll,
    )),
)]
struct Mxfp8Multi {
    count: u8,
    ns: [usize; 3],
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    warps: usize,
    min_blocks: usize,
    load_hint: usize,
    unroll: usize,
    form: &'static dyn Stored,
}

impl Mxfp8Multi {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
}

fn kernel_needs(k: &Mxfp8Multi) -> Needs {
    let smem = 1024 * 4 + k.warps * 268 * 4;
    needs(Backend::Cuda, smem, k.warps * 32)
}

fn kernel_accepts(k: &Mxfp8Multi, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        plain_bf16(form) == Some(k.x_bf16)
    } else if input <= k.count as usize {
        form.name() == k.form.name()
    } else {
        false
    }
}

fn kernel_emits(k: &Mxfp8Multi, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16)
}

fn kernel_emits_at(k: &Mxfp8Multi, output: usize, form: &dyn Stored) -> bool {
    if output < k.count as usize {
        plain_bf16(form) == Some(k.y_bf16)
    } else {
        true
    }
}

fn kernel_source(k: &Mxfp8Multi) -> Source {
    let entry = if k.count == 2 {
        "tessera_mxfp8_multi2"
    } else {
        "tessera_mxfp8_multi3"
    };
    let mut defs = vec![
        ("MM_WARPS", k.warps),
        ("MM_BLK", k.min_blocks),
        ("MN_LOAD", k.load_hint),
        ("MM_UNROLL", k.unroll),
    ];
    if k.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if k.y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    mxfp8_source_with(entry, defs)
}

fn kernel_shape(k: &Mxfp8Multi) -> Shape {
    Shape::Grid {
        across: k.total_n() / k.warps,
        down: 1,
        threads: k.warps * 32,
    }
}

fn kernel_launches(k: &Mxfp8Multi, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = Vec::with_capacity(2 + 3 * c);
    args.push(step.read(0));
    for i in 0..c {
        args.push(step.read(1 + i));
    }
    for i in 0..c {
        args.push(step.out_at(i));
    }
    for i in 0..c {
        args.push(Arg::count(k.ns[i]));
    }
    args.push(Arg::count(k.k));
    vec![Launch {
        args,
        shape: kernel_shape(k),
    }]
}

fn kernel_load(k: &Mxfp8Multi, _: usize) -> Option<Load> {
    let c = k.count as usize;
    let total_n = k.total_n();
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let y_w = if k.y_bf16 { 2 } else { 4 };
    let threads = k.warps * 32;
    let groups = total_n / k.warps;
    let mut reads = Vec::with_capacity(1 + c);
    reads.push((k.k * x_w) as f64);
    for &n in &k.ns[..c] {
        reads.push(k.form.bytes(n * k.k) as f64);
    }
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: (k.k / 1024) as f64,
        trip: Ops {
            float: 40.0,
            int: 48.0,
            loads: 3.0,
            width: 16.0,
            fresh: 1.0,
            shared: 3.0,
            e4m3: 32.0,
            ..Ops::default()
        },
        reads,
        written: (total_n * y_w) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn feeds_epilogue(tree: &Tree, t: T) -> bool {
    if tree.root(t) {
        return false;
    }
    let mut readers = ((t.0 + 1)..tree.len() as u32)
        .map(T)
        .filter(|&u| tree.node(u).args.contains(&t));
    let (Some(u), None) = (readers.next(), readers.next()) else {
        return false;
    };
    matches!(
        tree.node(u).term,
        Term::Stage(Stage::Add | Stage::Mul | Stage::Act(_))
    )
}

type SiblingGroup = (MatmulSite, Vec<(T, T, usize)>);

fn find_group(tree: &Tree, at: T, warps: usize) -> Option<SiblingGroup> {
    let first = match_matmul(tree, at, "mxfp8", 1024)?;
    if first.m != 1 || first.n == 0 || !first.n.is_multiple_of(warps) || feeds_epilogue(tree, at) {
        return None;
    }
    let want_c = tree.compute_at(at);
    let mut group = Vec::with_capacity(3);
    group.push((at, first.w_t, first.n));
    for i in ((first.x_t.0 + 1)..at.0).rev() {
        let t = T(i);
        let Some(s) = match_matmul(tree, t, "mxfp8", 1024) else {
            continue;
        };
        if s.x_t == first.x_t
            && s.m == 1
            && s.k == first.k
            && s.x_bf16 == first.x_bf16
            && s.y_bf16 == first.y_bf16
            && s.n > 0
            && s.n.is_multiple_of(warps)
            && tree.compute_at(t) == want_c
            && !tree.outputs.iter().any(|(o, _)| *o == t)
            && !((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
            && !feeds_epilogue(tree, t)
        {
            group.push((t, s.w_t, s.n));
            if group.len() == 3 {
                break;
            }
        }
    }
    let total_n: usize = group.iter().map(|&(_, _, n)| n).sum();
    if group.len() < 2 || total_n < MIN_TOTAL_N {
        return None;
    }
    Some((first, group))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let target = Target {
        rows: 1,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let warps = tune.warps();
    let (first, group) = find_group(tree, at, warps)?;
    let mut ns = [0usize; 3];
    let mut reads = Vec::with_capacity(1 + group.len());
    reads.push(Read::Node(first.x_t));
    for (idx, &(_, w, n)) in group.iter().enumerate() {
        ns[idx] = n;
        reads.push(Read::Node(w));
    }
    let kernel = Mxfp8Multi {
        count: group.len() as u8,
        ns,
        k: first.k,
        x_bf16: first.x_bf16,
        y_bf16: first.y_bf16,
        warps,
        min_blocks: tune.min_blocks(),
        load_hint: tune.load_hint(),
        unroll: tune.unroll(),
        form: first.form,
    };
    let mut draft = Draft::new(kernel, reads, ns[0]);
    for &(t, _, n) in &group[1..] {
        draft = draft.also(t, n);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_gemv_mxfp8_multi", propose);
