//! Fused CUDA HyperConn pre-mix kernels: down+inject and up-mix.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, leaf_mm, plan_target};
use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree,
    load_key,
};

mod up_mix;

const THREADS: usize = 256;
const DOWN_INJ_SMEM: usize = 3 * (128 + 128) * 32 * 2;
const UP_MIX_SMEM: usize = 2 * (128 + 64) * 32 * 4;
const HC_STREAMS: usize = 4;
const MIN_ROWS: usize = 32;
const MAX_ROWS: usize = 1 << 24;
const MAX_DIM: usize = 1 << 20;

kernel_file! {
    file = "hc_mix.cu",
    rule = "cuda_hc_down_inject",
    check = check_hc_down_inject,
    concrete {
        hcm_threads: HCM_THREADS = 256;
        hcm_groups: HCM_GROUPS = 2, knob 1..=2;
        hcm_dec_groups: HCM_DEC_GROUPS = 2, knob 1..=5;
    }
}

/// Fused CUDA HyperConn down and inject projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_down_inject",
    sizes = [self.rows, self.k, self.n_dn, self.n_inj],
    work = self.rows * (self.n_dn + self.n_inj) * self.k,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = hc_di_accepts,
    emits = hc_di_emits,
    emits_at = hc_di_emits_at,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, DOWN_INJ_SMEM, THREADS) },
    source = PORT.source(
        self.tune,
        if flag_bf16(self.flags, 0) {
            "cuda_hc_down_inject_bf16"
        } else {
            "cuda_hc_down_inject_f32"
        },
    ),
    launches = hc_di_launches,
    load = hc_di_load,
    load_key = load_key((self.rows, self.k, self.n_dn, self.n_inj, self.flags, self.down_main, self.tune)),
    pdl,
)]
struct HcDownInject {
    rows: usize,
    k: usize,
    n_dn: usize,
    n_inj: usize,
    s1_dn: f32,
    s1_inj: f32,
    s2_inj: f32,
    /// Bitmask: bit0=hn_bf16, bit1=inj_bf16, bit2=down_bf16.
    flags: u8,
    /// Whether the step's first output is the down rows.
    down_main: bool,
    tune: base::Tune,
}

impl HcDownInject {
    /// The flag bit of output `output`'s form.
    fn out_bit(&self, output: usize) -> u8 {
        if (output == 0) == self.down_main {
            2
        } else {
            1
        }
    }
}

fn hc_di_accepts(k: &HcDownInject, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
        1 | 2 => f.name() == BF16_FORM.name(),
        _ => false,
    }
}

fn hc_di_emits(k: &HcDownInject, f: &dyn Stored) -> bool {
    hc_di_emits_at(k, 0, f)
}

fn hc_di_emits_at(k: &HcDownInject, output: usize, f: &dyn Stored) -> bool {
    output < 2 && form_bf16(f) == Some(flag_bf16(k.flags, k.out_bit(output)))
}

fn hc_di_launches(k: &HcDownInject, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: (k.n_dn + k.n_inj).div_ceil(128),
        down: k.rows.div_ceil(128),
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out_at(usize::from(k.down_main)),
        step.out_at(usize::from(!k.down_main)),
        Arg::count(k.rows),
        Arg::count(k.k),
        Arg::count(k.n_dn),
        Arg::count(k.n_inj),
        Arg::value(&k.s1_dn),
        Arg::value(&k.s1_inj),
        Arg::value(&k.s2_inj),
        Arg::count(usize::from(k.flags)),
    ];
    vec![Launch { args, shape }]
}

fn hc_di_load(k: &HcDownInject, _: usize) -> Option<Load> {
    let n_tiles = (k.n_dn + k.n_inj).div_ceil(128);
    let groups = n_tiles * k.rows.div_ceil(128);
    let trips = k.k.div_ceil(32) as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads: vec![
            flag_bytes(k.flags, 0, k.rows * k.k),
            (2 * k.n_dn * k.k) as f64,
            (2 * k.n_inj * k.k) as f64,
        ],
        written: flag_bytes(k.flags, 1, k.rows * k.n_inj) + flag_bytes(k.flags, 2, k.rows * k.n_dn),
        flight: 512.0,
        group_bytes: DOWN_INJ_SMEM as f64,
        trip: Ops {
            bf16_flops: (2 * 128 * 128 * 32 / THREADS) as f64,
            ..Ops::default()
        },
    })
}

fn match_scaled_mm(tree: &Tree, at: T) -> Option<(T, T, usize, usize, usize, f32)> {
    let sc = tree.node(at);
    let Term::Stage(Stage::Scale(scale)) = sc.term else {
        return None;
    };
    let mat_id = sc.args[0];
    if tree.root(mat_id) || tree.node(mat_id).term != Term::Op(Op::Matmul) {
        return None;
    }
    let limits = |n: usize, k: usize| n != 0 && k != 0 && k <= MAX_DIM && k.is_multiple_of(32);
    let m = leaf_mm(tree, mat_id, at, limits)?;
    if !m.x_bf16 && tree.compute_at(mat_id) != Compute::Bf16 {
        return None;
    }
    if !(MIN_ROWS..=MAX_ROWS).contains(&m.rows) || tree.elements(at) != m.rows * m.n {
        return None;
    }
    Some((m.x, m.w, m.rows, m.n, m.k, scale))
}

/// One scaled matmul branch and its last stage.
#[derive(Clone, Copy)]
struct Branch {
    at: T,
    x: T,
    w: T,
    rows: usize,
    n: usize,
    k: usize,
    s1: f32,
    bf16: bool,
}

/// The branch under row stage `at`, through `sc`.
fn branch(tree: &Tree, at: T, sc: T) -> Option<Branch> {
    let bf16 = form_bf16(tree.node(at).form)?;
    if tree.root(sc) {
        return None;
    }
    let (x, w, rows, n, k, s1) = match_scaled_mm(tree, sc)?;
    (tree.elements(at) == rows * n).then_some(Branch {
        at,
        x,
        w,
        rows,
        n,
        k,
        s1,
        bf16,
    })
}

/// The inject branch ending at `at`, and its last scale.
fn peel_inject(tree: &Tree, at: T) -> Option<(Branch, f32)> {
    let node = tree.node(at);
    let Term::Stage(Stage::Scale(s2)) = node.term else {
        return None;
    };
    let sig_id = node.args[0];
    if tree.root(sig_id) || tree.node(sig_id).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let b = branch(tree, at, tree.node(sig_id).args[0])?;
    (b.n <= 64).then_some((b, s2))
}

/// The down branch ending at `at`.
fn peel_down(tree: &Tree, at: T) -> Option<Branch> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Act(Act::Silu)) {
        return None;
    }
    let b = branch(tree, at, node.args[0])?;
    (b.n >= 32).then_some(b)
}

/// Whether both branches fit one launch ending at `at`.
fn pairs(tree: &Tree, dn: &Branch, inj: &Branch, at: T) -> bool {
    let first = if dn.at == at { inj.at } else { dn.at };
    dn.x == inj.x
        && dn.rows == inj.rows
        && dn.k == inj.k
        && u32::try_from(dn.n + inj.n).is_ok()
        && !tree.outputs.iter().any(|(o, _)| *o == first)
        && !((first.0 + 1)..at.0)
            .map(T)
            .any(|u| tree.node(u).args.contains(&first))
}

/// The down and inject branches whose later one is `at`.
fn find_pair(tree: &Tree, at: T) -> Option<(Branch, Branch, f32)> {
    if let Some((inj, s2)) = peel_inject(tree, at) {
        for i in ((inj.x.0 + 1)..at.0).rev() {
            if let Some(dn) = peel_down(tree, T(i))
                && pairs(tree, &dn, &inj, at)
            {
                return Some((dn, inj, s2));
            }
        }
        return None;
    }
    let dn = peel_down(tree, at)?;
    for i in ((dn.x.0 + 1)..at.0).rev() {
        if let Some((inj, s2)) = peel_inject(tree, T(i))
            && pairs(tree, &dn, &inj, at)
        {
            return Some((dn, inj, s2));
        }
    }
    None
}

fn check_hc_down_inject(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let (dn, inj, s2_inj) = find_pair(tree, at)?;
    let hn_bf16 = form_bf16(tree.node(dn.x).form)?;
    let down_main = dn.at == at;
    let flags = u8::from(hn_bf16) | (u8::from(inj.bf16) << 1) | (u8::from(dn.bf16) << 2);
    let kernel = HcDownInject {
        rows: dn.rows,
        k: dn.k,
        n_dn: dn.n,
        n_inj: inj.n,
        s1_dn: dn.s1,
        s1_inj: inj.s1,
        s2_inj,
        flags,
        down_main,
        tune: port.tune(&tree.knobs, &plan_target(tree, dn.rows)),
    };
    let (main, other) = if down_main { (dn, inj) } else { (inj, dn) };
    let draft = Draft::new(kernel, [dn.x, dn.w, inj.w], main.rows * main.n)
        .also(other.at, other.rows * other.n);
    Some(Ok(vec![draft]))
}
