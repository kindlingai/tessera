//! MoE picked CUDA FITQ 1.0 matmul lowering rule for `fitq_mix`.

use crate::{DECODE_HDR, FLAG_X_BF16, FLAG_Y_BF16, pick_ob, plain_bf16, prep_f32_len, prep_smem};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::sites;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("fitq_moe.cu");
const PREP_THREADS: usize = 256;
const GEMM_THREADS: usize = 128;

tessera_device::device_module!(
    moe_text,
    moe_source_with = Cuda("fitq_moe.kernel", SRC, DECODE_HDR)
);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_prep",
    sizes = [self.rows, self.k],
    work = self.rows * self.k,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, prep_smem(self.k), PREP_THREADS),
    accepts = moe_prep_accepts(self, input, form),
    emits = form.name() == "f32",
    source = moe_source_with("fitq_moe_prep", [("FITQ_SMEM", self.k.min(8192) + 32)]),
    launches = moe_prep_launches,
    shape = Shape::grid((self.rows, 1), PREP_THREADS),
    load = moe_prep_load,
    load_key = load_key((self.rows, self.k, self.repeat, self.first, self.flags)),
)]
struct FitqMoePrep {
    rows: usize,
    k: usize,
    repeat: usize,
    first: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn moe_prep_accepts(k: &FitqMoePrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some((k.flags & FLAG_X_BF16) != 0),
        1 => form.name() == k.form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn moe_prep_launches(k: &FitqMoePrep, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(
        step,
        &[k.rows, k.k, k.repeat, k.first],
        k.shape().expect("grid"),
    );
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn moe_prep_load(k: &FitqMoePrep, _: usize) -> Option<Load> {
    let x_w = if (k.flags & FLAG_X_BF16) != 0 { 2 } else { 4 };
    Some(Load {
        threads: k.rows * PREP_THREADS,
        group: PREP_THREADS,
        trips: k.k.div_ceil(PREP_THREADS).max(1) as f64,
        reads: vec![(k.rows * k.k * x_w) as f64],
        written: (prep_f32_len(k.rows, k.k) * 4) as f64,
        group_bytes: prep_smem(k.k) as f64,
        ..Load::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_gemm",
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.ob * 4, GEMM_THREADS),
    accepts = moe_gemm_accepts(self, input, form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = moe_source_with("fitq_moe_gemm", []),
    launches = moe_gemm_launches,
    shape = Shape::grid((self.n / self.ob, self.rows), GEMM_THREADS),
    load = moe_gemm_load,
    load_key = load_key((self.rows, self.n, self.k, self.ob, self.first, self.flags)),
)]
struct FitqMoeGemm {
    rows: usize,
    n: usize,
    k: usize,
    ob: usize,
    first: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn moe_gemm_accepts(k: &FitqMoeGemm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn moe_gemm_launches(k: &FitqMoeGemm, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(
        step,
        &[k.rows, k.n, k.k, k.ob, k.first],
        k.shape().expect("grid"),
    );
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn moe_gemm_load(k: &FitqMoeGemm, _: usize) -> Option<Load> {
    let y_w = if (k.flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    let blocks = (k.n / k.ob) * k.rows;
    Some(Load {
        threads: blocks * GEMM_THREADS,
        group: GEMM_THREADS,
        trips: (k.k / 16) as f64,
        trip: Ops {
            int: 4.0,
            loads: 2.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![(k.rows * k.n * k.k / 2) as f64, (k.rows * k.k) as f64],
        written: (k.rows * k.n * y_w) as f64,
        group_bytes: (k.ob * 4) as f64,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let site: sites::Matmul = tree.site(at)?;
    let pick = site.picked?;
    if site.form.name() != "fitq_mix" || tree.node(pick.ids).form.name() != "u32" {
        return None;
    }
    if site.n == 0 || site.k == 0 || !site.n.is_multiple_of(16) || !site.k.is_multiple_of(16) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(site.x).form)?;
    let x_elems = tree.elements(site.x);
    if x_elems == 0 || !x_elems.is_multiple_of(site.k) {
        return None;
    }
    let x_rows = x_elems / site.k;
    if x_rows == 0 || !site.m.is_multiple_of(x_rows) || site.m / x_rows != pick.repeat {
        return None;
    }
    let first = pick.first.unwrap_or(0);
    let flags = if x_bf16 { FLAG_X_BF16 } else { 0 } | if y_bf16 { FLAG_Y_BF16 } else { 0 };
    let ob = pick_ob(site.n);
    let prep = FitqMoePrep {
        rows: site.m,
        k: site.k,
        repeat: pick.repeat,
        first,
        flags,
        form: site.form,
    };
    let gemm = FitqMoeGemm {
        rows: site.m,
        n: site.n,
        k: site.k,
        ob,
        first,
        flags,
        form: site.form,
    };
    Some(vec![
        Draft::new(
            prep,
            [Read::Node(site.x), Read::Node(site.w), Read::Node(pick.ids)],
            prep_f32_len(site.m, site.k),
        ),
        Draft::new(
            gemm,
            [Read::Draft(0), Read::Node(site.w), Read::Node(pick.ids)],
            site.m * site.n,
        ),
    ])
}

cuda_rule!("cuda_fitq_moe", propose);
