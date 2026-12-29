//! Shared helpers for trellis Metal kbench targets.

use std::time::Instant;
use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_gpukit::device::KernelAttrs;
use tessera_interp::{Tensor, run};
use tessera_lower::form::Load;
use tessera_lower::{Plan, Settings, Weight};
use tessera_rule_cases::testing::{codes, diff_cos, run_step};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{PickPost, TrellisPick, trellis_pick};

pub const RULE: &str = "picked_trellis_metal";

pub fn entries(plan: &Plan) -> Vec<&'static str> {
    tessera_rule_cases::testing::trellis::entries(plan, |r| r == RULE)
}

pub fn graph_for(
    k: usize,
    n: usize,
    experts: usize,
    top_k: usize,
    max_rows: usize,
    post: PickPost,
) -> tessera_trace::Graph {
    trellis_pick(&TrellisPick {
        experts: experts as u64,
        top_k: top_k as u64,
        k: k as u64,
        n: n as u64,
        max_rows: max_rows as u64,
        turned: true,
        post,
    })
}

pub fn fast_codes(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut s = seed.max(1);
    let (chunks, rem) = out.as_chunks_mut::<8>();
    for chunk in chunks {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *chunk = s.to_le_bytes();
    }
    if !rem.is_empty() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        rem.copy_from_slice(&s.to_le_bytes()[..rem.len()]);
    }
    out
}

pub fn fast_tensor(shape: Vec<usize>, seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let mut vals = Vec::with_capacity(n);
    let mut s = seed.max(1);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        vals.push(u * 2.0 - 1.0);
    }
    Tensor::f32(shape, vals)
}

/// Deterministic uniform or Zipfian expert routing ids.
pub fn routing_ids(total: usize, count: usize, zipf_s: Option<f64>) -> Vec<u32> {
    let Some(exp) = zipf_s else {
        return (0..total)
            .map(|i| ((i * 7 + (i / count) * 13) % count) as u32)
            .collect();
    };
    let mut cdf = Vec::with_capacity(count);
    let mut sum = 0.0f64;
    for r in 1..=count {
        sum += 1.0 / (r as f64).powf(exp);
        cdf.push(sum);
    }
    let mut out = Vec::with_capacity(total);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..total {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * sum;
        let idx = cdf.partition_point(|&c| c < u).min(count - 1);
        out.push(idx as u32);
    }
    out
}

/// Distinct expert count present in `ids`.
pub fn unique_experts(ids: &[u32], count: usize) -> usize {
    let mut seen = vec![false; count];
    for &id in ids {
        seen[id as usize] = true;
    }
    seen.iter().filter(|&&v| v).count()
}

/// CPU parity fixture: graph, inputs, GPU weights, reference output.
pub fn parity_case(
    form: &'static dyn Load,
    bits: usize,
    [k, n, count]: [usize; 3],
    id_vals: &[u32],
    post: PickPost,
    draws: &mut Noise,
) -> (tessera_trace::Graph, Vec<Tensor>, [Weight; 4], Tensor) {
    let rows = id_vals.len();
    let g = graph_for(k, n, count, 1, rows, post);
    let bytes = packed(k, n, INPUT_SIDE, &codes(count * n * k * bits / 16, draws));
    let su = draws.tensor(vec![count, k]);
    let sv = draws.tensor(vec![count, n]);
    let signs = draws.tensor(vec![n]);
    let x = draws.tensor(vec![rows, k]);
    let ids = Tensor::u32(vec![rows], id_vals.to_vec());
    let mut ins = vec![x, ids];
    if matches!(post, PickPost::Gated) {
        ins.push(draws.tensor(vec![rows, n]));
    }
    let cpu_weights = [
        Tensor::f32(vec![count, n, k], form.unpack_all(&bytes)),
        su.clone(),
        sv.clone(),
        signs.clone(),
    ];
    let want = run(&g, &cpu_weights, 0, &ins).unwrap().remove(0);
    let gpu_weights = [
        Weight::Packed(form, bytes),
        Weight::Floats(su),
        Weight::Floats(sv),
        Weight::Floats(signs),
    ];
    (g, ins, gpu_weights, want)
}

/// Warmup and timed runs with optional step attrs.
pub fn time_plan(
    plan: Plan,
    settings: &Settings,
    weights: &[Weight],
    ins: &[Tensor],
    (warmup, iters, attr_step): (usize, usize, Option<usize>),
) -> (Vec<f32>, f64, f64, Option<KernelAttrs>) {
    let mut runner = open(plan, settings).unwrap();
    for (at, w) in weights.iter().enumerate() {
        runner.load_weight(at as u32, w).unwrap();
    }
    let mut last = None;
    for _ in 0..warmup {
        last = Some(run_step(runner.as_mut(), ins));
    }
    let attrs = attr_step.and_then(|s| runner.step_attrs(s));
    let out = last.unwrap().floats().unwrap().to_vec();
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = run_step(runner.as_mut(), ins);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    (out, times[iters / 2], times[0], attrs)
}

/// Baseline output tensor and median time in milliseconds.
pub type BaseRef = Option<(Vec<f32>, f64)>;

/// Checks `out` against baseline and returns `(speedup, status)`.
pub fn diff_tag(
    out: Vec<f32>,
    base: &mut BaseRef,
    med: f64,
    (min_cos, max_mad): (f32, Option<f32>),
    case: &str,
) -> (f64, String) {
    if let Some((ref_f, base_ms)) = base.as_ref() {
        let (mad, cos) = diff_cos(&out, ref_f);
        assert!(
            cos >= min_cos && max_mad.is_none_or(|lim| mad < lim),
            "{case}: mad={mad:.3e} cos={cos:.6}"
        );
        (*base_ms / med, format!("mad={mad:.2e} cos={cos:.6}"))
    } else {
        *base = Some((out, med));
        (1.0, String::from("baseline"))
    }
}

/// Formats optional register and occupancy attributes.
pub fn occ_tag(attrs: Option<KernelAttrs>) -> String {
    attrs.map_or(String::new(), |a| {
        format!(" regs={:3} ctas={}", a.regs, a.ctas_per_sm)
    })
}

/// Times one plan arm, checks baseline parity, and returns metrics.
pub fn run_arm(
    plan: Plan,
    settings: &Settings,
    (weights, ins): (&[Weight], &[Tensor]),
    (warmup, iters, step_idx, active_bytes): (usize, usize, usize, usize),
    (base, tol, case): (&mut BaseRef, (f32, Option<f32>), &str),
) -> (f64, f64, f64, f64, String, String) {
    let (out_f, med, min, attrs) = time_plan(
        plan,
        settings,
        weights,
        ins,
        (warmup, iters, Some(step_idx)),
    );
    let (ratio, parity_str) = diff_tag(out_f, base, med, tol, case);
    let bw = (active_bytes as f64 / 1e9) / (med * 1e-3);
    (med, min, bw, ratio, occ_tag(attrs), parity_str)
}
