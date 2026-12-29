//! GPU kbench for opt-in W8A8 INT8 stacked matmul (`stacked_metal:a8=1`).

use std::time::{Duration, Instant};
use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::named;
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::{diff_cos, gpu_runs, to_f32, trellis, tuned};
use tessera_run_device::{Run, open};
use tessera_testkit::Noise;
use tessera_testkit::graphs::{Stacked, stacked};

const BATCHES: usize = 8;
const N: usize = 1024;
const K: usize = 4096;
const PREHEAT_MS: u64 = 300;
const CLOCK_ITERS: usize = 20;
const REPEAT_CALLS: usize = 5;
const REPEAT_INNER: usize = 20;

fn open_loaded(plan: Plan, settings: &Settings, weight: &Weight) -> Box<dyn Run> {
    let mut r = open(plan, settings).unwrap();
    r.load_weight(0, weight).unwrap();
    r
}

fn preheat_gpu(runner: &mut dyn Run, steps: usize) {
    let start = Instant::now();
    let target = Duration::from_millis(PREHEAT_MS);
    let mut calls = 0usize;
    while start.elapsed() < target {
        runner.submit(0..steps).unwrap();
        calls += 1;
    }
    println!(
        "DVFS preheat: {calls} dispatches in {:.1} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
}

fn median_ms(mut vals: Vec<f64>) -> (f64, f64) {
    vals.sort_by(f64::total_cmp);
    (vals[vals.len() / 2], vals[0])
}

fn step_ms(runner: &mut dyn Run, step: usize) -> f64 {
    let mut samples = Vec::with_capacity(REPEAT_CALLS);
    for _ in 0..REPEAT_CALLS {
        samples.push(runner.repeat(step, REPEAT_INNER).unwrap() * 1e3);
    }
    median_ms(samples).0
}

fn time_arm(
    plan: Plan,
    settings: &Settings,
    weight: &Weight,
    x: &Tensor,
) -> (Vec<f32>, f64, f64, f64, Vec<f64>, String) {
    let n_steps = plan.steps.len();
    let mm_step = n_steps - 1;
    let out_slot = plan.outputs[0].slot;
    let mut r = open_loaded(plan, settings, weight);
    r.feed(&[x.view()]).unwrap();
    for _ in 0..3 {
        r.submit(0..n_steps).unwrap();
    }
    let out = to_f32(&r.read(out_slot).unwrap());
    let occ = r.step_attrs(mm_step).map_or(String::new(), |a| {
        format!(" regs={:3} ctas={}", a.regs, a.ctas_per_sm)
    });

    let mut totals = Vec::with_capacity(CLOCK_ITERS);
    for _ in 0..CLOCK_ITERS {
        let t0 = Instant::now();
        let gpu_s = r.clocked(0..n_steps).unwrap();
        totals.push(gpu_s.unwrap_or_else(|| t0.elapsed().as_secs_f64()) * 1e3);
    }
    let (tot_med, tot_min) = median_ms(totals);

    let mut per_step = Vec::with_capacity(n_steps);
    for s in 0..n_steps {
        per_step.push(step_ms(r.as_mut(), s));
    }
    let gemm_ms = *per_step.last().unwrap();
    (out, tot_med, tot_min, gemm_ms, per_step, occ)
}

fn main() {
    let settings = gpu_runs(Backend::Metal).expect("Metal GPU required for stacked_i8_kbench");
    let form = named("mxfp8").unwrap();
    let base = Device::guess(&settings)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    assert!(
        base.platform.limits.tensor_ops,
        "Metal 4 tensor ops required on {}",
        base.platform.arch
    );

    let g = stacked(&Stacked {
        batches: BATCHES as u64,
        block_rows: N as u64,
        width: K as u64,
        start: 0,
        len: N as u64,
        extra_k: 0,
        turned: false,
        rows_first: true,
        out_rows_first: true,
        max_rows: 2048,
    });

    let mut rng = Noise(0x5eed_2001);
    let w_vals: Vec<f32> = (0..BATCHES * N * K).map(|_| rng.draw() * 0.25).collect();
    let weight = Weight::Packed(form, form.pack(&w_vals));
    drop(w_vals);

    let x_pre = rng.scaled(&[2048, BATCHES, K], false, 0.25);
    let pre_plan = lower(&g, 0, &[(Rows, 2048)], &base).unwrap();
    let pre_steps = pre_plan.steps.len();
    let mut pre_run = open_loaded(pre_plan, &settings, &weight);
    pre_run.feed(&[x_pre.view()]).unwrap();
    preheat_gpu(pre_run.as_mut(), pre_steps);
    drop(pre_run);

    let arms: &[(&str, &[&str])] = &[
        ("bf16_base", &[]),
        (
            "a8_64x64",
            &["stacked_metal:a8=1", "stacked_metal:a8_tile=0"],
        ),
        (
            "a8_64x128",
            &["stacked_metal:a8=1", "stacked_metal:a8_tile=1"],
        ),
        (
            "a8_128x128",
            &["stacked_metal:a8=1", "stacked_metal:a8_tile=2"],
        ),
    ];

    for rows in [2048usize, 512, 256] {
        let x = if rows == 2048 {
            x_pre.clone()
        } else {
            rng.scaled(&[rows, BATCHES, K], false, 0.25)
        };
        let flops = 2.0 * (BATCHES as f64) * (rows as f64) * (N as f64) * (K as f64);
        println!(
            "\n=== DS41 stacked {BATCHES}x{rows}x{N}x{K} (x_stride=[{K},{}] o_stride=[{N},{}]) ===",
            BATCHES * K,
            BATCHES * N
        );

        let mut base_out: Option<Vec<f32>> = None;
        let mut base_tot = 0.0f64;
        let mut base_gemm = 0.0f64;

        for &(tag, knobs) in arms {
            let dev = if knobs.is_empty() {
                base.clone()
            } else {
                tuned(&base, knobs)
            };
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            let ents = trellis::entries(&plan, |_| true);
            let (out, tot_med, tot_min, gemm_ms, steps, occ) =
                time_arm(plan, &settings, &weight, &x);
            assert!(out.iter().all(|v| v.is_finite()), "{tag} rows={rows}: NaN");
            let parity = if let Some(ref b) = base_out {
                let (mad, cos) = diff_cos(&out, b);
                assert!(
                    cos >= 0.999,
                    "{tag} rows={rows}: mad={mad:.3e} cos={cos:.6}"
                );
                format!("mad={mad:.2e} cos={cos:.6}")
            } else {
                base_out = Some(out);
                base_tot = tot_med;
                base_gemm = gemm_ms;
                String::from("baseline")
            };
            let prep_ms: f64 = steps[..steps.len() - 1].iter().sum();
            let tot_tf = flops / (tot_med * 1e9);
            let gemm_tf = flops / (gemm_ms * 1e9);
            let step_str: Vec<String> = ents
                .iter()
                .zip(&steps)
                .map(|(e, t)| format!("{e}={t:.3}ms"))
                .collect();
            println!(
                "  {tag:<10}{occ} tot={tot_med:6.3}ms(min {tot_min:6.3}ms {tot_tf:5.1} TF/s {:.3}x) gemm={gemm_ms:6.3}ms({gemm_tf:5.1} TF/s {:.3}x) prep={prep_ms:5.3}ms {parity} [{}]",
                base_tot / tot_med,
                base_gemm / gemm_ms,
                step_str.join(" + ")
            );
        }
    }
}
