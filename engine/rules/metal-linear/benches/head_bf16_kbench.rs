//! Wide BF16 head kbench across M=1..64.

use std::time::{Duration, Instant};
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::{diff_cos, gpu_runs, rounded, to_f32, trellis, tuned};
use tessera_run_device::{Run, open};
use tessera_testkit::{Noise, graphs::dense};

const HEAD_N: usize = 129_280;
const HEAD_K: usize = 5120;
const MAX_ROWS: u64 = 128;
const ROWS_SWEEP: &[usize] = &[1, 3, 6, 12, 16, 24, 32, 40, 48, 56, 64];

struct HeadBench {
    settings: Settings,
    weight: Weight,
}

impl HeadBench {
    fn load(&self, plan: Plan) -> Box<dyn Run> {
        let mut runner = open(plan, &self.settings).unwrap();
        runner.load_weight(0, &self.weight).unwrap();
        runner
    }

    fn measure(&self, plan: Plan, x: &Tensor) -> (Vec<f32>, f64, f64, String) {
        let n_steps = plan.steps.len();
        let out_slot = plan.outputs[0].slot;
        let mut r = self.load(plan);
        r.feed(&[x.view()]).unwrap();
        for _ in 0..3 {
            r.submit(0..n_steps).unwrap();
        }
        let out = to_f32(&r.read(out_slot).unwrap());
        let occ = r.step_attrs(n_steps - 1).map_or(String::new(), |a| {
            format!(" regs={:3} ctas={}", a.regs, a.ctas_per_sm)
        });
        let mut times = Vec::with_capacity(15);
        for _ in 0..15 {
            let t0 = Instant::now();
            let gpu_s = r.clocked(0..n_steps).unwrap();
            times.push(gpu_s.unwrap_or_else(|| t0.elapsed().as_secs_f64()) * 1e3);
        }
        times.sort_by(f64::total_cmp);
        (out, times[times.len() / 2], times[0], occ)
    }
}

fn check_cpu_parity(settings: &Settings, base: &Device) {
    println!("=== BF16 CPU parity (tensor_mm T32x64/T64x64/T64x128 across M=12..64 + tails) ===");
    let mut rng = Noise(0x5eed_1001);
    for (n, k) in [(256usize, 256usize), (300, 264)] {
        let g = dense(MAX_ROWS, k as u64, n as u64, 0);
        let w_f = rounded(BF16_FORM, &rng.tensor(vec![n, k]));
        let w_gpu = Weight::Floats(w_f.clone());
        for &m in &[12usize, 16, 24, 32, 40, 48, 56, 64] {
            let x = rng.tensor(vec![m, k]);
            let want = run(&g, std::slice::from_ref(&w_f), 0, std::slice::from_ref(&x))
                .unwrap()
                .remove(0);
            let want_f = want.floats().unwrap();
            for (tag, mode) in [("t32x64", 3u8), ("t64x64", 1), ("t64x128", 2)] {
                let dev = tuned(
                    &base.clone().favoring("tensor_mm_metal"),
                    &[
                        "tensor_mm_metal:min_rows=1".to_string(),
                        format!("tensor_mm_metal:tile_mode={mode}"),
                        "tensor_mm_metal:sk_goal=0".to_string(),
                    ],
                );
                let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
                let ents = trellis::entries(&plan, |_| true);
                let mut r = open(plan, settings).unwrap();
                r.load_weight(0, &w_gpu).unwrap();
                r.feed(&[x.view()]).unwrap();
                r.submit(0..ents.len()).unwrap();
                let got_f = to_f32(&r.read(r.plan().outputs[0].slot).unwrap());
                let (mad, cos) = diff_cos(&got_f, want_f);
                assert!(
                    got_f.iter().all(|v| v.is_finite()) && cos >= 0.9999 && mad <= 0.05,
                    "parity {tag} {m}x{n}x{k} ({ents:?}): mad={mad:.3e} cos={cos:.6}"
                );
            }
        }
    }
    println!("  PASS all tensor_mm M=12..64 parity shapes");
}

fn tmm_device(base: &Device, mode: u8, f32x: u8) -> Device {
    tuned(
        &base.clone().favoring("tensor_mm_metal"),
        &[
            "tensor_mm_metal:min_rows=1".to_string(),
            format!("tensor_mm_metal:tile_mode={mode}"),
            format!("tensor_mm_metal:f32x={f32x}"),
            "tensor_mm_metal:sk_goal=0".to_string(),
        ],
    )
}

fn arm_device(base: &Device, tag: &str) -> Device {
    match tag {
        "auto" => base.clone(),
        "lanes" => tuned(
            &base.clone().favoring("lanes_metal"),
            &["lanes_metal:max_rows=32"],
        ),
        "fewrow" => tuned(
            &base.clone().favoring("fewrow_metal"),
            &["fewrow_metal:min_rows=8", "fewrow_metal:sk_goal=0"],
        ),
        "tiled" => tuned(
            &base.clone().favoring("tiled_metal"),
            &[
                "tiled_metal:min_rows=1",
                "tiled_metal:small_tile_max_rows=16",
            ],
        ),
        "tmm_bf_32" => tmm_device(base, 3, 0),
        "tmm_bf_64" => tmm_device(base, 1, 0),
        "tmm_bf_128" => tmm_device(base, 2, 0),
        "tmm_fx_32" => tmm_device(base, 3, 1),
        "tmm_fx_64" => tmm_device(base, 1, 1),
        "tmm_fx_128" => tmm_device(base, 2, 1),
        _ => unreachable!(),
    }
}

fn main() {
    let settings = gpu_runs(Backend::Metal).expect("Metal GPU required for head_bf16_kbench");
    let base = Device::guess(&settings)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    assert!(
        base.platform.limits.tensor_ops,
        "Metal 4 tensor ops required on {}",
        base.platform.arch
    );

    check_cpu_parity(&settings, &base);

    let g = dense(MAX_ROWS, HEAD_K as u64, HEAD_N as u64, 0);
    // Deterministic packed BF16 weights (1.32 GB) without huge F32 staging.
    let mut s = 0x5eed_cafe_1234_5678u64;
    let mut w_bytes = vec![0u8; HEAD_N * HEAD_K * 2];
    for chunk in w_bytes.as_chunks_mut::<2>().0 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        // Small BF16 values in [-0.25, 0.25] avoiding NaN/Inf.
        let sign = ((s >> 63) as u16) << 15;
        let exp = 121u16 + ((s >> 56) as u16 & 3);
        let mant = ((s >> 48) as u16) & 0x7f;
        let bits = sign | (exp << 7) | mant;
        *chunk = bits.to_le_bytes();
    }
    let bench = HeadBench {
        settings,
        weight: Weight::Packed(BF16_FORM, w_bytes),
    };

    let mut rng = Noise(0x5eed_1002);
    let x_max = rng.scaled(&[64, HEAD_K], false, 0.25);
    let pre_plan = lower(&g, 0, &[(Rows, 64)], &base).unwrap();
    let pre_steps = pre_plan.steps.len();
    let mut pre_run = bench.load(pre_plan);
    pre_run.feed(&[x_max.view()]).unwrap();
    let pre_t0 = Instant::now();
    let mut pre_calls = 0usize;
    while pre_t0.elapsed() < Duration::from_millis(250) {
        pre_run.submit(0..pre_steps).unwrap();
        pre_calls += 1;
    }
    println!(
        "DVFS preheat: {pre_calls} dispatches in {:.1} ms",
        pre_t0.elapsed().as_secs_f64() * 1e3
    );
    drop(pre_run);

    let w_gb = (HEAD_N * HEAD_K * 2) as f64 / 1e9;
    println!(
        "\n=== BF16 lm_head {HEAD_N}x{HEAD_K} ({w_gb:.3} GB weights) on {} ===",
        base.platform.arch
    );

    for &m in ROWS_SWEEP {
        let x = rng.scaled(&[m, HEAD_K], false, 0.25);
        let total_gb = ((HEAD_N * HEAD_K * 2) + (m * HEAD_K * 4) + (m * HEAD_N * 4)) as f64 / 1e9;
        println!("\n-- M={m:2} (bytes={total_gb:.3} GB) --");
        let mut ref_out: Option<(Vec<f32>, f64)> = None;

        for tag in [
            "auto",
            "lanes",
            "fewrow",
            "tiled",
            "tmm_bf_32",
            "tmm_bf_64",
            "tmm_bf_128",
            "tmm_fx_32",
            "tmm_fx_64",
            "tmm_fx_128",
        ] {
            if tag == "lanes" && m > 32 {
                continue;
            }
            if tag == "fewrow" && !(8..=32).contains(&m) {
                continue;
            }
            let dev = arm_device(&base, tag);
            let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            let ents = trellis::entries(&plan, |_| true);
            let want_rule = match tag {
                "lanes" => Some("lanes_metal"),
                "fewrow" => Some("fewrow_metal"),
                "tiled" => Some("tiled_metal"),
                t if t.starts_with("tmm_") => Some("tensor_mm_metal"),
                _ => None,
            };
            if let Some(wr) = want_rule
                && !plan.steps.iter().any(|st| st.rule == wr)
            {
                println!("  {tag:<10} skipped (declined, picked {:?})", ents);
                continue;
            }
            let (out, med, min, occ) = bench.measure(plan, &x);
            assert!(out.iter().all(|v| v.is_finite()), "{tag} M={m}: NaN/Inf");
            let bw = total_gb / (med * 1e-3);
            let (speedup, parity) = if let Some((ref b, base_ms)) = ref_out {
                let (mad, cos) = diff_cos(&out, b);
                assert!(cos >= 0.9995, "{tag} M={m}: mad={mad:.3e} cos={cos:.6}");
                (base_ms / med, format!("mad={mad:.2e} cos={cos:.6}"))
            } else {
                ref_out = Some((out, med));
                (1.0, String::from("auto"))
            };
            println!(
                "  {tag:<10}{occ} med={med:6.3}ms min={min:6.3}ms bw={bw:6.1} GB/s vs_auto={speedup:.3}x {parity} [{}]",
                ents.join(" + ")
            );
        }
    }
}
