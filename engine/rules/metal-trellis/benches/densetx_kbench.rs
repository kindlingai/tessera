//! Cold-DRAM kbench and CPU parity for dense Metal 4 trellis.

use std::time::{Duration, Instant};
use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::KernelAttrs;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::{
    assert_cos, diff_cos, gpu_runs, run_on, run_step, trellis, tuned,
};
use tessera_run_device::{Run, open};
use tessera_testkit::Noise;
use tessera_testkit::graphs::{TurnPost, TurnedLinear, turned_linear};
use tessera_trace::Graph;

const RULE: &str = "trellis_metal";
const K4_FORM: &str = "trellis_k4_pmul1x_f16";
const K3_FORM: &str = "trellis_k3_pmul1x_f16";
const POOL_BYTES: usize = 260_000_000;

fn make_graph(max_rows: usize, n: usize, k: usize, post: TurnPost) -> Graph {
    turned_linear(&TurnedLinear {
        k: k as u64,
        n: n as u64,
        max_rows: max_rows as u64,
        post,
    })
}

fn fill_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Noise(seed | 1);
    let mut out = vec![0u8; len];
    let (chunks, rem) = out.as_chunks_mut::<4>();
    for c in chunks {
        *c = rng.word().to_le_bytes();
    }
    if !rem.is_empty() {
        rem.copy_from_slice(&rng.word().to_le_bytes()[..rem.len()]);
    }
    out
}

fn rule_entries(plan: &Plan) -> Vec<&'static str> {
    trellis::entries(plan, |r| r == RULE)
}

fn step_smem(plan: &Plan, entry: &str) -> (usize, usize) {
    plan.steps
        .iter()
        .enumerate()
        .find(|(_, s)| s.rule == RULE && s.kernel.source().entry() == entry)
        .map(|(i, s)| (i, s.kernel.needs().group_bytes))
        .unwrap_or_else(|| panic!("missing step {entry} in {:?}", rule_entries(plan)))
}

fn check_norm(got: &[f32], want: &[f32], tag: &str) {
    let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
    let ratio = norm(got) / norm(want);
    assert!((ratio - 1.0).abs() < 1e-2, "{tag}: norm ratio {ratio}");
}

fn dense_plan(
    g: &Graph,
    m: usize,
    base: &Device,
    form: &'static dyn Load,
    specs: &[String],
    force_tx: bool,
) -> Plan {
    let mut dev = base
        .clone()
        .favoring(RULE)
        .pinned(Pins::default().pin("w", form));
    if force_tx {
        dev = dev
            .without(form.suffixed("trellis_turned"))
            .without(form.suffixed("trellis_metal"));
    }
    lower(g, 0, &[(Rows, m as u64)], &tuned(&dev, specs)).unwrap()
}

fn check_deq(settings: &Settings, base: &Device) {
    println!("=== CPU parity: tm_dequant_f16 + tm_densetx_deq128 ===");
    let (n, k) = (256usize, 512usize);
    let mut rng = Noise(0x5200_0001);
    let su = rng.tensor(vec![k]);
    let sv = rng.tensor(vec![n]);
    for (form_name, bits, k_tag) in [(K4_FORM, 8usize, "k4"), (K3_FORM, 6usize, "k3")] {
        let form = named(form_name).unwrap();
        let raw = packed(
            k,
            n,
            INPUT_SIDE,
            &fill_bytes(n * k * bits / 16, 0x5200 ^ (bits as u64)),
        );
        let w_cpu = Tensor::f32(vec![n, k], form.unpack_all(&raw));
        let cpu_w = [w_cpu, su.clone(), sv.clone()];
        let gpu_w = [
            Weight::Packed(form, raw),
            Weight::Floats(su.clone()),
            Weight::Floats(sv.clone()),
        ];
        for (p_tag, post) in [("turned", TurnPost::Signs), ("plain", TurnPost::Plain)] {
            let g = make_graph(512, n, k, post);
            for m in [128usize, 256, 512] {
                let x = [rng.tensor(vec![m, k])];
                let want = run(&g, &cpu_w, 0, &x).unwrap().remove(0);
                let want_f = want.floats().unwrap();
                let ks_modes: &[(&str, &[&str])] = if m == 128 {
                    &[
                        ("ks1", &["tx_deq_min_rows=128", "tx_split_goal=1"]),
                        (
                            "ks2",
                            &[
                                "tx_deq_min_rows=128",
                                "tx_split_max_rows=256",
                                "tx_split_goal=320",
                            ],
                        ),
                    ]
                } else {
                    &[("ks1", &["tx_deq_min_rows=128", "tx_split_goal=1"])]
                };
                for &(ks_tag, raw_specs) in ks_modes {
                    let specs: Vec<String> =
                        raw_specs.iter().map(|s| format!("{RULE}:{s}")).collect();
                    let plan = dense_plan(&g, m, base, form, &specs, true);
                    let ents = rule_entries(&plan);
                    assert!(
                        ents.contains(&"tm_dequant_f16") && ents.contains(&"tm_densetx_deq128"),
                        "unexpected entries {ents:?}"
                    );
                    assert_eq!(ents.contains(&"tm_reduce"), ks_tag == "ks2", "{ents:?}");
                    assert_eq!(step_smem(&plan, "tm_dequant_f16").1, 9_216);
                    assert_eq!(step_smem(&plan, "tm_densetx_deq128").1, 8_192);
                    let got = run_on(plan, settings, &gpu_w, &x);
                    let got_f = got.floats().unwrap();
                    let (mad, cos) = diff_cos(got_f, want_f);
                    let tag = format!("deq {k_tag} {p_tag:<6} M={m:3} {ks_tag}");
                    assert_cos(got_f, want_f, 0.9999, &tag);
                    check_norm(got_f, want_f, &tag);
                    println!("  PASS {tag:<28} mad={mad:.3e} cos={cos:.6} {ents:?}");
                }
            }
        }
    }
}

fn open_pool(plan: &Plan, settings: &Settings, pool: &[[Weight; 3]]) -> Vec<Box<dyn Run>> {
    pool.iter()
        .map(|ws| {
            let mut r = open(plan.clone(), settings).unwrap();
            for (at, w) in ws.iter().enumerate() {
                r.load_weight(at as u32, w).unwrap();
            }
            r
        })
        .collect()
}

/// Times a lowered plan rotating across cold-DRAM weight slots.
fn time_pool(
    plan: Plan,
    settings: &Settings,
    pool: &[[Weight; 3]],
    ins: &[Tensor],
    iters: usize,
    attr_step: usize,
) -> (Vec<f32>, f64, f64, Option<KernelAttrs>) {
    let mut runners = open_pool(&plan, settings, pool);
    let mut out0 = Vec::new();
    for (idx, r) in runners.iter_mut().enumerate() {
        let out = run_step(r.as_mut(), ins);
        if idx == 0 {
            out0 = out.floats().unwrap().to_vec();
        }
    }
    let attrs = runners[0].step_attrs(attr_step);
    let slots = runners.len();
    let mut times = Vec::with_capacity(iters);
    for i in 0..iters {
        let r = runners[i % slots].as_mut();
        let t0 = Instant::now();
        let _ = run_step(r, ins);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    (out0, times[iters / 2], times[0], attrs)
}

fn weight_pool(
    form: &'static dyn Load,
    bits: usize,
    n: usize,
    k: usize,
    seed: u64,
) -> (Vec<[Weight; 3]>, usize) {
    let w_bytes = n * k * bits / 16;
    let slots = POOL_BYTES.div_ceil(w_bytes).max(2);
    let mut rng = Noise(seed | 1);
    let su = rng.tensor(vec![k]);
    let sv = rng.tensor(vec![n]);
    let pool = (0..slots)
        .map(|i| {
            let raw = packed(
                k,
                n,
                INPUT_SIDE,
                &fill_bytes(w_bytes, seed ^ ((i as u64) << 16)),
            );
            [
                Weight::Packed(form, raw),
                Weight::Floats(su.clone()),
                Weight::Floats(sv.clone()),
            ]
        })
        .collect();
    (pool, w_bytes)
}

fn run_bench(
    settings: &Settings,
    base: &Device,
    (form_name, bits, k_tag): (&str, usize, &str),
    [m, n, k]: [usize; 3],
    arms: &[(&str, String, Option<&str>)],
) {
    let form = named(form_name).unwrap();
    let seed = 0x5300 ^ ((n as u64) << 8) ^ ((m as u64) << 4) ^ (bits as u64);
    let (pool, w_bytes) = weight_pool(form, bits, n, k, seed);
    let slots = pool.len();
    let iters = (slots * 2).max(20);
    let g = make_graph(m, n, k, TurnPost::Signs);
    let mut rng = Noise(seed ^ 1);
    let ins = [rng.tensor(vec![m, k])];
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    println!(
        "\n--- {k_tag} {m}x{n}x{k} w={:.2} MB x {slots} slots = {:.1} MB ---",
        w_bytes as f64 / 1e6,
        (w_bytes * slots) as f64 / 1e6
    );
    let mut base_ref: Option<(Vec<f32>, f64)> = None;
    for (tag, spec, want_mm) in arms {
        let plan = dense_plan(&g, m, base, form, std::slice::from_ref(spec), false);
        let ents = rule_entries(&plan);
        let mm_entry = want_mm.unwrap_or(ents[1]);
        let (step_idx, smem) = step_smem(&plan, mm_entry);
        let (out, med, min, attrs) = time_pool(plan, settings, &pool, &ins, iters, step_idx);
        let (ratio, parity) = match base_ref.as_ref() {
            Some((ref_f, ms0)) => {
                let (mad, cos) = diff_cos(&out, ref_f);
                assert!(
                    cos > 0.9999,
                    "{k_tag} {m}x{n}x{k} {tag}: mad={mad:.3e} cos={cos:.6}"
                );
                (ms0 / med, format!("cos={cos:.6}"))
            }
            None => {
                base_ref = Some((out, med));
                (1.0, String::from("base"))
            }
        };
        let occ = attrs.map_or(String::new(), |a| {
            format!(" regs={} ctas={}", a.regs, a.ctas_per_sm)
        });
        println!(
            "  {tag:<12} smem={smem:5}B{occ} med={med:6.3}ms min={min:6.3}ms {:6.1} GB/s {:5.1} TF/s vs_base={ratio:.3}x {parity} [{}]",
            (w_bytes as f64) / (med * 1e6),
            flops / (med * 1e9),
            ents.join("+")
        );
    }
}

fn bench_deq(settings: &Settings, base: &Device) {
    println!(
        "\n=== Cold-DRAM prefill benchmark: dequant-once vs tm_densetx128 (pool >= 260 MB) ==="
    );
    let shapes = [[2048usize, 2304, 5120], [2048, 5120, 2304]];
    for (form_name, bits, k_tag, base_entry) in [
        (K4_FORM, 8usize, "k4", "tm_densetx128_pmul1xf16_k4"),
        (K3_FORM, 6usize, "k3", "tm_densetx128_pmul1xf16_k3"),
    ] {
        let arms = [
            (
                "baseline",
                format!("{RULE}:tx_deq_min_rows=0"),
                Some(base_entry),
            ),
            (
                "deq128",
                format!("{RULE}:tx_deq_min_rows=512"),
                Some("tm_densetx_deq128"),
            ),
        ];
        for shape in shapes {
            run_bench(settings, base, (form_name, bits, k_tag), shape, &arms);
        }
    }
}

fn check_lowm_parity(settings: &Settings, base: &Device) {
    println!("=== CPU parity: dense k4 low-M NAX (tm_densetx16, M=1..8) ===");
    let (n, k) = (256usize, 512usize);
    let mut rng = Noise(0x5210_0001);
    let su = rng.tensor(vec![k]);
    let sv = rng.tensor(vec![n]);
    let form = named(K4_FORM).unwrap();
    let raw = packed(k, n, INPUT_SIDE, &fill_bytes(n * k * 8 / 16, 0x5210_0002));
    let w_cpu = Tensor::f32(vec![n, k], form.unpack_all(&raw));
    let cpu_w = [w_cpu, su.clone(), sv.clone()];
    let gpu_w = [
        Weight::Packed(form, raw),
        Weight::Floats(su),
        Weight::Floats(sv),
    ];
    for (p_tag, post) in [
        ("signs", TurnPost::Signs),
        ("bare", TurnPost::Bare),
        ("plain", TurnPost::Plain),
    ] {
        let g = make_graph(16, n, k, post);
        for m in [1usize, 3, 4, 5, 7, 8] {
            let x = [rng.tensor(vec![m, k])];
            let want = run(&g, &cpu_w, 0, &x).unwrap().remove(0);
            let want_f = want.floats().unwrap();
            for (ks_tag, goal) in [("ks1", 1usize), ("ks2+", 320usize)] {
                let specs = vec![
                    format!("{RULE}:tx_min_rows=1"),
                    format!("{RULE}:tx_split_goal={goal}"),
                ];
                let plan = dense_plan(&g, m, base, form, &specs, true);
                let ents = rule_entries(&plan);
                assert!(
                    ents.contains(&"tm_densetx16_pmul1xf16_k4"),
                    "m={m} {ks_tag}: {ents:?}"
                );
                let got = run_on(plan, settings, &gpu_w, &x);
                let got_f = got.floats().unwrap();
                let tag = format!("lowm k4 {p_tag:<5} M={m} tx16 {ks_tag}");
                assert_cos(got_f, want_f, 0.9999, &tag);
                check_norm(got_f, want_f, &tag);
            }
        }
    }
    println!("  PASS tm_densetx16_pmul1xf16_k4 x M=1,3,4,5,7,8 x signs,bare,plain x ks1,ks2+");
}

fn time_pool_clocked(
    plan: Plan,
    settings: &Settings,
    pool: &[[Weight; 3]],
    ins: &[Tensor],
    iters: usize,
    attr_step: usize,
) -> (Vec<f32>, f64, f64, Vec<f64>, Option<KernelAttrs>) {
    let n_steps = plan.steps.len();
    let out_slot = plan.outputs[0].slot;
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let mut runners = open_pool(&plan, settings, pool);
    for r in &mut runners {
        r.feed(&views).unwrap();
    }
    let mut out0 = Vec::new();
    for (idx, r) in runners.iter_mut().enumerate() {
        r.submit(0..n_steps).unwrap();
        if idx == 0 {
            out0 = r.read(out_slot).unwrap().floats().unwrap().to_vec();
        }
    }
    let attrs = runners[0].step_attrs(attr_step);
    let slots = runners.len();
    // Lock GPU boost clocks AFTER CPU weight loading finishes.
    let pre = Instant::now();
    let mut pi = 0usize;
    while pre.elapsed() < Duration::from_millis(100) {
        runners[pi % slots].submit(0..n_steps).unwrap();
        pi += 1;
    }
    let mut times = Vec::with_capacity(iters);
    for i in 0..iters {
        let r = runners[i % slots].as_mut();
        let t0 = Instant::now();
        let gpu_s = r.clocked(0..n_steps).unwrap();
        times.push(gpu_s.unwrap_or_else(|| t0.elapsed().as_secs_f64()) * 1e3);
    }
    times.sort_by(f64::total_cmp);
    // Cold-DRAM per-step breakdown over slots (median of 7).
    let mut step_meds = Vec::with_capacity(n_steps);
    for s in 0..n_steps {
        let mut st = Vec::with_capacity(7);
        for i in 0..7 {
            let r = runners[i % slots].as_mut();
            let t0 = Instant::now();
            let gs = r.clocked(s..s + 1).unwrap();
            st.push(gs.unwrap_or_else(|| t0.elapsed().as_secs_f64()) * 1e3);
        }
        st.sort_by(f64::total_cmp);
        step_meds.push(st[3]);
    }
    (out0, times[iters / 2], times[0], step_meds, attrs)
}

fn bench_lowm(settings: &Settings, base: &Device) {
    println!("\n=== DVFS-locked GPU-clocked cold-DRAM dense low-M crossover (pool >= 260 MB) ===");
    let shapes = [
        (
            K4_FORM,
            8usize,
            "k4",
            5120usize,
            1536usize,
            &[3usize, 4, 5, 6, 7, 8][..],
        ),
        (K4_FORM, 8, "k4", 5120, 5120, &[3, 4, 5, 6, 7, 8]),
        (K4_FORM, 8, "k4", 5120, 10240, &[3, 4, 5, 6, 7, 8]),
        (K4_FORM, 8, "k4", 2304, 5120, &[4, 5, 8]),
        (K4_FORM, 8, "k4", 5120, 2304, &[4, 5, 8]),
        ("trellis_k6_mul1_f16", 12, "k6", 7168, 5632, &[3, 4, 5, 8]),
    ];
    for (form_name, bits, k_tag, k, n, ms) in shapes {
        let form = named(form_name).unwrap();
        let seed = 0x5400 ^ ((n as u64) << 8) ^ ((k as u64) << 2) ^ (bits as u64);
        let (pool, w_bytes) = weight_pool(form, bits, n, k, seed);
        let slots = pool.len();
        let iters = (slots * 2).max(20);
        for &m in ms {
            let g = make_graph(m, n, k, TurnPost::Signs);
            let mut rng = Noise(seed ^ (m as u64) ^ 1);
            let ins = [rng.tensor(vec![m, k])];
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            println!(
                "\n--- {k_tag} {m}x{n}x{k} w={:.2} MB x {slots} slots ---",
                w_bytes as f64 / 1e6
            );
            let arms: Vec<(&str, Vec<String>, bool)> = vec![
                ("old_scalar", vec![format!("{RULE}:tx_min_rows=9")], false),
                ("new_default", vec![], false),
                ("force_tx16", vec![format!("{RULE}:tx_min_rows=1")], true),
            ];
            let mut base_ref: Option<(Vec<f32>, f64)> = None;
            for (tag, specs, force_tx) in &arms {
                let plan = dense_plan(&g, m, base, form, specs, *force_tx);
                let ents = rule_entries(&plan);
                let mm_entry = ents
                    .iter()
                    .copied()
                    .find(|e| *e != "tm_turn_in_pf" && *e != "tm_turn_in_swiz" && *e != "tm_reduce")
                    .unwrap_or(ents[0]);
                let (step_idx, smem) = step_smem(&plan, mm_entry);
                let (out, med, min, step_meds, attrs) =
                    time_pool_clocked(plan, settings, &pool, &ins, iters, step_idx);
                let (ratio, parity) = match base_ref.as_ref() {
                    Some((ref_f, ms0)) => {
                        let (mad, cos) = diff_cos(&out, ref_f);
                        assert!(
                            cos > 0.9999,
                            "{k_tag} {m}x{n}x{k} {tag}: mad={mad:.3e} cos={cos:.6}"
                        );
                        (ms0 / med, format!("cos={cos:.6}"))
                    }
                    None => {
                        base_ref = Some((out, med));
                        (1.0, String::from("base"))
                    }
                };
                let occ = attrs.map_or(String::new(), |a| {
                    format!(" r={} c={}", a.regs, a.ctas_per_sm)
                });
                let parts: Vec<String> = ents
                    .iter()
                    .zip(&step_meds)
                    .map(|(e, t)| format!("{e}={:.1}us", t * 1e3))
                    .collect();
                println!(
                    "  {tag:<12} smem={smem:5}B{occ} med={:5.1}us min={:5.1}us {:6.1} GB/s {:5.2} TF/s vs_base={ratio:.3}x {parity} [{}]",
                    med * 1e3,
                    min * 1e3,
                    (w_bytes as f64) / (med * 1e6),
                    flops / (med * 1e9),
                    parts.join("+")
                );
            }
        }
    }
}

fn main() {
    let settings = gpu_runs(Backend::Metal).expect("Metal GPU required for densetx_kbench");
    let base = Device::guess(&settings);
    assert!(
        base.platform.limits.tensor_ops,
        "Metal 4 tensor ops required on {}",
        base.platform.arch
    );
    if std::env::args().any(|a| a == "--lowm") {
        check_lowm_parity(&settings, &base);
        bench_lowm(&settings, &base);
        return;
    }
    check_deq(&settings, &base);
    bench_deq(&settings, &base);
}
