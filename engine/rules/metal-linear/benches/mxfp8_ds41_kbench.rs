//! Metal 4 NAX microbenchmark for dense and stacked MXFP8 projections.

use std::time::Instant;
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::{gpu_runs, grid, tuned};
use tessera_run_device::open;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{Stacked, dense, stacked};

const DEFAULT_MS: &[usize] = &[3, 6, 8, 20, 24, 32, 40, 48, 56];

fn stacked_mx_graph(batches: u64, n: u64, k: u64, rows_first: bool) -> Graph {
    stacked(&Stacked {
        batches,
        block_rows: n,
        width: k,
        start: 0,
        len: n,
        extra_k: 0,
        turned: false,
        rows_first,
        out_rows_first: rows_first,
        max_rows: 128,
    })
}

/// Packed MXFP8 bytes with E8M0 scales and E4M3 codes.
fn pack_mxfp8(form: &'static dyn Load, elems: usize, seed: u64) -> Weight {
    let nblk = elems / 32;
    let mut bytes = vec![0u8; nblk * 33];
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for blk in bytes.as_chunks_mut::<33>().0 {
        blk[0] = 0x7A;
        for b in &mut blk[1..] {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut v = (s >> 56) as u8;
            if (v & 0x7F) == 0x7F {
                v ^= 1;
            }
            *b = v;
        }
    }
    Weight::Packed(form, bytes)
}

fn plan_signature(plan: &Plan) -> (String, String) {
    let entries = plan
        .steps
        .iter()
        .map(|s| s.kernel.source().entry().to_string())
        .collect::<Vec<_>>()
        .join("+");
    let idx = usize::from(
        plan.steps
            .first()
            .is_some_and(|s| s.kernel.source().entry().contains("cast_bf16")),
    );
    let grd = plan
        .steps
        .get(idx)
        .map(|s| {
            let (a, d, th) = grid(s);
            format!("{a}x{d}@{th}")
        })
        .unwrap_or_else(|| "-".into());
    (entries, grd)
}

/// Runs warmup and timed iterations, returning `(med_us, min_us, gbs)`.
fn run_timed(
    plan: Plan,
    settings: &Settings,
    weight: &Weight,
    input: &Tensor,
    w_bytes: f64,
    warmup: usize,
    iters: usize,
) -> (f64, f64, f64) {
    let range = 0..plan.steps.len();
    let mut runner = open(plan, settings).expect("open metal runner");
    runner.load_weight(0, weight).expect("load weight");
    runner.feed(&[input.view()]).expect("feed input");
    for _ in 0..warmup {
        runner.submit(range.clone()).expect("warmup submit");
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let sec = runner
            .clocked(range.clone())
            .expect("clocked submit")
            .unwrap_or_else(|| start.elapsed().as_secs_f64());
        samples.push(sec * 1e6);
    }
    samples.sort_by(f64::total_cmp);
    let med = samples[samples.len() / 2];
    (med, samples[0], w_bytes / (med * 1e3))
}

fn bench_dense(settings: &Settings, ms: &[usize], warmup: usize, iters: usize) {
    let form = named("mxfp8").expect("mxfp8 form");
    let base = Device::guess(settings)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let mut rng = Noise(0xD541_0001);

    // Dense MXFP8 MLA and Engram projection shapes.
    let shapes: &[(&str, usize, usize)] = &[
        ("wq_a", 1536, 5120),
        ("wq_b", 12288, 1536),
        ("wkv", 576, 5120),
        ("wo", 5120, 8192),
        ("engram_kv", 5120, 6144),
        ("engram_w1", 1280, 5120),
    ];

    println!("\n=== Dense MXFP8 Projections ===");
    println!(
        "{:<10} {:>3} {:<12} {:>8} {:>8} {:>8} {:>6} {:<12} entries",
        "op", "M", "mode", "med_us", "min_us", "eff_GB/s", "vs_b", "grid"
    );

    for (si, &(label, n, k)) in shapes.iter().enumerate() {
        let g = dense(128, k as u64, n as u64, 0);
        let w = pack_mxfp8(form, n * k, 101 + si as u64);
        let w_bytes = (n * (k / 32) * 33) as f64;
        for &m in ms {
            let x = Tensor::f32(vec![m, k], (0..m * k).map(|_| rng.draw() * 0.25).collect());
            let modes: Vec<(&str, Device)> = if m < 8 {
                vec![
                    ("bm_def", base.clone()),
                    (
                        "nax_p3",
                        tuned(
                            &base.clone().favoring("mm_metal"),
                            &["mm_metal:tx_mx8_min_rows=3", "mm_metal:tx_mx8_pipe=3"],
                        ),
                    ),
                ]
            } else {
                let mut v = vec![
                    ("pipe2_base", tuned(&base, &["mm_metal:tx_mx8_pipe=2"])),
                    ("pipe3_b64", tuned(&base, &["mm_metal:tx_mx8_pipe=3"])),
                    ("pipe4_sg", tuned(&base, &["mm_metal:tx_mx8_pipe=4"])),
                ];
                if n >= 8192 && k <= 2048 {
                    v.push((
                        "pipe3_cap24",
                        tuned(
                            &base,
                            &["mm_metal:tx_mx8_pipe=3", "mm_metal:tx_split_cap=24"],
                        ),
                    ));
                }
                v
            };

            let mut base_med: Option<f64> = None;
            let mut p3_sig: Option<(String, String)> = None;
            for (mode, dev) in modes {
                let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower dense");
                let sig = plan_signature(&plan);
                if mode == "pipe3_cap24" && p3_sig.as_ref() == Some(&sig) {
                    continue;
                }
                if mode == "pipe3_b64" {
                    p3_sig = Some(sig.clone());
                }
                let (med, min, gbs) = run_timed(plan, settings, &w, &x, w_bytes, warmup, iters);
                let ratio = *base_med.get_or_insert(med) / med;
                println!(
                    "{:<10} {:>3} {:<12} {:>8.1} {:>8.1} {:>8.1} {:>5.2}x {:<12} {}",
                    label, m, mode, med, min, gbs, ratio, sig.1, sig.0
                );
            }
        }
    }
}

fn bench_stacked(settings: &Settings, ms: &[usize], warmup: usize, iters: usize) {
    let form = named("mxfp8").expect("mxfp8 form");
    let base = Device::guess(settings)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let mut rng = Noise(0xD541_0002);

    // Stacked MXFP8 MLA and wide reference shapes.
    let shapes: &[(&str, usize, usize, usize, bool)] = &[
        ("wk_b_rf1", 64, 128, 512, true),
        ("wv_b_rf0", 64, 128, 512, false),
        ("st_wide", 8, 1024, 4096, true),
    ];

    println!("\n=== Stacked MXFP8 Projections ===");
    println!(
        "{:<10} {:>3} {:<12} {:>8} {:>8} {:>8} {:>6} {:<12} entries",
        "op", "M", "mode", "med_us", "min_us", "eff_GB/s", "vs_b", "grid"
    );

    for (si, &(label, b, n, k, rows_first)) in shapes.iter().enumerate() {
        let g = stacked_mx_graph(b as u64, n as u64, k as u64, rows_first);
        let w = pack_mxfp8(form, b * n * k, 211 + si as u64);
        let w_bytes = (b * n * (k / 32) * 33) as f64;
        for &m in ms {
            let x_shape = if rows_first {
                vec![m, b, k]
            } else {
                vec![b, m, k]
            };
            let x = Tensor::f32(x_shape, (0..b * m * k).map(|_| rng.draw() * 0.25).collect());
            let modes: Vec<(&str, Device)> = if m <= 8 {
                vec![
                    (
                        "direct",
                        tuned(&base, &["stacked_metal:mx_direct_max_rows=8"]),
                    ),
                    (
                        "pipe2_nax",
                        tuned(
                            &base,
                            &[
                                "stacked_metal:mx_direct_max_rows=2",
                                "stacked_metal:mx_tx_pipe=2",
                            ],
                        ),
                    ),
                    (
                        "pipe3_b64",
                        tuned(
                            &base,
                            &[
                                "stacked_metal:mx_direct_max_rows=2",
                                "stacked_metal:mx_tx_pipe=3",
                            ],
                        ),
                    ),
                ]
            } else {
                vec![
                    ("pipe2_base", tuned(&base, &["stacked_metal:mx_tx_pipe=2"])),
                    ("pipe3_b64", tuned(&base, &["stacked_metal:mx_tx_pipe=3"])),
                ]
            };

            let mut base_med: Option<f64> = None;
            for (mode, dev) in modes {
                let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower stacked");
                let sig = plan_signature(&plan);
                let (med, min, gbs) = run_timed(plan, settings, &w, &x, w_bytes, warmup, iters);
                let ratio = *base_med.get_or_insert(med) / med;
                println!(
                    "{:<10} {:>3} {:<12} {:>8.1} {:>8.1} {:>8.1} {:>5.2}x {:<12} {}",
                    label, m, mode, med, min, gbs, ratio, sig.1, sig.0
                );
            }
        }
    }
}

fn main() {
    let mut warmup = 5usize;
    let mut iters = 25usize;
    let mut only: Option<String> = None;
    let mut ms: Vec<usize> = DEFAULT_MS.to_vec();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--warmup" => {
                if let Some(v) = args.next() {
                    warmup = v.parse().unwrap_or(warmup);
                }
            }
            "--iters" => {
                if let Some(v) = args.next() {
                    iters = v.parse().unwrap_or(iters);
                }
            }
            "--only" => only = args.next(),
            "--m" => {
                if let Some(v) = args.next() {
                    let parsed: Vec<usize> =
                        v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                    if !parsed.is_empty() {
                        ms = parsed;
                    }
                }
            }
            _ => {}
        }
    }
    let Some(settings) = gpu_runs(Backend::Metal) else {
        eprintln!("mxfp8_ds41_kbench: no live Metal device available");
        return;
    };
    let dev = Device::guess(&settings);
    println!(
        "Device: {} ({}, {} cores, {:.0} GB/s)",
        dev.platform.name,
        dev.platform.arch,
        dev.platform.units,
        dev.platform.bandwidth / 1e9
    );
    if only.as_deref() != Some("stacked") {
        bench_dense(&settings, &ms, warmup, iters);
    }
    if only.as_deref() != Some("dense") {
        bench_stacked(&settings, &ms, warmup, iters);
    }
}
