//! Metal 4 NAX microbenchmark for MXFP4 MoE and `int4_g32` projections.

use std::time::Instant;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK, Vocab};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::{gpu_runs, logits, tuned};
use tessera_run_device::open;
use tessera_testkit::Noise;
use tessera_trace::{Linear, Linears, Model, Weights};

#[derive(Weights)]
struct SingleBank {
    #[shape(Experts, Hidden, Ffn)]
    w: Linears,
}

#[derive(Weights)]
struct PairBank {
    #[shape(Experts, Hidden, Ffn)]
    gate: Linears,
    #[shape(Experts, Hidden, Ffn)]
    up: Linears,
}

fn moe_down_graph(experts: u64, k: u64, n: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 512),
        Dim::fixed(Experts, experts),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ]);
    let bank: SingleBank = tessera_trace::declare(&m);
    let [x, ids] = m.entry(
        EntryKind::Forward,
        [
            logits(TensorType::new([Rows, Hidden], DType::F32)),
            logits(TensorType::new([Rows], DType::U32)),
        ],
    );
    let out = x.matmul_rows(&m.pick(&bank.w, &ids));
    m.finish([(Role::Logits, &out)])
}

fn moe_gu_graph(experts: u64, k: u64, n: u64, top_k: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Experts, experts),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
        Dim::fixed(TopK, top_k),
    ]);
    let bank: PairBank = tessera_trace::declare(&m);
    let [x, ids] = m.entry(
        EntryKind::Forward,
        [
            logits(TensorType::new([Rows, Hidden], DType::F32)),
            logits(TensorType::new([Rows, TopK], DType::U32)),
        ],
    );
    let g = x.matmul_rows(&m.pick(&bank.gate, &ids));
    let u = x.matmul_rows(&m.pick(&bank.up, &ids));
    let out = g.min(10.0).act(Act::Silu).mul(&u.min(10.0).max(-10.0));
    m.finish([(Role::Logits, &out)])
}

fn dense_graph(k: u64, n: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Hidden, k),
        Dim::fixed(Vocab, n),
    ]);
    let port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let x = m.entry(EntryKind::Step, [port])[0].clone();
    let mut path = vec![PathSeg::Field("w".into())];
    let w = Linear::declare(&m, &mut path, &[Hidden.into(), Vocab.into()]);
    let out = x.matmul(&w);
    m.finish([(Role::Logits, &out)])
}

/// Packed MXFP4 bytes with valid E8M0 scale and nibbles.
fn pack_mxfp4(form: &'static dyn Load, elems: usize, seed: u64) -> Weight {
    let nblk = elems / 32;
    let mut bytes = vec![0u8; nblk * 17];
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for blk in bytes.as_chunks_mut::<17>().0 {
        blk[0] = 0x7C;
        for b in &mut blk[1..] {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
    }
    Weight::Packed(form, bytes)
}

/// Packed `int4_g32` bytes with valid FP16 scale and nibbles.
fn pack_int4(form: &'static dyn Load, elems: usize, seed: u64) -> Weight {
    let nblk = elems / 32;
    let mut bytes = vec![0u8; nblk * 18];
    let mut s = seed.wrapping_add(0x517C_C1B7_2722_0A95);
    for blk in bytes.as_chunks_mut::<18>().0 {
        blk[0] = 0x00;
        blk[1] = 0x2C;
        for b in &mut blk[2..] {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
    }
    Weight::Packed(form, bytes)
}

/// Generates distinct `top_k` expert IDs per token.
fn make_ids(tokens: usize, top_k: usize, experts: usize, zipf: bool) -> (Vec<u32>, usize) {
    let mut cdf = Vec::with_capacity(experts);
    let mut sum = 0.0f64;
    for e in 0..experts {
        let w = if zipf {
            1.0 / ((e + 1) as f64).powf(1.1)
        } else {
            1.0
        };
        sum += w;
        cdf.push(sum);
    }
    let mut state = if zipf { 0xCAFE_BABEu64 } else { 0x1234_5678u64 };
    let mut next_u = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut ids = Vec::with_capacity(tokens * top_k);
    let mut seen = vec![false; experts];
    for _ in 0..tokens {
        let mut chosen = Vec::with_capacity(top_k);
        while chosen.len() < top_k {
            let target = next_u() * sum;
            let pick = cdf.partition_point(|&v| v < target).min(experts - 1) as u32;
            if !chosen.contains(&pick) {
                chosen.push(pick);
            }
        }
        for e in chosen {
            seen[e as usize] = true;
            ids.push(e);
        }
    }
    let unique = seen.into_iter().filter(|&v| v).count();
    (ids, unique)
}

fn step_entries(plan: &Plan) -> String {
    plan.steps
        .iter()
        .map(|s| s.kernel.source().entry().to_string())
        .collect::<Vec<_>>()
        .join("+")
}

/// Times a lowered plan, returning `(median_us, min_us)`.
fn time_plan(
    plan: Plan,
    settings: &Settings,
    weights: &[Weight],
    inputs: &[Tensor],
    warmup: usize,
    iters: usize,
) -> (f64, f64) {
    let steps = 0..plan.steps.len();
    let mut runner = open(plan, settings).expect("open metal runner");
    for (idx, w) in weights.iter().enumerate() {
        runner.load_weight(idx as u32, w).expect("load weight");
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    runner.feed(&views).expect("feed inputs");
    for _ in 0..warmup {
        runner.submit(steps.clone()).expect("warmup submit");
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let sec = runner
            .clocked(steps.clone())
            .expect("clocked submit")
            .unwrap_or_else(|| t0.elapsed().as_secs_f64());
        samples.push(sec * 1e6);
    }
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2], samples[0])
}

fn bench_moe(settings: &Settings, warmup: usize, iters: usize) {
    let form = named("mxfp4").expect("mxfp4 form");
    let base = Device::guess(settings)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let (experts, h, f, top_k) = (128usize, 5120usize, 2304usize, 3usize);
    let wg = pack_mxfp4(form, experts * f * h, 11);
    let wu = pack_mxfp4(form, experts * f * h, 23);
    let wd = pack_mxfp4(form, experts * h * f, 37);
    let g_gu = moe_gu_graph(experts as u64, h as u64, f as u64, top_k as u64);
    let g_dn = moe_down_graph(experts as u64, f as u64, h as u64);
    let mut rng = Noise(17);

    println!("\n=== MXFP4 MoE (E=128, H=5120, F=2304, top_k=3) ===");
    println!(
        "{:<10} {:<7} {:<5} {:<4} {:<10} {:>9} {:>9} {:>8}  entries",
        "op", "dist", "slots", "uniq", "mode", "med_us", "min_us", "eff_GB/s"
    );
    let gu_weights = [wg, wu];
    let dn_weights = [wd];
    for &(dist, zipf) in &[("uniform", false), ("zipf", true)] {
        for &tokens in &[5usize, 20, 40] {
            let slots = tokens * top_k;
            let (ids, uniq) = make_ids(tokens, top_k, experts, zipf);
            let id_gu = Tensor::u32(vec![tokens, top_k], ids.clone());
            let id_dn = Tensor::u32(vec![slots], ids);
            let x_gu = Tensor::f32(
                vec![tokens, h],
                (0..tokens * h).map(|_| rng.draw() * 0.25).collect(),
            );
            let ins_gu = [x_gu, id_gu];
            let gu_bytes = (2 * uniq * f * h * 17 / 32) as f64;
            for &(mode, knobs) in &[
                (
                    "unfused",
                    &["moe_metal:pf_min_rows=4096", "moe_metal:gu_fuse=0"][..],
                ),
                ("grouped", &["moe_metal:gu_fuse=0"]),
                ("fused_gu", &["moe_metal:gu_fuse=1"]),
            ] {
                let plan =
                    lower(&g_gu, 0, &[(Rows, tokens as u64)], &tuned(&base, knobs)).expect("lower");
                let ent = step_entries(&plan);
                let (med, min) = time_plan(plan, settings, &gu_weights, &ins_gu, warmup, iters);
                let gbs = gu_bytes / (med * 1e3);
                println!(
                    "{:<10} {:<7} {:<5} {:<4} {:<10} {:>9.1} {:>9.1} {:>8.1}  {}",
                    "gate+up", dist, slots, uniq, mode, med, min, gbs, ent
                );
            }
            let x_dn = Tensor::f32(
                vec![slots, f],
                (0..slots * f).map(|_| rng.draw() * 0.25).collect(),
            );
            let ins_dn = [x_dn, id_dn];
            let dn_bytes = (uniq * h * f * 17 / 32) as f64;
            for &(mode, knobs) in &[
                ("unfused", &["moe_metal:pf_min_rows=4096"][..]),
                ("grouped", &[]),
            ] {
                let plan =
                    lower(&g_dn, 0, &[(Rows, slots as u64)], &tuned(&base, knobs)).expect("lower");
                let ent = step_entries(&plan);
                let (med, min) = time_plan(plan, settings, &dn_weights, &ins_dn, warmup, iters);
                let gbs = dn_bytes / (med * 1e3);
                println!(
                    "{:<10} {:<7} {:<5} {:<4} {:<10} {:>9.1} {:>9.1} {:>8.1}  {}",
                    "down", dist, slots, uniq, mode, med, min, gbs, ent
                );
            }
        }
    }
}

fn bench_int4(settings: &Settings, warmup: usize, iters: usize) {
    let form = named("int4_g32").expect("int4_g32 form");
    let base = Device::guess(settings)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let mut rng = Noise(53);

    println!("\n=== int4_g32 Projections (N=129280) ===");
    println!(
        "{:<10} {:<4} {:<10} {:>9} {:>9} {:>8}  entries",
        "op", "M", "mode", "med_us", "min_us", "eff_GB/s"
    );
    let suites: &[(&str, usize, usize, &[usize])] = &[
        ("head", 129_280, 5120, &[5, 15, 20, 35, 40]),
        ("markov_w2", 129_280, 256, &[4, 8]),
    ];
    for &(label, n, k, ms) in suites {
        let g = dense_graph(k as u64, n as u64);
        let w = [pack_int4(form, n * k, (k as u64) + 7)];
        let w_bytes = (n * (k / 32) * 18) as f64;
        for &m in ms {
            let x = [Tensor::f32(
                vec![m, k],
                (0..m * k).map(|_| rng.draw() * 0.25).collect(),
            )];
            for &(mode, knobs) in &[
                ("baseline", &["mm_metal:int4_nax=0"][..]),
                ("fast_nax", &["mm_metal:int4_nax=1"]),
            ] {
                let plan = lower(&g, 0, &[(Rows, m as u64)], &tuned(&base, knobs)).expect("lower");
                let ent = step_entries(&plan);
                let (med, min) = time_plan(plan, settings, &w, &x, warmup, iters);
                let gbs = w_bytes / (med * 1e3);
                println!(
                    "{:<10} {:<4} {:<10} {:>9.1} {:>9.1} {:>8.1}  {}",
                    label, m, mode, med, min, gbs, ent
                );
            }
        }
    }
}

fn main() {
    let mut warmup = 5usize;
    let mut iters = 25usize;
    let mut only: Option<String> = None;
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
            _ => {}
        }
    }
    let Some(settings) = gpu_runs(Backend::Metal) else {
        eprintln!("drafter_nax_kbench: no live Metal device available");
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
    if only.as_deref() != Some("int4") {
        bench_moe(&settings, warmup, iters);
    }
    if only.as_deref() != Some("moe") {
        bench_int4(&settings, warmup, iters);
    }
}
