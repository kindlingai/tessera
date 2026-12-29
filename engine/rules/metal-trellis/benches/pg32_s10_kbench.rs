//! Cold-DRAM kbench and CPU parity for compact grouped decode.

mod common;

use common::{
    RULE, entries, fast_codes, fast_tensor, graph_for, parity_case, routing_ids, run_arm,
    unique_experts,
};
use std::time::{Duration, Instant};
use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::trellis::{MoeSpec, moe_graph, moe_pins};
use tessera_rule_cases::testing::{assert_cos, diff_cos, gpu_runs, run_on, tuned};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_testkit::graphs::PickPost;

const K3_FORM: &str = "trellis_k3_pmul1x_f16";
const K4_FORM: &str = "trellis_k4_pmul1x_f16";

/// Variants: `(tag, bm, s10, hf, tx, sk, smem)`.
const VARIANTS: &[(&str, usize, u8, u8, &str, &str, usize)] = &[
    (
        "pg16_s10",
        16,
        1,
        0,
        "tm_pg16tx10_k3_t",
        "tm_pg16sk10_k3_t",
        9216,
    ),
    (
        "pg16_s10+hf",
        16,
        1,
        1,
        "tm_pg16tx10_k3_t",
        "tm_pg16sk10_k3_t",
        9216,
    ),
    (
        "pg32_s10+hf",
        32,
        1,
        1,
        "tm_pg32tx10_k3_t",
        "tm_pg32sk10_k3_t",
        10240,
    ),
    (
        "pg32_db+hf",
        32,
        4,
        1,
        "tm_pg32tx_db_k3_t",
        "tm_pg32sk_db_k3_t",
        20480,
    ),
    (
        "pg32_sg+hf",
        32,
        5,
        1,
        "tm_pg32txsg_s16_k3_t",
        "tm_pg32sksg_s16_k3_t",
        16384,
    ),
    (
        "pg8_s10",
        8,
        1,
        0,
        "tm_pg8tx10_k3_t",
        "tm_pg8sk10_k3_t",
        8704,
    ),
    (
        "pg8_s10+hf",
        8,
        1,
        1,
        "tm_pg8tx10_k3_t",
        "tm_pg8sk10_k3_t",
        8704,
    ),
    (
        "pg8_s10_m2p4",
        8,
        3,
        0,
        "tm_pg8tx10_m2p4_k3_t",
        "tm_pg8sk10_m2p4_k3_t",
        8704,
    ),
    (
        "pg0",
        0,
        0,
        0,
        "tm_pickgrp8_pmul1xf16_k3_t",
        "tm_pg8sk_k3_t",
        2080,
    ),
];

fn pg_plan(
    g: &tessera_trace::Graph,
    rows: usize,
    base: &Device,
    (bm, s10, ks, hf, lpt, ws32, swiz4, ind): (usize, u8, usize, u8, u8, u8, u8, Option<u8>),
    (want_entry, want_smem): (&str, usize),
) -> (Plan, usize, usize) {
    let mut specs = vec![
        format!("{RULE}:pf_min_rows=2048"),
        format!("{RULE}:grp_bm8=1"),
        format!("{RULE}:pg_tx_bm={bm}"),
        format!("{RULE}:pg_tx_s10={s10}"),
        format!("{RULE}:group_heavy_first={hf}"),
        format!("{RULE}:pg_lpt={lpt}"),
        format!("{RULE}:pg_ws32={ws32}"),
        format!("{RULE}:pg_swiz4={swiz4}"),
        format!("{RULE}:grp_splits={ks}"),
        format!("{RULE}:grp_split_min_k=256"),
        format!("{RULE}:grp_split_max_n=8192"),
    ];
    if let Some(v) = ind {
        specs.push(format!("{RULE}:indirect_dispatch={v}"));
    }
    let dev = tuned(base, &specs);
    let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    let ents = entries(&plan);
    let use_ind = ind.map_or(base.platform.arch == "applegpu_g17d", |v| v != 0);
    let want_grp = match (use_ind, hf != 0, lpt) {
        (true, true, 3..) => "tm_pick_group_ilpts",
        (true, true, 2) => "tm_pick_group_ilpt4",
        (true, true, 1) => "tm_pick_group_ilpt",
        (true, true, 0) => "tm_pick_group_ihf",
        (true, false, _) => "tm_pick_group_ind",
        (false, true, 3..) => "tm_pick_group_lpts",
        (false, true, 2) => "tm_pick_group_lpt4",
        (false, true, 1) => "tm_pick_group_lpt",
        (false, true, 0) => "tm_pick_group_hf",
        (false, false, _) => "tm_pick_group",
    };
    assert_eq!(ents[0], want_grp, "unexpected group entry: {ents:?}");
    let mm_pos = if s10 == 5 {
        assert_eq!(ents[1], "tm_pick_turn_pg", "missing turn_pg: {ents:?}");
        2
    } else {
        1
    };
    assert_eq!(
        ents[mm_pos], want_entry,
        "unexpected lowered entry: {ents:?}"
    );
    let (step_idx, step) = plan
        .steps
        .iter()
        .enumerate()
        .filter(|(_, s)| s.rule == RULE)
        .nth(mm_pos)
        .unwrap();
    let smem = step.kernel.needs().group_bytes;
    assert_eq!(smem, want_smem, "{want_entry} smem mismatch");
    (plan, step_idx, smem)
}

/// Parity case: `(bm, s10, hf, ind, suffix, smem)`.
type ParityMode = (usize, u8, u8, Option<u8>, &'static str, usize);

fn check_parity(settings: &Settings, base: &Device) {
    let mut draws = Noise(0x5100_0001);
    // Skewed counts hitting every scalar, tensor, and multi-tile branch.
    let counts = [1usize, 2, 3, 4, 5, 8, 12, 16, 23, 32, 37];
    let rows: usize = counts.iter().sum();
    let count = counts.len();
    let id_vals: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c))
        .collect();
    let modes: &[ParityMode] = &[
        (8, 1, 0, None, "", 8704),
        (8, 1, 1, None, "", 8704),
        (8, 1, 1, Some(0), "", 8704),
        (8, 2, 0, None, "_m2", 8704),
        (8, 3, 0, None, "_m2p4", 8704),
        (16, 1, 0, None, "", 9216),
        (16, 1, 1, None, "", 9216),
        (32, 1, 0, None, "", 10240),
    ];

    for (form_name, bits, k_tag) in [(K3_FORM, 6usize, "k3"), (K4_FORM, 8usize, "k4")] {
        let form = named(form_name).unwrap();
        let dev_form = base.clone().pinned(Pins::default().pin("codes", form));
        for &(k, n, post) in &[
            (256usize, 256usize, PickPost::Plain),
            (512, 256, PickPost::Gated),
        ] {
            let (g, ins, gpu_weights, want) =
                parity_case(form, bits, [k, n, count], &id_vals, post, &mut draws);
            let want_f = want.floats().unwrap();

            for &(bm, s10, hf, ind, sfx, want_smem) in modes {
                if bits == 8 && s10 >= 3 {
                    continue;
                }
                for ks in [1usize, 2, 4] {
                    let kind = if ks > 1 { "sk" } else { "tx" };
                    let want_entry = format!("tm_pg{bm}{kind}10{sfx}_{k_tag}_t");
                    let (plan, _, smem) = pg_plan(
                        &g,
                        rows,
                        &dev_form,
                        (bm, s10, ks, hf, 1, 1, 0, ind),
                        (&want_entry, want_smem),
                    );
                    let got = run_on(plan, settings, &gpu_weights, &ins);
                    let got_f = got.floats().unwrap();
                    let (mad, cos) = diff_cos(got_f, want_f);
                    let hf_tag = if hf != 0 { "+hf" } else { "" };
                    let tag = format!("{want_entry}{hf_tag} ks={ks} k={k} n={n} post={post:?}");
                    assert_cos(got_f, want_f, 0.9999, &tag);
                    println!(
                        "  parity PASS {tag:<55} smem={smem:5}B max_diff={mad:.3e} cos={cos:.6}"
                    );
                }
            }
        }
    }
}

const BENCH_SHAPES: [(&str, usize, usize, usize); 2] = [
    ("gate_up_5120x2304", 5120, 2304, 6),
    ("down_2304x5120", 2304, 5120, 1),
];

fn k3_weights(
    form: &'static dyn tessera_lower::form::Load,
    count: usize,
    k: usize,
    n: usize,
) -> ([Weight; 4], usize, usize) {
    let expert_bytes = n * k * 6 / 16;
    let w_len = count * expert_bytes;
    let packed_w = packed(
        k,
        n,
        INPUT_SIDE,
        &fast_codes(w_len, 0x5100_0002 ^ (k as u64)),
    );
    let su = fast_tensor(vec![count, k], 0x5100_0003);
    let sv = fast_tensor(vec![count, n], 0x5100_0004);
    let signs = fast_tensor(vec![n], 0x5100_0005);
    let ws = [
        Weight::Packed(form, packed_w),
        Weight::Floats(su),
        Weight::Floats(sv),
        Weight::Floats(signs),
    ];
    (ws, expert_bytes, w_len)
}

const BENCH_EXPERTS: usize = 384;
const BENCH_TOP_K: usize = 6;

struct BenchCase<'a> {
    dev: &'a Device,
    label: &'a str,
    repeat: usize,
    m: usize,
    rows: usize,
    total_rows: usize,
    expert_bytes: usize,
    weights: &'a [Weight; 4],
    graph: &'a tessera_trace::Graph,
    x: &'a Tensor,
}

fn run_k3_shapes(base: &Device, hdr: &str, ms: &[usize], mut body: impl FnMut(&BenchCase<'_>)) {
    let form = named(K3_FORM).unwrap();
    let dev = base.clone().pinned(Pins::default().pin("codes", form));
    for (label, k, n, repeat) in BENCH_SHAPES {
        let (weights, expert_bytes, w_len) = k3_weights(form, BENCH_EXPERTS, k, n);
        println!(
            "\n=== {hdr}{label} (E={BENCH_EXPERTS}, top_k={BENCH_TOP_K}, expert={:.2} MB, total={:.2} GB) ===",
            expert_bytes as f64 / 1e6,
            w_len as f64 / 1e9
        );
        for &m in ms {
            let rows = if repeat == 1 { m * BENCH_TOP_K } else { m };
            let total_rows = rows * repeat;
            let graph = graph_for(k, n, BENCH_EXPERTS, repeat, rows, PickPost::Plain);
            let x = fast_tensor(vec![rows, k], 0x5100_0006 ^ (m as u64));
            body(&BenchCase {
                dev: &dev,
                label,
                repeat,
                m,
                rows,
                total_rows,
                expert_bytes,
                weights: &weights,
                graph: &graph,
                x: &x,
            });
        }
    }
}

fn bench_shapes(settings: &Settings, base: &Device) {
    let (warmup, iters) = (3usize, 10usize);
    run_k3_shapes(base, "", &[16, 32, 48, 64], |c| {
        for (r_name, mode) in [("uniform", 0u8), ("hot_low", 1u8), ("hot_high", 2u8)] {
            let mut id_vals = routing_ids(c.total_rows, BENCH_EXPERTS, (mode != 0).then_some(1.1));
            if mode == 2 {
                for id in &mut id_vals {
                    *id = (BENCH_EXPERTS as u32 - 1) - *id;
                }
            }
            let uniq = unique_experts(&id_vals, BENCH_EXPERTS);
            let active_bytes = uniq * c.expert_bytes;
            let id_shape = if c.repeat == 1 {
                vec![c.rows]
            } else {
                vec![c.rows, c.repeat]
            };
            let ins = [c.x.clone(), Tensor::u32(id_shape, id_vals)];

            for ks in [1usize, 2, 4] {
                let mut base_ref = None;

                for &(tag, bm, s10, hf, tx_e, sk_e, want_smem) in VARIANTS {
                    let want_entry = if ks > 1 { sk_e } else { tx_e };
                    let (plan, step_idx, smem) = pg_plan(
                        c.graph,
                        c.rows,
                        c.dev,
                        (bm, s10, ks, hf, 1, 1, 0, None),
                        (want_entry, want_smem),
                    );
                    let case = format!("{} M={} {r_name} ks={ks} {tag}", c.label, c.m);
                    let (med, min, bw, ratio, occ, parity_str) = run_arm(
                        plan,
                        settings,
                        (c.weights, &ins),
                        (warmup, iters, step_idx, active_bytes),
                        (&mut base_ref, (0.9999, None), &case),
                    );
                    println!(
                        "  M={:2} {r_name:<8} u={uniq:3} ks={ks} {tag:<14} ({want_entry:<26}) smem={smem:5}B{occ} med={med:6.3} ms  min={min:6.3} ms  bw={bw:6.1} GB/s  vs_pg16={ratio:.3}x  {parity_str}",
                        c.m
                    );
                }
            }
        }
    });
}

fn hist_tag(ids: &[u32], count: usize) -> String {
    let mut cnt = vec![0usize; count];
    for &id in ids {
        cnt[id as usize] += 1;
    }
    let (mut b12, mut b34, mut b58, mut b916, mut b17, mut mx) = (0, 0, 0, 0, 0, 0);
    for c in cnt {
        mx = mx.max(c);
        match c {
            0 => {}
            1..=2 => b12 += 1,
            3..=4 => b34 += 1,
            5..=8 => b58 += 1,
            9..=16 => b916 += 1,
            _ => b17 += 1,
        }
    }
    format!("hist[1-2:{b12},3-4:{b34},5-8:{b58},9-16:{b916},17+:{b17},max:{mx}]")
}

fn check_lowm_parity(settings: &Settings, base: &Device) {
    println!(
        "=== CPU parity: ws40, s16, s10, bn64, s16p/w40p, sg4w40, kc16, swiz4, BM=16/64 (nr=1..69) ==="
    );
    let mut draws = Noise(0x5100_0099);
    let counts = [
        1usize, 2, 3, 4, 5, 8, 12, 16, 17, 23, 25, 32, 35, 48, 52, 69,
    ];
    let count = counts.len();
    let mut id_vals: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c))
        .collect();
    id_vals.extend([count as u32, count as u32 + 5, count as u32]);
    let rows = id_vals.len();
    let form = named(K3_FORM).unwrap();
    let dev_form = base.clone().pinned(Pins::default().pin("codes", form));
    for &(k, n, post) in &[
        (128usize, 256usize, PickPost::Plain),
        (256, 256, PickPost::Plain),
        (512, 256, PickPost::Gated),
    ] {
        let (g, ins, gpu_weights, want) =
            parity_case(form, 6, [k, n, count], &id_vals, post, &mut draws);
        let want_f = want.floats().unwrap();
        for (bm, s10, lpt, ws32, sw4) in [
            (32usize, 4u8, 0u8, 0u8, 0u8),
            (32, 5, 0, 0, 0),
            (32, 5, 1, 1, 0),
            (32, 5, 1, 2, 0),
            (32, 5, 1, 3, 0),
            (32, 5, 1, 4, 0),
            (32, 5, 1, 5, 0),
            (32, 5, 1, 6, 0),
            (32, 5, 1, 7, 0),
            (32, 5, 1, 8, 0),
            (32, 5, 2, 5, 1),
            (32, 5, 3, 6, 1),
            (16, 5, 1, 1, 0),
            (16, 5, 1, 2, 0),
            (16, 5, 1, 3, 0),
            (16, 5, 2, 5, 0),
            (16, 5, 1, 7, 0),
            (16, 5, 1, 8, 0),
            (64, 5, 2, 5, 0),
            (64, 5, 2, 6, 0),
            (64, 5, 2, 7, 0),
        ] {
            let (tx, sk, tx_sm, sk_sm) = if s10 == 4 {
                (
                    "tm_pg32tx_db_k3_t".into(),
                    "tm_pg32sk_db_k3_t".into(),
                    20480usize,
                    20480usize,
                )
            } else {
                let sw = sw4 != 0 && bm == 32 && matches!(ws32, 5 | 6);
                let (ts, ss, tsm, ssm) = match (bm, ws32, sw) {
                    (64, 5, _) => ("_s16p", "_s16p", 16384, 16384),
                    (64, 6, _) => ("_w40p", "_w40p", 20480, 20480),
                    (64, 7, _) => ("_s16p", "_bn64p", 16384, 10240),
                    (_, 0, _) => ("", "", 20480, 20480),
                    (_, 1, _) => ("_s16", "_s16", 16384, 16384),
                    (_, 2, _) => ("_s10", "_s10", 10240, 10240),
                    (_, 3, _) => ("_s10", "_bn64", 10240, 10240),
                    (_, 4, _) => ("_w40", "_w40", 20480, 20480),
                    (_, 5, true) => ("_s16p4", "_s16p4", 16384, 16384),
                    (_, 5, false) => ("_s16p", "_s16p", 16384, 16384),
                    (_, 6, true) => ("_w40p4", "_w40p4", 20480, 20480),
                    (_, 6, false) => ("_w40p", "_w40p", 20480, 20480),
                    (_, 7, _) => ("_sg4w40", "_bn64p", 10240, 10240),
                    (_, 8, _) => ("_kc16", "_kc16", 12288, 12288),
                    _ => unreachable!(),
                };
                (
                    format!("tm_pg{bm}txsg{ts}_k3_t"),
                    format!("tm_pg{bm}sksg{ss}_k3_t"),
                    tsm,
                    ssm,
                )
            };
            for ks in [1usize, 2, 4] {
                if ks > k / 128 {
                    continue;
                }
                let (want_entry, smem) = if ks > 1 { (&sk, sk_sm) } else { (&tx, tx_sm) };
                let (plan, _, _) = pg_plan(
                    &g,
                    rows,
                    &dev_form,
                    (bm, s10, ks, 1, lpt, ws32, sw4, None),
                    (want_entry, smem),
                );
                let got = run_on(plan, settings, &gpu_weights, &ins);
                let tag = format!(
                    "{want_entry} bm={bm} w={ws32} sw4={sw4} lpt={lpt} ks={ks} k={k} post={post:?}"
                );
                assert_cos(got.floats().unwrap(), want_f, 0.99999, &tag);
            }
        }
    }
    println!(
        "  PASS pg32_db, w40/s16/s10/bn64, s16p/w40p/swiz4, sg4w40(10KB), kc16(12KB) & BM=16/64"
    );
}

fn time_pg_clocked(
    plan: Plan,
    settings: &Settings,
    weights: &[Weight],
    ins_rots: &[Vec<Tensor>],
    attr_steps: &[usize],
    iters: usize,
) -> (Vec<f32>, f64, f64, String) {
    let n_steps = plan.steps.len();
    let out_slot = plan.outputs[0].slot;
    let mut runner = open(plan, settings).unwrap();
    for (at, w) in weights.iter().enumerate() {
        runner.load_weight(at as u32, w).unwrap();
    }
    let views0: Vec<_> = ins_rots[0].iter().map(Tensor::view).collect();
    runner.feed(&views0).unwrap();
    runner.submit(0..n_steps).unwrap();
    let out0 = runner.read(out_slot).unwrap().floats().unwrap().to_vec();
    let mut occ = String::new();
    for &si in attr_steps {
        if let Some(a) = runner.step_attrs(si) {
            occ.push_str(&format!(" [r={} c={}]", a.regs, a.ctas_per_sm));
        }
    }
    // Lock GPU clocks after loading weights.
    let pre = Instant::now();
    let nrot = ins_rots.len();
    let mut pi = 0usize;
    while pre.elapsed() < Duration::from_millis(100) {
        let views: Vec<_> = ins_rots[pi % nrot].iter().map(Tensor::view).collect();
        runner.feed(&views).unwrap();
        runner.submit(0..n_steps).unwrap();
        pi += 1;
    }
    let mut times = Vec::with_capacity(iters);
    for i in 0..iters {
        let views: Vec<_> = ins_rots[i % nrot].iter().map(Tensor::view).collect();
        runner.feed(&views).unwrap();
        let t0 = Instant::now();
        let gpu_s = runner.clocked(0..n_steps).unwrap();
        times.push(gpu_s.unwrap_or_else(|| t0.elapsed().as_secs_f64()) * 1e3);
    }
    times.sort_by(f64::total_cmp);
    (out0, times[iters / 2], times[0], occ)
}

fn cmp_ref(
    base: &mut Option<(Vec<f32>, f64)>,
    out: Vec<f32>,
    med: f64,
    min_cos: f32,
    tag: &str,
) -> (f64, String) {
    match base.as_ref() {
        Some((ref_f, ms0)) => {
            let (mad, cos) = diff_cos(&out, ref_f);
            assert!(cos >= min_cos, "{tag}: mad={mad:.3e} cos={cos:.6}");
            (ms0 / med, format!("cos={cos:.6}"))
        }
        None => {
            *base = Some((out, med));
            (1.0, String::from("base"))
        }
    }
}

fn pg_sub16_arms(chain: bool, is_down: bool) -> Vec<(&'static str, Vec<&'static str>)> {
    let mk = |extra: &[&'static str]| {
        let mut v = vec!["pg_tx_s10=5", "group_heavy_first=1", "pg_lpt=1"];
        if chain {
            v.push("pg_gu_fuse=2");
        }
        v.extend_from_slice(extra);
        v
    };
    let mut arms = vec![
        ("pg_ws32_4_ref", mk(&["pg_ws32=4"])),
        ("s16_16kb_lpt", mk(&["pg_ws32=1"])),
        ("s16p_pf4_h24", mk(&["pg_ws32=5"])),
        ("w40p_pf4_h24", mk(&["pg_ws32=6"])),
        ("sg4w40_10kb", mk(&["pg_ws32=7"])),
        ("kc16_12kb", mk(&["pg_ws32=8"])),
        ("s16p_swiz4", mk(&["pg_ws32=5", "pg_swiz4=1"])),
        ("w40p_swiz4", mk(&["pg_ws32=6", "pg_swiz4=1"])),
        ("w40p_lpt4", mk(&["pg_ws32=6", "pg_lpt=2"])),
        ("s16p_lpts", mk(&["pg_ws32=5", "pg_lpt=3"])),
        ("bm64_s16p", mk(&["pg_tx_bm=64", "pg_ws32=5", "pg_lpt=2"])),
        ("bm64_w40p", mk(&["pg_tx_bm=64", "pg_ws32=6", "pg_lpt=2"])),
        ("bm64_sg4w40", mk(&["pg_tx_bm=64", "pg_ws32=7", "pg_lpt=2"])),
        ("bn64_10kb_lpt", mk(&["pg_ws32=3"])),
    ];
    if chain {
        arms.push(("dn_ks2_bn64p", mk(&["pg_ws32=7", "dn_splits=2"])));
    } else if is_down {
        let dsk = [
            "grp_split_min_k=2304",
            "grp_split_max_n=5120",
            "grp_splits=2",
        ];
        arms.push(("dn_ks2_bn64p", mk(&["pg_ws32=7", dsk[0], dsk[1], dsk[2]])));
    }
    arms
}

fn bench_lowm(settings: &Settings, base: &Device) {
    let iters = 15usize;
    run_k3_shapes(base, "GPU-clocked ", &[3, 6, 12, 16, 24, 32, 56], |c| {
        for (r_name, zipf_s) in [("zipf1.1", Some(1.1)), ("uniform", None)] {
            let id_vals = routing_ids(c.total_rows, BENCH_EXPERTS, zipf_s);
            let uniq = unique_experts(&id_vals, BENCH_EXPERTS);
            let htag = hist_tag(&id_vals, BENCH_EXPERTS);
            let active_bytes = uniq * c.expert_bytes;
            let id_shape = if c.repeat == 1 {
                vec![c.rows]
            } else {
                vec![c.rows, c.repeat]
            };
            // Rotate expert ids so active weights exceed SLC.
            let nrot = [6usize, 3, 2][usize::from(c.m > 6) + usize::from(c.m > 24)];
            let step = BENCH_EXPERTS / nrot;
            let ins_rots: Vec<Vec<Tensor>> = (0..nrot)
                .map(|ri| {
                    let shifted: Vec<u32> = id_vals
                        .iter()
                        .map(|&id| ((id as usize + ri * step) % BENCH_EXPERTS) as u32)
                        .collect();
                    vec![c.x.clone(), Tensor::u32(id_shape.clone(), shifted)]
                })
                .collect();
            println!(
                "\n  -- {} M={} ({}x) {r_name} u={uniq}/{BENCH_EXPERTS} {htag} active={:.1} MB (rot={nrot}) --",
                c.label,
                c.m,
                c.total_rows,
                active_bytes as f64 / 1e6
            );

            // Paired A/B: w40 baseline vs sub-16KB variants.
            let arms = pg_sub16_arms(false, c.repeat == 1);
            let mut base_ref: Option<(Vec<f32>, f64)> = None;
            for (tag, ks_args) in &arms {
                let specs: Vec<String> = ks_args.iter().map(|s| format!("{RULE}:{s}")).collect();
                let dev = tuned(c.dev, &specs);
                let plan = lower(c.graph, 0, &[(Rows, c.rows as u64)], &dev).unwrap();
                let ents = entries(&plan);
                let mm_pos = usize::from(ents.get(1) == Some(&"tm_pick_turn_pg")) + 1;
                let (step_idx, step) = plan
                    .steps
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.rule == RULE)
                    .nth(mm_pos)
                    .unwrap();
                let ks = step.kernel.sizes().get(3).copied().unwrap_or(1);
                let smem = step.kernel.needs().group_bytes;
                let (out_f, med, min, occ) =
                    time_pg_clocked(plan, settings, c.weights, &ins_rots, &[step_idx], iters);
                let (ratio, parity_str) = cmp_ref(
                    &mut base_ref,
                    out_f,
                    med,
                    0.99999,
                    &format!("{} M={} {r_name} {tag}", c.label, c.m),
                );
                let bw = (active_bytes as f64 / 1e9) / (med * 1e-3);
                println!(
                    "    {tag:<14} ks={ks} ({:<24}) smem={smem:5}B{occ} med={med:6.3}ms min={min:6.3}ms bw={bw:6.1} GB/s vs_w40={ratio:.3}x {parity_str}",
                    ents[mm_pos]
                );
            }
        }
    });
}

fn bench_chain(settings: &Settings, base: &Device) {
    let form = named(K3_FORM).unwrap();
    let spec = MoeSpec {
        experts: 384,
        top_k: 6,
        hidden: 5120,
        ffn: 2304,
        out_dim: 5120,
        signs_in: false,
        signs_out: false,
        clamp: Some(10.0),
        bf16_io: false,
        bf16_w: false,
        mix_axis: None,
        ..Default::default()
    };
    let g = moe_graph(spec, None);
    let dev_k3 = base
        .clone()
        .with_compute(tessera_lower::Compute::Exact)
        .pinned(moe_pins(K3_FORM, false));
    let expert_bytes = spec.hidden * spec.ffn * 6 / 16;
    let mk = |i: usize, o: usize, s: u64| {
        let raw = packed(
            i,
            o,
            INPUT_SIDE,
            &fast_codes(spec.experts * o * i * 6 / 16, s),
        );
        [
            Weight::Packed(form, raw),
            Weight::Floats(fast_tensor(vec![spec.experts, i], s ^ 1)),
            Weight::Floats(fast_tensor(vec![spec.experts, o], s ^ 2)),
        ]
    };
    let mut gpu_w = Vec::with_capacity(9);
    for (i, o, s) in [
        (spec.hidden, spec.ffn, 0x5100_0100u64),
        (spec.hidden, spec.ffn, 0x5100_0200),
        (spec.ffn, spec.out_dim, 0x5100_0300),
    ] {
        gpu_w.extend(mk(i, o, s));
    }
    println!("\n=== GPU-clocked MoE chain (E=384, top_k=6, H=5120, F=2304, 18x..336x) ===");
    for m in [3usize, 6, 12, 16, 24, 32, 56] {
        let x = fast_tensor(vec![m, spec.hidden], 0x5100_0400 ^ (m as u64));
        for (r_name, zipf_s) in [("zipf1.1", Some(1.1)), ("uniform", None)] {
            let id_vals = routing_ids(m * spec.top_k, spec.experts, zipf_s);
            let uniq = unique_experts(&id_vals, spec.experts);
            let active_bytes = 3 * uniq * expert_bytes;
            let nrot = [6usize, 3, 2][usize::from(m > 6) + usize::from(m > 24)];
            let stride = spec.experts / nrot;
            let ins_rots: Vec<Vec<Tensor>> = (0..nrot)
                .map(|ri| {
                    let s: Vec<u32> = id_vals
                        .iter()
                        .map(|&id| ((id as usize + ri * stride) % spec.experts) as u32)
                        .collect();
                    vec![x.clone(), Tensor::u32(vec![m, spec.top_k], s)]
                })
                .collect();
            println!(
                "\n  -- chain M={m} ({}x) {r_name} u={uniq}/384 {} active={:.1} MB --",
                m * spec.top_k,
                hist_tag(&id_vals, spec.experts),
                active_bytes as f64 / 1e6
            );
            let arms = pg_sub16_arms(true, false);
            let mut base_ref: Option<(Vec<f32>, f64)> = None;
            for (tag, ks_args) in &arms {
                let specs: Vec<String> = ks_args.iter().map(|s| format!("{RULE}:{s}")).collect();
                let plan = lower(&g, 0, &[(Rows, m as u64)], &tuned(&dev_k3, &specs)).unwrap();
                let ps: Vec<_> = plan
                    .steps
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.rule == RULE)
                    .collect();
                let ks = ps[2].1.kernel.sizes().get(3).copied().unwrap_or(1);
                let smem = ps[2].1.kernel.needs().group_bytes;
                let dn_smem = ps[4].1.kernel.needs().group_bytes;
                let attrs = [ps[2].0, ps[4].0];
                let (out_f, med, min, occ) =
                    time_pg_clocked(plan, settings, &gpu_w, &ins_rots, &attrs, 15);
                let (ratio, pstr) = cmp_ref(
                    &mut base_ref,
                    out_f,
                    med,
                    0.9999,
                    &format!("chain M={m} {r_name} {tag}"),
                );
                let bw = (active_bytes as f64 / 1e9) / (med * 1e-3);
                println!(
                    "    {tag:<14} ks={ks} smem={smem:5}/{dn_smem:5}B{occ} med={med:6.3}ms min={min:6.3}ms bw={bw:6.1} GB/s vs_w40={ratio:.3}x {pstr}"
                );
            }
        }
    }
}

fn main() {
    let settings = gpu_runs(Backend::Metal).expect("Metal GPU required for pg32_s10_kbench");
    let base = Device::guess(&settings);
    assert!(
        base.platform.limits.tensor_ops,
        "Metal 4 tensor ops required on {}",
        base.platform.arch
    );
    if std::env::args().any(|a| a == "--chain") {
        check_lowm_parity(&settings, &base);
        bench_chain(&settings, &base);
        return;
    }
    if std::env::args().any(|a| a == "--lowm") {
        check_lowm_parity(&settings, &base);
        bench_lowm(&settings, &base);
        return;
    }
    println!("=== CPU reference parity (k3 + k4, BM=8/16/32, s10=1..3, hf=0/1, ks=1/2/4) ===");
    check_parity(&settings, &base);
    bench_shapes(&settings, &base);
}
