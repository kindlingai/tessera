//! Which launch takes picked trellis matmuls on each backend.

use PickPost::*;
use tessera_codegen::trellis::{INPUT_SIDE, alloc_mixed, packed};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Backend, Device, Pins, Plan, Settings, Shape, Weight, lower};
use tessera_mem::trellis::{Q7X_BOOK, parse_form_any};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::{
    any_gpu, asked, assert_cos, codes, gpu_runs, m5_max, run_on, tuned,
};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{PICK_CAP, PickPost, TrellisPick, picked_ffn, trellis_pick};
use tessera_trace::Graph;

const RULE: &str = "picked_trellis_metal";
const MIXED: &str = "tm_pickmix_pmcgx_t";
const GENERAL: &str = "tm_picked_gen";
/// The tensor-op prefill launches.
const TENSOR: [&str; 3] = ["tm_pick_group", "tm_pick_turn_x", "tm_picktx_pmcgx_t"];
const TENSOR16: [&str; 3] = ["tm_pick_group", "tm_pick_turn_x", "tm_picktx16_pmcgx_t"];
const TENSOR32: [&str; 3] = ["tm_pick_group", "tm_pick_turn_x", "tm_picktx32_pmcgx_t"];
const INP: usize = 256;
const OUT: usize = 256;
const COUNT: usize = 4;

const CAP: f32 = PICK_CAP;
/// Picked posts, in test numbering order.
const POSTS: [PickPost; 9] = [
    Plain,
    Signs,
    Gated,
    Softcap,
    Swing,
    Relu2,
    Clamp,
    ClampGated,
    ClampedRelu2,
];

/// Picked experts graph. `post`: 0..=7.
fn picked_graph_experts(count: usize, rotated: bool, post: u32, repeat: usize) -> Graph {
    picked_graph_sized([INP, OUT], count, rotated, post, repeat)
}

/// Picked experts graph with `[inputs, outputs]` per expert.
fn picked_graph_sized(io: [usize; 2], c: usize, turned: bool, p: u32, r: usize) -> Graph {
    let [k, n, experts, top_k] = [io[0], io[1], c, r].map(|v| v as u64);
    trellis_pick(&TrellisPick {
        experts,
        top_k,
        k,
        n,
        max_rows: 1024,
        turned,
        post: POSTS[p as usize],
    })
}

/// Rows on picked experts. `post` scales rotated rows by signs.
fn picked(rotated: bool, post: bool) -> Graph {
    picked_graph_experts(COUNT, rotated, u32::from(post), 1)
}

fn plan_rows(g: &Graph, form: &str, rows: u64, on: Platform) -> Plan {
    let pins = Pins::default().pin("codes", named(form).unwrap());
    let device = Device::guess(&host()).on(on).pinned(pins);
    lower(g, 0, &[(Rows, rows)], &device).unwrap()
}

fn plan(g: &Graph, form: &str, on: Platform) -> Plan {
    plan_rows(g, form, 8, on)
}

/// The entry of each launch the Metal rule took.
fn entries(plan: &Plan) -> Vec<&'static str> {
    tessera_rule_cases::testing::trellis::entries(plan, |r| r == RULE)
}

fn apple() -> Platform {
    asked("metal", "apple9")
}

#[test]
fn mixed_takes_fast_entry() {
    for post in [false, true] {
        let plan = plan(&picked(true, post), "trellis_mix_pmcgx", apple());
        assert_eq!(entries(&plan), [MIXED], "post {post}");
        assert_eq!(plan.steps.len(), 1, "post {post}");
        let args = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0).args;
        assert_eq!(
            (args[13].u32(), args[16].u32()),
            (Some(0), Some(u32::from(post)))
        );
    }
}

#[test]
fn uniform_takes_general_entry() {
    for rotated in [false, true] {
        let plan = plan(&picked(rotated, false), "trellis_k3_pmcgx", apple());
        let want = [GENERAL, "tm_pick_pmcgx_k3_t"][usize::from(rotated)];
        assert_eq!(entries(&plan), [want], "rotated {rotated}");
        let args = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0).args;
        assert_eq!(
            (args[13].u32(), args[15].u32()),
            (Some(6), Some(u32::from(rotated)))
        );
    }
    assert_eq!(
        entries(&plan(&picked(false, false), "trellis_mix_pmcgx", apple())),
        [GENERAL]
    );
    let p = plan(&picked(true, false), "trellis_mix_pmul1x_f16", apple());
    assert_eq!(entries(&p), ["tm_pickmix_pmul1xf16_t"]);
}

#[test]
fn prefill_takes_mma() {
    for (count, post, rows, want, bytes) in [
        (8, true, 64, PF16, 9536),
        (COUNT, false, 80, PF32, 13952),
        (COUNT, false, 256, PF64, 22784),
    ] {
        let g = picked_graph_experts(count, true, u32::from(post), 1);
        let p = plan_rows(&g, "trellis_mix_pmcgx", rows, apple());
        assert_eq!(entries(&p), want, "rows={rows}");
        let n = p.steps[2].kernel.needs();
        assert_eq!((n.group_threads, n.group_bytes), (256, bytes));
    }
    for post in [3u32, 4, 6, 7, 8] {
        let g = picked_graph_experts(8, true, post, 1);
        let p = plan_rows(&g, "trellis_mix_pmcgx", 64, apple());
        assert_eq!(entries(&p), PF16, "post={post}");
        assert!(p.steps.iter().all(|s| s.rule != "map"), "post={post}");
        let a = p.steps[2].kernel.launches(&p.steps[2]).remove(0).args;
        assert_eq!(
            (a[16].u32(), a[17].u32()),
            (Some(post), Some(CAP.to_bits()))
        );
    }
    let plain = plan_rows(&picked(false, false), "trellis_k3_pmcgx", 80, apple());
    assert_eq!(entries(&plain), PF32_GEN);
}

#[test]
fn prefill_takes_tensor_ops() {
    let form = named("trellis_mix_pmcgx").unwrap();
    let pins = Pins::default().pin("codes", form);
    let device = Device::guess(&host()).on(m5_max()).pinned(pins);
    let classic = device.clone().without(form.suffixed("picked_metal_pf_t"));
    let plan = lower(&picked(true, false), 0, &[(Rows, 256)], &classic).unwrap();
    assert_eq!(entries(&plan), TENSOR);
    let tx = plan.steps.iter().filter(|s| s.rule == RULE).nth(2).unwrap();
    assert!(tx.kernel.needs().tensor_ops);
    // Tensor-op tiers pick BM=64, BM=32, BM=16 by per-expert occupancy.
    for (count, want) in [(4, TENSOR), (8, TENSOR32), (16, TENSOR16)] {
        let g = picked_graph_sized([2048, 2048], count, true, 0, 1);
        assert_eq!(
            entries(&lower(&g, 0, &[(Rows, 256)], &device).unwrap()),
            want
        );
    }
    let mut g17d = m5_max();
    g17d.arch = "applegpu_g17d".into();
    let gtx = classic.on(g17d);
    let moe = picked_graph_sized([2048, 2048], 384, true, 0, 6);
    for (r, w) in [(1536, TENSOR32), (2048, TENSOR)] {
        assert_eq!(
            entries(&lower(&moe, 0, &[(Rows, r)], &gtx).unwrap()),
            ["tm_pick_group_ilpt", w[1], w[2]]
        );
    }
    let k3 = named("trellis_k3_pmul1x_f16").unwrap();
    let gtx_k3 = gtx
        .pinned(Pins::default().pin("codes", k3))
        .without(k3.suffixed("picked_metal_pf_t"));
    for (mode, tag, tag32) in [
        (None, "fast", "fast"),
        (Some(1), "s32", "s32"),
        (Some(2), "opfirst", "opfirst"),
        (Some(3), "fast", "fast"),
        (Some(4), "split", "fast"),
    ] {
        let dev = match mode {
            Some(m) => tuned(&gtx_k3, &[format!("{RULE}:tx_db32={m}")]),
            None => gtx_k3.clone(),
        };
        let want = format!("tm_picktx_db32_{tag}_pmul1xf16_k3_t");
        let want32 = format!("tm_picktx32_db32_{tag32}_pmul1xf16_k3_t");
        for (r, w, want_bm) in [(2048, want.as_str(), 64), (1536, want32.as_str(), 32)] {
            let p = lower(&moe, 0, &[(Rows, r)], &dev).unwrap();
            assert_eq!(entries(&p), ["tm_pick_group_ilpt", "tm_pick_turn_x", w]);
            let tx = p.steps.last().unwrap();
            assert_eq!(
                (tx.kernel.needs().group_bytes, tx.kernel.sizes()[5]),
                (16_384, want_bm)
            );
        }
    }
}

#[test]
fn grouped_decode_select() {
    let mix = picked_graph_experts(128, true, 0, 8);
    for m in [2u64, 4, 8, 16] {
        let p = plan_rows(&mix, "trellis_mix_pmcgx", m, apple());
        let want_e = if m * 8 * 2 <= 128 { GRP2 } else { GRP };
        assert_eq!(entries(&p), want_e, "m={m}");
        let grouped = p.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
        let launch = grouped.kernel.launches(grouped).remove(0);
        let want = Shape::grid((OUT / 128, (m * 8) as usize), 256);
        assert_eq!(launch.shape, want, "tight max_pick_tiles for m={m}");
    }
    // Uniform pmul1x_f16 k2 selects fixed-width direct and grouped entries.
    let wide = picked_graph_experts(512, true, 8, 10);
    let p1 = plan_rows(&wide, "trellis_k2_pmul1x_f16", 1, apple());
    assert_eq!(entries(&p1), ["tm_pick_pmul1xf16_k2_t"]);
    let p4 = plan_rows(&wide, "trellis_k2_pmul1x_f16", 4, apple());
    assert_eq!(
        entries(&p4),
        ["tm_pick_group", "tm_pickgrp2_pmul1xf16_k2_t"]
    );
    // Shared PickGroup deduplicates across sibling gate/up projections.
    let k2 = named("trellis_k2_pmul1x_f16").unwrap();
    let pins = Pins::default().pin("gate", k2).pin("up", k2);
    let dev = Device::guess(&host()).on(apple()).pinned(pins);
    let ffn = picked_ffn(64, [16, 4, 256, 256], true, true);
    let fp = lower(&ffn, 0, &[(Rows, 8)], &dev).unwrap();
    let es = entries(&fp);
    assert_eq!(es.iter().filter(|&&e| e == "tm_pick_group").count(), 1);
    // Capped decode posts fuse in grouped, direct, and split-K paths.
    let dev_for = |f| {
        Device::guess(&host())
            .on(apple())
            .pinned(Pins::default().pin("codes", named(f).unwrap()))
    };
    let dev = dev_for("trellis_mix_pmcgx");
    for post in [7u32, 8] {
        let capped = picked_graph_experts(128, true, post, 8);
        let pg = lower(&capped, 0, &[(Rows, 4)], &dev).unwrap();
        assert_eq!(entries(&pg), GRP2, "grp post={post}");
        assert!(pg.steps.iter().all(|s| s.rule != "map"));
        let pd = lower(&capped, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(entries(&pd), [MIXED], "dir post={post}");
        assert!(pd.steps.iter().all(|s| s.rule != "map"));
        let sk_dev = tuned(&dev, &["picked_trellis_metal:dec_splits=2"]);
        let ps = lower(&capped, 0, &[(Rows, 1)], &sk_dev).unwrap();
        assert_eq!(entries(&ps), ["tm_pick_sk_pmcgx_t", RED]);
        let red = ps.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
        let a = red.kernel.launches(red).remove(0).args;
        assert_eq!(
            (a[10].u32(), a[11].u32()),
            (Some(post), Some(CAP.to_bits()))
        );
    }
    // Grouped split-K activates only on small-N, large-K shapes when tuned.
    let k3_dev = dev_for("trellis_k3_pmul1x_f16");
    let gsk_dev = tuned(&k3_dev, &["picked_trellis_metal:grp_splits=2"]);
    for (io, want) in [
        ([7168, 1536], &[PG, "tm_pickgrp_sk_pmul1xf16_k3_t", RED][..]),
        ([1536, 7168], &[PG, "tm_pickgrp_pmul1xf16_k3_t"][..]),
    ] {
        let g = picked_graph_sized(io, 128, true, 0, 10);
        assert_eq!(
            entries(&lower(&g, 0, &[(Rows, 16)], &gsk_dev).unwrap()),
            want
        );
    }
    // Uneven-K grouped split-K lowering for k3 and mixed forms.
    for (fname, sk) in [
        ("trellis_k3_pmul1x_f16", "tm_pickgrp_sk_pmul1xf16_k3_t"),
        ("trellis_mix_pmcgx", "tm_pickgrp_sk_pmcgx_t"),
    ] {
        let (b, g) = (
            dev_for(fname),
            picked_graph_sized([1408, 512], 8, true, 0, 4),
        );
        for k in GRP_SK_KNOBS {
            let p = lower(&g, 0, &[(Rows, 8)], &tuned(&b, &k)).unwrap();
            assert_eq!(entries(&p), [PG, sk, RED]);
        }
    }
}

#[test]
fn indirect_dispatch_lowering() {
    let mut g17d = m5_max();
    g17d.arch = "applegpu_g17d".into();
    let k3 = named("trellis_k3_pmul1x_f16").unwrap();
    let dev = Device::guess(&host())
        .on(g17d)
        .pinned(Pins::default().pin("codes", k3));
    let low_p = |g: &Graph, r: u64, d: &Device| lower(g, 0, &[(Rows, r)], d).unwrap();
    fn step_at(p: &Plan, i: usize) -> &tessera_lower::Step {
        p.steps.iter().filter(|s| s.rule == RULE).nth(i).unwrap()
    }
    let shape_at = |p: &Plan, i: usize| step_at(p, i).kernel.launches(step_at(p, i))[0].shape;
    let is_ind =
        |p: &Plan, i: usize| matches!(shape_at(p, i), Shape::Indirect { threads: 256, .. });
    let (ihf, tpg) = ("tm_pick_group_ilpt", "tm_pick_turn_pg");
    let (db_tx, db_sk) = ("tm_pg32tx_db_k3_t", "tm_pg32sk_db_k3_t");
    let (sg_tx, sg_sk) = ("tm_pg32txsg_s16_k3_t", "tm_pg32sksg_s16_k3_t");
    let w40_sk = "tm_pg32sksg_w40_k3_t";
    let g_of = |io, c, r| picked_graph_sized(io, c, true, 0, r);
    let ks_of = |p: &Plan| step_at(p, 2).kernel.sizes()[3];
    let tk = |d: &Device, s: &str| tuned(d, &[format!("{RULE}:{s}")]);
    let smem_of = |p: &Plan| {
        let i = usize::from(entries(p).get(1) == Some(&tpg)) + 1;
        step_at(p, i).kernel.needs().group_bytes
    };
    // Default g17d uses row-aware w40 (<240) / s16 (>=240) and splits.
    let sk_g = g_of([4096, 2048], 128, 8);
    let p_sk = low_p(&sk_g, 8, &dev);
    assert_eq!(entries(&p_sk), [ihf, tpg, w40_sk, RED]);
    assert_eq!(ks_of(&p_sk), 4);
    assert!(matches!(shape_at(&p_sk, 1), Shape::Indirect { threads: 128, .. }) && is_ind(&p_sk, 2));
    assert_eq!(ks_of(&low_p(&g_of([4096, 2048], 256, 8), 48, &dev)), 2);
    assert_eq!(
        entries(&low_p(&g_of([2304, 5120], 256, 8), 48, &dev)),
        [ihf, tpg, sg_tx]
    );
    let p_gu48 = low_p(&g_of([5120, 2304], 256, 8), 48, &dev);
    assert_eq!(
        (entries(&p_gu48), ks_of(&p_gu48)),
        (vec![ihf, tpg, sg_sk, RED], 2)
    );
    let gu = g_of([5120, 2304], 384, 6);
    for (m, ks, w) in [
        (5, 4, &[ihf, tpg, w40_sk, RED][..]),
        (20, 2, &[ihf, tpg, w40_sk, RED]),
        (40, 2, &[ihf, tpg, sg_sk, RED]),
        (72, 1, &[ihf, tpg, sg_tx]),
    ] {
        let p = low_p(&gu, m, &dev);
        assert_eq!(entries(&p), w);
        assert_eq!(if ks > 1 { ks_of(&p) } else { 1 }, ks);
    }
    assert_eq!(ks_of(&low_p(&gu, 72, &tk(&dev, "grp_splits=4"))), 4);
    let off = tk(&dev, "indirect_dispatch=0");
    let p_off = low_p(&sk_g, 8, &off);
    assert_eq!(entries(&p_off), ["tm_pick_group_lpt", tpg, w40_sk, RED]);
    assert!(matches!(
        shape_at(&p_off, 2),
        Shape::Grid { threads: 256, .. }
    ));
    // Prefill tensor-op path uses indirect heavy-first dispatch.
    let p_pf = low_p(&g_of([2048, 2048], 4, 1), 256, &dev);
    assert_eq!(entries(&p_pf)[..2], [ihf, "tm_pick_turn_x"]);
    assert!(entries(&p_pf)[2].starts_with("tm_picktx") && is_ind(&p_pf, 1) && is_ind(&p_pf, 2));
    // High-row k3 pre-turns 32-row tiles on g17d.
    let (down, up) = (g_of([2048, 7168], 384, 6), g_of([7168, 2048], 384, 6));
    let (pg0, off_pg0) = (tk(&dev, "pg_tx_bm=0"), tk(&off, "pg_tx_bm=0"));
    let check_pg =
        |d: &Device, m: u64, (bm, s10, tx_e, sk_e, smem): (usize, u8, &str, &str, usize)| {
            let td = tuned(
                d,
                &[
                    format!("{RULE}:pg_tx_bm={bm}"),
                    format!("{RULE}:pg_tx_s10={s10}"),
                ],
            );
            let (p_tx, p_sk) = (low_p(&down, m, &td), low_p(&up, m, &td));
            let (w_tx, w_sk) = if tx_e == sg_tx {
                (vec![ihf, tpg, tx_e], vec![ihf, tpg, sk_e, RED])
            } else {
                (vec![ihf, tx_e], vec![ihf, sk_e, RED])
            };
            assert_eq!((entries(&p_tx), smem_of(&p_tx)), (w_tx, smem));
            assert_eq!((entries(&p_sk), smem_of(&p_sk)), (w_sk, smem));
        };
    let modes = [
        (32usize, 0u8, "tm_pg32tx_k3_t", "tm_pg32sk_k3_t", 16384usize),
        (32, 1, "tm_pg32tx10_k3_t", "tm_pg32sk10_k3_t", 10240),
        (32, 4, db_tx, db_sk, 20480),
        (32, 5, sg_tx, sg_sk, 16384),
        (16, 0, "tm_pg16tx_k3_t", "tm_pg16sk_k3_t", 12288),
        (16, 1, "tm_pg16tx10_k3_t", "tm_pg16sk10_k3_t", 9216),
        (8, 0, "tm_pg8tx10_k3_t", "tm_pg8sk10_k3_t", 8704),
        (8, 1, "tm_pg8tx10_k3_t", "tm_pg8sk10_k3_t", 8704),
        (8, 2, "tm_pg8tx10_m2_k3_t", "tm_pg8sk10_m2_k3_t", 8704),
        (8, 3, "tm_pg8tx10_m2p4_k3_t", "tm_pg8sk10_m2p4_k3_t", 8704),
        (8, 4, "tm_pg8tx10_k3_t", "tm_pg8sk10_k3_t", 8704),
        (16, 4, "tm_pg16tx10_k3_t", "tm_pg16sk10_k3_t", 9216),
    ];
    for m in [48u64, 64] {
        let (pd, pu) = (low_p(&down, m, &dev), low_p(&up, m, &dev));
        assert_eq!((entries(&pd), smem_of(&pd)), (vec![ihf, tpg, sg_tx], 16384));
        assert_eq!(
            (entries(&pu), smem_of(&pu)),
            (vec![ihf, tpg, sg_sk, RED], 16384)
        );
        for &mode in &modes {
            check_pg(&dev, m, mode);
        }
        let pd0 = low_p(&down, m, &pg0);
        assert_eq!(
            (entries(&pd0), smem_of(&pd0)),
            (vec![ihf, "tm_pickgrp8_pmul1xf16_k3_t"], 2080)
        );
        assert_eq!(step_at(&pd0, 0).kernel.sizes()[4], 0);
        let po = low_p(&down, m, &off_pg0);
        assert_eq!(
            shape_at(&po, 1),
            Shape::grid((7168 / 128, (m * 6) as usize), 256)
        );
        assert_eq!(entries(&low_p(&up, m, &pg0)), [ihf, "tm_pg8sk_k3_t", RED]);
    }
    let k4 = named("trellis_k4_pmul1x_f16").unwrap();
    let dev_k4 = dev.clone().pinned(Pins::default().pin("codes", k4));
    for mode in [
        (8usize, 1u8, "tm_pg8tx10_k4_t", "tm_pg8sk10_k4_t", 8704usize),
        (8, 2, "tm_pg8tx10_m2_k4_t", "tm_pg8sk10_m2_k4_t", 8704),
        (8, 3, "tm_pg8tx10_m2_k4_t", "tm_pg8sk10_m2_k4_t", 8704),
        (16, 2, "tm_pg16tx10_k4_t", "tm_pg16sk10_k4_t", 9216),
        (32, 5, "tm_pg32tx10_k4_t", "tm_pg32sk10_k4_t", 10240),
    ] {
        check_pg(&dev_k4, 48, mode);
    }
    let hf_ind = tk(
        &tk(&tk(&dev, "pg_tx_bm=8"), "pg_tx_s10=1"),
        "group_heavy_first=1",
    );
    let hf_dir = tk(&hf_ind, "indirect_dispatch=0");
    for (g, d, w) in [
        (&down, &hf_ind, &[ihf, "tm_pg8tx10_k3_t"][..]),
        (&up, &hf_ind, &[ihf, "tm_pg8sk10_k3_t", RED]),
        (&down, &hf_dir, &["tm_pick_group_lpt", "tm_pg8tx10_k3_t"]),
    ] {
        assert_eq!(entries(&low_p(g, 48, d)), w);
    }
}

/// Packs `count` expert matrices of shape `[k, n]`.
fn pack_codes(form: &str, [k, n]: [usize; 2], count: usize, side: u32, d: &mut Noise) -> Vec<u8> {
    if let Some((width, book)) = parse_form_any(form) {
        let per_byte = if book == Q7X_BOOK { 32 } else { 16 };
        return packed(
            k,
            n,
            side,
            &codes(count * n * k * width as usize / per_byte, d),
        );
    }
    let widths: Vec<u32> = (0..count).map(|i| [2u32, 3, 4][i % 3]).collect();
    let (mut bytes, at) = alloc_mixed(k, n, side, &widths);
    for (w, pos) in widths.into_iter().zip(at) {
        bytes[pos..pos + k * n * w as usize / 8].copy_from_slice(&codes(k * n * w as usize / 8, d));
    }
    bytes
}

/// Inputs `x` and ids. The gate joins at `post` 2.
fn picked_inputs(
    x: Tensor,
    ids: Vec<u32>,
    [r, n]: [usize; 2],
    post: u32,
    d: &mut Noise,
) -> Vec<Tensor> {
    let mut lead = if r > 1 {
        vec![x.shape[0], r]
    } else {
        vec![x.shape[0]]
    };
    let ids = Tensor::u32(lead.clone(), ids);
    lead.push(n);
    let mut ins = vec![x, ids];
    if matches!(post, 2 | 4 | 7) {
        ins.push(d.tensor(lead));
    }
    ins
}

/// Packed codes in a form, then `su`, `sv` and `signs`.
type Coded<'a> = (&'static dyn Load, &'a [u8], [&'a Tensor; 3]);

/// `plan` on `settings` matches the CPU on `g` and `ins`.
fn matches_cpu(settings: &Settings, plan: Plan, g: &Graph, c: Coded, ins: &[Tensor], case: &str) {
    let (form, bytes, scales) = c;
    let [su, sv, _] = scales;
    let (count, k, n) = (su.shape[0], su.shape[1], sv.shape[1]);
    let mut floats = vec![Tensor::f32(vec![count, n, k], form.unpack_all(bytes))];
    let mut weights = vec![Weight::Packed(form, bytes.to_vec())];
    for t in scales {
        floats.push(t.clone());
        weights.push(Weight::Floats(t.clone()));
    }
    let want = run(g, &floats, 0, ins).unwrap();
    let got = run_on(plan, settings, &weights, ins);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    assert_cos(got, want, 0.99999, case); // A scaled output keeps its cosine.
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    assert!(err <= 1e-4 * norm, "{case}: error {}", (err / norm).sqrt());
}

const PG: &str = "tm_pick_group";
const PT: &str = "tm_pick_turn_x";
const RED: &str = "tm_pick_reduce";
const K_MIN: &str = "picked_trellis_metal:grp_split_min_k=256";
/// Each way's launches, by book.
const GRP: &[&str] = &[PG, "tm_pickgrp_pmcgx_t"];
const GRP2: &[&str] = &[PG, "tm_pickgrp2_pmcgx_t"];
const GRP_K3: &[&str] = &[PG, "tm_pickgrp_pmcgx_k3_t"];
const GRP_GEN: &[&str] = &[PG, "tm_pickgrp_gen"];
const GRP_P1X: &[&str] = &[PG, "tm_pickgrp_pmul1x_t"];
const PF16: &[&str] = &[PG, PT, "tm_pickmix_pf16_pmcgx_t"];
const PF32: &[&str] = &[PG, PT, "tm_pickmix_pf32_pmcgx_t"];
const PF64: &[&str] = &[PG, PT, "tm_pickmix_pf64_pmcgx_t"];
const PF32_GEN: &[&str] = &[PG, "tm_pick_pf32_gen"];
const PF16_P1X: &[&str] = &[PG, PT, "tm_pickmix_pf16_pmul1x_t"];
const PF32_P1X: &[&str] = &[PG, PT, "tm_pickmix_pf32_pmul1x_t"];

/// Hits nr = 1..4 across 32 rows.
const GRP_IDS: [u32; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6,
];
/// Grouped split-K knobs for uneven K=1408.
const GRP_SK_KNOBS: [[&str; 2]; 2] = [
    ["picked_trellis_metal:grp_splits=2", K_MIN],
    ["picked_trellis_metal:grp_splits=4", K_MIN],
];

#[test]
fn metal_picked_matches_cpu() {
    let Some(settings) = any_gpu() else {
        return;
    };
    const GRP_COUNT: usize = 24;
    const TX: [[&str; 2]; 3] = [
        ["tm_picktx16_pmcgx_t", "tm_picktx16_pmul1x_t"],
        ["tm_picktx32_pmcgx_t", "tm_picktx32_pmul1x_t"],
        ["tm_picktx_pmcgx_t", "tm_picktx_pmul1x_t"],
    ];
    let mut draws = Noise(53);
    let su_all = draws.tensor(vec![GRP_COUNT, INP]);
    let sv_all = draws.tensor(vec![GRP_COUNT, OUT]);
    let few = |t: &Tensor, w, c| Tensor::f32(vec![c, w], t.floats().unwrap()[..c * w].to_vec());
    let (su_few, sv_few) = (few(&su_all, INP, COUNT), few(&sv_all, OUT, COUNT));
    let (su7, sv7) = (few(&su_all, INP, 7), few(&sv_all, OUT, 7));
    let signs = draws.tensor(vec![OUT]);
    for side in [1u32, INPUT_SIDE] {
        for (count, mixed, rotated, post, repeat, rows, skew, want_entries) in [
            (COUNT, true, true, 0, 1, 5usize, 0u8, &[MIXED][..]),
            (COUNT, true, true, 1, 1, 5, 0, &[MIXED]),
            (COUNT, true, true, 2, 2, 5, 0, &[MIXED]),
            (COUNT, true, false, 0, 1, 5, 0, &[GENERAL]),
            (COUNT, false, true, 1, 2, 5, 0, &["tm_pick_pmcgx_k3_t"]),
            (COUNT, false, false, 0, 1, 5, 0, &[GENERAL]),
            (GRP_COUNT, true, true, 0, 1, 32, 2, GRP),
            (GRP_COUNT, true, true, 1, 1, 32, 2, GRP),
            (GRP_COUNT, true, true, 2, 4, 8, 2, GRP),
            (GRP_COUNT, true, false, 0, 1, 32, 2, GRP_GEN),
            (GRP_COUNT, false, true, 1, 4, 8, 2, GRP_K3),
            (GRP_COUNT, false, false, 0, 1, 32, 2, GRP_GEN),
            (COUNT, true, true, 0, 1, 64, 0, PF16),
            (COUNT, true, true, 0, 1, 64, 1, PF16),
            (COUNT, true, true, 1, 2, 40, 0, PF32),
            (COUNT, true, true, 2, 2, 40, 0, PF32),
            (COUNT, true, true, 2, 2, 40, 1, PF32),
            (COUNT, false, true, 0, 2, 128, 0, PF64),
            (COUNT, true, true, 1, 2, 128, 1, PF64),
            (COUNT, true, true, 1, 2, 128, 0, PF64),
            (COUNT, false, false, 0, 1, 80, 0, PF32_GEN),
            (COUNT, true, true, 2, 2, 5, 0, &["tm_pickmix_pmul1x_t"]),
            (GRP_COUNT, true, true, 1, 1, 32, 2, GRP_P1X),
            (GRP_COUNT, true, true, 0, 1, 64, 0, PF16_P1X),
            (COUNT, true, true, 2, 2, 40, 1, PF32_P1X),
            // Seven experts with 1..64 rows hit every tile height.
            (7, false, true, 0, 1, 228, 3, PF64),
        ] {
            let pmul1x = want_entries.iter().any(|e| e.contains("pmul1x"));
            let names = [
                ["trellis_k3_pmcgx", "trellis_k3_pmul1x"],
                ["trellis_mix_pmcgx", "trellis_mix_pmul1x"],
            ];
            let form_name = names[usize::from(mixed)][usize::from(pmul1x)];
            let bytes = pack_codes(form_name, [INP, OUT], count, side, &mut draws);
            let form = named(form_name).unwrap();
            let g = picked_graph_experts(count, rotated, post, repeat);
            let x = draws.tensor(vec![rows, INP]);
            let id_vals: Vec<u32> = match skew {
                3 => [1usize, 16, 17, 33, 48, 49, 64]
                    .into_iter()
                    .enumerate()
                    .flat_map(|(e, c)| std::iter::repeat_n(e as u32, c))
                    .collect(),
                2 => GRP_IDS.to_vec(),
                1 => (0..rows * repeat)
                    .map(|i| usize::from(i >= 35) + usize::from(i >= 48) + usize::from(i >= 61))
                    .map(|v| v as u32)
                    .collect(),
                _ => (0..rows * repeat)
                    .map(|i| ((i * 3 + 1) % count) as u32)
                    .collect(),
            };
            let ins = picked_inputs(x, id_vals, [repeat, OUT], post, &mut draws);
            let (su, sv) = match count {
                7 => (&su7, &sv7),
                GRP_COUNT => (&su_all, &sv_all),
                _ => (&su_few, &sv_few),
            };
            let device = Device::guess(&settings).pinned(Pins::default().pin("codes", form));
            let mut legs = vec![(
                device.clone().without(form.suffixed("picked_metal_tx_t")),
                want_entries.to_vec(),
            )];
            if device.platform.limits.tensor_ops
                && want_entries.iter().any(|e| e.starts_with("tm_pickmix_pf"))
            {
                let bm64 = if device.platform.arch == "applegpu_g17d" {
                    24
                } else {
                    32
                };
                let tier = usize::from(rows * repeat > count * 16)
                    + usize::from(rows * repeat > count * bm64);
                legs.push((
                    device.without(form.suffixed("picked_metal_pf_t")),
                    vec![PG, PT, TX[tier][usize::from(pmul1x)]],
                ));
            }
            for (device, want_entries) in legs {
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                let case = format!("s={side} m={mixed} r={rotated} p={post} k={repeat} n={rows}");
                if device.platform.backend == "metal" {
                    assert_eq!(
                        entries(&plan),
                        want_for(&device, rows * repeat, &want_entries),
                        "{case}"
                    );
                }
                matches_cpu(
                    &settings,
                    plan,
                    &g,
                    (form, &bytes[..], [su, sv, &signs]),
                    &ins,
                    &case,
                );
            }
        }
    }
}

/// Adjusts expected entries for `applegpu_g17d` tuned defaults.
fn want_for<'a>(device: &Device, slots: usize, want: &[&'a str]) -> Vec<&'a str> {
    if device.platform.arch != "applegpu_g17d" {
        return want.to_vec();
    }
    let mut out = Vec::with_capacity(want.len() + 1);
    for &e in want {
        match e {
            "tm_pick_group" => out.push("tm_pick_group_ilpt"),
            "tm_pickgrp_pmul1xf16_k3_t" => out.extend([
                "tm_pick_turn_pg",
                if slots < 240 {
                    "tm_pg32txsg_w40_k3_t"
                } else {
                    "tm_pg32txsg_s16_k3_t"
                },
            ]),
            "tm_pickgrp_sk_pmul1xf16_k3_t" => out.extend([
                "tm_pick_turn_pg",
                if slots < 240 {
                    "tm_pg32sksg_w40_k3_t"
                } else {
                    "tm_pg32sksg_s16_k3_t"
                },
            ]),
            "tm_pickgrp_pmul1xf16_k4_t" => out.push("tm_pg32tx10_k4_t"),
            "tm_pickgrp_sk_pmul1xf16_k4_t" => out.push("tm_pg32sk10_k4_t"),
            "tm_picktx32_pmul1xf16_k3_t" => out.push("tm_picktx32_db32_fast_pmul1xf16_k3_t"),
            "tm_picktx_pmul1xf16_k3_t" => out.push("tm_picktx_db32_fast_pmul1xf16_k3_t"),
            _ => out.push(e),
        }
    }
    out
}

/// `[k, n]`, count, rows, repeat and post.
type Sizes = ([usize; 2], usize, usize, usize, u32);
/// Form, sizes, launches and tensor ops.
type Case<'a> = (&'a str, Sizes, &'a [&'a str], bool);
/// Runtime knobs and optional row IDs.
type Extra<'a> = (&'a [&'a str], Option<&'a [u32]>);

/// One rotated picked case, checked against the CPU.
fn check_case(settings: &Settings, c: Case<'_>, (knobs, ids): Extra<'_>, draws: &mut Noise) {
    let (form_name, ([k, n], count, rows, repeat, post), want, tensor) = c;
    let form = named(form_name).unwrap();
    let g = picked_graph_sized([k, n], count, true, post, repeat);
    let bytes = pack_codes(form_name, [k, n], count, INPUT_SIDE, draws);
    let su = draws.tensor(vec![count, k]);
    let sv = draws.tensor(vec![count, n]);
    let signs = draws.tensor(vec![n]);
    let x = draws.tensor(vec![rows, k]);
    let ids = match ids {
        Some(s) => s.to_vec(),
        None => (0..rows * repeat)
            .map(|i| ((i * 3 + 1) % count) as u32)
            .collect(),
    };
    let ins = picked_inputs(x, ids, [repeat, n], post, draws);
    let barred = ["picked_metal_tx_t", "picked_metal_pf_t"][usize::from(tensor)];
    let base = Device::guess(settings)
        .pinned(Pins::default().pin("codes", form))
        .without(form.suffixed(barred));
    let device = if knobs.is_empty() {
        base
    } else {
        tuned(&base, knobs)
    };
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
    let label = format!("{form_name} post={post} knobs={knobs:?} want={want:?}");
    assert_eq!(
        entries(&plan),
        want_for(&device, rows * repeat, want),
        "{label}"
    );
    let coded = (form, &bytes[..], [&su, &sv, &signs]);
    matches_cpu(settings, plan, &g, coded, &ins, &label);
}

/// Every picked way for `form`.
fn check_ways(form: &str, book: &str, seed: u64) {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let tensor_ops = Device::guess(&settings).platform.limits.tensor_ops;
    let mut draws = Noise(seed);
    let fixed_k = match (book, form.split('_').nth(1)) {
        ("mul1" | "pmcgx", Some(k @ ("k2" | "k3" | "k4"))) => Some(k),
        ("pmul1xf16", Some(k @ ("k2" | "k2p5" | "k3" | "k4"))) => Some(k),
        ("mul1f16", Some(k @ "k6")) => Some(k),
        ("q7x", Some(k @ ("k1" | "k1p25"))) => Some(k),
        _ => None,
    };
    let entry = |kind: &str| format!("tm_{kind}_{book}_t");
    let pick = |k: &str| fixed_k.map_or_else(|| entry(k), |w| format!("tm_{k}_{book}_{w}_t"));
    let direct = fixed_k.map_or_else(|| entry("pickmix"), |w| format!("tm_pick_{book}_{w}_t"));
    let [split, grp, grp_sk] = ["pick_sk", "pickgrp", "pickgrp_sk"].map(pick);
    let fixed_tx = fixed_k.filter(|_| book != "pmcgx");
    let tx_entry = |kind: &str| match fixed_tx {
        Some(k) if book != "mul1" || kind == "picktx" => format!("tm_{kind}_{book}_{k}_t"),
        _ => entry(kind),
    };
    let [tx16, tx32, tx64] = ["picktx16", "picktx32", "picktx"].map(tx_entry);
    let [pf16, pf32, pf64] = ["pf16", "pf32", "pf64"].map(|t| entry(&format!("pickmix_{t}")));
    let mut case = |io, count, rows, repeat, post, want: &[&str], tensor| {
        let c = (form, (io, count, rows, repeat, post), want, tensor);
        check_case(&settings, c, (&[], None), &mut draws);
    };
    let extra: &[u32] = if form == "trellis_k4_pmcgx" {
        &[3, 4, 6, 7, 8]
    } else {
        &[]
    };
    for post in [0, 5, 8] {
        if post < 8 || extra.contains(&post) {
            case([256, 256], 4, 2, 1, post, &[&direct], false);
            case([256, 256], 8, 4, 4, post, &[PG, &grp], false);
        }
    }
    let sk = [&split[..], RED];
    for &post in [0, 1, 2, 5].iter().chain(extra) {
        case([1408, 512], 8, 1, 8, post, &sk, false);
    }
    for &post in [2].iter().chain(extra) {
        case([256, 256], 8, 64, 1, post, &[PG, PT, &pf16], false);
    }
    for &post in [5].iter().chain(extra) {
        case([256, 256], 4, 80, 1, post, &[PG, PT, &pf32], false);
        case([256, 256], 4, 200, 1, post, &[PG, PT, &pf64], false);
        if tensor_ops {
            case([256, 256], 8, 64, 1, post, &[PG, PT, &tx16], true);
            case([256, 256], 4, 80, 1, post, &[PG, PT, &tx32], true);
            case([256, 256], 4, 200, 1, post, &[PG, PT, &tx64], true);
        }
    }
    let gsk = [PG, &grp_sk[..], RED];
    for knobs in GRP_SK_KNOBS {
        for &post in [0, 1, 2, 5].iter().chain(extra) {
            let c = (form, ([1408, 512], 8, 8, 4, post), &gsk[..], false);
            check_case(&settings, c, (&knobs, Some(&GRP_IDS)), &mut draws);
        }
    }
}

#[test]
fn mcg_matches_cpu() {
    check_ways("trellis_k2", "mcg", 0x51a7_2000);
    check_ways("trellis_k3", "mcg", 0x51a7_3000);
    check_ways("trellis_k4", "mcg", 0x51a7_4000);
}

#[test]
fn mul1_split_matches_cpu() {
    check_ways("trellis_k2_mul1", "mul1", 0x51a7_2001);
    check_ways("trellis_k3_mul1", "mul1", 0x51a7_3001);
    check_ways("trellis_k4_mul1", "mul1", 0x51a7_4001);
}

#[test]
fn pmul1x_f16_matches_cpu() {
    check_ways("trellis_k4_pmul1x_f16", "pmul1xf16", 0x9f16_0004);
    check_ways("trellis_k3_pmul1x_f16", "pmul1xf16", 0x9f16_0006);
    check_ways("trellis_k2_pmul1x_f16", "pmul1xf16", 0x9f16_0002);
    check_ways("trellis_k4p5_pmul1x_f16", "pmul1xf16", 0x9f16_0009);
    check_ways("trellis_k2p5_pmul1x_f16", "pmul1xf16", 0x9f16_0005);
    check_ways("trellis_k1p5_pmul1x_f16", "pmul1xf16", 0x9f16_0003);
    check_ways("trellis_k2p5_pmcgx", "pmcgx", 0x9f16_0105);
    check_ways("trellis_k4_pmcgx", "pmcgx", 0x9f16_0108);
    check_ways("trellis_k1p5_pmul1x", "pmul1x", 0x9f16_0203);
}

#[test]
fn grp_sk_matches_cpu() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut draws = Noise(0x9f16_5c00);
    // In-rank (nr=1..4) plus off-rank (>= count=8) IDs.
    let mut off_ids = GRP_IDS;
    (off_ids[4], off_ids[7], off_ids[13]) = (8, 99, 8);
    let mix = [PG, "tm_pickgrp_sk_pmcgx_t", RED];
    let k3 = [PG, "tm_pickgrp_sk_pmul1xf16_k3_t", RED];
    for knobs in GRP_SK_KNOBS {
        for post in [0, 1, 2, 5] {
            for (form, want, ids) in [
                ("trellis_mix_pmcgx", &mix[..], &GRP_IDS[..]),
                ("trellis_k3_pmul1x_f16", &k3[..], &off_ids[..]),
            ] {
                let c = (form, ([1408, 512], 8, 8, 4, post), want, false);
                check_case(&settings, c, (&knobs, Some(ids)), &mut draws);
            }
        }
    }
}

#[test]
fn pg32_db_matches_cpu() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    if !Device::guess(&settings).platform.limits.tensor_ops {
        return;
    }
    // Every tile height class plus off-rank rows.
    let tall: Vec<u32> = [1usize, 2, 3, 4, 5, 16, 17, 32, 37, 18]
        .into_iter()
        .enumerate()
        .flat_map(|(e, rows)| std::iter::repeat_n(e as u32, rows))
        .collect();
    let ids: Vec<u32> = (0..135).map(|i| tall[i * 7 % 135]).collect();
    let mut draws = Noise(0x9f16_3204);
    let (k_pf, k_bm) = (
        format!("{RULE}:pf_min_rows=2048"),
        format!("{RULE}:pg_tx_bm=32"),
    );
    for (s10, ws, tx, sk) in [
        (4u8, 1u8, "tm_pg32tx_db_k3_t", "tm_pg32sk_db_k3_t"),
        (5, 1, "tm_pg32txsg_s16_k3_t", "tm_pg32sksg_s16_k3_t"),
        (5, 4, "tm_pg32txsg_w40_k3_t", "tm_pg32sksg_w40_k3_t"),
    ] {
        let s10_k = format!("{RULE}:pg_tx_s10={s10}");
        let ws_k = format!("{RULE}:pg_ws32={ws}");
        for (splits, post) in [(1, 0), (1, 2), (2, 0), (4, 2)] {
            let sk_k = format!("{RULE}:grp_splits={splits}");
            let knobs = [&*k_pf, &k_bm, &s10_k, &ws_k, &sk_k, K_MIN];
            let want: &[&str] = match (s10, splits > 1) {
                (5, true) => &[PG, "tm_pick_turn_pg", sk, RED],
                (5, false) => &[PG, "tm_pick_turn_pg", tx],
                (_, true) => &[PG, sk, RED],
                (_, false) => &[PG, tx],
            };
            let c = (
                "trellis_k3_pmul1x_f16",
                ([1408, 512], 9, 45, 3, post),
                want,
                true,
            );
            check_case(&settings, c, (&knobs, Some(&ids)), &mut draws);
        }
    }
}

#[test]
fn mul1_f16_matches_cpu() {
    check_ways("trellis_k2_mul1_f16", "mul1f16", 0x51a7_0205);
    check_ways("trellis_k3_mul1_f16", "mul1f16", 0x51a7_0305);
    check_ways("trellis_k4_mul1_f16", "mul1f16", 0x51a7_0405);
    check_ways("trellis_k5_mul1_f16", "mul1f16", 0x51a7_0505);
    check_ways("trellis_k6_mul1_f16", "mul1f16", 0x51a7_0605);
}

#[test]
fn q7x_matches_cpu() {
    check_ways("trellis_k0p75_q7x", "q7x", 0x51a7_0306);
    check_ways("trellis_k1_q7x", "q7x", 0x51a7_0406);
    check_ways("trellis_k1p25_q7x", "q7x", 0x51a7_0506);
}

#[test]
fn compact_scales() {
    use tessera_rule_cases::testing::trellis::{MoeSpec, low, moe_graph, set_knobs};
    use tessera_rule_cases::testing::{check_compact_parity, compact_scale_pins};
    let spec = MoeSpec {
        bf16_io: false,
        ..Default::default()
    };
    let (fname, g) = ("trellis_k3_mul1", moe_graph(spec, None));
    let base = Device::guess(&host()).pinned(compact_scale_pins(fname, false));
    let gsk = [
        "group_min_rows=4",
        "pf_min_rows=64",
        "grp_splits=2",
        "grp_split_min_k=256",
    ];
    let cases: &[(usize, &str, &[&str])] = &[
        (1, RULE, &["dec_splits=1", "group_min_rows=16"]),
        (1, RULE, &["dec_splits=2", "group_min_rows=16"]),
        (8, RULE, &["group_min_rows=4", "pf_min_rows=64"]),
        (8, RULE, &gsk),
        (64, RULE, &["pf_min_rows=16", "pf_density=1"]),
    ];
    for tx in [false, true] {
        for &(rows, _, knobs) in cases {
            let mut plat = apple();
            plat.limits.tensor_ops = tx;
            let mut dev = base.clone().on(plat);
            set_knobs(&mut dev, RULE, knobs.iter().copied());
            let pl = low(&g, rows as u64, &dev);
            assert!(
                pl.steps.iter().any(|s| s.rule == RULE)
                    && pl.steps.iter().all(|s| s.kernel.name() != "widen")
            );
        }
    }
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut plat = apple();
    plat.limits.tensor_ops = Device::guess(&settings).platform.limits.tensor_ops;
    check_compact_parity(&(settings.clone(), plat.clone()), spec, fname, cases);
    if plat.limits.tensor_ops {
        plat.limits.tensor_ops = false;
        check_compact_parity(&(settings, plat), spec, fname, &cases[4..]);
    }
}

#[test]
fn picked_a8_dispatch() {
    let (f, m5) = (named("trellis_k2p5_pmul1x_f16").unwrap(), m5_max());
    let g = picked_graph_sized([512, 128], 4, true, 0, 1);
    let g2 = picked_graph_sized([5120, 128], 2, true, 0, 1);
    let base = Device::guess(&host())
        .on(m5.clone())
        .pinned(Pins::default().pin("codes", f))
        .without(f.suffixed("picked_metal_pf_t"));
    let mut a8 = base.clone();
    a8.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
    let pe = |gr: &Graph, d: &Device| entries(&lower(gr, 0, &[(Rows, 200)], d).unwrap());
    let tk = |d: &Device, ks: &[&str]| {
        let v: Vec<_> = ks.iter().map(|s| format!("{RULE}:{s}")).collect();
        tuned(d, &v)
    };
    let (tok, pb, trn) = ("tm_picka8_prep_tok", "tm_picka8_prep_blk", "tm_pick_turn_x");
    let (e0, s1) = (&[][..], &["a8_scale=1"][..]);
    let off = &["tx_bm128_per_expert=0"][..];
    for (gr, d, ks, w) in [
        (&g, &base, e0, [trn, "tm_picktx_pmul1xf16_k2p5_t"]),
        (&g, &a8, e0, [tok, "tm_picktx_a8tok_k2p5"]),
        (&g, &a8, s1, [pb, "tm_picktx32_a8blk_k2p5"]),
        (&g2, &a8, e0, [tok, "tm_picktx128_a8tok_k2p5"]),
        (&g2, &a8, off, [tok, "tm_picktx_a8tok_k2p5"]),
        (&g2, &base, e0, [trn, "tm_picktx_pmul1xf16_k2p5_t"]),
    ] {
        assert_eq!(pe(gr, &tk(d, ks))[1..], w);
    }
    let (mut no_tx, mut g17d) = (m5.clone(), m5);
    (no_tx.limits.tensor_ops, g17d.arch) = (false, "applegpu_g17d".into());
    assert!(!pe(&g, &a8.on(no_tx)).iter().any(|e| e.contains("a8")));
    let k3 = named("trellis_k3_pmul1x_f16").unwrap();
    let mut g17a = Device::guess(&host())
        .on(g17d)
        .pinned(Pins::default().pin("codes", k3));
    g17a.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
    let p0 = picked_graph_sized([2048, 2048], 4, true, 0, 1);
    let ftok = "tm_picka8_prep_fast";
    let leg = &["a8_prep_fast=0"][..];
    for (gr, r, ks, w, sb) in [
        (&p0, 256, e0, [ftok, "tm_picktx_a8tok_k3"], (8_704, 64)),
        (&p0, 256, s1, [pb, "tm_picktx32_a8blk_k3"], (18_816, 32)),
        (&g2, 200, e0, [ftok, "tm_picktx128_a8tok_k3"], (9_216, 128)),
        (&g2, 200, leg, [tok, "tm_picktx128_a8tok_k3"], (9_216, 128)),
    ] {
        let p = lower(gr, 0, &[(Rows, r)], &tk(&g17a, ks)).unwrap();
        assert_eq!(entries(&p), ["tm_pick_group_ilpt", w[0], w[1]]);
        let st: Vec<_> = p.steps.iter().filter(|s| s.rule == RULE).collect();
        let k = &st[2].kernel;
        assert_eq!(
            (k.name(), k.needs().group_bytes, k.sizes()[5]),
            (k3.suffixed("picked_metal_a8_t"), sb.0, sb.1)
        );
        assert!(st[1..3].iter().all(|s| {
            matches!(
                s.kernel.launches(s)[0].shape,
                Shape::Indirect { threads: 256, .. }
            )
        }));
    }
}
