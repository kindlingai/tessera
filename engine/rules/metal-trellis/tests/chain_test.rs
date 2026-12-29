//! Lowering and parity tests for MoE and SwiGLU fusions.

use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::named;
use tessera_lower::{Arg, Backend, Device, Pins, Plan, Platform, Shape, Weight};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::trellis::{
    MoeFix, MoeSpec, entries, low, moe_dev, moe_graph, moe_pins, set_knobs,
};
use tessera_rule_cases::testing::{assert_cos, codes, gpu_runs, mock_platform, run_on, tuned};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_trace::{
    Act, DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Vector, Weights,
};

const PICKED: &str = "picked_trellis_metal";
const DENSE: &str = "trellis_metal";
const K3: &str = "trellis_k3_pmul1x_f16";
const K4: &str = "trellis_k4_pmul1x_f16";

fn g17d_plat() -> Platform {
    let mut p = mock_platform("metal", "applegpu_g17d", "Apple M5 Ultra");
    p.units = 80;
    p.bandwidth = 1228e9;
    p.limits.tensor_ops = true;
    p
}

#[derive(Weights)]
struct SwigluW {
    #[shape(Hidden, Ffn)]
    gate: Linear,
    #[shape(Hidden)]
    g_su: Vector,
    #[shape(Ffn)]
    g_sv: Vector,
    #[shape(Hidden, Ffn)]
    up: Linear,
    #[shape(Hidden)]
    u_su: Vector,
    #[shape(Ffn)]
    u_sv: Vector,
    #[shape(Ffn, Hidden)]
    down: Linear,
    #[shape(Ffn)]
    d_su: Vector,
    #[shape(Hidden)]
    d_sv: Vector,
}

fn swiglu_graph(k: usize, ffn: usize, limit: Option<f32>, rotated: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Hidden, k as u64),
        Dim::fixed(Ffn, ffn as u64),
    ]);
    let w: SwigluW = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let proj = |inp: &tessera_trace::Tensor, lin: &Linear, su: &Vector, sv: &Vector| {
        if rotated {
            inp.mul_vector(su)
                .hadamard(128)
                .matmul(lin)
                .hadamard(128)
                .mul_vector(sv)
        } else {
            inp.matmul(lin)
        }
    };
    let g = proj(&x, &w.gate, &w.g_su, &w.g_sv);
    let u = proj(&x, &w.up, &w.u_su, &w.u_sv);
    let inner = match limit {
        Some(lim) => g.min(lim).act(Act::Silu).mul(&u.min(lim).max(-lim)),
        None => g.act(Act::Silu).mul(&u),
    };
    let out = proj(&inner, &w.down, &w.d_su, &w.d_sv);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn pg_chain_lowering() {
    let plat = g17d_plat();
    let dev = moe_dev(&plat, tessera_lower::Compute::Exact, K3, false);
    let spec = MoeSpec {
        experts: 384,
        top_k: 6,
        hidden: 5120,
        ffn: 2304,
        out_dim: 5120,
        clamp: Some(10.0),
        bf16_io: false,
        bf16_w: false,
        mix_axis: None,
        ..Default::default()
    };
    let g = moe_graph(spec, None);
    let (ilpt, pg2, sk, tx, rot, r2, gusk) = (
        "tm_pick_group_ilpt",
        "tm_pick_turn_pg2",
        "tm_pg32sksg_s16_k3_t",
        "tm_pg32txsg_s16_k3_t",
        "tm_pg32txrot_s16_k3_t",
        "tm_pick_redturn2",
        "tm_pg32gusk_s16_k3_t",
    );
    let (w40_sk, w40_tx, w40_gusk) = (
        "tm_pg32sksg_w40_k3_t",
        "tm_pg32txsg_w40_k3_t",
        "tm_pg32gusk_w40_k3_t",
    );
    let arg_u32 = |a: &Arg| match a {
        Arg::Value(b) => u32::from_ne_bytes(b.as_slice().try_into().unwrap()),
        _ => panic!("expected u32 count arg"),
    };
    let tk = |ks: &[&str]| {
        let v: Vec<_> = ks.iter().map(|s| format!("{PICKED}:{s}")).collect();
        tuned(&dev, &v)
    };
    let ihf_slots = |p: &Plan| {
        let s0 = p.steps.iter().find(|s| s.rule == PICKED).unwrap();
        let a = &s0.kernel.launches(s0)[0].args;
        (arg_u32(&a[6]), arg_u32(&a[10]))
    };
    let shape_at = |p: &Plan, i: usize| {
        let s = p.steps.iter().filter(|s| s.rule == PICKED).nth(i).unwrap();
        s.kernel.launches(s)[0].shape
    };
    let nblk = (spec.ffn / 128) as u32;
    // Default g17d crosses over: w40 (<240 rows), s16 (>=240 rows).
    let m_ks: &[(u64, usize)] = &[
        (3, 4),
        (5, 4),
        (6, 4),
        (12, 4),
        (16, 2),
        (20, 2),
        (24, 2),
        (32, 2),
        (39, 2),
        (40, 2),
        (56, 2),
        (72, 1),
    ];
    for &(m, want_ks) in m_ks {
        let p = low(&g, m, &dev);
        let low_r = (m as usize) * spec.top_k < 240;
        let (want_gu, want_dn, want_sm) = if low_r {
            (w40_gusk, w40_tx, 20_480)
        } else {
            (gusk, tx, 16_384)
        };
        assert_eq!(
            entries(&p, |r| r == PICKED),
            [ilpt, pg2, want_gu, r2, want_dn],
            "m={m}"
        );
        let ps: Vec<_> = p.steps.iter().filter(|s| s.rule == PICKED).collect();
        for (i, th) in [(1, 128), (2, 256), (3, 128), (4, 256)] {
            assert!(matches!(shape_at(&p, i), Shape::Indirect { threads, .. } if threads == th));
        }
        assert_eq!(ps[2].kernel.sizes()[3], want_ks, "m={m} ks_gu");
        assert_eq!(
            (
                ps[2].kernel.needs().group_bytes,
                ps[4].kernel.needs().group_bytes
            ),
            (want_sm, want_sm)
        );
        assert_eq!(ihf_slots(&p), (2 * nblk * want_ks as u32, nblk), "m={m}");
    }
    // Explicit pg_ws32 overrides row-aware crossover in both directions.
    assert_eq!(
        entries(&low(&g, 20, &tk(&["pg_ws32=1"])), |r| r == PICKED),
        [ilpt, pg2, gusk, r2, tx]
    );
    assert_eq!(
        entries(&low(&g, 40, &tk(&["pg_ws32=4"])), |r| r == PICKED),
        [ilpt, pg2, w40_gusk, r2, w40_tx]
    );
    // Explicit pg_ws32=0 and pg_lpt=0 restore 20 KB baseline.
    let p_ws40 = low(&g, 20, &tk(&["pg_ws32=0", "pg_lpt=0"]));
    assert_eq!(
        entries(&p_ws40, |r| r == PICKED),
        [
            "tm_pick_group_ihf",
            pg2,
            "tm_pg32gusk_k3_t",
            r2,
            "tm_pg32txsg_k3_t"
        ]
    );
    let ps40: Vec<_> = p_ws40.steps.iter().filter(|s| s.rule == PICKED).collect();
    assert_eq!(
        (
            ps40[2].kernel.needs().group_bytes,
            ps40[4].kernel.needs().group_bytes
        ),
        (20_480, 20_480)
    );
    // Knob grp_split_gu=1 scales fused gate+up split-K width by 2x.
    let d_gu = tk(&["grp_split_gu=1"]);
    for (m, want_ks) in [(5u64, 4usize), (16, 2), (24, 1), (48, 1), (64, 1)] {
        let p = low(&g, m, &d_gu);
        let ps: Vec<_> = p.steps.iter().filter(|s| s.rule == PICKED).collect();
        assert_eq!(ps[2].kernel.sizes()[3], want_ks, "grp_split_gu m={m}");
    }
    // Explicit pg_gu_fuse=1 at M=72 uses separate tx and rot.
    let fuse1 = tk(&["pg_gu_fuse=1"]);
    let p72_f1 = low(&g, 72, &fuse1);
    assert_eq!(entries(&p72_f1, |r| r == PICKED), [ilpt, pg2, tx, rot, tx]);
    assert_eq!(ihf_slots(&p72_f1), (nblk, 0));
    // Explicit pg_gu_fuse=2 matches default (indirect and direct grid).
    assert_eq!(
        entries(&low(&g, 72, &tk(&["pg_gu_fuse=2"])), |r| r == PICKED),
        [ilpt, pg2, gusk, r2, tx]
    );
    let p72_f2d = low(&g, 72, &tk(&["pg_gu_fuse=2", "indirect_dispatch=0"]));
    assert_eq!(
        entries(&p72_f2d, |r| r == PICKED),
        ["tm_pick_group_lpt", pg2, gusk, r2, tx]
    );
    assert!(
        matches!(shape_at(&p72_f2d, 2), Shape::Grid { across, threads: 256, .. } if across == (2 * nblk) as usize)
    );
    assert!(
        matches!(shape_at(&p72_f2d, 3), Shape::Grid { across, threads: 128, .. } if across == nblk as usize)
    );
    // Unfused pg_gu_fuse=0 preserves separate s10=5 A/B paths.
    let unf = tk(&["pg_gu_fuse=0"]);
    assert_eq!(
        entries(&low(&g, 20, &unf), |r| r == PICKED),
        [ilpt, pg2, w40_sk, w40_sk, r2, w40_tx]
    );
    assert_eq!(
        entries(&low(&g, 40, &unf), |r| r == PICKED),
        [ilpt, pg2, sk, sk, r2, tx]
    );
    assert_eq!(
        entries(&low(&g, 72, &unf), |r| r == PICKED),
        [ilpt, pg2, tx, rot, tx]
    );
    // Mix-wrapped MoE lowers identically with one group and turn.
    let g_mix = moe_graph(
        MoeSpec {
            mix_axis: Some(1),
            ..spec
        },
        None,
    );
    assert_eq!(
        entries(&low(&g_mix, 20, &dev), |r| r == PICKED),
        [ilpt, pg2, w40_gusk, r2, w40_tx]
    );
    // Indirect-off preserves chain with direct grids.
    let p_dir = low(&g, 20, &tk(&["indirect_dispatch=0"]));
    assert_eq!(
        entries(&p_dir, |r| r == PICKED),
        ["tm_pick_group_lpt", pg2, w40_gusk, r2, w40_tx]
    );
    // Knob pg_chain=0 restores standalone unfused schedule for A/B testing.
    let e_off = entries(&low(&g, 20, &tk(&["pg_chain=0"])), |r| r == PICKED);
    assert_eq!(e_off.iter().filter(|&&e| e == ilpt).count(), 2);
    assert_eq!(e_off.iter().filter(|&&e| e == "tm_pick_turn_pg").count(), 3);
    // Plain and softcap SwiGLU chains fuse identically.
    for (clamp, softcap) in [(None, None), (None, Some(3.5))] {
        let gs = moe_graph(
            MoeSpec {
                clamp,
                softcap,
                ..spec
            },
            None,
        );
        assert_eq!(
            entries(&low(&gs, 20, &dev), |r| r == PICKED),
            [ilpt, pg2, w40_gusk, r2, w40_tx]
        );
        assert_eq!(
            entries(&low(&gs, 72, &dev), |r| r == PICKED),
            [ilpt, pg2, gusk, r2, tx]
        );
        assert_eq!(
            entries(&low(&gs, 72, &fuse1), |r| r == PICKED),
            [ilpt, pg2, tx, rot, tx]
        );
    }
    // Split-K down also chains cleanly via slot 2.
    let g_dsk = moe_graph(
        MoeSpec {
            hidden: 1408,
            ffn: 1408,
            out_dim: 512,
            ..spec
        },
        None,
    );
    let mut d_dsk = dev.clone();
    set_knobs(&mut d_dsk, PICKED, ["grp_splits=2", "grp_split_min_k=256"]);
    assert_eq!(
        entries(&low(&g_dsk, 8, &d_dsk), |r| r == PICKED),
        [ilpt, pg2, w40_gusk, r2, w40_sk, "tm_pick_reduce"]
    );
    // Verify ws32, swiz4, BM=16/64, and lpt4/lpts lowering.
    type Case<'a> = ([usize; 3], [u8; 3], [usize; 2], u32, [&'a str; 2]);
    #[rustfmt::skip]
    let cases: &[Case<'_>] = &[
        ([32, 10_240, 10_240], [2, 0, 1], [256, 256], 2, ["_s10", "_s10"]),
        ([32, 10_240, 10_240], [3, 0, 1], [128, 256], 4, ["_bn64", "_s10"]),
        ([32, 20_480, 20_480], [4, 0, 1], [256, 256], 2, ["_w40", "_w40"]),
        ([32, 16_384, 16_384], [5, 0, 1], [256, 256], 2, ["_s16p", "_s16p"]),
        ([32, 20_480, 20_480], [6, 0, 2], [256, 256], 2, ["_w40p", "_w40p"]),
        ([32, 16_384, 16_384], [5, 1, 3], [256, 256], 2, ["_s16p4", "_s16p4"]),
        ([32, 10_240, 10_240], [7, 0, 1], [128, 128], 4, ["_bn64p", "_sg4w40"]),
        ([32, 12_288, 12_288], [8, 0, 1], [256, 256], 2, ["_kc16", "_kc16"]),
        ([16, 10_240, 10_240], [7, 0, 1], [128, 128], 4, ["_bn64p", "_sg4w40"]),
        ([64, 16_384, 16_384], [5, 0, 2], [256, 256], 2, ["_s16p", "_s16p"]),
        ([64, 10_240, 16_384], [7, 0, 2], [128, 256], 4, ["_bn64p", "_s16p"]),
    ];
    let grps = [
        "tm_pick_group_ihf",
        ilpt,
        "tm_pick_group_ilpt4",
        "tm_pick_group_ilpts",
    ];
    for &([bm, gsm, dsm], [ws32, sw4, lpt], [g_th, d_th], mul, [gs, ds]) in cases {
        let grp = grps[lpt as usize];
        let (ge, de, ske) = (
            format!("tm_pg{bm}gusk{gs}_k3_t"),
            format!("tm_pg{bm}txsg{ds}_k3_t"),
            format!("tm_pg{bm}sksg{gs}_k3_t"),
        );
        let ks = [
            format!("pg_tx_bm={bm}"),
            format!("pg_ws32={ws32}"),
            format!("pg_swiz4={sw4}"),
            format!("pg_lpt={lpt}"),
        ];
        let kr: Vec<&str> = ks.iter().map(String::as_str).collect();
        let p = low(&g, 20, &tk(&kr));
        assert_eq!(entries(&p, |r| r == PICKED), [grp, pg2, &ge, r2, &de]);
        let ps: Vec<_> = p.steps.iter().filter(|s| s.rule == PICKED).collect();
        assert_eq!(
            (
                ps[2].kernel.needs().group_bytes,
                ps[4].kernel.needs().group_bytes
            ),
            (gsm, dsm)
        );
        assert!(matches!(shape_at(&p, 2), Shape::Indirect { threads, .. } if threads == g_th));
        assert!(matches!(shape_at(&p, 4), Shape::Indirect { threads, .. } if threads == d_th));
        assert_eq!(ihf_slots(&p), (mul * nblk * 2, nblk));
        let mut ko = vec!["pg_chain=0"];
        ko.extend_from_slice(&kr);
        let es_off = entries(&low(&g, 20, &tk(&ko)), |r| r == PICKED);
        assert!(es_off.contains(&ske.as_str()) && es_off.contains(&de.as_str()));
    }
    let p_dn2 = low(&g, 20, &tk(&["pg_ws32=3", "dn_splits=2"]));
    let dn2_want = [
        ilpt,
        pg2,
        "tm_pg32gusk_bn64_k3_t",
        r2,
        "tm_pg32sksg_bn64_k3_t",
        "tm_pick_reduce",
    ];
    assert_eq!(entries(&p_dn2, |r| r == PICKED), dn2_want);
    assert!(matches!(
        shape_at(&p_dn2, 4),
        Shape::Indirect { threads: 128, .. }
    ));
}

#[test]
fn dense_swiglu_lowering() {
    let f4 = named(K4).unwrap();
    let pins = Pins::default()
        .pin("gate", f4)
        .pin("up", f4)
        .pin("down", f4);
    let dev = Device::guess(&host())
        .on(g17d_plat())
        .favoring(DENSE)
        .pinned(pins);
    let g_c = swiglu_graph(5120, 2304, Some(10.0), true);
    let check = |p: &Plan, want: &str, max_red: usize, tag: &str| {
        let es = entries(p, |r| r == DENSE);
        assert!(es.contains(&want), "{tag}: {es:?}");
        assert!(
            es.iter().filter(|&&e| e == "tm_reduce").count() <= max_red,
            "{tag}: {es:?}"
        );
        assert!(
            p.steps.iter().all(|s| s.rule != "map"),
            "{tag}: unfused map"
        );
    };
    // Default g17d fuses gate+up k4_sg across M=5..64 with single M-tile.
    for (m, gu_e, dn_e) in [
        (
            5u64,
            "tm_densetx8_gu_sg_pmul1xf16_k4",
            "tm_densetx8_sg_pmul1xf16_k4",
        ),
        (
            12,
            "tm_densetx16_gu_sg_pmul1xf16_k4",
            "tm_densetx16_sg_pmul1xf16_k4",
        ),
        (
            16,
            "tm_densetx16_gu_sg_pmul1xf16_k4",
            "tm_densetx16_sg_pmul1xf16_k4",
        ),
        (
            20,
            "tm_densetx32_gu_sg_pmul1xf16_k4",
            "tm_densetx32_sg_pmul1xf16_k4",
        ),
        (
            40,
            "tm_densetx48_gu_sg_pmul1xf16_k4",
            "tm_densetx48_sg_pmul1xf16_k4",
        ),
        (
            64,
            "tm_densetx64_gu_sg_pmul1xf16_k4",
            "tm_densetx64_sg_pmul1xf16_k4",
        ),
    ] {
        let p = low(&g_c, m, &dev);
        check(&p, "tm_reduce_gated", 1, &format!("m={m}"));
        assert_eq!(
            entries(&p, |r| r == DENSE),
            ["tm_turn_in_pf2", gu_e, "tm_reduce_gated", dn_e, "tm_reduce"],
            "m={m}"
        );
    }
    // Legacy k4_sg=0 picks scalar d5 for M=5 down_proj over tm_densetx16.
    let leg_m5 = low(&g_c, 5, &tuned(&dev, &[format!("{DENSE}:k4_sg=0")]));
    assert_eq!(
        entries(&leg_m5, |r| r == DENSE),
        [
            "tm_pmul1xf16_k4_d5",
            "tm_pmul1xf16_k4_d5",
            "tm_reduce_gated",
            "tm_pmul1xf16_k4_d5",
            "tm_reduce"
        ]
    );
    // Unfused swiglu_gu_fuse=0 keeps separate k4_sg launches for A/B.
    let unf40 = low(
        &g_c,
        40,
        &tuned(&dev, &[format!("{DENSE}:swiglu_gu_fuse=0")]),
    );
    assert_eq!(
        entries(&unf40, |r| r == DENSE),
        [
            "tm_turn_in_pf",
            "tm_turn_in_pf",
            "tm_densetx48_sg_pmul1xf16_k4",
            "tm_densetx48_sg_pmul1xf16_k4",
            "tm_reduce_gated",
            "tm_densetx48_sg_pmul1xf16_k4",
            "tm_reduce",
        ]
    );
    for (m, want_sg) in [
        (72u64, "tm_densetx48_sg_pmul1xf16_k4"),
        (96, "tm_densetx48_sg_pmul1xf16_k4"),
        (128, "tm_densetx64_sg_pmul1xf16_k4"),
    ] {
        let p = low(&g_c, m, &dev);
        check(&p, "tm_turn_in_swiglu", 0, &format!("m={m}"));
        let es = entries(&p, |r| r == DENSE);
        assert_eq!(
            es.iter().filter(|&&e| e == want_sg).count(),
            3,
            "m={m}: {es:?}"
        );
    }
    let sk128 = tuned(&dev, &[format!("{DENSE}:tx_split_max_rows=128")]);
    for m in [72u64, 96] {
        assert_eq!(
            entries(&low(&g_c, m, &sk128), |r| r == DENSE),
            [
                "tm_turn_in_pf2",
                "tm_densetx48_gu_sg_pmul1xf16_k4",
                "tm_reduce_gated",
                "tm_densetx48_sg_pmul1xf16_k4",
                "tm_reduce",
            ],
            "sk128 m={m}"
        );
    }
    let p_off = low(&g_c, 40, &tuned(&dev, &[format!("{DENSE}:swiglu_chain=0")]));
    assert_eq!(
        entries(&p_off, |r| r == DENSE)
            .iter()
            .filter(|&&e| e == "tm_reduce")
            .count(),
        3
    );
    let g_plain = swiglu_graph(5120, 2304, None, false);
    let p_pl40 = low(&g_plain, 40, &dev);
    check(&p_pl40, "tm_reduce_gated", 1, "plain m=40");
    assert_eq!(
        entries(&p_pl40, |r| r == DENSE),
        [
            "tm_turn_in_pf",
            "tm_densetx48_gu_sg_pmul1xf16_k4",
            "tm_reduce_gated",
            "tm_densetx48_sg_pmul1xf16_k4",
            "tm_reduce",
        ]
    );
    check(
        &low(&g_plain, 72, &dev),
        "tm_turn_in_geglu",
        0,
        "plain m=72",
    );
}

#[test]
fn pg_chain_matches_cpu() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let dev0 = Device::guess(&settings);
    if !dev0.platform.limits.tensor_ops {
        return;
    }
    // Skewed routing hits nr=1..37 plus off-rank expert ids.
    let counts = [1usize, 2, 3, 4, 5, 8, 12, 16, 17, 32, 37];
    let experts = counts.len();
    let mut id_vals: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c))
        .collect();
    id_vals.extend([experts as u32, experts as u32 + 3, experts as u32]);
    let top_k = 2usize;
    let m_rows = id_vals.len() / top_k;
    let mut rng = Noise(0x7a1c_0001);
    let base = dev0
        .with_compute(tessera_lower::Compute::Exact)
        .pinned(moe_pins(K3, false));
    let mk_dev = |[bm, fuse, ks, dn_ks, max_n, ind, ws32, lpt, sw4]: [usize; 9]| {
        let mut dev = base.clone();
        set_knobs(
            &mut dev,
            PICKED,
            [
                "pf_min_rows=2048",
                &format!("pg_tx_bm={bm}"),
                "pg_tx_s10=5",
                &format!("pg_gu_fuse={fuse}"),
                &format!("pg_ws32={ws32}"),
                &format!("pg_lpt={lpt}"),
                &format!("pg_swiz4={sw4}"),
                "group_heavy_first=1",
                "grp_split_min_k=256",
                &format!("grp_split_max_n={max_n}"),
                &format!("grp_splits={ks}"),
                &format!("dn_splits={dn_ks}"),
                &format!("indirect_dispatch={ind}"),
            ],
        );
        dev
    };

    for (clamp, softcap, dims) in [
        (Some(10.0), None, [512usize, 256, 512]),
        (None, None, [512, 256, 512]),
        (None, Some(3.5), [512, 256, 512]),
        (Some(10.0), None, [512, 512, 256]),
    ] {
        let spec = MoeSpec {
            experts,
            top_k,
            hidden: dims[0],
            ffn: dims[1],
            out_dim: dims[2],
            clamp,
            softcap,
            bf16_io: false,
            bf16_w: false,
            mix_axis: None,
            ..Default::default()
        };
        let g = moe_graph(spec, None);
        let fix = MoeFix::make(spec, K3, INPUT_SIDE, false, [0.5, 0.5, 0.5], &mut rng);
        let ins = vec![
            rng.tensor(vec![m_rows, dims[0]]),
            Tensor::u32(vec![m_rows, top_k], id_vals.clone()),
        ];
        let want = run(&g, &fix.ref_w, 0, &ins).unwrap().remove(0);
        let want_f = want.floats().unwrap();
        #[rustfmt::skip]
        let cfgs: &[[usize; 9]] = &[
            [32, 0, 1, 1, 512, 1, 1, 1, 0], [32, 0, 2, 1, 256, 1, 1, 1, 0],
            [32, 1, 1, 1, 512, 1, 1, 1, 0], [32, 1, 2, 1, 256, 1, 1, 1, 0],
            [32, 1, 4, 1, 256, 1, 1, 1, 0], [32, 1, 2, 1, 512, 1, 1, 1, 0],
            [32, 1, 2, 1, 256, 0, 1, 1, 0], [32, 2, 1, 1, 512, 1, 1, 1, 0],
            [32, 2, 1, 1, 512, 0, 1, 1, 0], [32, 2, 2, 1, 256, 1, 1, 0, 0],
            [32, 2, 2, 1, 256, 1, 0, 0, 0], [32, 0, 1, 1, 512, 1, 0, 0, 0],
            [32, 2, 2, 1, 256, 1, 2, 1, 0], [32, 0, 2, 1, 256, 1, 2, 1, 0],
            [32, 0, 1, 1, 512, 1, 2, 1, 0], [32, 2, 2, 1, 256, 1, 3, 1, 0],
            [32, 2, 2, 2, 256, 1, 3, 1, 0], [32, 2, 2, 1, 256, 0, 3, 1, 0],
            [32, 2, 2, 1, 256, 1, 4, 1, 0], [32, 2, 2, 1, 256, 1, 5, 1, 0],
            [32, 2, 2, 1, 256, 1, 6, 2, 0], [32, 2, 2, 1, 256, 1, 5, 2, 1],
            [32, 0, 1, 1, 512, 1, 6, 3, 1], [32, 2, 2, 1, 256, 1, 7, 1, 0],
            [32, 0, 1, 1, 512, 1, 7, 1, 0], [32, 2, 2, 2, 256, 1, 7, 2, 0],
            [32, 2, 2, 1, 256, 1, 8, 1, 0], [32, 0, 1, 1, 512, 1, 8, 1, 0],
            [16, 2, 2, 1, 256, 1, 1, 1, 0], [16, 0, 2, 1, 256, 1, 1, 1, 0],
            [16, 2, 2, 1, 256, 1, 2, 1, 0], [16, 2, 2, 2, 256, 1, 3, 1, 0],
            [16, 2, 2, 1, 256, 1, 7, 1, 0], [16, 2, 2, 1, 256, 1, 8, 1, 0],
            [64, 2, 2, 1, 256, 1, 5, 2, 0], [64, 0, 1, 1, 512, 1, 6, 2, 0],
            [64, 2, 2, 1, 256, 1, 7, 2, 0],
        ];
        for &cfg in cfgs {
            let [bm, fuse, ks, dn_ks, max_n, ind, ws32, lpt, sw4] = cfg;
            let plan = low(&g, m_rows as u64, &mk_dev(cfg));
            let es = entries(&plan, |r| r == PICKED);
            assert!(es.contains(&"tm_pick_turn_pg2"), "{es:?}");
            let has_sk = ks > 1 && dims[1] <= max_n;
            let use_gusk = fuse == 2 || (fuse == 1 && has_sk);
            let sw = sw4 != 0 && bm == 32 && matches!(ws32, 5 | 6);
            let (sfx, rot_sfx) = match (bm, ws32, sw) {
                (64, 5, _) => ("_s16p", "_s16p"),
                (64, 6, _) => ("_w40p", "_w40p"),
                (64, 7, _) => ("_bn64p", "_s16p"),
                (_, 0, _) => ("", ""),
                (_, 1, _) => ("_s16", "_s16"),
                (_, 2, _) => ("_s10", "_s10"),
                (_, 3, _) => ("_bn64", "_s10"),
                (_, 4, _) => ("_w40", "_w40"),
                (_, 5, true) => ("_s16p4", "_s16p4"),
                (_, 5, false) => ("_s16p", "_s16p"),
                (_, 6, true) => ("_w40p4", "_w40p4"),
                (_, 6, false) => ("_w40p", "_w40p"),
                (_, 7, _) => ("_bn64p", "_sg4w40"),
                (_, 8, _) => ("_kc16", "_kc16"),
                _ => unreachable!(),
            };
            let gusk_e = format!("tm_pg{bm}gusk{sfx}_k3_t");
            let sk_e = format!("tm_pg{bm}sksg{sfx}_k3_t");
            let rot_e = format!("tm_pg{bm}txrot{rot_sfx}_k3_t");
            if use_gusk {
                assert!(es.contains(&gusk_e.as_str()), "{es:?} want {gusk_e}");
                assert!(es.contains(&"tm_pick_redturn2"), "{es:?}");
            } else if has_sk {
                assert!(es.contains(&sk_e.as_str()), "{es:?} want {sk_e}");
                assert!(es.contains(&"tm_pick_redturn2"), "{es:?}");
            } else {
                assert!(es.contains(&rot_e.as_str()), "{es:?} want {rot_e}");
            }
            let got = run_on(plan, &settings, &fix.loads, &ins);
            let got_f = got.floats().unwrap();
            let tag = format!(
                "pg_chain bm={bm} f={fuse} w={ws32} sw4={sw4} l={lpt} c={clamp:?} s={softcap:?} ks={ks} dks={dn_ks} ind={ind}"
            );
            assert_cos(got_f, want_f, 0.9999, &tag);
            let err: f32 = got_f
                .iter()
                .zip(want_f)
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            let norm: f32 = want_f.iter().map(|b| b * b).sum();
            assert!(err <= 1e-4 * norm, "{tag}: rel {}", (err / norm).sqrt());
        }
    }
    // Zipf routing across M=3..56 (max 112) on all variants.
    let spec_z = MoeSpec {
        experts: 16,
        top_k: 6,
        hidden: 512,
        ffn: 256,
        out_dim: 512,
        clamp: Some(10.0),
        bf16_io: false,
        bf16_w: false,
        mix_axis: None,
        ..Default::default()
    };
    let gz = moe_graph(spec_z, None);
    let fix_z = MoeFix::make(spec_z, K3, INPUT_SIDE, false, [0.5, 0.5, 0.5], &mut rng);
    for m in [3usize, 6, 12, 16, 24, 32, 56] {
        let total = m * spec_z.top_k;
        let z_ids: Vec<u32> = (0..total)
            .map(|i| match i {
                _ if i + 1 == total => 16,
                _ if i % 3 == 0 => 0,
                _ if i % 5 == 0 => 1,
                _ if i % 7 == 0 => 2,
                _ => (3 + (i % 13)) as u32,
            })
            .collect();
        let ins = vec![rng.tensor(vec![m, 512]), Tensor::u32(vec![m, 6], z_ids)];
        let want = run(&gz, &fix_z.ref_w, 0, &ins).unwrap().remove(0);
        let want_f = want.floats().unwrap();
        for (bm, ws32, ks, dn_ks, lpt, sw4) in [
            (32, 1, 1, 1, 1, 0),
            (32, 1, 2, 1, 1, 0),
            (32, 2, 2, 1, 1, 0),
            (32, 3, 2, 2, 1, 0),
            (32, 5, 2, 1, 2, 0),
            (32, 6, 2, 1, 3, 1),
            (32, 7, 2, 1, 1, 0),
            (32, 8, 2, 1, 1, 0),
            (16, 1, 4, 1, 1, 0),
            (64, 5, 2, 1, 2, 0),
            (64, 7, 2, 1, 2, 0),
        ] {
            let dev = mk_dev([bm, 2, ks, dn_ks, 512, 1, ws32, lpt, sw4]);
            let got = run_on(low(&gz, m as u64, &dev), &settings, &fix_z.loads, &ins);
            let tag = format!(
                "pg_chain_zipf m={m} bm={bm} w={ws32} sw4={sw4} l={lpt} ks={ks} dks={dn_ks}"
            );
            assert_cos(got.floats().unwrap(), want_f, 0.9999, &tag);
        }
    }
    // Heavy Zipf (max=54, max_tiles == rows) exercises adaptive sub-16 split.
    let spec_h = MoeSpec {
        experts: 80,
        hidden: 256,
        ffn: 256,
        out_dim: 256,
        ..spec_z
    };
    let (gh, fix_h) = (
        moe_graph(spec_h, None),
        MoeFix::make(spec_h, K3, INPUT_SIDE, false, [0.5, 0.5, 0.5], &mut rng),
    );
    let mut h_ids = vec![0u32; 54];
    h_ids.extend([1, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 80]);
    let ins_h = vec![rng.tensor(vec![12, 256]), Tensor::u32(vec![12, 6], h_ids)];
    let want_h = run(&gh, &fix_h.ref_w, 0, &ins_h).unwrap().remove(0);
    for (bm, ws32, lpt, sw4) in [(32, 5, 3, 1), (32, 7, 3, 0), (32, 8, 3, 0), (64, 6, 2, 0)] {
        let dev = mk_dev([bm, 2, 2, 1, 256, 1, ws32, lpt, sw4]);
        let got = run_on(low(&gh, 12, &dev), &settings, &fix_h.loads, &ins_h);
        assert_cos(
            got.floats().unwrap(),
            want_h.floats().unwrap(),
            0.9999,
            &format!("pg_chain_heavy bm={bm} w={ws32} l={lpt} sw4={sw4}"),
        );
    }
}

#[test]
fn dense_swiglu_matches_cpu() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let dev0 = Device::guess(&settings);
    if dev0.platform.backend != "metal" {
        return;
    }
    let has_tx = dev0.platform.limits.tensor_ops;
    let f4 = named(K4).unwrap();
    let pins = Pins::default()
        .pin("gate", f4)
        .pin("up", f4)
        .pin("down", f4);
    let base = dev0.favoring(DENSE).pinned(pins);
    let mut rng = Noise(0x7a1c_0002);
    let (k, ffn) = (512usize, 256usize);
    let mk_w = |inp: usize, out: usize, rng: &mut Noise| {
        let raw = packed(inp, out, INPUT_SIDE, &codes(out * inp * 8 / 16, rng));
        (
            Tensor::f32(vec![out, inp], f4.unpack_all(&raw)),
            Weight::Packed(f4, raw),
        )
    };
    let (gw_f, gw) = mk_w(k, ffn, &mut rng);
    let (uw_f, uw) = mk_w(k, ffn, &mut rng);
    let (dw_f, dw) = mk_w(ffn, k, &mut rng);
    let (gsu, gsv) = (rng.tensor(vec![k]), rng.tensor(vec![ffn]));
    let (usu, usv) = (rng.tensor(vec![k]), rng.tensor(vec![ffn]));
    let (dsu, dsv) = (rng.tensor(vec![ffn]), rng.tensor(vec![k]));
    let ref_w = [
        gw_f,
        gsu.clone(),
        gsv.clone(),
        uw_f,
        usu.clone(),
        usv.clone(),
        dw_f,
        dsu.clone(),
        dsv.clone(),
    ];
    let gpu_w = [
        gw,
        Weight::Floats(gsu),
        Weight::Floats(gsv),
        uw,
        Weight::Floats(usu),
        Weight::Floats(usv),
        dw,
        Weight::Floats(dsu),
        Weight::Floats(dsv),
    ];

    for (limit, rotated) in [(Some(10.0), true), (None, true), (Some(10.0), false)] {
        let g = swiglu_graph(k, ffn, limit, rotated);
        for rows in [1usize, 5, 12, 16, 20, 40, 48, 64, 72, 96, 128] {
            let x = rng.tensor(vec![rows, k]);
            let want = run(&g, &ref_w, 0, std::slice::from_ref(&x))
                .unwrap()
                .remove(0);
            let want_f = want.floats().unwrap();
            let modes: &[(u8, u8, usize)] = if (5..=128).contains(&rows) && has_tx {
                if rows > 64 {
                    &[(1, 1, 128), (1, 0, 64), (0, 0, 64)]
                } else {
                    &[(1, 1, 64), (1, 0, 64), (0, 0, 64)]
                }
            } else {
                &[(0, 0, 64)]
            };
            for &(k4_sg, fuse, sk_max) in modes {
                let mut dev = base.clone();
                set_knobs(
                    &mut dev,
                    DENSE,
                    [
                        "split_goal=128",
                        "split_min_blocks=1",
                        "tx_min_rows=4",
                        "tx_split_goal=128",
                        &format!("tx_split_max_rows={sk_max}"),
                        "tx_split_min_blocks=1",
                        &format!("k4_sg={k4_sg}"),
                        &format!("swiglu_gu_fuse={fuse}"),
                    ],
                );
                let plan = low(&g, rows as u64, &dev);
                if k4_sg == 1 && fuse == 1 {
                    let es = entries(&plan, |r| r == DENSE);
                    assert!(
                        es.iter().any(|e| e.contains("_gu_sg_pmul1xf16_k4")),
                        "{es:?}"
                    );
                    if rotated {
                        assert_eq!(es[0], "tm_turn_in_pf2", "{es:?}");
                    }
                }
                let got = run_on(plan, &settings, &gpu_w, std::slice::from_ref(&x));
                let got_f = got.floats().unwrap();
                let tag = format!(
                    "dense_swiglu sg={k4_sg} f={fuse} sk={sk_max} lim={limit:?} rot={rotated} m={rows}"
                );
                assert_cos(got_f, want_f, 0.999, &tag);
            }
        }
    }
}

#[test]
fn a8_prep_matches_cpu() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let dev0 = Device::guess(&settings);
    if !dev0.platform.limits.tensor_ops {
        return;
    }
    let k3 = named(K3).unwrap();
    let mut base = dev0
        .with_compute(tessera_lower::Compute::Exact)
        .pinned(Pins::default().pin("codes", k3))
        .without(k3.suffixed("picked_metal_pf_t"));
    base.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
    let mut rng = Noise(0x7a1c_a807);
    // Cover PASSES=2 (K=512), PASSES=3 (K=2304), PASSES=5 (K=4224) and BM=16..128.
    type A8Case<'a> = ([usize; 2], usize, &'a [usize], &'a str, &'a [&'a str]);
    let cases: &[A8Case<'_>] = &[
        (
            [512, 256],
            4,
            &[12, 30, 44, 62, 78, 112],
            "tm_picktx128_a8tok_k3",
            &["tx_bm128_per_expert=16"],
        ),
        (
            [2304, 128],
            2,
            &[18, 42],
            "tm_picktx_a8tok_k3",
            &["tx_bm128_per_expert=0", "tx_bm64_per_expert=16"],
        ),
        (
            [4224, 128],
            2,
            &[6, 18],
            "tm_picktx32_a8tok_k3",
            &[
                "tx_bm128_per_expert=0",
                "tx_bm64_per_expert=256",
                "tx_bm32_per_expert=4",
            ],
        ),
        (
            [512, 128],
            2,
            &[5, 11],
            "tm_picktx16_a8tok_k3",
            &[
                "tx_bm128_per_expert=0",
                "tx_bm64_per_expert=256",
                "tx_bm32_per_expert=256",
            ],
        ),
    ];
    for &([k, n], experts, counts, want_mm, extra_k) in cases {
        let mut id_vals: Vec<u32> = counts
            .iter()
            .enumerate()
            .flat_map(|(i, &c)| std::iter::repeat_n((i % experts) as u32, c))
            .collect();
        // Append off-rank ids to verify sentinel zeroing.
        id_vals.extend([experts as u32, experts as u32 + 1]);
        let rows = id_vals.len();
        let g = tessera_testkit::graphs::trellis_pick(&tessera_testkit::graphs::TrellisPick {
            k: k as u64,
            n: n as u64,
            experts: experts as u64,
            max_rows: rows as u64,
            top_k: 1,
            turned: true,
            post: tessera_testkit::graphs::PickPost::Plain,
        });
        let raw = packed(k, n, INPUT_SIDE, &codes(experts * n * k * 6 / 16, &mut rng));
        let su = rng.tensor(vec![experts, k]);
        let sv = rng.tensor(vec![experts, n]);
        let signs = rng.tensor(vec![n]);
        let x = rng.tensor(vec![rows, k]);
        let ins = [x, Tensor::u32(vec![rows], id_vals)];
        let ref_w = [
            Tensor::f32(vec![experts, n, k], k3.unpack_all(&raw)),
            su.clone(),
            sv.clone(),
            signs.clone(),
        ];
        let gpu_w = [
            Weight::Packed(k3, raw),
            Weight::Floats(su),
            Weight::Floats(sv),
            Weight::Floats(signs),
        ];
        let want = run(&g, &ref_w, 0, &ins).unwrap().remove(0);
        let want_f = want.floats().unwrap();
        for ind in [1u8, 0] {
            let mut dev = base.clone();
            set_knobs(
                &mut dev,
                PICKED,
                [
                    "pf_min_rows=8",
                    "pf_density=1",
                    "a8_prep_fast=1",
                    &format!("indirect_dispatch={ind}"),
                ]
                .into_iter()
                .chain(extra_k.iter().copied()),
            );
            let plan = low(&g, rows as u64, &dev);
            let es = entries(&plan, |r| r == PICKED);
            assert_eq!(es[1], "tm_picka8_prep_fast", "{es:?}");
            assert_eq!(es[2], want_mm, "{es:?}");
            let got = run_on(plan, &settings, &gpu_w, &ins);
            let tag = format!("a8_prep_fast k={k} mm={want_mm} ind={ind}");
            assert_cos(got.floats().unwrap(), want_f, 0.999, &tag);
        }
    }
}
