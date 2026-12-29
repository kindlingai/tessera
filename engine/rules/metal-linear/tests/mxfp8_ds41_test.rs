//! Lowering and Metal parity tests for dense/stacked MXFP8 pipes.

mod common;

use common::*;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::named;
use tessera_lower::{Backend, Compute, Device, Pins, Platform, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::metal::apple;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{Stacked, stacked};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn g17d_metal() -> Platform {
    let mut p = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    p.limits.msl_bfloat = true;
    p.limits.tensor_ops = true;
    p
}

fn mx_device(plat: Platform) -> Device {
    Device::guess(&host())
        .on(plat)
        .pinned(Pins::all(named("mxfp8").unwrap()))
        .with_compute(Compute::Bf16)
}

fn stacked_g(batches: u64, n: u64, k: u64, rows_first: bool) -> tessera_graph::Graph {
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

#[test]
fn mxfp8_ds41_lowering() {
    let base = mx_device(g17d_metal());
    let p3 = tuned(&base, &["mm_metal:tx_mx8_pipe=3"]);
    let p4 = tuned(&base, &["mm_metal:tx_mx8_pipe=4"]);
    let p3_low = tuned(
        &base.clone().favoring("mm_metal"),
        &["mm_metal:tx_mx8_min_rows=3", "mm_metal:tx_mx8_pipe=3"],
    );

    // Dense pipe=3: zero-cast M<=32, 2-SG 8KB BK=64 M=33..64.
    let g_wo = dense(8192, 5120, 0);
    for (m, cast, want_e, want_th, want_sm) in [
        (8u64, false, "mm_tx8_mx8_32_b64s", 128usize, 11_520usize),
        (16, false, "mm_tx16_mx8_32_b64s", 128, 12_288),
        (20, false, "mm_tx24_mx8_32_b64s", 128, 14_336),
        (24, false, "mm_tx24_mx8_32_b64s", 128, 14_336),
        (32, false, "mm_tx32_mx8_32_b64s", 128, 16_384),
        (40, true, "mm_tx40_mx8_32_b64", 64, 8_192),
        (48, true, "mm_tx48_mx8_32_b64", 64, 8_192),
        (56, true, "mm_tx64_mx8_32_b64", 64, 8_192),
    ] {
        let plan = lower(&g_wo, 0, &[(Rows, m)], &p3).unwrap();
        let es = entries(&plan);
        let idx = usize::from(cast);
        assert_eq!(es.get(idx), Some(&want_e), "p3 m={m} es={es:?}");
        assert_eq!(es[0] == "mm_cast_bf16_pad", cast, "p3 cast m={m}");
        let s = &plan.steps[idx];
        assert_eq!(grid(s).2, want_th, "p3 threads m={m}");
        assert_eq!(s.kernel.needs().group_bytes, want_sm, "p3 smem m={m}");
        assert!(s.kernel.needs().group_bytes <= 16_384, "p3 occupancy m={m}");
    }

    // Dense pipe=4: 2-SG 8KB M=9..32, 4-SG 16KB M=33..64.
    for (m, want_e, want_th, want_sm) in [
        (16u64, "mm_tx16_mx8_32_b64", 64usize, 8_192usize),
        (20, "mm_tx24_mx8_32_b64", 64, 8_192),
        (24, "mm_tx24_mx8_32_b64", 64, 8_192),
        (32, "mm_tx32_mx8_32_b64", 64, 8_192),
        (40, "mm_tx40_mx8_64_b64", 128, 16_384),
        (48, "mm_tx48_mx8_64_b64", 128, 16_384),
        (56, "mm_tx64_mx8_64_b64", 128, 16_384),
    ] {
        let plan = lower(&g_wo, 0, &[(Rows, m)], &p4).unwrap();
        let es = entries(&plan);
        assert_eq!(es[0], "mm_cast_bf16_pad", "p4 cast m={m}");
        assert_eq!(es[1], want_e, "p4 m={m} es={es:?}");
        let s = &plan.steps[1];
        assert_eq!(grid(s).2, want_th, "p4 threads m={m}");
        assert_eq!(s.kernel.needs().group_bytes, want_sm, "p4 smem m={m}");
        assert!(s.kernel.needs().group_bytes <= 16_384, "p4 occupancy m={m}");
    }

    // tx_mx8_min_rows=3 unlocks zero-cast NAX at M=3,6 while default keeps block_metal.
    for (m, want_bm) in [(3u64, "bm_mxfp8_m3_c2"), (6, "bm_mxfp8_m6")] {
        assert_eq!(
            entries(&lower(&g_wo, 0, &[(Rows, m)], &base).unwrap())[0],
            want_bm
        );
        let plan = lower(&g_wo, 0, &[(Rows, m)], &p3_low).unwrap();
        assert_eq!(entries(&plan)[0], "mm_tx8_mx8_32_b64s", "low m={m}");
        assert_eq!(plan.steps[0].kernel.needs().group_bytes, 11_520);
    }

    // tx_split_cap lifts split-K throttling on wide, shallow-K shapes (12288x1536).
    let g_wqb = dense(1536, 12288, 0);
    let p3_m48 = lower(&g_wqb, 0, &[(Rows, 48)], &p3).unwrap();
    let p3_cap = tuned(
        &base,
        &["mm_metal:tx_mx8_pipe=3", "mm_metal:tx_split_cap=24"],
    );
    let p3_m48_cap = lower(&g_wqb, 0, &[(Rows, 48)], &p3_cap).unwrap();
    assert_eq!(grid(&p3_m48.steps[1]).1, 1);
    assert_eq!(grid(&p3_m48_cap.steps[1]).1, 2);

    // K=1056 (not mult of 64) falls back to BK=32.
    let g_k1056 = dense(1056, 2048, 0);
    let p_fb = lower(&g_k1056, 0, &[(Rows, 24)], &p3).unwrap();
    assert_eq!(
        entries(&p_fb)[..2],
        ["mm_cast_bf16_pad", "mm_tx24_mx8_64_b32"]
    );

    // Stacked pipe=3 unlocks 64x128x512 with BK=64 tiles.
    let sp3 = tuned(&base, &["stacked_metal:mx_tx_pipe=3"]);
    let sp3_low = tuned(
        &base,
        &[
            "stacked_metal:mx_tx_pipe=3",
            "stacked_metal:mx_direct_max_rows=2",
        ],
    );
    for rf in [false, true] {
        let g_st = stacked_g(64, 128, 512, rf);
        for (m, cast, want_e, want_th, want_sm) in [
            (8u64, false, "st_tx_nt_mx8_8x32_b64s", 128usize, 10_240usize),
            (16, false, "st_tx_nt_mx8_16x32_b64s", 128, 12_288),
            (20, false, "st_tx_nt_mx8_24x32_b64s", 128, 14_336),
            (24, false, "st_tx_nt_mx8_24x32_b64s", 128, 14_336),
            (32, false, "st_tx_nt_mx8_32x32_b64s", 128, 16_384),
            (40, true, "st_tx_nt_mx8_40x32_b64", 64, 8_192),
            (48, true, "st_tx_nt_mx8_48x32_b64", 64, 8_192),
            (56, true, "st_tx_nt_mx8_64x32_b64", 64, 8_192),
        ] {
            let plan = lower(&g_st, 0, &[(Rows, m)], &sp3).unwrap();
            let es = entries(&plan);
            let idx = usize::from(cast);
            assert_eq!(es.get(idx), Some(&want_e), "st rf={rf} m={m} es={es:?}");
            assert_eq!(es[0] == "st_cast_bf16_pad", cast, "st cast rf={rf} m={m}");
            let s = &plan.steps[idx];
            assert_eq!(grid(s).2, want_th, "st threads rf={rf} m={m}");
            assert_eq!(
                s.kernel.needs().group_bytes,
                want_sm,
                "st smem rf={rf} m={m}"
            );
            assert!(s.kernel.needs().group_bytes <= 16_384);
        }
        for m in [3u64, 6] {
            let plan = lower(&g_st, 0, &[(Rows, m)], &sp3_low).unwrap();
            assert_eq!(entries(&plan)[0], "st_tx_nt_mx8_8x32_b64s", "st low m={m}");
        }
    }

    // Odd N=131 lowers cleanly with pipe=3 on stacked 16x131x512.
    let g_odd = stacked_g(16, 131, 512, true);
    let p_odd = lower(&g_odd, 0, &[(Rows, 40)], &sp3).unwrap();
    assert_eq!(
        entries(&p_odd)[..2],
        ["st_cast_bf16_pad", "st_tx_nt_mx8_40x32_b64"]
    );
}

#[test]
fn mxfp8_ds41_metal_parity() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let form = named("mxfp8").unwrap();
    let base = Device::guess(&settings)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let mut rng = Noise(0x0E06_1B01);

    // 1. Upgraded block_metal (quad-broadcast scale + 2x K prefetch + odd-block tail).
    for (n, k) in [(131usize, 288usize), (131, 544), (512, 2048)] {
        let g = dense(k as u64, n as u64, 0);
        let w = [rounded(form, &rng.scaled(&[n, k], false, 0.25))];
        let mut solo_row0: Option<Vec<f32>> = None;
        for m in [1usize, 3, 5, 6] {
            let x_full = rng.scaled(&[m, k], false, 0.25);
            let x = if m == 1 {
                x_full.clone()
            } else {
                let mut xf = x_full.floats().unwrap().to_vec();
                if let Some(ref s0) = solo_row0 {
                    xf[..k].copy_from_slice(&s0[..k]);
                }
                Tensor::f32(vec![m, k], xf)
            };
            if m == 1 {
                solo_row0 = Some(x.floats().unwrap().to_vec());
            }
            let want = run(&g, &w, 0, std::slice::from_ref(&x)).unwrap();
            let p = lower(&g, 0, &[(Rows, m as u64)], &base).unwrap();
            let got = run_floats(p, &settings, &w, std::slice::from_ref(&x));
            let (gf, wf) = (got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                gf.iter().all(|v| v.is_finite())
                    && max_abs_diff(gf, wf) < 5e-3
                    && cosine_f32(gf, wf) > 0.99999,
                "bm {m}x{n}x{k}: d={:e} c={}",
                max_abs_diff(gf, wf),
                cosine_f32(gf, wf)
            );
        }
    }

    if base.platform.arch != "applegpu_g17d" || !base.platform.limits.tensor_ops {
        return;
    }

    // 2. Dense NAX pipe=3/4 vs CPU (including odd N=1027).
    let p3 = tuned(&base, &["mm_metal:tx_mx8_pipe=3"]);
    let p4 = tuned(
        &base.clone().favoring("mm_metal"),
        &["mm_metal:tx_mx8_pipe=4"],
    );
    let p3_low = tuned(
        &base.clone().favoring("mm_metal"),
        &["mm_metal:tx_mx8_min_rows=3", "mm_metal:tx_mx8_pipe=3"],
    );
    let p3_cap = tuned(
        &base,
        &["mm_metal:tx_mx8_pipe=3", "mm_metal:tx_split_cap=24"],
    );
    for (n, k) in [(1027usize, 1024usize), (1024, 2048)] {
        let g = dense(k as u64, n as u64, 0);
        let w = [rounded(form, &rng.scaled(&[n, k], false, 0.25))];
        let x_base = rng.scaled(&[56, k], false, 0.25);
        let x_all = x_base.floats().unwrap();
        let slice_x = |m: usize| Tensor::f32(vec![m, k], x_all[..m * k].to_vec());

        let mut ref_row0: Option<Vec<f32>> = None;
        for (tag, dev, m, want_e) in [
            ("p3_m3", &p3_low, 3usize, "mm_tx8_mx8_32_b64s"),
            ("p3_m6", &p3_low, 6, "mm_tx8_mx8_32_b64s"),
            ("p3_m8", &p3, 8, "mm_tx8_mx8_32_b64s"),
            ("p3_m16", &p3, 16, "mm_tx16_mx8_32_b64s"),
            ("p3_m20", &p3, 20, "mm_tx24_mx8_32_b64s"),
            ("p3_m24", &p3, 24, "mm_tx24_mx8_32_b64s"),
            ("p3_m32", &p3, 32, "mm_tx32_mx8_32_b64s"),
            ("p3_m40", &p3, 40, "mm_tx40_mx8_32_b64"),
            ("p3_m48", &p3_cap, 48, "mm_tx48_mx8_32_b64"),
            ("p3_m56", &p3, 56, "mm_tx64_mx8_32_b64"),
            ("p4_m16", &p4, 16, "mm_tx16_mx8_32_b64"),
            ("p4_m24", &p4, 24, "mm_tx24_mx8_32_b64"),
            ("p4_m32", &p4, 32, "mm_tx32_mx8_32_b64"),
            ("p4_m40", &p4, 40, "mm_tx40_mx8_64_b64"),
            ("p4_m48", &p4, 48, "mm_tx48_mx8_64_b64"),
            ("p4_m56", &p4, 56, "mm_tx64_mx8_64_b64"),
        ] {
            let x = slice_x(m);
            let want = run(&g, &w, 0, std::slice::from_ref(&x)).unwrap();
            let p = lower(&g, 0, &[(Rows, m as u64)], dev).unwrap();
            let es = entries(&p);
            assert!(es.contains(&want_e), "{tag} {n}x{k}: es={es:?}");
            let got = run_floats(p, &settings, &w, std::slice::from_ref(&x));
            let (gf, wf) = (got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                gf.iter().all(|v| v.is_finite())
                    && max_abs_diff(gf, wf) < 5e-2
                    && cosine_f32(gf, wf) > 0.9999,
                "{tag} {m}x{n}x{k}: d={:e} c={}",
                max_abs_diff(gf, wf),
                cosine_f32(gf, wf)
            );
            if tag == "p3_m8" {
                ref_row0 = Some(gf[..n].to_vec());
            } else if matches!(tag, "p3_m24" | "p3_m40" | "p4_m24" | "p4_m40")
                && let Some(ref r0) = ref_row0
            {
                assert!(
                    max_abs_diff(&gf[..n], r0) < 5e-3,
                    "batch invariance {tag} {n}x{k}"
                );
            }
        }
    }

    // 3. Stacked NAX pipe=3 vs CPU (odd N=131, K=512).
    let (b, n, k) = (16usize, 131usize, 512usize);
    let w_st = [rounded(form, &rng.scaled(&[b * n, k], false, 0.25))];
    let sp3 = tuned(&base, &["stacked_metal:mx_tx_pipe=3"]);
    let sp3_low = tuned(
        &base,
        &[
            "stacked_metal:mx_tx_pipe=3",
            "stacked_metal:mx_direct_max_rows=2",
        ],
    );
    for rf in [false, true] {
        let g = stacked_g(b as u64, n as u64, k as u64, rf);
        for (m, dev, want_e) in [
            (3usize, &sp3_low, "st_tx_nt_mx8_8x32_b64s"),
            (6, &sp3_low, "st_tx_nt_mx8_8x32_b64s"),
            (8, &sp3, "st_tx_nt_mx8_8x32_b64s"),
            (16, &sp3, "st_tx_nt_mx8_16x32_b64s"),
            (20, &sp3, "st_tx_nt_mx8_24x32_b64s"),
            (24, &sp3, "st_tx_nt_mx8_24x32_b64s"),
            (32, &sp3, "st_tx_nt_mx8_32x32_b64s"),
            (40, &sp3, "st_tx_nt_mx8_40x32_b64"),
            (48, &sp3, "st_tx_nt_mx8_48x32_b64"),
            (56, &sp3, "st_tx_nt_mx8_64x32_b64"),
        ] {
            let xs = if rf { vec![m, b, k] } else { vec![b, m, k] };
            let x = rng.scaled(&xs, false, 0.25);
            let want = run(&g, &w_st, 0, std::slice::from_ref(&x)).unwrap();
            let p = lower(&g, 0, &[(Rows, m as u64)], dev).unwrap();
            let es = entries(&p);
            assert!(es.contains(&want_e), "st rf={rf} m={m} es={es:?}");
            let got = run_floats(p, &settings, &w_st, std::slice::from_ref(&x));
            let (gf, wf) = (got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                gf.iter().all(|v| v.is_finite())
                    && max_abs_diff(gf, wf) < 5e-2
                    && cosine_f32(gf, wf) > 0.9999,
                "st rf={rf} m={m}: d={:e} c={}",
                max_abs_diff(gf, wf),
                cosine_f32(gf, wf)
            );
        }
    }
}
