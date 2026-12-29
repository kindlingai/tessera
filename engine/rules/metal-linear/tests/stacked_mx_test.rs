//! Native Metal stacked mxfp8 matmuls.
mod common;

use common::*;
use tessera_graph::DType;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Backend, Compute, Device, Pins, lower};
use tessera_metal_linear as _;
use tessera_rule_cases::testing::metal::apple;
use tessera_rule_cases::testing::stacked::{
    mxfp8_prefill_lowers, mxfp8_prefill_parity, stacked_graph,
};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{Stacked, stacked};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, x_pair_of};

const B: usize = 8;
const W: u64 = 256;
const L: u64 = 64;

fn spec(rows_first: bool) -> Stacked {
    Stacked {
        batches: B as u64,
        block_rows: 64,
        width: W,
        start: 0,
        len: L,
        extra_k: 0,
        turned: false,
        rows_first,
        out_rows_first: rows_first,
        max_rows: 2048,
    }
}

fn shape(m: u64, rows_first: bool) -> Vec<usize> {
    let (m, b, w) = (m as usize, B, W as usize);
    let (a, c) = if rows_first { (m, b) } else { (b, m) };
    vec![a, c, w]
}

#[test]
fn stacked_mxfp8_matches() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let form = named("mxfp8").unwrap();
    let mut draws = Noise(811);
    let w = draws.tensor(vec![B * L as usize, W as usize]);
    let weights = [rounded(form, &w)];
    let device = Device::guess(&settings).pinned(Pins::all(form));
    for rows_first in [false, true] {
        let g = stacked(&spec(rows_first));
        for m in [1u64, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 33, 48, 64] {
            let x = draws.tensor(shape(m, rows_first));
            let plan = lower(&g, 0, &[(Rows, m)], &device).unwrap();
            if m <= 8 {
                assert_eq!(names(&plan), ["stacked_metal_mxfp8"], "{m} {rows_first}");
            }
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let got = run_floats(plan, &settings, &weights, std::slice::from_ref(&x));
            let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
            assert!(got.iter().all(|v| v.is_finite()), "non-finite rows={m}");
            let off = max_abs_diff(got, want);
            assert!(off < 2e-3 && cosine_f32(got, want) > 0.99999, "{m}");
            // Batch invariance: row 0 alone matches in a batch.
            if m == 4 || m == 8 {
                let (w, l, k) = (W as usize, L as usize, m as usize);
                let (xs, os) = if rows_first { (w, l) } else { (k * w, k * l) };
                let xf = x.floats().unwrap();
                let x1f: Vec<f32> = (0..B).flat_map(|b| xf[b * xs..][..w].to_vec()).collect();
                let x1 = Tensor::f32(shape(1, rows_first), x1f);
                let p1 = lower(&g, 0, &[(Rows, 1)], &device).unwrap();
                let r1 = run_floats(p1, &settings, &weights, std::slice::from_ref(&x1));
                let r1 = r1.floats().unwrap();
                for b in 0..B {
                    let d = max_abs_diff(&r1[b * l..(b + 1) * l], &got[b * os..b * os + l]);
                    assert!(d < 1e-4, "batch {b} m={m} perm={rows_first}: {d:e}");
                }
            }
        }
    }
}

#[test]
fn stacked_mxfp8_prefill_lowers() {
    mxfp8_prefill_lowers();
    let mut g17d = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    (g17d.limits.msl_bfloat, g17d.limits.tensor_ops) = (true, true);
    let dev = Device::guess(&host())
        .on(g17d)
        .pinned(Pins::all(named("mxfp8").unwrap()))
        .with_compute(Compute::Bf16);
    let g = stacked_graph((8, 1024, 4096, 4096, 0, false, true, true, DType::F32));
    for (m, cy, we, sm) in [
        (5u64, 0usize, "st_tx_nt_mx8_8x64_b32s", 11_520),
        (12, 0, "st_tx_nt_mx8_16x64_b32s", 10_240),
        (20, 0, "st_tx_nt_mx8_24x64_b32s", 11_264),
        (32, 256, "st_tx_nt_mx8_32x64_b32", 10_240),
        (40, 320, "st_tx_nt_mx8_40x64_b32", 8_192),
        (48, 384, "st_tx_nt_mx8_48x64_b32", 8_192),
        (72, 576, "st_tx_nt_mx8_72x64_b32", 10_240),
        (96, 768, "st_tx_nt_mx8_96x64_b32", 10_240),
    ] {
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        if cy > 0 {
            assert_eq!(grid(&p.steps[0]), (4, cy, 128), "cast m={m}");
        }
        let s = &p.steps[usize::from(cy > 0)];
        assert_eq!((s.kernel.source().entry(), grid(s)), (we, (16, 32, 128)));
        assert_eq!(s.kernel.needs().group_bytes, sm);
    }
    let d1 = tuned(&dev, &["stacked_metal:mx_tx_splits=1"]);
    let p4 = &lower(&g, 0, &[(Rows, 40)], &d1).unwrap().steps[1];
    assert_eq!(
        (p4.kernel.source().entry(), p4.kernel.needs().group_bytes),
        ("st_tx_nt_mx8_40x64_b32_4sg", 10_240)
    );
}

#[test]
fn stacked_mxfp8_prefill_parity() {
    mxfp8_prefill_parity();
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let dev = Device::guess(&settings)
        .pinned(Pins::all(named("mxfp8").unwrap()))
        .with_compute(Compute::Bf16);
    if dev.platform.arch != "applegpu_g17d" {
        return;
    }
    let (b, n, k) = (8usize, 131usize, 1024usize);
    let mut draws = Noise(0x0e04_357a);
    let w = [rounded(
        named("mxfp8").unwrap(),
        &draws.scaled(&[b * n, k], false, 0.25),
    )];
    let d_ref = tuned(&dev, &["stacked_metal:mx_tx_pipe=1"]);
    for rf in [false, true] {
        let g = stacked(&Stacked {
            batches: b as u64,
            block_rows: n as u64,
            width: k as u64,
            start: 0,
            len: n as u64,
            extra_k: 0,
            turned: false,
            rows_first: rf,
            out_rows_first: rf,
            max_rows: 128,
        });
        for (m, cast, want_e) in [
            (5u64, false, "st_tx_nt_mx8_8x64_b32s"),
            (8, false, "st_tx_nt_mx8_8x64_b32s"),
            (16, false, "st_tx_nt_mx8_16x64_b32s"),
            (20, false, "st_tx_nt_mx8_24x64_b32s"),
            (32, true, "st_tx_nt_mx8_32x64_b32"),
            (40, true, "st_tx_nt_mx8_40x64_b32"),
            (48, true, "st_tx_nt_mx8_48x64_b32"),
            (64, true, "st_tx_nt_mx8_64x64_b32"),
            (72, true, "st_tx_nt_mx8_72x64_b32"),
            (80, true, "st_tx_nt_mx8_80x64_b32"),
            (96, true, "st_tx_nt_mx8_96x64_b32"),
        ] {
            let xs = if rf {
                [m as usize, b, k]
            } else {
                [b, m as usize, k]
            };
            let x = [draws.scaled(&xs, false, 0.25)];
            let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let es = entries(&p);
            if cast {
                assert_eq!(es[..2], ["st_cast_bf16_pad", want_e], "m={m} rf={rf}");
            } else {
                assert_eq!(es[0], want_e, "m={m} rf={rf}");
            }
            let got = run_floats(p, &settings, &w, &x);
            let want = run_floats(
                lower(&g, 0, &[(Rows, m)], &d_ref).unwrap(),
                &settings,
                &w,
                &x,
            );
            let (g, w) = (got.floats().unwrap(), want.floats().unwrap());
            assert!(
                g.iter().all(|v| v.is_finite())
                    && max_abs_diff(g, w) < 5e-2
                    && cosine_f32(g, w) > 0.9999,
                "m={m} rf={rf}"
            );
        }
    }
}

const I8_TILES: [(usize, &str); 3] = [
    (0, "st_tx_nt_i8_64x64"),
    (1, "st_tx_nt_i8_64x128"),
    (2, "st_tx_nt_i8_128x128"),
];

#[test]
fn stacked_i8_lowers() {
    let mut m5 = m5_max();
    m5.limits.msl_bfloat = true;
    let mut g17d = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    g17d.limits.msl_bfloat = true;
    g17d.limits.tensor_ops = true;
    let mx = named("mxfp8").unwrap();
    let g_ds41 = stacked_graph((8, 1024, 4096, 4096, 0, false, true, true, DType::F32));

    for plat in [&m5, &g17d] {
        for (form, want_w) in [(mx, "st_deq_mxfp8_i8"), (BF16_FORM, "st_quant_bf16_i8")] {
            let base = Device::guess(&host())
                .on(plat.clone())
                .pinned(Pins::all(form))
                .with_compute(Compute::Bf16);
            // Default a8=0 stays off.
            let off = lower(&g_ds41, 0, &[(Rows, 2048)], &base).unwrap();
            assert!(!entries(&off).contains(&"st_quant_x_i8"));

            for (tile, want_mm) in I8_TILES {
                let d = tuned(
                    &base,
                    &[
                        "stacked_metal:a8=1",
                        &format!("stacked_metal:a8_tile={tile}"),
                    ],
                );
                for (rows, n, k, perm, dt) in [
                    (2048u64, 1024u64, 4096u64, true, DType::F32),
                    (256, 128, 256, true, DType::Bf16),
                    (137, 70, 160, false, DType::F32),
                ] {
                    let g = stacked_graph((4, n, k, k, 0, false, perm, perm, dt));
                    let p = lower(&g, 0, &[(Rows, rows)], &d).unwrap();
                    assert_eq!(
                        entries(&p),
                        ["st_quant_x_i8", want_w, want_mm],
                        "{} {rows}x{n}x{k} perm={perm} {dt:?}",
                        plat.arch
                    );
                }
            }
            // Rows below a8_min_rows fall back, lowered threshold selects a8.
            let d_def = tuned(&base, &["stacked_metal:a8=1"]);
            let low = lower(&g_ds41, 0, &[(Rows, 64)], &d_def).unwrap();
            assert!(!entries(&low).contains(&"st_quant_x_i8"));
            let d_low = tuned(
                &base,
                &["stacked_metal:a8=1", "stacked_metal:a8_min_rows=64"],
            );
            let hit = lower(&g_ds41, 0, &[(Rows, 64)], &d_low).unwrap();
            assert_eq!(
                entries(&hit),
                ["st_quant_x_i8", want_w, "st_tx_nt_i8_64x64"]
            );
        }
    }
    // Swapped weights and non-tensor-ops Metal skip a8.
    let g_sw = stacked_graph((4, 128, 256, 256, 0, true, true, true, DType::F32));
    let d_sw = tuned(
        &Device::guess(&host())
            .on(g17d)
            .pinned(Pins::all(BF16_FORM))
            .with_compute(Compute::Bf16),
        &["stacked_metal:a8=1"],
    );
    assert!(!entries(&lower(&g_sw, 0, &[(Rows, 256)], &d_sw).unwrap()).contains(&"st_quant_x_i8"));
    let d_m4 = tuned(
        &Device::guess(&host())
            .on(m4_pro(true))
            .pinned(Pins::all(mx))
            .with_compute(Compute::Bf16),
        &["stacked_metal:a8=1"],
    );
    assert!(
        !entries(&lower(&g_ds41, 0, &[(Rows, 256)], &d_m4).unwrap()).contains(&"st_quant_x_i8")
    );
}

#[test]
fn stacked_i8_parity() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let probe = Device::guess(&settings);
    if !probe.platform.limits.tensor_ops {
        return;
    }
    let mx = named("mxfp8").unwrap();
    let mut draws = Noise(0x5eed_4001);
    let (dm, qb) = ("st_deq_mxfp8_i8", "st_quant_bf16_i8");
    let cases = [
        ([4usize, 137, 70, 160], true, mx, dm, DType::F32),
        ([4, 137, 70, 160], false, BF16_FORM, qb, DType::Bf16),
        ([4, 256, 128, 256], true, mx, dm, DType::Bf16),
        ([4, 256, 128, 256], true, BF16_FORM, qb, DType::F32),
        ([4, 256, 128, 256], false, mx, dm, DType::F32),
    ];
    for ([b, m, n, k], perm, form, want_w, dt) in cases {
        let g_cpu = stacked_graph((
            b as u64,
            n as u64,
            k as u64,
            k as u64,
            0,
            false,
            perm,
            perm,
            DType::F32,
        ));
        let g_gpu = stacked_graph((
            b as u64, n as u64, k as u64, k as u64, 0, false, perm, perm, dt,
        ));
        let w = draws.tensor(vec![b * n, k]);
        let weights = [rounded(form, &w)];
        let x_shape = if perm { vec![m, b, k] } else { vec![b, m, k] };
        let x_vals: Vec<f32> = (0..b * m * k).map(|_| draws.draw()).collect();
        let (x_cpu, x_gpu) = x_pair_of(x_shape, x_vals, dt == DType::Bf16);
        let want = run(&g_cpu, &weights, 0, std::slice::from_ref(&x_cpu)).unwrap();
        let want = want[0].floats().unwrap();

        let base = probe
            .clone()
            .pinned(Pins::all(form))
            .with_compute(Compute::Bf16);
        let p_base = lower(&g_gpu, 0, &[(Rows, m as u64)], &base).unwrap();
        let base_t = run_floats(p_base, &settings, &weights, std::slice::from_ref(&x_gpu));
        let base_f = base_t.floats().unwrap();
        let mut ref_t0: Option<Vec<f32>> = None;

        for (tile, want_mm) in I8_TILES {
            let dev = tuned(
                &base,
                &[
                    "stacked_metal:a8=1",
                    &format!("stacked_metal:a8_tile={tile}"),
                ],
            );
            let plan = lower(&g_gpu, 0, &[(Rows, m as u64)], &dev).unwrap();
            assert_eq!(entries(&plan), ["st_quant_x_i8", want_w, want_mm]);
            let got_t = run_floats(plan, &settings, &weights, std::slice::from_ref(&x_gpu));
            let got = got_t.floats().unwrap();
            assert!(got.iter().all(|v| v.is_finite()), "{want_mm} non-finite");
            let tag = format!("{want_w}/{want_mm} {b}x{m}x{n}x{k} perm={perm} {dt:?}");
            let (d_cpu, c_cpu) = (max_abs_diff(got, want), cosine_f32(got, want));
            let (d_bf, c_bf) = (max_abs_diff(got, base_f), cosine_f32(got, base_f));
            assert!(
                d_cpu < 0.25 && c_cpu > 0.9999,
                "{tag} cpu: d={d_cpu:e} c={c_cpu}"
            );
            assert!(
                d_bf < 0.25 && c_bf > 0.9999,
                "{tag} bf16: d={d_bf:e} c={c_bf}"
            );
            if let Some(ref t0) = ref_t0 {
                assert!(max_abs_diff(got, t0) < 1e-5, "{tag} tile mismatch");
            } else {
                ref_t0 = Some(got.to_vec());
            }
        }
    }
}
