//! Lowering and parity tests for wide BF16 `tensor_mm_metal`.

mod common;

use common::*;
use tessera_graph::DimName::Rows;
use tessera_interp::run;
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Pins, Platform, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};

fn g17d_bf16() -> Device {
    let mut base = m5_max();
    base.limits.msl_bfloat = true;
    let g17d = Platform {
        arch: "applegpu_g17d".into(),
        name: "Apple M5 Ultra".into(),
        units: 80,
        bandwidth: 1228e9,
        ..base
    };
    Device::guess(&host())
        .on(g17d)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16)
}

#[test]
fn g17d_head_129280x5120_lowering() {
    let dev = g17d_bf16();
    let g = dense(5120, 129_280, 0);

    // M=1,3,6 stay on lanes_metal.
    for m in [1u64, 3, 6] {
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(rules(&p), ["lanes_metal"], "m={m}: {:?}", entries(&p));
    }

    // M=12,16,24 stay on fewrow_metal (min_rows=29 on g17d).
    for m in [12u64, 16, 24] {
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(rules(&p), ["fewrow_metal"], "m={m}: {:?}", entries(&p));
    }

    // M=32 selects single-row-tile T32x64 (2020 TGs).
    let p32 = lower(&g, 0, &[(Rows, 32)], &dev).unwrap();
    assert!(
        rules(&p32).contains(&"tensor_mm_metal"),
        "m=32: {:?} {:?}",
        rules(&p32),
        entries(&p32)
    );
    let mm32 = p32.steps.last().unwrap();
    assert!(
        mm32.kernel.source().entry().ends_with("_32x64"),
        "m=32 entry={}",
        mm32.kernel.source().entry()
    );
    assert_eq!(grid(mm32), (2020, 1, 64), "m=32 grid");

    // M=40..64 select T64x128 (1010 TGs) automatically on large-N head shapes.
    for m in [40u64, 48, 56, 64] {
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert!(
            rules(&p).contains(&"tensor_mm_metal"),
            "m={m}: {:?} {:?}",
            rules(&p),
            entries(&p)
        );
        let mm = p.steps.last().unwrap();
        assert!(
            mm.kernel.source().entry().ends_with("_64x128"),
            "m={m} entry={}",
            mm.kernel.source().entry()
        );
        assert_eq!(grid(mm), (1010, 1, 128), "m={m} grid");
    }

    // f32x knob isolates cast+bf16 (T64x128) vs direct f32x (T64x64).
    let p48_bf = lower(
        &g,
        0,
        &[(Rows, 48)],
        &tuned(&dev, &["tensor_mm_metal:f32x=0"]),
    )
    .unwrap();
    assert_eq!(entries(&p48_bf), ["tmm_cast_bf16", "tmm_bf16_64x128"]);
    let p48_fx = lower(
        &g,
        0,
        &[(Rows, 48)],
        &tuned(&dev, &["tensor_mm_metal:f32x=1"]),
    )
    .unwrap();
    assert_eq!(entries(&p48_fx), ["tmm_f32x_64x64"]);

    // Tile mode overrides select T32x64 and T64x128.
    for m in [40u64, 48, 56] {
        let d32 = tuned(&dev, &["tensor_mm_metal:tile_mode=3"]);
        let p_t32 = lower(&g, 0, &[(Rows, m)], &d32).unwrap();
        let mm_t32 = p_t32.steps.last().unwrap();
        assert!(
            mm_t32.kernel.source().entry().ends_with("_32x64"),
            "m={m} mode=3 entry={}",
            mm_t32.kernel.source().entry()
        );
        assert_eq!(grid(mm_t32), (4040, 1, 64), "m={m} mode=3 grid");

        let d128 = tuned(&dev, &["tensor_mm_metal:tile_mode=2"]);
        let p_t128 = lower(&g, 0, &[(Rows, m)], &d128).unwrap();
        let mm_t128 = p_t128.steps.last().unwrap();
        assert!(
            mm_t128.kernel.source().entry().ends_with("_64x128"),
            "m={m} mode=2 entry={}",
            mm_t128.kernel.source().entry()
        );
        assert_eq!(grid(mm_t128), (1010, 1, 128), "m={m} mode=2 grid");
    }

    // Explicit min_rows=64 restores legacy tiled_metal fallback at M=40..56 for A/B.
    let leg = tuned(&dev, &["tensor_mm_metal:min_rows=64"]);
    for m in [40u64, 48, 56] {
        let p = lower(&g, 0, &[(Rows, m)], &leg).unwrap();
        assert_eq!(
            rules(&p),
            ["tiled_metal"],
            "legacy m={m}: {:?}",
            entries(&p)
        );
    }

    // Non-g17d Metal 4 chip keeps default min_rows=64.
    let mut m5 = m5_max();
    m5.limits.msl_bfloat = true;
    let m5_dev = Device::guess(&host())
        .on(m5)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    let p48_m5 = lower(&g, 0, &[(Rows, 48)], &m5_dev).unwrap();
    assert!(!rules(&p48_m5).contains(&"tensor_mm_metal"));
}

#[test]
fn tmm_head_bf16_parity() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let base = Device::guess(&settings)
        .favoring("tensor_mm_metal")
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    if !base.platform.limits.tensor_ops || !base.platform.limits.msl_bfloat {
        return;
    }

    let mut rng = Noise(0x5eed_4856);
    // Cover aligned, unaligned, and post-op shapes.
    for &(n, k, post) in &[
        (256u64, 256u64, 0u32),
        (300, 264, 0),
        (256, 512, 1),
        (300, 512, 3),
        (256, 256, 8),
    ] {
        let g = dense(k, n, post);
        let w = [rounded(
            BF16_FORM,
            &rng.tensor(vec![n as usize, k as usize]),
        )];
        for &m in &[12usize, 16, 24, 32, 40, 48, 56, 64] {
            let mut ins = vec![rng.tensor(vec![m, k as usize])];
            if post >= 3 {
                ins.push(rng.tensor(vec![m, n as usize]));
            }
            let want = run(&g, &w, 0, &ins).unwrap().remove(0);
            let want_f = want.floats().unwrap();
            let mut ins_bf = ins.clone();
            ins_bf[0] = rounded(BF16_FORM, &ins[0]);
            let want_bf = run(&g, &w, 0, &ins_bf).unwrap().remove(0);
            let want_bf_f = want_bf.floats().unwrap();
            for mode in [1u8, 2, 3] {
                for f32x in [0u8, 1] {
                    let dev = tuned(
                        &base,
                        &[
                            "tensor_mm_metal:min_rows=1".to_string(),
                            format!("tensor_mm_metal:tile_mode={mode}"),
                            format!("tensor_mm_metal:f32x={f32x}"),
                            "tensor_mm_metal:sk_goal=0".to_string(),
                        ],
                    );
                    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
                    assert!(rules(&plan).contains(&"tensor_mm_metal"));
                    let got = run_floats(plan, &settings, &w, &ins);
                    let got_f = got.floats().unwrap();
                    let ref_f = if f32x == 0 { want_bf_f } else { want_f };
                    let scale = ref_f.iter().fold(1.0f32, |a, v| a.max(v.abs()));
                    let mad = max_abs_diff(got_f, ref_f);
                    let tag = format!("tmm mode={mode} f32x={f32x} {m}x{n}x{k} post={post}");
                    assert_cos(got_f, want_f, 0.9995, &tag);
                    assert!(
                        mad <= 0.03 * scale,
                        "{tag}: mad={mad:.3e} scale={scale:.3e}"
                    );
                }
            }
        }
    }
}
