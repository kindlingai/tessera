//! Lowering and CUDA parity tests for fast_gemv_mxfp8 tunable decode knobs.

use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, Op};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Device, Limits, Pins, Plan, Platform, Shape, Source, Weight, lower};
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending, entry as override_entry};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn mxfp8_dev(platform: Platform) -> Device {
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    Device::default()
        .on(platform)
        .pinned(Pins::default().pin("w", mxfp8))
}

fn bf16_io_graph(k: u64, n: u64) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 64)], k, n);
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    g
}

fn cuda_platform() -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    Platform {
        backend: "cuda".into(),
        arch: "sm_121a".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(limits)
    }
}

fn with_cuda(f: impl FnOnce(Platform, &dyn Fn(tessera_lower::Plan, &Weight, &Tensor) -> Tensor)) {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let probe = lower(&g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let eval = |plan: tessera_lower::Plan, weight: &Weight, x: &Tensor| -> Tensor {
        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, weight).unwrap();
        exe.run(&[x.view()]).unwrap().into_iter().next().unwrap()
    };
    f(plat, &eval);
}

fn fixed_meta(step: &tessera_lower::Step) -> (&str, &str) {
    let Source::Fixed { entry, text, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    let pre = text
        .0
        .iter()
        .find(|s| s.contains("TESSERA_CUDA"))
        .unwrap()
        .split("#line 1 ")
        .next()
        .unwrap_or("");
    (entry, pre)
}

#[test]
fn mxfp8_knobs_lower() {
    let mut dev = mxfp8_dev(cuda_platform());
    let g_wide = linear(&[Dim::bounded(Rows, 64)], 2304, 3072);
    let plan_def = lower(&g_wide, 0, &[(Rows, 1)], &dev).unwrap();
    let step = &plan_def.steps[0];
    assert_eq!(step.kernel.name(), "fast_gemv_mxfp8");
    let grid = |across, threads| {
        Some(Shape::Grid {
            across,
            down: 1,
            threads,
        })
    };
    assert_eq!(step.kernel.shape(), grid(3072 / 8, 256));
    let (entry_def, p_def) = fixed_meta(step);
    assert_eq!(entry_def, "tessera_gemv_mxfp8");
    for macro_name in [
        "GEMV_MXFP8_WARPS",
        "GEMV_MXFP8_PREFETCH",
        "GEMV_MXFP8_LOAD",
        "GEMV_MXFP8_UNROLL",
    ] {
        assert!(!p_def.contains(macro_name), "got: {p_def}");
    }

    for spec in [
        "fast_gemv_mxfp8:warps=4",
        "fast_gemv_mxfp8:narrow_max_n=1024",
        "fast_gemv_mxfp8:narrow_warps=2",
        "fast_gemv_mxfp8:prefetch=0",
        "fast_gemv_mxfp8:load_hint=1",
        "fast_gemv_mxfp8:unroll=4",
        "fast_gemv_mxfp8:min_blocks=4",
    ] {
        dev.knobs.parse(spec).unwrap();
    }

    let plan_wide = lower(&g_wide, 0, &[(Rows, 1)], &dev).unwrap();
    let sw = &plan_wide.steps[0];
    let (ew, pw) = fixed_meta(sw);
    assert_eq!(
        (sw.kernel.name(), ew, sw.kernel.shape()),
        (
            "fast_gemv_mxfp8",
            "tessera_gemv_mxfp8_w4_f32_f32",
            grid(3072 / 4, 128)
        )
    );
    for def in [
        "#define GEMV_MXFP8_WARPS 4",
        "#define GEMV_MXFP8_PREFETCH 0",
        "#define GEMV_MXFP8_LOAD 1",
        "#define GEMV_MXFP8_UNROLL 4",
        "#define GEMV_MXFP8_BLK 4",
    ] {
        assert!(pw.contains(def), "got: {pw}");
    }

    let g_narrow = linear(&[Dim::bounded(Rows, 64)], 2304, 384);
    let plan_narrow = lower(&g_narrow, 0, &[(Rows, 1)], &dev).unwrap();
    let sn = &plan_narrow.steps[0];
    let (en, pn) = fixed_meta(sn);
    assert_eq!(
        (sn.kernel.name(), en, sn.kernel.shape()),
        (
            "fast_gemv_mxfp8",
            "tessera_gemv_mxfp8_w2_f32_f32",
            grid(384 / 2, 64)
        )
    );
    assert!(pn.contains("#define GEMV_MXFP8_WARPS 2"));

    let mut dev8 = mxfp8_dev(cuda_platform());
    dev8.knobs.parse("fast_gemv_mxfp8:warps=8").unwrap();
    let p8 = lower(&g_wide, 0, &[(Rows, 1)], &dev8).unwrap();
    let (e8, pre8) = fixed_meta(&p8.steps[0]);
    assert_eq!(e8, "tessera_gemv_mxfp8");
    assert!(!pre8.contains("GEMV_MXFP8_WARPS"));

    let g_pre = linear(&[Dim::bounded(Rows, 2048)], 2304, 3072);
    let p_pre = lower(&g_pre, 0, &[(Rows, 2048)], &dev).unwrap();
    assert!(
        p_pre
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gemv_mxfp8")
    );
}

fn gemv_plan(
    plat: &Platform,
    form: &'static dyn Stored,
    knobs: &[&str],
    dims: (u64, u64),
    bf16: (bool, bool),
) -> (Graph, Plan) {
    let mut pins = Pins::default().pin("w", form);
    if bf16.1 {
        pins = pins.outputs(BF16_FORM);
    }
    let mut dev = Device::default()
        .on(plat.clone())
        .pinned(pins)
        .favoring("fast_gemv");
    for spec in knobs {
        dev.knobs.parse(spec).unwrap();
    }
    let g = if bf16.0 {
        bf16_io_graph(dims.0, dims.1)
    } else {
        linear(&[Dim::bounded(Rows, 64)], dims.0, dims.1)
    };
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    (g, plan)
}

#[test]
fn gemv_override_abi_isolation() {
    let plat = cuda_platform();
    let root = tessera_testkit::scratch(&format!("gemv-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let ov: Overrides<String> = Overrides::new(root.clone(), Backend::Cuda);

    for (form_name, rule, legacy, prefix) in [
        (
            "mxfp8",
            "fast_gemv_mxfp8",
            "tessera_gemv_mxfp8",
            "tessera_gemv_mxfp8_w4",
        ),
        (
            "int4_g32",
            "fast_gemv_int4_g32",
            "tessera_gemv_int4",
            "tessera_gemv_int4_w4",
        ),
    ] {
        let form = named(form_name).unwrap();
        let f32_w4 = format!("{prefix}_f32_f32");
        std::fs::write(ov.path(legacy), "// legacy w8 override").unwrap();
        std::fs::write(ov.path(&f32_w4), "// f32/f32 w4 override").unwrap();

        let w8 = format!("{rule}:warps=8");
        let (_, p8) = gemv_plan(&plat, form, &[&w8], (1024, 256), (false, false));
        let src8 = p8.steps[0].kernel.source();
        let k8 = override_entry(&src8);
        assert_eq!(k8, legacy);
        assert!(matches!(
            ov.scan(k8, false, || String::from("stock")),
            Some(Pending::Compile { .. })
        ));

        let w4 = format!("{rule}:warps=4");
        for (x_bf16, y_bf16, tag) in [
            (false, false, "f32_f32"),
            (false, true, "f32_bf16"),
            (true, false, "bf16_f32"),
            (true, true, "bf16_bf16"),
        ] {
            let (_, plan) = gemv_plan(&plat, form, &[&w4], (1024, 256), (x_bf16, y_bf16));
            let src = plan.steps[0].kernel.source();
            let key = override_entry(&src);
            assert_eq!(key, format!("{prefix}_{tag}"));
            assert_ne!(ov.path(key), ov.path(legacy));
            let hit = ov.scan(key, false, || String::from("stock"));
            assert_eq!(
                matches!(hit, Some(Pending::Compile { .. })),
                !x_bf16 && !y_bf16
            );
        }
    }
    // Non-1024 INT4 launches isolate from legacy k%1024 overrides.
    let int4 = named("int4_g32").unwrap();
    std::fs::write(
        ov.path("tessera_gemv_int4_k256_w8_f32_f32"),
        "// k256 w8 override",
    )
    .unwrap();
    for (warps, x_bf16, y_bf16, tag) in [
        (8u64, false, false, "f32_f32"),
        (8, false, true, "f32_bf16"),
        (8, true, false, "bf16_f32"),
        (8, true, true, "bf16_bf16"),
        (4, false, false, "f32_f32"),
    ] {
        let spec = format!("fast_gemv_int4_g32:warps={warps}");
        let (_, plan) = gemv_plan(&plat, int4, &[&spec], (2560, 256), (x_bf16, y_bf16));
        let src = plan.steps[0].kernel.source();
        let key = override_entry(&src);
        assert_eq!(key, format!("tessera_gemv_int4_k256_w{warps}_{tag}"));
        assert_ne!(ov.path(key), ov.path("tessera_gemv_int4"));
        assert_ne!(ov.path(key), ov.path("tessera_gemv_int4_w4_f32_f32"));
        assert_eq!(
            ov.scan(key, false, || String::from("stock")).is_some(),
            warps == 8 && !x_bf16 && !y_bf16
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

fn unpack_output(got: &Tensor, want: &Tensor, y_bf16: bool) -> (Vec<f32>, Vec<f32>) {
    let want_f = if y_bf16 {
        BF16_FORM.roundtrip(want.floats().unwrap())
    } else {
        want.floats().unwrap().to_vec()
    };
    (got.floats().unwrap().to_vec(), want_f)
}

#[test]
fn mxfp8_knobs_parity() {
    with_cuda(|plat, eval| {
        let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
        let mut rng = Noise(0x5EED_F808);
        let cases = [
            (2304u64, 384u64, false, false, 1u64, 0u64, 1u64, 2u64),
            (2304, 384, true, false, 2, 0, 2, 4),
            (2304, 1024, true, true, 4, 0, 1, 1),
            (3072, 1024, false, false, 8, 1, 2, 8),
            (1792, 512, true, false, 16, 0, 0, 4),
            (768, 256, false, true, 1, 1, 1, 8),
            (256, 128, true, true, 4, 0, 2, 2),
            (1024, 256, false, true, 4, 0, 1, 4),
        ];
        for (k, n, x_bf16, y_bf16, warps, pf, lh, unroll) in cases {
            let specs = [
                format!("fast_gemv_mxfp8:warps={warps}"),
                format!("fast_gemv_mxfp8:prefetch={pf}"),
                format!("fast_gemv_mxfp8:load_hint={lh}"),
                format!("fast_gemv_mxfp8:unroll={unroll}"),
            ];
            let refs: Vec<&str> = specs.iter().map(String::as_str).collect();
            let (_, plan) = gemv_plan(&plat, mxfp8, &refs, (k, n), (x_bf16, y_bf16));
            assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8");
            let w_f32: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
            let w_raw = mxfp8.pack(&w_f32);
            let x_f32: Vec<f32> = (0..k as usize).map(|_| rng.draw() * 0.5).collect();
            let (x_in, ref_x) = if x_bf16 {
                let raw = BF16_FORM.pack(&x_f32);
                (
                    Tensor::from_bytes(vec![1, k as usize], DType::Bf16, &raw),
                    Tensor::f32(vec![1, k as usize], BF16_FORM.unpack_all(&raw)),
                )
            } else {
                (
                    Tensor::f32(vec![1, k as usize], x_f32.clone()),
                    Tensor::f32(vec![1, k as usize], x_f32),
                )
            };
            let ref_w = vec![Tensor::f32(
                vec![n as usize, k as usize],
                mxfp8.unpack_all(&w_raw),
            )];
            let want = run(
                &linear(&[Dim::bounded(Rows, 64)], k, n),
                &ref_w,
                0,
                &[ref_x],
            )
            .unwrap();
            let got = eval(plan, &Weight::Packed(mxfp8, w_raw), &x_in);
            let (got_f, want_f) = unpack_output(&got, &want[0], y_bf16);
            let (cos, diff) = (cosine_f32(&got_f, &want_f), max_abs_diff(&got_f, &want_f));
            assert!(
                cos > 0.9999 && diff < 0.05,
                "k={k} n={n} x_bf16={x_bf16} y_bf16={y_bf16} w={warps} pf={pf} lh={lh} u={unroll}: cos={cos} max_abs={diff}"
            );
        }
    });
}

#[test]
fn int4_warps_parity() {
    let int4 = named("int4_g32").unwrap();
    let plat = cuda_platform();
    let (_, plan) = gemv_plan(
        &plat,
        int4,
        &["fast_gemv_int4_g32:warps=4"],
        (1024, 256),
        (false, false),
    );
    assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_int4_g32");
    let (entry, pre) = fixed_meta(&plan.steps[0]);
    assert_eq!(entry, "tessera_gemv_int4_w4_f32_f32");
    assert!(pre.contains("#define GEMV_INT4_WARPS 4"), "got: {pre}");
    for k in [256u64, 512, 768, 1280] {
        let (_, p) = gemv_plan(
            &plat,
            int4,
            &["fast_gemv_int4_g32:warps=4"],
            (k, 256),
            (false, false),
        );
        assert_eq!(p.steps[0].kernel.name(), "fast_gemv_int4_g32");
    }

    with_cuda(|gpu_plat, eval| {
        let mut rng = Noise(0x1474_0A19);
        for (k, warps, y_bf16) in [
            (1024u64, 1u64, false),
            (1024, 4, false),
            (1024, 4, true),
            (1024, 8, false),
            (1024, 16, false),
            (256, 8, false),
            (512, 8, false),
            (768, 4, true),
            (1280, 8, false),
            (1536, 8, false),
            (1792, 4, false),
        ] {
            let spec = format!("fast_gemv_int4_g32:warps={warps}");
            let (g, plan) = gemv_plan(&gpu_plat, int4, &[&spec], (k, 256), (false, y_bf16));
            assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_int4_g32");
            let (entry, _) = fixed_meta(&plan.steps[0]);
            let io = if y_bf16 { "f32_bf16" } else { "f32_f32" };
            let want_entry = if !k.is_multiple_of(1024) {
                format!("tessera_gemv_int4_k256_w{warps}_{io}")
            } else if warps == 8 {
                "tessera_gemv_int4".to_string()
            } else {
                format!("tessera_gemv_int4_w{warps}_{io}")
            };
            assert_eq!(entry, want_entry);
            let ku = k as usize;
            let w_raw = int4.pack(
                &(0..(256 * ku))
                    .map(|_| rng.draw() * 0.25)
                    .collect::<Vec<_>>(),
            );
            let x_in = Tensor::f32(vec![1, ku], (0..ku).map(|_| rng.draw() * 0.5).collect());
            let want = run(
                &g,
                &[Tensor::f32(vec![256, ku], int4.unpack_all(&w_raw))],
                0,
                std::slice::from_ref(&x_in),
            )
            .unwrap();
            let got = eval(plan, &Weight::Packed(int4, w_raw), &x_in);
            let (got_f, want_f) = unpack_output(&got, &want[0], y_bf16);
            let (cos, diff) = (cosine_f32(&got_f, &want_f), max_abs_diff(&got_f, &want_f));
            assert!(
                cos > 0.9999 && diff < 0.05,
                "int4 k={k} warps={warps} y_bf16={y_bf16}: cos={cos} max_abs={diff}"
            );
        }
        // Large x * nibble stays finite after scaling.
        for k in [256usize, 1280] {
            let (g, plan) = gemv_plan(&gpu_plat, int4, &[], (k as u64, 32), (false, false));
            assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_int4_g32");
            let mut w_raw = vec![0x88u8; 32 * (k / 32) * 18];
            for r in 0..32 {
                for blk in 0..(k / 32) {
                    let off = (r * (k / 32) + blk) * 18;
                    w_raw[off..off + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                    if blk == 0 || blk == (k / 32) - 1 {
                        w_raw[off + 2] = 0x8C;
                    }
                }
            }
            let mut x_f32 = vec![0.0f32; k];
            (x_f32[0], x_f32[k - 32]) = (16384.0, 16384.0);
            let x_in = Tensor::f32(vec![1, k], x_f32);
            let want = run(
                &g,
                &[Tensor::f32(vec![32, k], int4.unpack_all(&w_raw))],
                0,
                std::slice::from_ref(&x_in),
            )
            .unwrap();
            let got = eval(plan, &Weight::Packed(int4, w_raw), &x_in);
            let (got_f, want_f) = unpack_output(&got, &want[0], false);
            assert!(got_f.iter().all(|v| v.is_finite()), "non-finite at k={k}");
            assert!(max_abs_diff(&got_f, &want_f) < 1e-3, "finite_range k={k}");
        }
    });
}
