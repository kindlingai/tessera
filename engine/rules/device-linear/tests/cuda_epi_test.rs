//! CUDA sigmoid/tanh, gated epilogue, and 128x128 BF16 matmul tests.

use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Platform, Site, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, with_bf16_x, with_stage};
use tessera_testkit::{Noise, cosine_f32, x_pair};

fn gated_graph(k: u64, n: u64, act: Option<Act>, gated: bool) -> Graph {
    let base = linear(&[Dim::bounded(Rows, 4096)], k, n);
    let Some(act) = act else { return base };
    let g = with_stage(base, Stage::Act(act), None);
    if !gated {
        return g;
    }
    let out_ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    with_stage(g, Stage::Mul, Some(out_ty))
}

fn bf16_dev(platform: Platform) -> Device {
    Device::default()
        .on(platform)
        .pinned(Pins::default().pin("w", BF16_FORM))
}

#[test]
fn cuda_epi_selection() {
    let lim = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX PRO 6000".into(),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(lim)
    };
    let dev = bf16_dev(cuda.clone());
    for (k, n, m, act, gated, want) in [
        (2304u64, 3072u64, 1u64, Act::Sigmoid, true, "fast_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "fast_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "fast_mm_bf16"),
        (2304, 3072, 64, Act::Sigmoid, true, "fast_mm_bf16"),
        (2304, 128, 1, Act::Sigmoid, false, "fast_gemv_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "fast_mm_bf16"),
        (2304, 128, 64, Act::Sigmoid, false, "fast_mm_bf16"),
        (256, 2304, 1, Act::Tanh, true, "fast_gemv_bf16"),
        (256, 2304, 1, Act::Tanh, false, "fast_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "fast_mm_bf16"),
        (64, 2304, 64, Act::Tanh, false, "fast_mm_bf16"),
    ] {
        let plan = lower(&gated_graph(k, n, Some(act), gated), 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names[0].starts_with(want) && !names.iter().any(|nm| nm.starts_with("map")));
    }
    let mut sm = cuda;
    (sm.limits.group_bytes, sm.limits.dynamic_group_bytes) = (32 * 1024, 0);
    let (sdev, sig) = (bf16_dev(sm), Some(Act::Sigmoid));
    let (big, wide) = ("tessera_mm_bf128x128", "tessera_mm_bf128");
    for (k, n, m, act, gated, x_bf, d, want) in [
        (320, 10240, 4096, sig, true, true, &dev, big),
        (2560, 6144, 4096, None, false, true, &dev, big),
        (2560, 6144, 4096, None, false, false, &dev, wide),
        (512, 4304, 192, None, false, true, &dev, wide),
        (512, 256, 4096, None, false, true, &sdev, "tessera_mm_bf64"),
    ] {
        let base = gated_graph(k, n, act, gated);
        let g = if x_bf { with_bf16_x(base) } else { base };
        let plan = lower(&g, 0, &[(Rows, m)], d).unwrap();
        assert_eq!(plan.steps[0].kernel.source().entry(), want);
    }
}

#[test]
fn cuda_epi_gpu_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let p0 = lower(
        &linear(&[Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let (plat, mut rng) = (open(p0, &settings).unwrap().platform(), Noise(0xC0DA_E110));
    let mut run_case = |dim: (u64, u64, u64), act, gated, io: (bool, bool), we: Option<&str>| {
        let (k, n, m) = dim;
        let base = gated_graph(k, n, act, gated);
        let g = if io.0 {
            with_bf16_x(base.clone())
        } else {
            base.clone()
        };
        let mut pins = Pins::default().pin("w", BF16_FORM);
        if io.1 {
            pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
        }
        let dev = Device::default().on(plat.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        if let Some(w) = we {
            assert_eq!(
                plan.steps[0].kernel.source().entry(),
                w,
                "{k}x{n}x{m} {io:?}"
            );
        }
        let wf: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
        let w_raw = BF16_FORM.pack(&wf);
        let rw = vec![Tensor::f32(
            vec![n as usize, k as usize],
            BF16_FORM.unpack_all(&w_raw),
        )];
        let (xr, xg) = x_pair(m as usize, k as usize, io.0, &mut rng);
        let (mut ri, mut gi) = (vec![xr], vec![xg]);
        if gated {
            let vals = (0..(m * n) as usize).map(|_| rng.draw() * 0.5).collect();
            let o = Tensor::f32(vec![m as usize, n as usize], vals);
            ri.push(o.clone());
            gi.push(o);
        }
        let want = run(&base, &rw, 0, &ri).unwrap();
        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, &Weight::Packed(BF16_FORM, w_raw))
            .unwrap();
        let views: Vec<_> = gi.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap();
        let wv = want[0].floats().unwrap();
        let rv = if io.1 {
            BF16_FORM.roundtrip(wv)
        } else {
            wv.to_vec()
        };
        assert!(
            cosine_f32(got[0].floats().unwrap(), &rv) > 0.9999,
            "{k}x{n}x{m}"
        );
    };
    let (sig, tan) = (Some(Act::Sigmoid), Some(Act::Tanh));
    for (k, n, m, act, gated) in [
        (2304u64, 3072u64, 1u64, sig, true),
        (1024, 64, 1, sig, true),
        (2304, 128, 1, sig, false),
        (256, 512, 1, tan, true),
        (256, 512, 1, tan, false),
        (2304, 3072, 4, sig, true),
        (2304, 128, 4, sig, false),
        (2304, 24, 8, sig, false),
        (256, 24, 8, sig, false),
        (256, 512, 64, sig, true),
        (2304, 128, 64, sig, false),
        (64, 256, 4, tan, true),
        (64, 256, 64, tan, false),
    ] {
        run_case((k, n, m), act, gated, (false, false), None);
    }
    let big = Some("tessera_mm_bf128x128");
    for (k, n, m, act, gated, io, want) in [
        (16, 1024, 768, None, false, (true, false), big),
        (32, 1024, 768, sig, true, (true, true), big),
        (48, 768, 1024, None, false, (false, true), None),
        (96, 1280, 773, None, false, (true, false), big),
        (320, 2048, 513, sig, true, (true, false), big),
        (512, 1408, 2048, None, false, (true, true), big),
    ] {
        run_case((k, n, m), act, gated, io, want);
    }
}
