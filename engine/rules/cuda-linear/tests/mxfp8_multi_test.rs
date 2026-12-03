//! Lowering and CUDA parity tests for `cuda_gemv_mxfp8_multi`.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn sibling_graph(ns: &[u64], k: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![DimExpr::from(Rows), k.into()], DType::F32),
        }],
    );
    let mut outs = Vec::with_capacity(ns.len());
    for (idx, &n) in ns.iter().enumerate() {
        let name = format!("proj_{idx}");
        let w = Linear::of(m.weight(
            &[PathSeg::Field(name)],
            TensorType::new(vec![n.into(), k.into()], DType::F32),
        ));
        outs.push(x.matmul(&w));
    }
    let joined = outs
        .into_iter()
        .reduce(|a, b| a.concat(&b))
        .expect("at least one projection");
    m.finish([(Role::Logits, &joined)])
}

fn lower_names(
    (arch, name, units, bw): (&str, &str, usize, f64),
    m: u64,
    ns: &[u64],
    k: u64,
    bf16: bool,
) -> Vec<String> {
    let g = sibling_graph(ns, k);
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
    let mut pins = Pins::all(act);
    for idx in 0..ns.len() {
        let name = format!("proj_{idx}");
        pins = pins.pin(&name, mx8);
    }
    let mut plat = Platform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    });
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), arch.into(), name.into());
    (plat.units, plat.bandwidth) = (units, bw);
    let dev = Device::guess(&Settings::default())
        .on(plat)
        .pinned(pins)
        .with_compute(if bf16 { Compute::Bf16 } else { Compute::Exact });
    lower(&g, 0, &[(Rows, m)], &dev)
        .expect("lower plan")
        .steps
        .iter()
        .map(|s| s.kernel.name().to_string())
        .collect()
}

#[test]
fn mxfp8_multi_lower() {
    let sm120 = ("sm_120", "RTX PRO 6000", 188usize, 1792e9);
    let gb10 = ("sm_121", "GB10", 48usize, 273e9);

    for (tag, p) in [("sm_120", sm120), ("gb10", gb10)] {
        for (ns, k, bf16) in [
            (&[2048u64, 256, 256][..], 8192u64, true),
            (&[2048u64, 256, 256][..], 8192u64, false),
            (&[1024u64, 1024][..], 4096u64, true),
        ] {
            let names = lower_names(p, 1, ns, k, bf16);
            assert!(
                names.iter().any(|s| s == "cuda_gemv_mxfp8_multi"),
                "{tag} 1x{ns:?}x{k} bf16={bf16} got {names:?}"
            );
        }

        let tiny = lower_names(p, 1, &[128, 128], 8192, true);
        assert!(
            !tiny.iter().any(|s| s == "cuda_gemv_mxfp8_multi"),
            "{tag} tiny 1x[128,128]x8192 should stay narrow, got {tiny:?}"
        );
    }
}

fn cuda_live() -> Option<Settings> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
}

fn check_parity(settings: &Settings, ns: &[usize], k: usize, bf16: bool) {
    let ns_u64: Vec<u64> = ns.iter().map(|&n| n as u64).collect();
    let g = sibling_graph(&ns_u64, k as u64);
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
    let mut pins = Pins::all(act);
    for idx in 0..ns.len() {
        let name = format!("proj_{idx}");
        pins = pins.pin(&name, mx8);
    }
    let dev = Device::guess(settings).pinned(pins).with_compute(if bf16 {
        Compute::Bf16
    } else {
        Compute::Exact
    });
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.contains(&"cuda_gemv_mxfp8_multi"),
        "1x{ns:?}x{k} bf16={bf16} lowered to {names:?}"
    );

    let mut rng = Noise(2000 + k as u64 + ns.len() as u64);
    let mut weights = Vec::with_capacity(ns.len());
    for &n in ns {
        let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.25).collect();
        weights.push(Tensor::f32(vec![n, k], mx8.roundtrip(&raw)));
    }
    let x_raw: Vec<f32> = (0..k).map(|_| rng.draw() * 0.5).collect();
    let x_t = Tensor::f32(vec![1, k], act.roundtrip(&x_raw));

    let expected = run(&g, &weights, 0, std::slice::from_ref(&x_t))
        .expect("interp")
        .remove(0)
        .floats()
        .expect("f32")
        .to_vec();

    let mut rt = open(plan, settings).expect("open");
    for (idx, w) in weights.iter().enumerate() {
        rt.load(idx as u32, w.view()).expect("load");
    }
    let got = rt
        .run(&[x_t.view()])
        .expect("run")
        .remove(0)
        .floats()
        .expect("f32")
        .to_vec();

    let cos = cosine_f32(&expected, &got);
    let max_d = max_abs_diff(&expected, &got);
    let tol = if bf16 { 0.08 } else { 1e-3 };
    assert!(
        cos > 0.9999 && max_d < tol,
        "1x{ns:?}x{k} bf16={bf16}: cos={cos:.6} max_d={max_d:.5} (tol={tol})"
    );
}

#[test]
fn mxfp8_multi_cuda_parity() {
    let Some(settings) = cuda_live() else {
        return;
    };
    check_parity(&settings, &[2048, 256, 256], 8192, true);
    check_parity(&settings, &[2048, 256, 256], 8192, false);
    check_parity(&settings, &[512, 512], 4096, true);
    check_parity(&settings, &[512, 512], 4096, false);
}
