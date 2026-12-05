//! Lowering and CUDA parity for narrow and multi MXFP8 GEMV.

mod common;

use tessera_cuda_linear as _;

use tessera_device_linear as _;

use common::{assert_close, cuda_settings, gpu_out, names, rand_tensor, ref_out};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Graph, Node, NodeId, Op, PathSeg, Row, Stage, TensorType,
};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Settings, lower};
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn proj_graph(ns: &[u64], k: u64, epi: u8) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![DimExpr::from(Rows), k.into()], DType::F32),
        }],
    );
    let outs: Vec<_> = ns
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let nm = if ns.len() == 1 {
                "proj".into()
            } else {
                format!("proj_{i}")
            };
            let w = Linear::of(m.weight(
                &[PathSeg::Field(nm)],
                TensorType::new(vec![n.into(), k.into()], DType::F32),
            ));
            x.matmul(&w)
        })
        .collect();
    let out = outs.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    let mut g = m.finish([(Role::Logits, &out)]);
    let mut push = |stage| {
        let prev = g.entries[0].outputs[0].node;
        let ty = g.nodes[prev.0 as usize].ty.clone();
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op: Op::Row(Row(vec![stage])),
            args: vec![prev],
            ty,
            numerics: None,
        });
        g.entries[0].outputs[0].node = id;
    };
    if epi == 1 {
        push(Stage::Scale(0.5));
        push(Stage::Act(Act::Silu));
    } else if epi == 2 {
        push(Stage::Scale(0.25));
        push(Stage::Act(Act::Sigmoid));
        push(Stage::Scale(2.0));
    }
    g
}

fn pin_projs(count: usize, act: &'static dyn Stored, mx8: &'static dyn Stored) -> Pins {
    let mut pins = Pins::all(act);
    if count == 1 {
        return pins.pin("proj", mx8);
    }
    for idx in 0..count {
        let name = format!("proj_{idx}");
        pins = pins.pin(&name, mx8);
    }
    pins
}

fn narrow_plat(arch: &str, name: Option<&str>, units: usize, bw: f64) -> Platform {
    let mut plat = Platform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    });
    (plat.backend, plat.arch, plat.units, plat.bandwidth) = ("cuda".into(), arch.into(), units, bw);
    if let Some(n) = name {
        plat.name = n.into();
    }
    plat
}

fn lower_names(
    (arch, name, units, bw): (&str, &str, usize, f64),
    m: u64,
    ns: &[u64],
    k: u64,
    bf16: bool,
    epi: u8,
) -> Vec<&'static str> {
    let g = proj_graph(ns, k, epi);
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
    let dev = Device::guess(&Settings::default())
        .on(narrow_plat(arch, Some(name), units, bw))
        .pinned(pin_projs(ns.len(), act, mx8))
        .with_compute(if bf16 { Compute::Bf16 } else { Compute::Exact });
    names(&lower(&g, 0, &[(Rows, m)], &dev).expect("lower plan"))
}

#[test]
fn mxfp8_narrow_lower() {
    let sm120 = ("sm_120", "RTX PRO 6000", 188usize, 1792e9);
    let gb10 = ("sm_121", "GB10", 48usize, 273e9);

    for (n, k, bf16, epi) in [
        (256, 8192, true, 0),
        (256, 8192, false, 0),
        (256, 8192, true, 1),
        (256, 8192, false, 1),
        (256, 8192, false, 2),
        (512, 8192, true, 0),
        (128, 4096, true, 0),
    ] {
        let names = lower_names(sm120, 1, &[n], k, bf16, epi);
        assert!(
            names.contains(&"cuda_gemv_mxfp8_narrow"),
            "sm_120 1x{n}x{k} bf16={bf16} epi={epi} got {names:?}"
        );
    }

    let gb10_thin = lower_names(gb10, 1, &[64], 8192, true, 0);
    assert!(
        gb10_thin.contains(&"cuda_gemv_mxfp8_narrow"),
        "gb10 1x64x8192 got {gb10_thin:?}"
    );
    for epi in [0u8, 1] {
        let gb10_kv = lower_names(gb10, 1, &[256], 8192, epi == 0, epi);
        assert!(
            !gb10_kv.contains(&"lanes_mxfp8"),
            "gb10 epi={epi} got {gb10_kv:?}"
        );
    }

    for (tag, p) in [("sm_120", sm120), ("gb10", gb10)] {
        let wide = lower_names(p, 1, &[2048], 8192, true, 0);
        assert!(
            wide.contains(&"cuda_mxfp8_decode") && !wide.contains(&"cuda_gemv_mxfp8_narrow"),
            "{tag} wide {wide:?}"
        );
        let batch = lower_names(p, 2, &[256], 8192, true, 0);
        assert!(
            !batch.contains(&"cuda_gemv_mxfp8_narrow"),
            "{tag} batch {batch:?}"
        );
        for (ns, k, bf16) in [
            (&[2048u64, 256, 256][..], 8192u64, true),
            (&[2048u64, 256, 256][..], 8192u64, false),
            (&[1024u64, 1024][..], 4096u64, true),
        ] {
            let names = lower_names(p, 1, ns, k, bf16, 0);
            assert!(
                names.contains(&"cuda_gemv_mxfp8_multi"),
                "{tag} 1x{ns:?}x{k} got {names:?}"
            );
        }
        let tiny = lower_names(p, 1, &[128, 128], 8192, true, 0);
        assert!(
            !tiny.contains(&"cuda_gemv_mxfp8_multi"),
            "{tag} tiny {tiny:?}"
        );
    }
}

/// Output rows, depth, bf16 input and output, epilogue.
type Case<'a> = (&'a [usize], usize, bool, bool, u8);

fn check_parity(settings: &Settings, case: Case, want_kernel: &str, form: &str) -> Vec<f32> {
    let (ns, k, x_bf16, y_bf16, epi) = case;
    let ns_u64: Vec<u64> = ns.iter().map(|&n| n as u64).collect();
    let g = proj_graph(&ns_u64, k as u64, epi);
    let mx8 = named(form).expect("weight form");
    let x_form: &'static dyn Stored = if x_bf16 { BF16_FORM } else { F32_FORM };
    let y_form: &'static dyn Stored = if y_bf16 { BF16_FORM } else { F32_FORM };
    let pins = pin_projs(ns.len(), y_form, mx8).pin("forward.in.0", x_form);
    let dev = Device::guess(settings)
        .pinned(pins)
        .with_compute(if x_bf16 || y_bf16 {
            Compute::Bf16
        } else {
            Compute::Exact
        })
        .favoring(want_kernel);
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
    let label = format!("1x{ns:?}x{k} x_bf16={x_bf16} y_bf16={y_bf16}");
    let got = names(&plan);
    assert!(got.contains(&want_kernel), "{label} lowered to {got:?}");

    let mut rng = Noise(1000 + ns[0] as u64 + k as u64 + ns.len() as u64);
    let weights: Vec<Tensor> = ns
        .iter()
        .map(|&n| rand_tensor(&mut rng, vec![n, k], 0.25, mx8))
        .collect();
    let x_t = rand_tensor(&mut rng, vec![1, k], 0.5, x_form);
    let expected = ref_out(&g, &weights, std::slice::from_ref(&x_t));
    let got = gpu_out(plan, settings, &weights.iter().collect::<Vec<_>>(), &[x_t]);
    let tol = if y_bf16 { 0.15 } else { 1e-3 };
    assert_close(&expected, &got, 0.9999, tol, &label);
    got
}

/// Both layouts give the same bits and match the reference.
fn check_layouts(settings: &Settings, case: Case, want: &str) {
    let (ns, k) = (case.0, case.1);
    let run = |form| check_parity(settings, case, want, form);
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert_eq!(
        bits(run("mxfp8p")),
        bits(run("mxfp8")),
        "1x{ns:?}x{k} planar"
    );
}

#[test]
fn narrow_knobs() {
    let base = Device::guess(&Settings::default())
        .on(narrow_plat("sm_120", None, 188, 1792e9))
        .pinned(pin_projs(1, BF16_FORM, named("mxfp8").unwrap()))
        .with_compute(Compute::Bf16)
        .favoring("cuda_gemv_mxfp8_narrow");
    let has = |n, k, kv: Option<(&str, u64)>| {
        let mut dev = base.clone();
        if let Some((nm, v)) = kv {
            dev.knobs.set(nm, v).unwrap();
        }
        lower(&proj_graph(&[n], k, 0), 0, &[(Rows, 1)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_gemv_mxfp8_narrow")
    };
    assert!(!has(768, 8192, None) && has(768, 8192, Some(("mxfp8_narrow:max_narrow_n", 1024))));
    assert!(has(256, 2048, None) && !has(256, 2048, Some(("mxfp8_narrow:min_narrow_k", 4096))));
}

#[test]
fn mxfp8p_narrow_and_fallback() {
    let gb10 = common::cuda_gb10("sm_121a");
    let planar = named("mxfp8p").expect("mxfp8p form");
    let dev = Device::default()
        .on(gb10)
        .pinned(pin_projs(1, BF16_FORM, planar))
        .with_compute(Compute::Bf16);
    for (n, k) in [(256, 8192), (512, 2048), (128, 8192)] {
        let g = proj_graph(&[n], k, 0);
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(
            plan.steps[0].kernel.name(),
            "cuda_gemv_mxfp8_narrow",
            "{n}x{k}: {}",
            tessera_lower::explain(&g, 0, &[(Rows, 1)], &dev)
                .unwrap()
                .format(10)
        );
        assert_eq!(common::step_entry(&plan.steps[0]), "tessera_mxfp8p_narrow");
    }
    // K off a 1024-column boundary keeps fast_gemv_mxfp8.
    let p_2560 = lower(&proj_graph(&[128], 2560, 0), 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(p_2560.steps[0].kernel.name(), "fast_gemv_mxfp8");
    assert_eq!(common::step_entry(&p_2560.steps[0]), "tessera_gemv_mxfp8p");
    // Excluding narrow or setting fast_gemv knobs keeps fast_gemv_mxfp8.
    let no_nar = dev.clone().without("cuda_gemv_mxfp8_narrow");
    let p_ex = lower(&proj_graph(&[256], 8192, 0), 0, &[(Rows, 1)], &no_nar).unwrap();
    assert_eq!(p_ex.steps[0].kernel.name(), "fast_gemv_mxfp8");
    let mut tuned = dev;
    tuned.knobs.parse("fast_gemv_mxfp8:warps=4").unwrap();
    let p_kn = lower(&proj_graph(&[256], 8192, 0), 0, &[(Rows, 1)], &tuned).unwrap();
    assert_eq!(p_kn.steps[0].kernel.name(), "fast_gemv_mxfp8");
}

#[test]
fn mxfp8_narrow_parity() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    for (n, k, x_bf16, y_bf16, epi) in [
        (256, 8192, true, true, 0),
        (256, 8192, false, false, 0),
        (256, 8192, true, false, 1),
        (256, 8192, false, false, 1),
        (256, 8192, true, true, 2),
        (128, 2048, true, false, 0),
        (64, 4096, false, true, 0),
        (128, 16384, true, true, 0),
    ] {
        check_layouts(
            &settings,
            (&[n], k, x_bf16, y_bf16, epi),
            "cuda_gemv_mxfp8_narrow",
        );
    }
    for (ns, k, bf16) in [
        (&[2048usize, 256, 256][..], 8192usize, true),
        (&[2048usize, 256, 256][..], 8192usize, false),
        (&[512usize, 512][..], 4096usize, true),
        (&[512usize, 512][..], 4096usize, false),
    ] {
        check_layouts(&settings, (ns, k, bf16, bf16, 0), "cuda_gemv_mxfp8_multi");
    }
    // Planar narrow and multi honor load_hint and unroll knobs.
    let mut rng = Noise(0x5EED_4444);
    let mxp = named("mxfp8p").unwrap();
    let w_t = rand_tensor(&mut rng, vec![256, 2048], 0.25, mxp);
    let x_t = rand_tensor(&mut rng, vec![1, 2048], 0.5, BF16_FORM);
    let g = proj_graph(&[256], 2048, 0);
    let want = ref_out(&g, std::slice::from_ref(&w_t), std::slice::from_ref(&x_t));
    for lh in [1, 2] {
        let dev = common::with_knobs(
            Device::guess(&settings)
                .pinned(pin_projs(1, BF16_FORM, mxp))
                .with_compute(Compute::Bf16)
                .favoring("cuda_gemv_mxfp8_narrow"),
            "mxfp8_narrow",
            &[&format!("load_hint={lh}"), "unroll=2"],
        );
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let got = gpu_out(plan, &settings, &[&w_t], std::slice::from_ref(&x_t));
        assert_close(&want, &got, 0.9999, 0.15, &format!("planar narrow lh={lh}"));
    }
}
