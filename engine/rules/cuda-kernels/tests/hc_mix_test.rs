//! Selection and live CUDA parity tests for `cuda_hc_down_inject` and `cuda_hc_up_mix`.

use tessera_cuda_kernels::cuda_hc_mix_source;
use tessera_gpukit::{
    backend::{Backend, picked},
    platform::Platform,
};
use tessera_graph::{
    Act, DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, Node, NodeId, Op, Output,
    Port, Role, Row, Shape, Stage, TensorType, View, Weight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Limits, Pins, Settings, form::BF16_FORM, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use {tessera_cuda_kernels as _, tessera_kernels as _, tessera_linear as _};

fn push(g: &mut Graph, op: Op, args: Vec<NodeId>, dims: Vec<DimExpr>, dt: DType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty: TensorType::new(dims, dt),
        numerics: None,
    });
    id
}

fn push_weight(g: &mut Graph, dims: Vec<DimExpr>, dt: DType) -> NodeId {
    let wi = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![],
        ty: TensorType::new(dims.clone(), dt),
    });
    push(g, Op::Weight(wi), vec![], dims, dt)
}

fn push_up_mix(
    g: &mut Graph,
    down: NodeId,
    hn: NodeId,
    w_up: NodeId,
    r: DimExpr,
    hidden: u64,
) -> NodeId {
    let hc = 4u64;
    let hd = vec![r.clone(), (hc * hidden).into()];
    let mat = push(g, Op::Matmul, vec![down, w_up], hd.clone(), DType::F32);
    let sig = push(
        g,
        Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
        vec![mat],
        hd.clone(),
        DType::F32,
    );
    let mul = push(
        g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![hn, sig],
        hd,
        DType::F32,
    );
    let rsh_dims = vec![r.clone(), hc.into(), hidden.into()];
    let rsh = push(
        g,
        Op::View(View::Reshape(Shape(rsh_dims.clone()))),
        vec![mul],
        rsh_dims,
        DType::F32,
    );
    push(
        g,
        Op::Mean(1),
        vec![rsh],
        vec![r, hidden.into()],
        DType::F32,
    )
}

fn hc_up_mix_graph(hidden: u64, rank: u64, dt_down: DType, dt_hn: DType, dt_w: DType) -> Graph {
    let hc = 4u64;
    let r = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let dd = vec![r.clone(), rank.into()];
    let hd = vec![r.clone(), (hc * hidden).into()];
    let down = push(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        dd.clone(),
        dt_down,
    );
    let hn = push(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        vec![],
        hd.clone(),
        dt_hn,
    );
    let w_up = push_weight(&mut g, vec![(hc * hidden).into(), rank.into()], dt_w);
    let out = push_up_mix(&mut g, down, hn, w_up, r, hidden);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![
            Port {
                role: Role::Tokens,
                ty: TensorType::new(dd, dt_down),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(hd, dt_hn),
            },
        ],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn hc_pre_graph(hidden: u64, rank: u64, dt_hn: DType, dt_w: DType) -> Graph {
    let hc = 4u64;
    let r = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let hd = vec![r.clone(), (hc * hidden).into()];
    let dd = vec![r.clone(), rank.into()];
    let id = vec![r.clone(), hc.into()];
    let hn = push(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        hd.clone(),
        dt_hn,
    );
    let w_dn = push_weight(&mut g, vec![rank.into(), (hc * hidden).into()], dt_w);
    let w_inj = push_weight(&mut g, vec![hc.into(), (hc * hidden).into()], dt_w);
    let w_up = push_weight(&mut g, vec![(hc * hidden).into(), rank.into()], dt_w);

    let dn_mm = push(&mut g, Op::Matmul, vec![hn, w_dn], dd.clone(), DType::F32);
    let dn_sc = push(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(0.25)])),
        vec![dn_mm],
        dd.clone(),
        DType::F32,
    );
    let down = push(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![dn_sc],
        dd,
        DType::F32,
    );

    let inj_mm = push(&mut g, Op::Matmul, vec![hn, w_inj], id.clone(), DType::F32);
    let inj_sc = push(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(0.25)])),
        vec![inj_mm],
        id.clone(),
        DType::F32,
    );
    let inj_sig = push(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
        vec![inj_sc],
        id.clone(),
        DType::F32,
    );
    let inj = push(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(2.0)])),
        vec![inj_sig],
        id,
        DType::F32,
    );

    let mixed = push_up_mix(&mut g, down, hn, w_up, r, hidden);

    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: TensorType::new(hd, dt_hn),
        }],
        outputs: vec![
            Output {
                role: Role::Logits,
                node: mixed,
            },
            Output {
                role: Role::Logits,
                node: inj,
            },
        ],
    });
    g
}

fn to_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::Bf16 {
        t.bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
            .collect()
    } else {
        t.floats().unwrap().to_vec()
    }
}

fn make_tensor(shape: Vec<usize>, dt: DType, rng: &mut Noise, scale: f32) -> Tensor {
    let vals: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * scale)
        .collect();
    if dt == DType::Bf16 {
        let bytes: Vec<u8> = vals
            .into_iter()
            .flat_map(|v| {
                let b = v.to_bits();
                (((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16).to_le_bytes()
            })
            .collect();
        Tensor::from_bytes(shape, DType::Bf16, &bytes)
    } else {
        Tensor::f32(shape, vals)
    }
}

fn gb10_platform() -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        })
    }
}

#[test]
fn hc_mix_select() {
    let src = cuda_hc_mix_source();
    for sym in [
        "cuda_hc_down_inject_f32",
        "cuda_hc_down_inject_bf16",
        "cuda_hc_up_mix_f32",
        "cuda_hc_up_mix_bf16",
    ] {
        assert!(src.contains(sym), "missing {sym}");
    }
    let s = Settings::default();
    let dev = Device::guess(&s)
        .on(gb10_platform())
        .pinned(Pins::all(BF16_FORM));

    let g_up = hc_up_mix_graph(2560, 320, DType::F32, DType::F32, DType::Bf16);
    let plan_up = lower(&g_up, 0, &[(Rows, 2048)], &dev).unwrap();
    assert_eq!(
        plan_up.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
        vec!["cuda_hc_up_mix"]
    );

    let g_pre = hc_pre_graph(2560, 320, DType::F32, DType::Bf16);
    let plan_pre = lower(&g_pre, 0, &[(Rows, 2048)], &dev).unwrap();
    assert_eq!(
        plan_pre.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
        vec!["cuda_hc_down_inject", "cuda_hc_up_mix"]
    );
}

fn cuda_dev(settings: &Settings, platform: &Platform, bf16_act: bool, bf16_out: bool) -> Device {
    let mut pins = Pins::all(BF16_FORM);
    if bf16_act {
        pins.activations = BF16_FORM;
    }
    if bf16_out {
        pins.outputs = BF16_FORM;
    }
    Device::guess(settings).pinned(pins).on(platform.clone())
}

#[test]
fn hc_mix_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &hc_up_mix_graph(64, 64, DType::F32, DType::F32, DType::Bf16),
        0,
        &[(Rows, 64)],
        &Device::guess(&settings).pinned(Pins::all(BF16_FORM)),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(9191);

    for &(rows, hidden, rank, dt_down, dt_hn, bf16_out) in &[
        (32usize, 64usize, 48usize, DType::F32, DType::F32, false),
        (130, 128, 320, DType::F32, DType::F32, false),
        (130, 128, 320, DType::Bf16, DType::F32, false),
        (130, 128, 320, DType::Bf16, DType::Bf16, true),
    ] {
        let g = hc_up_mix_graph(hidden as u64, rank as u64, dt_down, dt_hn, DType::Bf16);
        let g_ref = hc_up_mix_graph(
            hidden as u64,
            rank as u64,
            DType::F32,
            DType::F32,
            DType::F32,
        );
        let dev = cuda_dev(&settings, &platform, false, bf16_out);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            (plan.steps.len(), plan.steps[0].rule),
            (1, "cuda_hc_up_mix")
        );

        let down_in = make_tensor(vec![rows, rank], dt_down, &mut rng, 0.25);
        let hn_in = make_tensor(vec![rows, 4 * hidden], dt_hn, &mut rng, 0.5);
        let w_up = make_tensor(vec![4 * hidden, rank], DType::Bf16, &mut rng, 0.2);

        let want = run(
            &g_ref,
            &[Tensor::f32(vec![4 * hidden, rank], to_f32(&w_up))],
            0,
            &[
                Tensor::f32(vec![rows, rank], to_f32(&down_in)),
                Tensor::f32(vec![rows, 4 * hidden], to_f32(&hn_in)),
            ],
        )
        .unwrap();

        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_up.view()).unwrap();
        let got = runner
            .run(&[down_in.view(), hn_in.view()])
            .unwrap()
            .remove(0);

        let diff = max_abs_diff(&to_f32(&got), want[0].floats().unwrap());
        assert!(
            diff <= 2e-2,
            "up_mix rows={rows} hidden={hidden} rank={rank} dt_down={dt_down:?} dt_hn={dt_hn:?} bf16_out={bf16_out}: diff={diff}"
        );
    }

    for &(rows, hidden, rank, dt_hn, bf16_store) in &[
        (32usize, 64usize, 64usize, DType::F32, false),
        (130, 128, 320, DType::F32, false),
        (130, 128, 320, DType::Bf16, false),
        (130, 128, 320, DType::Bf16, true),
    ] {
        let g = hc_pre_graph(hidden as u64, rank as u64, dt_hn, DType::Bf16);
        let g_ref = hc_pre_graph(hidden as u64, rank as u64, DType::F32, DType::F32);
        let dev = cuda_dev(&settings, &platform, bf16_store, bf16_store);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            plan.steps.iter().map(|st| st.rule).collect::<Vec<_>>(),
            vec!["cuda_hc_down_inject", "cuda_hc_up_mix"]
        );

        let k = 4 * hidden;
        let hn_in = make_tensor(vec![rows, k], dt_hn, &mut rng, 0.4);
        let w_dn = make_tensor(vec![rank, k], DType::Bf16, &mut rng, 0.15);
        let w_inj = make_tensor(vec![4, k], DType::Bf16, &mut rng, 0.15);
        let w_up = make_tensor(vec![k, rank], DType::Bf16, &mut rng, 0.15);

        let want = run(
            &g_ref,
            &[
                Tensor::f32(vec![rank, k], to_f32(&w_dn)),
                Tensor::f32(vec![4, k], to_f32(&w_inj)),
                Tensor::f32(vec![k, rank], to_f32(&w_up)),
            ],
            0,
            &[Tensor::f32(vec![rows, k], to_f32(&hn_in))],
        )
        .unwrap();

        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_dn.view()).unwrap();
        runner.load(1, w_inj.view()).unwrap();
        runner.load(2, w_up.view()).unwrap();
        let got = runner.run(&[hn_in.view()]).unwrap();

        let d_mixed = max_abs_diff(&to_f32(&got[0]), want[0].floats().unwrap());
        let d_inj = max_abs_diff(&to_f32(&got[1]), want[1].floats().unwrap());
        assert!(
            d_mixed <= 2.5e-2 && d_inj <= 2.5e-2,
            "pre rows={rows} hidden={hidden} rank={rank} dt_hn={dt_hn:?} bf16_store={bf16_store}: d_mixed={d_mixed} d_inj={d_inj}"
        );
    }
}
