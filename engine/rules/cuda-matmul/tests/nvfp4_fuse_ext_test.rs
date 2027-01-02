//! Lowering and CUDA parity for fused NVFP4 and MXFP8 packs.

mod common;

use common::{live_cuda, logits_port, make_dev, run_plan, set_bf16_inputs};
use tessera_cuda_linear as _;
use tessera_cuda_matmul as _;
use tessera_cuda_mhc as _;
use tessera_device_linear as _;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, Graph, PathSeg, TensorType};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, lower};
use tessera_rule_cases::testing::cuda::{assert_close, cuda_gb10};
use tessera_rule_cases::testing::linear::rand_tensor;
use tessera_rule_cases::testing::picked::act_in;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Norm, Role, Tensor as TrTensor};

const STREAMS: DimName = DimName::named("Streams");

fn relu2_graph(max_m: u64, k: u64, n: u64, cap: Option<f32>) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_m)]);
    let [x] = m.entry(
        EntryKind::Forward,
        [logits_port(TensorType::new(
            vec![DimExpr::from(Rows), k.into()],
            DType::F32,
        ))],
    );
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    let pre = match cap {
        Some(c) => x.scale(c.recip()).act(Act::Tanh).scale(c),
        None => x,
    };
    let r = pre.act(Act::Relu);
    let y = r.mul(&r).matmul(&w);
    m.finish([(Role::Logits, &y)])
}

fn wide_graph(rows: u64, dim: u64, n: u64, mode: u8) -> Graph {
    let dims = [(Rows, rows), (STREAMS, 3), (Hidden, dim)];
    let m = Model::new(dims.map(|(nm, v)| Dim::fixed(nm, v)).into());
    let s_ty = TensorType::new(vec![STREAMS.into()], DType::F32);
    let h_ty = TensorType::new(vec![Hidden.into()], DType::F32);
    let wf = |nm: &str, ty: TensorType| m.weight(&[PathSeg::Field(nm.into())], ty);
    let [read_a, read_b, write_l, ret_l] = ["ra", "rb", "wl", "rl"].map(|nm| wf(nm, s_ty.clone()));
    let [gain_a, gain_b] = ["ga", "gb"].map(|nm| Norm::of(wf(nm, h_ty.clone())));
    let w = Linear::of(wf(
        "w",
        TensorType::new(vec![n.into(), Hidden.into()], DType::F32),
    ));
    let rd = |st: &TrTensor, lg: &TrTensor| {
        let g = lg
            .act(Act::Sigmoid)
            .reshape(vec![1u64.into(), STREAMS.into()])
            .expand(0, Rows);
        st.mix(1, &g)
    };
    let wr = |st: &TrTensor, u: &TrTensor| {
        let bc = |x: TrTensor| {
            x.reshape(vec![1u64.into(), STREAMS.into(), 1u64.into()])
                .expand(0, Rows)
                .expand(2, Hidden)
        };
        let gw = bc(write_l.act(Act::Sigmoid).scale(2.0));
        let gr = bc(ret_l.scale(-1.0).act(Act::Sigmoid).scale(-0.1).shift(1.0));
        let eu = u
            .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
            .expand(1, STREAMS);
        st.mul(&gr).add(&eu.mul(&gw))
    };
    let p_s = logits_port(TensorType::new(
        vec![Rows.into(), STREAMS.into(), Hidden.into()],
        DType::F32,
    ));
    let p_u = logits_port(TensorType::new(
        vec![Rows.into(), Hidden.into()],
        DType::F32,
    ));
    if mode == 0 {
        let [s] = m.entry(EntryKind::Forward, [p_s]);
        let y = rd(&s.scale(1.0), &read_a)
            .rms_norm(&gain_a, 1e-5)
            .matmul(&w);
        return m.finish([(Role::Logits, &y)]);
    }
    let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
    let next = wr(&s.scale(1.0), &u.scale(1.0));
    let na = rd(&next, &read_a).rms_norm(&gain_a, 1e-5);
    if mode == 1 {
        let y = na.matmul(&w);
        let ns = next.scale(1.0);
        return m.finish([(Role::Logits, &y), (Role::Taps, &ns)]);
    }
    if mode == 3 {
        let w2 = Linear::of(wf(
            "w2",
            TensorType::new(vec![n.into(), Hidden.into()], DType::F32),
        ));
        return m.finish([
            (Role::Logits, &na.matmul(&w)),
            (Role::Taps, &na.matmul(&w2)),
        ]);
    }
    let nb = rd(&next, &read_b).rms_norm(&gain_b, 2e-5);
    let y = nb.matmul(&w);
    let ns = next.scale(1.0);
    m.finish([(Role::Logits, &y), (Role::Taps, &na), (Role::Taps, &ns)])
}

#[test]
fn relu2_pack_parity() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(0x4E10);
    for (k, cap) in [(256usize, Some(16.0f32)), (256, None), (12288, Some(16.0))] {
        let (m, n) = (257usize, 512usize);
        let g = set_bf16_inputs(relu2_graph(m as u64, k as u64, n as u64, cap), &[0]);
        let mut pins = Pins::all(BF16_FORM).pin("w", nv);
        (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
        let d_on = make_dev("sm_121", pins.clone(), "2", false);
        let mut d_off = d_on.clone();
        d_off.knobs.parse("nvfp4_fuse:relu2=0").unwrap();
        let p_on = lower(&g, 0, &[(Rows, m as u64)], &d_on).unwrap();
        let p_off = lower(&g, 0, &[(Rows, m as u64)], &d_off).unwrap();
        assert!(
            p_on.steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_nvfp4_pack_relu2_dyn")
        );
        assert!(!p_on.steps.iter().any(|s| s.kernel.name() == "map"));
        assert!(p_off.steps.iter().any(|s| s.kernel.name() == "map"));

        let Some(set) = &live else { continue };
        let w = rand_tensor(&mut rng, vec![n, k], 0.05, nv);
        let vals: Vec<f32> = (0..m * k).map(|_| rng.draw() * 2.0).collect();
        let x = act_in(vec![m, k], &vals, true);
        let want = run_plan(p_off, set, &[&w], std::slice::from_ref(&x));
        let got = run_plan(p_on, set, &[&w], std::slice::from_ref(&x));
        assert_close(&want[0], &got[0], 0.9995, 5e-2, &format!("r2_k{k}"));
    }
}

struct WideCase {
    m: usize,
    n: usize,
    dim: usize,
    mode: u8,
    w_form: &'static dyn Stored,
    w_amp: f32,
    tol: (f32, f32),
}

fn check_wide_live(
    c: &WideCase,
    p_on: Plan,
    p_off: Plan,
    set: &Settings,
    rng: &mut Noise,
    tag: &str,
) {
    let ws = [
        rng.scaled(&[3], false, 0.8),
        rng.scaled(&[3], false, 0.8),
        rng.scaled(&[3], false, 0.8),
        rng.scaled(&[3], false, 0.8),
        rng.scaled(&[c.dim], false, 0.5),
        rng.scaled(&[c.dim], false, 0.5),
        rand_tensor(rng, vec![c.n, c.dim], c.w_amp, c.w_form),
    ];
    let s_in = act_in(
        vec![c.m, 3, c.dim],
        &(0..c.m * 3 * c.dim).map(|_| rng.draw()).collect::<Vec<_>>(),
        true,
    );
    let u_in = act_in(
        vec![c.m, c.dim],
        &(0..c.m * c.dim).map(|_| rng.draw()).collect::<Vec<_>>(),
        true,
    );
    let ins = if c.mode == 0 {
        vec![s_in]
    } else {
        vec![s_in, u_in]
    };
    let wrefs: Vec<_> = ws.iter().collect();
    let want = run_plan(p_off, set, &wrefs, &ins);
    let got = run_plan(p_on, set, &wrefs, &ins);
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_close(b, a, c.tol.0, c.tol.1, &format!("{tag}_m{}_{i}", c.mode));
    }
}

fn assert_wide_steps(mode: u8, p_on: &Plan, p_off: &Plan, want_k: &str, base_k: &str) {
    let ns_on: Vec<_> = p_on.steps.iter().map(|s| s.kernel.name()).collect();
    let ns_off: Vec<_> = p_off.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(ns_on.contains(&want_k), "m{mode}: {ns_on:?}");
    assert!(!ns_on.contains(&base_k), "m{mode}: {ns_on:?}");
    assert!(!ns_off.contains(&want_k), "m{mode}: {ns_off:?}");
    assert!(ns_off.contains(&base_k), "m{mode}: {ns_off:?}");
}

#[test]
fn wide_pack_parity() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(0x4E22);
    let cases = [
        (0u8, 256u64, "cuda_nvfp4_pack_wide_rn_dyn"),
        (1, 3072, "cuda_nvfp4_pack_wide_wr_dyn"),
        (2, 256, "cuda_nvfp4_pack_wide_wr2_dyn"),
    ];
    for (mode, dim, want_k) in cases {
        let (m, n) = (257usize, 512usize);
        let ports: &[u32] = if mode == 0 { &[0] } else { &[0, 1] };
        let g = set_bf16_inputs(wide_graph(m as u64, dim, n as u64, mode), ports);
        let mut pins = Pins::all(BF16_FORM).pin("w", nv);
        (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
        let d_on = make_dev("sm_121", pins, "2", false);
        let mut d_off = d_on.clone();
        d_off.knobs.parse("nvfp4_fuse:wide=0").unwrap();
        let p_on = lower(&g, 0, &[], &d_on).unwrap();
        let p_off = lower(&g, 0, &[], &d_off).unwrap();
        assert_wide_steps(mode, &p_on, &p_off, want_k, "cuda_nvfp4_pack");

        if let Some(set) = &live {
            let c = WideCase {
                m,
                n,
                dim: dim as usize,
                mode,
                w_form: nv,
                w_amp: 0.08,
                tol: (0.9995, 5e-2),
            };
            check_wide_live(&c, p_on, p_off, set, &mut rng, "wp");
        }
    }
    // Ungrouped sibling matmuls share one pack instead of duplicating.
    let g_sib = set_bf16_inputs(wide_graph(257, 256, 512, 3), &[0, 1]);
    let mut pins = Pins::all(BF16_FORM).pin("w", nv).pin("w2", nv);
    (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
    let p_sib = lower(&g_sib, 0, &[], &make_dev("sm_121", pins, "2", false)).unwrap();
    let packs = p_sib
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "cuda_nvfp4_pack")
        .count();
    assert_eq!(packs, 1);
}

#[test]
fn wide_mx8_parity() {
    let mx8 = named("mxfp8p").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(0x77A8);
    let cases = [
        (0u8, 256u64, "cuda_wide_read_norm_mx8"),
        (1, 256, "cuda_wide_wr_norm_mx8"),
        (2, 3072, "cuda_wide_wr2_norm_mx8"),
    ];
    for (mode, dim, want_k) in cases {
        let (m, n) = (513usize, 2048usize);
        let ports: &[u32] = if mode == 0 { &[0] } else { &[0, 1] };
        let g = set_bf16_inputs(wide_graph(m as u64, dim, n as u64, mode), ports);
        let mut pins = Pins::all(BF16_FORM).pin("w", mx8);
        (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
        let d_on = Device::default()
            .on(cuda_gb10("sm_121"))
            .pinned(pins)
            .favoring("cuda_mm_mxfp8_128")
            .with_compute(Compute::Bf16);
        let mut d_off = d_on.clone();
        d_off.knobs.parse("wide_mx8:enabled=0").unwrap();
        let p_on = lower(&g, 0, &[], &d_on).unwrap();
        let p_off = lower(&g, 0, &[], &d_off).unwrap();
        assert_wide_steps(mode, &p_on, &p_off, want_k, "cuda_mm_mxfp8_prep");

        if let Some(set) = &live {
            let c = WideCase {
                m,
                n,
                dim: dim as usize,
                mode,
                w_form: mx8,
                w_amp: 0.125,
                tol: (0.9999, 2e-2),
            };
            check_wide_live(&c, p_on, p_off, set, &mut rng, "wmx");
        }
    }
}
