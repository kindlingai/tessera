//! GDP gate lowering tests.

use tessera_cuda_mhc as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, TensorType};
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Pins, Shape, lower};
use tessera_rule_cases::testing::{
    cuda::{cuda_settings, step_text},
    gap, names, rule_step, tuned,
};
use tessera_trace::{Linear, Model, Port, Vector, Weights};

use DimName::{Hidden, Rows};
const GDP_HEADS: DimName = DimName::named("GdpHeads");
const HOUSEHOLDER: DimName = DimName::named("Householder");

#[derive(Weights)]
struct GdpGateW {
    #[shape(Hidden, GDP_HEADS)]
    w_decay: Linear,
    #[shape(Hidden, GDP_HEADS * HOUSEHOLDER)]
    w_beta: Linear,
    #[shape(GDP_HEADS)]
    a_log: Vector,
    #[shape(GDP_HEADS)]
    dt_bias: Vector,
}

fn gates(rows: u64, decay_lower: Option<f32>, row_bias: bool) -> Graph {
    let dims = vec![
        Dim::fixed(Rows, rows),
        Dim::fixed(Hidden, 3072),
        Dim::fixed(GDP_HEADS, 24),
        Dim::fixed(HOUSEHOLDER, 3),
    ];
    let m = Model::new(dims);
    let w: GdpGateW = tessera_trace::declare(&m);
    let p_x = Port {
        role: Role::Logits,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [p_x]);
    let h = x.scale(1.0);
    let beta = h.matmul(&w.w_beta).act(Act::Sigmoid);
    let beta = beta.reshape([Rows, GDP_HEADS, HOUSEHOLDER]);
    let a_neg = Vector::of(w.a_log.stored().act(Act::Exp).scale(-1.0));
    let proj = h.matmul(&w.w_decay);
    let soft = if row_bias {
        let bias = w
            .dt_bias
            .stored()
            .reshape(vec![Rows.into(), 1u64.into()])
            .expand(1, GDP_HEADS);
        proj.add(&bias)
    } else {
        proj.add_vector(&w.dt_bias)
    }
    .act(Act::Softplus);
    let decay = soft.mul_vector(&a_neg);
    let decay = match decay_lower {
        Some(lb) => decay.shift(-lb).act(Act::Relu).shift(lb),
        None => decay,
    };
    let beta_out = beta.scale(1.0);
    m.finish([(Role::Logits, &decay), (Role::Logits, &beta_out)])
}

const RULE: &str = "cuda_gdp_decay_beta";
#[test]
fn gdp_gates_lower() {
    use Compute::{Bf16, Exact};
    let base = Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let base = base
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM))
        .with_compute(Bf16);
    for (rows, compute, row_bias) in [
        (1, Bf16, false),
        (4, Bf16, false),
        (32, Bf16, false),
        (33, Bf16, false),
        (4, Exact, false),
        (24, Bf16, true),
    ] {
        let dev = base.clone().with_compute(compute);
        let want = rows <= 32 && compute == Bf16 && !row_bias;
        for lb in [None, Some(-5.0)] {
            let g = gates(rows, lb, row_bias);
            let ks = names(&lower(&g, 0, &[], &dev).unwrap());
            let count = ks.iter().filter(|n| **n == RULE).count();
            assert_eq!(count, usize::from(want), "{ks:?}");
            if want {
                assert!(ks.len() <= 3 && !ks.iter().any(|n| n.contains("lanes")));
            }
        }
    }
    let g = gates(5, None, false);
    for knob in ["warps=0", "warps=9", "threads=31", "threads=257"] {
        let mut k = tessera_lower::Knobs::default();
        assert!(k.parse(&format!("gdp_gates:{knob}")).is_err());
    }
    for (knob, t) in [("warps=2", 64), ("threads=256", 256), ("threads=63", 0)] {
        let dev = tuned(&base, &[format!("gdp_gates:{knob}")]);
        let p = lower(&g, 0, &[], &dev).unwrap();
        if t == 0 {
            assert!(!names(&p).contains(&RULE));
        } else {
            let st = rule_step(&p, RULE, None);
            assert!(step_text(st).contains(&format!("#define GDP_THREADS {t}\n")));
            assert_eq!(st.launches()[0].shape, Shape::grid((96, 2), t));
        }
    }
    let old = base.clone().on(Platform::preset("cuda", "sm_75").unwrap());
    assert!(!names(&lower(&g, 0, &[], &old).unwrap()).contains(&RULE));
    use tessera_graph::{Composite, NodeId, Op, Region};
    use tessera_lower::{Recipe, Scoped};
    let exact = base.with(&Recipe {
        compute: Bf16,
        pins: Pins::all(BF16_FORM),
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    });
    for (i, node) in g.nodes.iter().enumerate() {
        if node.op == Op::Matmul {
            let mut mat = g.clone();
            let id = NodeId(i as u32);
            let span = [id, NodeId(id.0 + 1)];
            let layer = Region::new(Composite::Layer, span, node.args.clone(), vec![id]);
            mat.regions.push(layer);
            assert!(!names(&lower(&mat, 0, &[], &exact).unwrap()).contains(&RULE));
        }
    }
}

#[test]
fn gdp_gates_parity() {
    use tessera_testkit::{Noise, weights_with};
    let Some(s) = cuda_settings() else { return };
    let platform = tessera_run::sizer::platform(&s);
    if platform.backend != "cuda" || platform.bf16_tile().is_none() {
        return;
    }
    let mut rng = Noise(533);
    for (r, lb) in [(1, None), (5, Some(-0.7))] {
        let g = gates(r, lb, false);
        let w = weights_with(&g, &mut rng, |_| (0.0, 0.02));
        let x = [rng.scaled(&[r as usize, 3072], false, 0.25)];
        let want = tessera_interp::run(&g, &w, 0, &x).unwrap();
        for f in [BF16_FORM, F32_FORM] {
            let pins = Pins::all(BF16_FORM).activations(f).outputs(F32_FORM);
            let dev = Device::guess(&s).with_compute(Compute::Bf16).pinned(pins);
            let p = lower(&g, 0, &[], &dev).unwrap();
            assert!(names(&p).contains(&RULE));
            assert!(gap(p, &s, &w, &x, &want) < 0.012);
        }
    }
}
