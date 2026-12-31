//! Lowering dispatch, coverage, and isolation tests for dense NVFP4 shadows.

use tessera_cuda_matmul as _;
use tessera_cuda_rocm_trellis as _;
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, PathSeg, Role, TensorType};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{ActDtype, BF16_FORM, F32_FORM, PrefillShadow, named};
use tessera_lower::fp4_shadow::plan_bytes;
use tessera_lower::{Arg, Compute, Device, Pins, Plan, ShadowFormat};
use tessera_rule_cases::testing::trellis::{entries, gb10, low, pinned, set_knobs, sm120};
use tessera_testkit::graphs::turned;
use tessera_trace::{Model, Norm, Port, Rotated, Tensor, Weights, part};

fn shadows(p: &Plan) -> usize {
    let args = p
        .steps
        .iter()
        .flat_map(|s| s.launches())
        .flat_map(|l| l.args);
    args.filter(|a| matches!(a, Arg::Fp4Shadow(s) if s.format == ShadowFormat::Nvfp4))
        .count()
}

fn dense_case(qkv: bool, h: u64, n: u64) -> Graph {
    let d = vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Hidden, h),
        Dim::fixed(Ffn, n),
    ];
    let m = Model::new(d);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let rot = |k: &str, i: DimName, o: DimName| -> Rotated {
        let mut p = vec![PathSeg::Field(k.into())];
        Rotated::declare(&m, &mut p, &[i.into(), o.into()])
    };
    let ap = |t: &Tensor, w: &Rotated| {
        let y = t.mul_vector(&w.suh).hadamard(128).matmul(&w.w);
        y.hadamard(128).mul_vector(&w.svh)
    };
    let norm: Norm = part(&m, &mut Vec::new(), "norm", &[Hidden.into()]);
    let xn = x.rms_norm(&norm, 1e-6);
    if qkv {
        let q = ap(&xn, &rot("q", Hidden, Ffn));
        let k = ap(&xn, &rot("k", Hidden, Hidden));
        let v = ap(&xn, &rot("v", Hidden, Hidden));
        m.finish([(Role::Logits, &q), (Role::Logits, &k), (Role::Logits, &v)])
    } else {
        let gt = ap(&xn, &rot("gate", Hidden, Ffn)).act(Act::Silu);
        let mid = gt.mul(&ap(&xn, &rot("up", Hidden, Ffn)));
        let dn = ap(&mid, &rot("down", Ffn, Hidden)).add(&x);
        m.finish([(Role::Logits, &dn)])
    }
}

#[test]
fn dense_nvfp4_shadow_dispatch() {
    let g = turned(&[Dim::bounded(Rows, 512)]);
    let plats = [gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9)];
    for plat in &plats {
        let mk = |mode| {
            let mut d = pinned(plat, Compute::Bf16, "trellis_k4_pmul1x_f16");
            d.pins = d.pins.with_prefill_shadow(mode);
            d
        };
        assert_eq!(shadows(&low(&g, 256, &mk(PrefillShadow::Off))), 0);
        assert_eq!(shadows(&low(&g, 256, &mk(PrefillShadow::Moe))), 0);
        let all = mk(PrefillShadow::All);
        assert_eq!(shadows(&low(&g, 1, &all)) + shadows(&low(&g, 64, &all)), 0);
        let pf = low(&g, 256, &all);
        let ents = entries(&pf, |_| true);
        assert!(ents.contains(&"tessera_nvfp4_pack_dyn") && ents.contains(&"tessera_nvfp4_a4"));
        assert_eq!(shadows(&pf), 1);
        assert!(plan_bytes(&pf) > 0);
        let mut a16 = all;
        set_knobs(&mut a16, "trellis_nvfp4_shadow", ["a4=0"]);
        let e16 = entries(&low(&g, 256, &a16), |_| true);
        assert!(e16.contains(&"tessera_nvfp4_pack_bf16") && e16.contains(&"tessera_nvfp4_mma"));
    }
    // Qwen4 Int8 and Mistral pmcgx QKV + SwiGLU+residual lower cleanly.
    let cases = [
        (
            "trellis_k4_pmul1x_f16",
            ActDtype::Int8,
            4096u64,
            true,
            2048,
            512,
        ),
        ("trellis_k4_pmcgx", ActDtype::Auto, 2048, false, 4096, 14336),
    ];
    for (form, act, pf, qwen, h, n) in cases {
        let tf = named(form).unwrap();
        let mut pins = Pins::default().with_prefill_shadow(PrefillShadow::All);
        pins = pins.pin("norm", BF16_FORM);
        pins.act_dtypes.dense = act;
        for k in ["q", "k", "v", "gate", "up", "down"] {
            pins = pins.pin(&format!("{k}.w"), tf);
            pins = pins
                .pin(&format!("{k}.suh"), F32_FORM)
                .pin(&format!("{k}.svh"), F32_FORM);
        }
        for (graph, want_p) in [
            (dense_case(true, h, n), 1usize),
            (dense_case(false, h, n), 2),
        ] {
            for plat in &plats {
                let mut dev = Device::default()
                    .on(plat.clone())
                    .with_compute(Compute::Bf16);
                dev = dev.pinned(pins.clone());
                if qwen {
                    set_knobs(&mut dev, "trellis_turned", ["a8_scale=1"]);
                }
                let plan = low(&graph, pf, &dev);
                let is_p =
                    |s: &&tessera_lower::Step| s.kernel.name() == "trellis_nvfp4_shadow_pack";
                assert_eq!(
                    (shadows(&plan), plan.steps.iter().filter(is_p).count()),
                    (3, want_p)
                );
                assert!(plan.steps.iter().all(|s| s.rule != "trellis_mma"));
                assert_eq!(shadows(&low(&graph, 16, &dev)), 0);
            }
        }
    }
}
