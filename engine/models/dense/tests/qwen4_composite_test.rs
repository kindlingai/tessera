//! Checks the named composite of `qwen4_exp` against linked rules.
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_lower::form::BF16_FORM;
use tessera_lower::sites::{WANTS, Want, unmet};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Recipe, Settings, lower};
use tessera_models_core::Stack;
use tessera_models_dense::qwen4_exp::{self, HC_DOWN_INJECT, Ple, RotatedMoe};
use tessera_models_dense::qwen35::Recurrent;
use tessera_rules as _;

/// A two-layer step graph wide enough for the fused kernels.
fn traced() -> Graph {
    let tiny = qwen4_exp::Config::tiny();
    let c = qwen4_exp::Config {
        stack: Stack::sized([256, 128, 2, 2, 64, 128], 2, 64),
        rotary: 16,
        hc_rank: 32,
        shared_ffn: 128,
        linear: Recurrent {
            key_dim: 32,
            value_dim: 32,
            ..tiny.linear
        },
        ple: tiny.ple.map(|p| Ple { dim: 128, ..p }),
        ..tiny
    };
    qwen4_exp::stepper::<RotatedMoe>(&c)
}

/// Every linked rule reads what the model declares.
#[test]
fn wants_declared() {
    let g = traced();
    for want in WANTS.iter() {
        assert_eq!(unmet(want, &[&g]), None);
    }
    let port = Want {
        name: HC_DOWN_INJECT,
        inputs: &["x", "gate"],
        outputs: &[],
        values: &[],
    };
    let lost = unmet(&port, &[&g]).expect("an undeclared port");
    assert!(lost.contains("input `gate`"), "{lost}");
    let kind = Want {
        name: "hc_gone",
        ..port
    };
    let lost = unmet(&kind, &[&g]).expect("an undeclared composite");
    assert!(lost.contains("composite `hc_gone`"), "{lost}");
}

/// Each traced pre-mix lowers to the fused kernel.
#[test]
fn composite_lowers() {
    let g = traced();
    let platform = Platform {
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
    };
    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        favor: Some("cuda_hc_down_inject".into()),
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default())
        .on(platform)
        .with(&recipe);
    let sizes = [(Seqs, 1), (Rows, 32), (Context, 64)];
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    let fused = |s: &&tessera_lower::Step| s.rule == "cuda_hc_down_inject";
    assert_eq!(plan.steps.iter().filter(fused).count(), 4);
}
