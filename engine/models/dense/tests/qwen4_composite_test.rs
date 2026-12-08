//! Checks the named composite of `qwen4_exp` against linked rules.
use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
use tessera_graph::{Act, DimExpr, DimName, Graph, Op, Row, Stage, body_hash, trim};
use tessera_lower::form::BF16_FORM;
use tessera_lower::sites::{WANTS, Want, unmet};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Recipe, Settings, explain, lower};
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
    let real = WANTS.iter().find(|w| w.name == HC_DOWN_INJECT);
    let port = Want {
        inputs: &["x", "gate"],
        ..*real.expect("a linked want")
    };
    let lost = unmet(&port, &[&g]).expect("an undeclared port");
    assert!(lost.contains("input `gate`"), "{lost}");
    let count = Want {
        values: &[],
        counts: &["down_scale"],
        ..port
    };
    let lost = unmet(
        &Want {
            inputs: &["x"],
            ..count
        },
        &[&g],
    )
    .expect("a float read as a count");
    assert!(
        lost.contains("wants value `down_scale` of `hc_down_inject` as a count, found Float"),
        "{lost}"
    );
    let kind = Want {
        name: "hc_gone",
        ..port
    };
    let lost = unmet(&kind, &[&g]).expect("an undeclared composite");
    assert!(lost.contains("composite `hc_gone`"), "{lost}");
}

/// A mock GB10 that favors the fused rule.
fn device() -> Device {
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
    let dev = Device::guess(&Settings::default());
    dev.on(platform).with(&recipe)
}

const SIZES: [(DimName, u64); 3] = [(Seqs, 1), (Rows, 32), (Context, 64)];

/// Swaps each pre-mix activation. `stamp` renews the stored hash.
fn relu(stamp: bool) -> Graph {
    let mut g = traced();
    let silu = Op::Row(Row(vec![Stage::Act(Act::Silu)]));
    for i in 0..g.regions.len() {
        if g.regions[i].named.is_none() {
            continue;
        }
        let at = g.regions[i].outputs[0].0 as usize;
        assert_eq!(g.nodes[at].op, silu);
        g.nodes[at].op = Op::Row(Row(vec![Stage::Act(Act::Relu)]));
        if stamp {
            let body = body_hash(&g, &g.regions[i]);
            g.regions[i].named.as_mut().unwrap().body = body;
        }
    }
    g
}

fn fused(g: &Graph) -> usize {
    let plan = lower(g, 0, &SIZES, &device()).unwrap();
    let fused = |s: &&tessera_lower::Step| s.rule == "cuda_hc_down_inject";
    plan.steps.iter().filter(fused).count()
}

/// A pre-mix fuses. A stale body lowers by nodes.
#[test]
fn composite_lowers() {
    assert_eq!(fused(&traced()), 4);
    let stale = relu(false);
    assert_eq!(fused(&stale), 0);
    let report = explain(&stale, 0, &SIZES, &device()).unwrap();
    assert_eq!((report.changed.len(), report.unverified.len()), (4, 0));
    assert!(report.changed.iter().all(|c| c.stored != c.found));
    assert!(
        report
            .format(0)
            .contains("body changed after trace: stored")
    );
}

/// An unlisted body lowers by nodes and is reported.
#[test]
fn changed_body_declines() {
    let g = relu(true);
    assert_eq!(fused(&g), 0);
    let report = explain(&g, 0, &SIZES, &device()).unwrap();
    let body = g
        .regions
        .iter()
        .find_map(|r| r.named.as_ref())
        .unwrap()
        .body;
    let found = report.unverified.iter();
    let found: Vec<_> = found.map(|u| (u.rule, u.composite, u.body)).collect();
    assert_eq!(found, [("cuda_hc_down_inject", HC_DOWN_INJECT, body); 4]);
    assert!(
        report
            .format(0)
            .contains("declined `hc_down_inject` at node")
    );
    let traced = explain(&traced(), 0, &SIZES, &device()).unwrap();
    assert_eq!((traced.unverified, traced.changed), (vec![], vec![]));
}

/// Trim keeps a pre-mix whose nodes share one row set.
#[test]
fn trim_keeps_whole() {
    let g = trim(&traced(), 0).unwrap();
    let mut picked = Vec::new();
    for r in g.regions.iter().filter(|r| r.named.is_some()) {
        assert_eq!(body_hash(&g, r), r.named.as_ref().unwrap().body);
        let rows = &g.node(r.outputs[0]).ty.shape.0[0];
        picked.push((r.start, *rows == DimExpr::Dim(Picks)));
    }
    picked.sort();
    let picked: Vec<bool> = picked.iter().map(|p| p.1).collect();
    assert_eq!(picked, [false, false, true]);
}
