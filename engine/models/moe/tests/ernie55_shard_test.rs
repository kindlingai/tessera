//! ERNIE 5.5 HCA attention splits by heads under TP=2.

use tessera_graph::{MoeShard, Parts, PathSeg, Placement, shard_mode, verify};
use tessera_interp::{Tensor, run, run_parts};
use tessera_models_moe::ernie55::{Config, Moe, RotatedMoe, program, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn hca_splits_heads_tp2() {
    let g = stepper::<RotatedMoe>(&Config::ernie55_small());
    let parts = Parts::even(2);
    let sharded = shard_mode(&g, &parts, &|_, _, _, _| true, MoeShard::Tp).expect("tp=2");
    verify(&sharded.graph).expect("sharded ernie55 verifies");
    let place = |name: &str| {
        let w = (sharded.graph.weights.iter())
            .find(|w| PathSeg::dotted(&w.path) == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        w.ty.placement
    };
    let whole: Vec<_> = (sharded.whole.iter())
        .map(|w| {
            let path = PathSeg::dotted(&sharded.graph.weights[w.weight as usize].path);
            format!("{path}: {}", w.why)
        })
        .collect();
    for name in ["q_up", "gate", "o_group", "o", "sinks"] {
        let full = format!("layers.0.hca.{name}");
        let p = place(&full);
        assert!(
            matches!(p, Placement::Split { .. }),
            "{full} stayed {p:?}; whole: {whole:#?}"
        );
    }
    for name in ["kv_proj", "comp_kv", "comp_gate", "comp_ape"] {
        let full = format!("layers.0.hca.{name}");
        assert_eq!(place(&full), Placement::Replicated, "{full}");
    }
    assert_eq!(place("hca_cos"), Placement::Replicated);
}

#[test]
fn hca_tp2_parity() {
    let g = program::<Moe>(&Config::ernie55_small());
    let w = weights(&g, &mut Noise(5555));
    let toks = Tensor::u32(vec![1, 6], vec![1, 4, 2, 7, 5, 3]);
    let pos = Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]);
    let want = run(&g, &w, 0, &[toks.clone(), pos.clone()]).unwrap();
    let parts = Parts::even(2);
    let sh = shard_mode(&g, &parts, &|_, _, _, _| true, MoeShard::Tp).unwrap();
    let split = (sh.graph.weights.iter())
        .filter(|w| {
            PathSeg::dotted(&w.path).contains(".hca.") && w.ty.placement != Placement::Replicated
        })
        .count();
    assert!(split > 0, "no hca weight split");
    let got = run_parts(&sh.graph, &w, 0, &[toks, pos], &parts).unwrap();
    let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
    let peak = (want[0].floats().unwrap().iter()).fold(0f32, |m, v| m.max(v.abs()));
    assert!(diff < 1e-5 * peak, "diff={diff:.3e} peak={peak:.3}");
}
