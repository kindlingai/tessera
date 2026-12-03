//! Verifies fused per-head norm and kept-cache scatter.

use tessera_rules as _;

use tessera_graph::DimName::{Context, HeadDim, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, Pairs, Role, Size, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Mask, Model, Norm, Port};

fn norm_scatter_graph(window: Option<u64>, is_clip: bool) -> Graph {
    let dims = vec![
        Dim {
            name: Seqs,
            size: Size::Fixed(2),
        },
        Dim {
            name: Context,
            size: Size::Bounded(32),
        },
        Dim {
            name: KvHeads,
            size: Size::Fixed(4),
        },
        Dim {
            name: HeadDim,
            size: Size::Fixed(64),
        },
        Dim {
            name: Rows,
            size: Size::Bounded(32),
        },
    ];
    let m = Model::new(dims);
    let tok = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
    };
    let id = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let [q, k, v, slots, pos] = m.entry(
        EntryKind::Step,
        [
            tok.clone(),
            tok.clone(),
            tok,
            id(Role::Slots),
            id(Role::Positions),
        ],
    );
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, vals) = (m.kept(kept.clone()), m.kept(kept));
    let by = [&slots, &pos];
    let k_norm = if is_clip {
        k.l2_clip(4.0, 1e-6)
    } else {
        k.rms(1e-6)
    };
    let v_norm = v.rms(1e-6);
    let (k_app, v_app) = (k_norm.append(&keys, by), v_norm.append(&vals, by));
    let mask = window.map_or(Mask::Causal, Mask::Back);
    let out = m.attend_rows(mask, 0.125, [&q, &k_app, &v_app], by, None);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn kv_norm_scatter_matches() {
    let mut draws = Noise(73);
    for (window, is_clip, expect) in [
        (None, true, "l2_clip_scatter"),
        (Some(12), true, "l2_clip_scatter"),
        (Some(12), false, "rms_scatter"),
    ] {
        let g = norm_scatter_graph(window, is_clip);
        let batches: [(Vec<u32>, Vec<u32>); 2] = [
            (vec![0; 10], (0..10).collect()),
            (vec![0, 0, 0, 1, 1, 1, 1], vec![10, 11, 12, 0, 1, 2, 3]),
        ];
        for settings in runs() {
            let mut store = Store::default();
            let mut runner: Option<Box<dyn Run>> = None;
            for (slots, pos) in &batches {
                let n = slots.len();
                let inputs = [
                    Tensor::f32(vec![n, 4, 64], (0..n * 256).map(|_| draws.draw()).collect()),
                    Tensor::f32(vec![n, 4, 64], (0..n * 256).map(|_| draws.draw()).collect()),
                    Tensor::f32(vec![n, 4, 64], (0..n * 256).map(|_| draws.draw()).collect()),
                    Tensor::u32(vec![n], slots.clone()),
                    Tensor::u32(vec![n], pos.clone()),
                ];
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let mut dev = Device::guess(&settings)
                    .with_compute(Compute::Exact)
                    .favoring("kv_norm_scatter");
                if window.is_some() {
                    dev.knobs.parse("kv_norm_scatter:vec=1").unwrap();
                }
                let plan = lower(&g, 0, &[(Context, 32), (Rows, n as u64)], &dev).unwrap();
                if settings.gpu().is_some() {
                    assert!(
                        plan.steps.iter().any(|s| s.kernel.name() == expect),
                        "expected {expect} in {:?}",
                        plan.steps
                            .iter()
                            .map(|s| s.kernel.name())
                            .collect::<Vec<_>>()
                    );
                }
                if let Some(r) = runner.as_mut() {
                    r.replan(&plan).unwrap();
                } else {
                    runner = Some(open(plan, &settings).unwrap());
                }
                let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
                let got = runner.as_mut().unwrap().run(&views).unwrap().remove(0);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    off < 1e-3,
                    "win={window:?} clip={is_clip} n={n}: off {off:e}"
                );
            }
        }
    }
}

#[test]
fn kv_rope_scatter_matches() {
    let mut draws = Noise(91);
    for (window, pairs, expect) in [
        (None, None, "rms_scatter"),
        (Some(12), Some(Pairs::Adjacent), "rms_rope_scatter"),
        (None, Some(Pairs::Halves), "rms_rope_scatter"),
    ] {
        let dims = vec![
            Dim {
                name: Seqs,
                size: Size::Fixed(2),
            },
            Dim {
                name: Context,
                size: Size::Bounded(32),
            },
            Dim {
                name: KvHeads,
                size: Size::Fixed(2),
            },
            Dim {
                name: HeadDim,
                size: Size::Fixed(128),
            },
            Dim {
                name: Rows,
                size: Size::Bounded(32),
            },
        ];
        let m = Model::new(dims);
        let tok = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
        };
        let id = |role| Port {
            role,
            ty: TensorType::new([Rows], DType::U32),
        };
        let w_port = Port {
            role: Role::Tokens,
            ty: TensorType::new([HeadDim], DType::F32),
        };
        let [q, k, v, w_in, slots, pos] = m.entry(
            EntryKind::Step,
            [
                tok.clone(),
                tok.clone(),
                tok,
                w_port,
                id(Role::Slots),
                id(Role::Positions),
            ],
        );
        let k_w = Norm::of(w_in);
        let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let (keys, vals) = (m.kept(kept.clone()), m.kept(kept));
        let by = [&slots, &pos];
        let k_normed = k.rms_norm(&k_w, 1e-6);
        let k_ready = match pairs {
            Some(p) => k_normed.rope(&pos, 1_000_000.0, p),
            None => k_normed,
        };
        let (k_app, v_app) = (k_ready.append(&keys, by), v.append(&vals, by));
        let mask = window.map_or(Mask::Causal, Mask::Back);
        let out = m.attend_rows(mask, 0.125, [&q, &k_app, &v_app], by, None);
        let g = m.finish([(Role::Logits, &out)]);
        let w_t = Tensor::f32(
            vec![128],
            (0..128).map(|_| 0.5 + draws.draw() * 0.2).collect(),
        );
        let batches: [(Vec<u32>, Vec<u32>); 2] =
            [(vec![0; 6], (0..6).collect()), (vec![0, 1], vec![6, 0])];
        for settings in runs() {
            for (x_f, kv_f, tol) in [
                (F32_FORM, F32_FORM, 1e-3f32),
                (BF16_FORM, FP8_FORM, 8e-2f32),
            ] {
                let mut store = Store::default();
                let mut runner: Option<Box<dyn Run>> = None;
                for (slots_v, pos_v) in &batches {
                    let n = slots_v.len();
                    let inputs = [
                        Tensor::f32(
                            vec![n, 2, 128],
                            (0..n * 256).map(|_| draws.draw()).collect(),
                        ),
                        Tensor::f32(
                            vec![n, 2, 128],
                            (0..n * 256).map(|_| draws.draw()).collect(),
                        ),
                        Tensor::f32(
                            vec![n, 2, 128],
                            (0..n * 256).map(|_| draws.draw()).collect(),
                        ),
                        w_t.clone(),
                        Tensor::u32(vec![n], slots_v.clone()),
                        Tensor::u32(vec![n], pos_v.clone()),
                    ];
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let dev = Device::guess(&settings)
                        .with_compute(Compute::Exact)
                        .pinned(Pins::all(x_f).kept(kv_f))
                        .favoring("kv_norm_scatter");
                    let plan = lower(&g, 0, &[(Context, 32), (Rows, n as u64)], &dev).unwrap();
                    if settings.gpu().is_some() {
                        assert!(
                            plan.steps.iter().any(|s| s.kernel.name() == expect),
                            "pairs={pairs:?} x={} kv={} expected {expect} in {:?}",
                            x_f.name(),
                            kv_f.name(),
                            plan.steps
                                .iter()
                                .map(|s| s.kernel.name())
                                .collect::<Vec<_>>()
                        );
                    }
                    if let Some(r) = runner.as_mut() {
                        r.replan(&plan).unwrap();
                    } else {
                        runner = Some(open(plan, &settings).unwrap());
                    }
                    let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
                    let got = runner.as_mut().unwrap().run(&views).unwrap().remove(0);
                    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(
                        off < tol,
                        "win={window:?} pairs={pairs:?} x={} kv={} n={n}: off {off:e}",
                        x_f.name(),
                        kv_f.name()
                    );
                }
            }
        }
    }
}
