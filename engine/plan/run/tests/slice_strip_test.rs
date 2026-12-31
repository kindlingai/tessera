//! Sliced-plan liveness and parity tests for L2-stripped `Home::Slice` outputs.

use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::{
    Home, KernelRef, Op, Plan, Selected, Slot, Val, Value, assign, assign_waves, schedule,
    schedule_waves,
};
use tessera_mem::Tensor;
use tessera_run::testing::{host, lockstep, op, slice_parity, value as fval};

fn mop(k: KernelRef, site: &str, reads: Vec<Val>, write: Val, also: Vec<Val>) -> Op {
    let (rule, site) = ("test_map", Some(site.into()));
    Op {
        rule,
        site,
        also,
        ..op(k, reads, write)
    }
}

fn scale(s: f32) -> KernelRef {
    KernelRef::new(Map::plain(vec![MapStage::Scale(s)]))
}

fn add() -> KernelRef {
    KernelRef::new(Map::plain(vec![MapStage::Add]))
}

/// Reads `Val(0)` and writes `out`, with strips `edges` and `inner`.
fn selected(
    values: Vec<Value>,
    ops: Vec<Op>,
    out: u32,
    edges: &[(usize, usize)],
    inner: &[bool],
) -> Selected {
    Selected {
        values,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(Val(out), vec![16])],
        strip_edges: edges.to_vec(),
        strip_interior: inner.to_vec(),
        ..Selected::default()
    }
}

/// Eight-element strips of `of`, at 0 then at 8.
fn strips(of: &[u32]) -> Vec<Value> {
    let at = |at| of.iter().map(move |&v| fval(8, Home::Slice(Val(v), at)));
    at(0).chain(at(8)).collect()
}

fn covers(spans: &[(u32, usize, usize)], slot: Slot) -> bool {
    let (lo, hi) = (slot.offset, slot.offset + slot.bytes());
    spans
        .iter()
        .any(|&(b, s, n)| b == slot.buffer && s <= lo && s + n >= hi)
}

fn clobber_plan() -> Plan {
    let (inp, temp) = (fval(16, Home::Input(0)), fval(16, Home::Temp));
    let ops = vec![
        mop(scale(-9.5), "layer.0.c", vec![Val(0)], Val(1), vec![]),
        mop(scale(-9.5), "layer.1.c", vec![Val(1)], Val(2), vec![]),
    ];
    let sel = selected(vec![inp, temp, temp], ops, 2, &[], &[]);
    assign(&sel, &schedule(&sel))
}

fn check_slice_parity(plan: &Plan, slices: usize) {
    let inp = Tensor::f32(vec![16], (0..16).map(|i| i as f32 * 0.5 + 1.0).collect());
    let alt = Tensor::f32(vec![16], (0..16).map(|i| -100.0 - i as f32).collect());
    let open = |p| lockstep(p, &host()).unwrap();
    slice_parity(open, plan, &clobber_plan(), (&inp, &alt), slices);
}

#[test]
fn sliced_layer_live_parity() {
    // Layer 0 writes `mid` via `Home::Slice` strips.
    let (inp, temp) = (fval(16, Home::Input(0)), fval(16, Home::Temp));
    let values = [vec![inp, temp], strips(&[0, 1]), vec![temp; 2]].concat();
    let ops = vec![
        mop(scale(2.0), "layer.0.s0", vec![Val(2)], Val(3), vec![]),
        mop(scale(2.0), "layer.0.s1", vec![Val(4)], Val(5), vec![]),
        mop(add(), "layer.1.a", vec![Val(1), Val(0)], Val(6), vec![]),
        mop(scale(0.5), "layer.2.b", vec![Val(6)], Val(7), vec![]),
    ];
    let sel = selected(values, ops, 7, &[(0, 1)], &[false, true, false, false]);
    for plan in [
        assign(&sel, &schedule(&sel)),
        assign_waves(&sel, &schedule_waves(&sel)),
    ] {
        let (cut, spans) = &plan.layer_live[0];
        assert!(covers(spans, plan.steps[*cut].reads[0]));
        check_slice_parity(&plan, 2);
    }

    // Sliced `op.also` outputs are tracked too.
    let values = [vec![inp, temp, temp], strips(&[0, 1, 2]), vec![temp]].concat();
    let ops = vec![
        mop(scale(2.0), "layer.0.s0", vec![Val(3)], Val(4), vec![Val(5)]),
        mop(scale(2.0), "layer.0.s1", vec![Val(6)], Val(7), vec![Val(8)]),
        mop(add(), "layer.1.a", vec![Val(1), Val(2)], Val(9), vec![]),
    ];
    let also_sel = selected(values, ops, 9, &[(0, 1)], &[false, true, false]);
    let aplan = assign(&also_sel, &schedule(&also_sel));
    let (acut, aspans) = &aplan.layer_live[0];
    assert!(covers(aspans, aplan.steps[*acut].reads[0]));
    assert!(covers(aspans, aplan.steps[*acut].reads[1]));
}

#[test]
fn cross_layer_strip_cuts() {
    // Cross-layer strip spans `layer.0` and `layer.1`.
    let (inp, temp) = (fval(16, Home::Input(0)), fval(16, Home::Temp));
    let strip = |v, at| fval(8, Home::Slice(Val(v), at));
    let half = |at| vec![strip(0, at), fval(8, Home::Temp), strip(1, at)];
    let values = [vec![inp, temp], half(0), half(8), vec![temp; 2]].concat();
    let ops = vec![
        mop(scale(2.0), "layer.0.s0", vec![Val(2)], Val(3), vec![]),
        mop(scale(3.0), "layer.1.s0", vec![Val(3)], Val(4), vec![]),
        mop(scale(2.0), "layer.0.s1", vec![Val(5)], Val(6), vec![]),
        mop(scale(3.0), "layer.1.s1", vec![Val(6)], Val(7), vec![]),
        mop(add(), "layer.1.post", vec![Val(1), Val(0)], Val(8), vec![]),
        mop(scale(0.5), "layer.2.end", vec![Val(8)], Val(9), vec![]),
    ];
    let edges = [(0, 1), (1, 2), (2, 3)];
    let inner = [false, true, true, true, false, false];
    let cross = selected(values, ops, 9, &edges, &inner);
    let cplan = assign(&cross, &schedule(&cross));
    let cut_steps: Vec<usize> = cplan.layer_live.iter().map(|&(s, _)| s).collect();
    assert_eq!(cut_steps, vec![4, 5]);
    assert!(covers(&cplan.layer_live[0].1, cplan.steps[4].reads[0]));
    check_slice_parity(&cplan, 2);
}

#[test]
fn ranked_tap_overlap() {
    use std::ops::Range;
    use tessera_lower::kernels::AllGather;
    use tessera_run::slice::{OVERLAP_EV_TAPS, run_with_taps, tap_split_for};
    use tessera_run::{Base, Error as RunError, Run};

    struct TraceRun {
        base: Base,
        isolated: bool,
        log: Vec<String>,
    }
    impl Run for TraceRun {
        fn base(&self) -> &Base {
            &self.base
        }
        fn base_mut(&mut self) -> &mut Base {
            &mut self.base
        }
        fn replan(&mut self, _: &Plan) -> Result<(), RunError> {
            Ok(())
        }
        fn submit(&mut self, s: Range<usize>) -> Result<(), RunError> {
            self.log.push(format!("sub:{}..{}", s.start, s.end));
            Ok(())
        }
        fn queue(&mut self, s: Range<usize>) -> Result<(), RunError> {
            self.log.push(format!("q:{}..{}", s.start, s.end));
            Ok(())
        }
        fn supports_overlap(&self) -> bool {
            true
        }
        fn has_isolated_comm(&self) -> bool {
            self.isolated
        }
        fn record_lane(&mut self, l: u8, ev: usize) -> Result<(), RunError> {
            self.log.push(format!("rec:{l}:{ev}"));
            Ok(())
        }
        fn address(&self, _: Slot) -> Option<u64> {
            Some(0x2000)
        }
        fn repeat(&mut self, _: usize, _: usize) -> Result<f64, RunError> {
            Ok(0.0)
        }
        fn device(&self) -> String {
            "trace".into()
        }
        fn platform(&self) -> tessera_gpukit::Platform {
            Default::default()
        }
        fn precision(&self) -> tessera_lower::Precision {
            tessera_lower::Precision::EXACT
        }
    }

    let mk_plan = |cross_tail: bool, post_sample: bool| {
        let mut ops = vec![
            mop(scale(2.0), "layer.39.tap", vec![Val(0)], Val(1), vec![]),
            mop(scale(0.5), "tail.head", vec![Val(1)], Val(2), vec![]),
        ];
        let mut vals = vec![
            fval(16, Home::Input(0)),
            fval(16, Home::Temp),
            fval(16, Home::Temp),
        ];
        let mut last = 2u32;
        if cross_tail {
            let ag = KernelRef::new(AllGather {
                len: 16,
                rows: 1,
                wire: tessera_mem::DType::F32,
                bf16: false,
                widths: Vec::new(),
            });
            vals.push(fval(16, Home::Temp));
            ops.push(mop(ag, "tail.ag", vec![Val(last)], Val(3), vec![]));
            last = 3;
        }
        if post_sample {
            let out = last + 1;
            vals.push(fval(16, Home::Temp));
            ops.push(mop(
                scale(1.0),
                "tail.sample",
                vec![Val(last)],
                Val(out),
                vec![],
            ));
            last = out;
        }
        let sel = Selected {
            values: vals,
            ops,
            inputs: vec![Val(0)],
            outputs: vec![(Val(1), vec![16]), (Val(last), vec![16])],
            ..Selected::default()
        };
        let mut plan = assign(&sel, &schedule(&sel));
        plan.ranks = 2;
        plan
    };

    // Isolated comm splits right after tap write despite tail AllGather.
    let p_full = mk_plan(true, true);
    let tap = p_full.outputs[0].slot;
    assert_eq!(tap_split_for(&p_full, tap, true), Some(1));
    assert_eq!(tap_split_for(&p_full, tap, false), Some(3));

    let run_case = |plan: Plan, isolated: bool| {
        let slot = plan.outputs[0].slot;
        let mut r = TraceRun {
            base: Base::default(),
            isolated,
            log: Vec::new(),
        };
        r.base.plan = std::sync::Arc::new(plan);
        let hit = std::cell::RefCell::new(Vec::new());
        run_with_taps(&mut r, Some(slot), |a, b| -> Result<(), RunError> {
            hit.borrow_mut().push((a, b));
            Ok(())
        })
        .unwrap();
        assert_eq!(*hit.borrow(), vec![(0x2000, 4)]);
        r.log
    };

    assert_eq!(
        run_case(p_full.clone(), true),
        vec![
            "q:0..1".into(),
            format!("rec:0:{OVERLAP_EV_TAPS}"),
            "sub:1..4".into()
        ]
    );
    assert_eq!(
        run_case(p_full, false),
        vec![
            "q:0..3".into(),
            format!("rec:0:{OVERLAP_EV_TAPS}"),
            "sub:3..4".into()
        ]
    );
    // Trailing AllGather submits before firing overlap on shared grids.
    let p_trail = mk_plan(true, false);
    assert_eq!(
        tap_split_for(&p_trail, p_trail.outputs[0].slot, false),
        Some(3)
    );
    assert_eq!(
        run_case(p_trail, false),
        vec!["sub:0..3".into(), format!("rec:0:{OVERLAP_EV_TAPS}")]
    );
    // Collective-free tail splits right after taps even on shared grids.
    let p_local = mk_plan(false, true);
    assert_eq!(
        tap_split_for(&p_local, p_local.outputs[0].slot, false),
        Some(1)
    );
    assert_eq!(
        run_case(p_local, false),
        vec![
            "q:0..1".into(),
            format!("rec:0:{OVERLAP_EV_TAPS}"),
            "sub:1..3".into()
        ]
    );
}
