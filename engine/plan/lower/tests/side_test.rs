//! MoE router steps run beside compute until the picks join.

use tessera_lower::form::F32_FORM;
use tessera_lower::{
    ByBackend, Home, Kernel, KernelRef, Launch, Needs, Op, Selected, Source, Step, Val, Value,
    assign_side,
};

#[derive(Clone, Copy, Debug)]
struct Named(&'static str);

impl Kernel for Named {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        let text = ByBackend::default();
        Source::Fixed {
            text,
            entry: self.0,
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn needs(&self) -> Needs {
        Needs::text()
    }
}

/// One layer: router, route, shared and MoE steps.
fn layer() -> Selected {
    let value = |home| Value {
        len: 64,
        home,
        zone: 0,
        form: F32_FORM,
        share: None,
        dims: 1,
        shape: [64, 0, 0, 0],
        bytes: None,
    };
    let homes = [
        Home::Input(0),
        Home::Weight(0),
        Home::Temp,
        Home::Temp,
        Home::Temp,
        Home::Temp,
    ];
    let op = |name, reads: &[u32], write| Op {
        kernel: KernelRef::new(Named(name)),
        rule: "r",
        site: None,
        reads: reads.iter().map(|&v| Val(v)).collect(),
        write: Val(write),
        also: Vec::new(),
        counters: 0,
        covers: Vec::new(),
        zone: 0,
    };
    Selected {
        values: homes.map(value).to_vec(),
        ops: vec![
            op("fast_gemv_bf16", &[0, 1], 2),
            op("cuda_moe_route", &[2], 3),
            op("fast_gemv_bf16", &[0, 1], 4),
            op("moe", &[3, 4], 5),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(5), vec![64])],
        ..Selected::default()
    }
}

#[test]
fn router_moves_beside_compute() {
    let s = layer();
    let lanes = |side| {
        assign_side(&s, &[0, 1, 2, 3], side)
            .steps
            .iter()
            .map(|st| st.lane)
            .collect::<Vec<_>>()
    };
    assert_eq!(lanes(false), [0, 0, 0, 0]);
    assert_eq!(lanes(true), [3, 3, 0, 0]);
    // The shared step keeps off what the side lane touches.
    let plan = assign_side(&s, &[0, 1, 2, 3], true);
    let side: Vec<_> = plan.steps[..2]
        .iter()
        .flat_map(|st| st.reads.iter().chain([&st.write]))
        .collect();
    let w = plan.steps[2].write;
    assert!(side.iter().all(|r| r.buffer != w.buffer
        || r.offset + r.bytes() <= w.offset
        || w.offset + w.bytes() <= r.offset));
    // No step between the route and its reader: nothing moves.
    assert_eq!(
        assign_side(&s, &[0, 2, 1, 3], true)
            .steps
            .iter()
            .filter(|st| st.lane != 0)
            .count(),
        0
    );
}
