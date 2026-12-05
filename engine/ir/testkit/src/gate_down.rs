//! Two RMS-normed rows, joined, then one down matmul.

use serde::Deserialize;
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Weights};

const SLOTS: DimName = DimName::named("Slots");
const GATE_IN: DimName = DimName::named("GateIn");
const GATE_RANK: DimName = DimName::named("GateRank");
const GATE_A: DimName = DimName::named("GateA");
const GATE_B: DimName = DimName::named("GateB");

/// One gate-down graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateDown {
    /// The widths of the two rows. Equal widths share `Hidden`.
    pub widths: [u64; 2],
    pub rank: u64,
    /// Slots of the second input. Zero reads a plain row.
    pub slots: u64,
    /// The slot the second row comes from.
    pub slot: u64,
    pub max_rows: u64,
}

fn port(shape: &[DimName]) -> Port {
    let shape: Vec<tessera_graph::DimExpr> = shape.iter().map(|&d| d.into()).collect();
    Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    }
}

/// The graph `spec` names.
pub fn gate_down(spec: &GateDown) -> Graph {
    let [a, b] = spec.widths;
    let (dim_a, dim_b) = if a == b {
        (Hidden, Hidden)
    } else {
        (GATE_A, GATE_B)
    };
    let mut dims = vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(dim_a, a),
        Dim::fixed(GATE_IN, a + b),
        Dim::fixed(GATE_RANK, spec.rank),
    ];
    if dim_b != dim_a {
        dims.insert(2, Dim::fixed(dim_b, b));
    }
    if spec.slots > 0 {
        assert!(a == b, "slots need equal widths");
        dims.push(Dim::fixed(SLOTS, spec.slots));
    }
    let m = Model::new(dims);
    let both = if spec.slots > 0 {
        let ports = [port(&[Rows, Hidden]), port(&[Rows, SLOTS, Hidden])];
        let [h, msgs] = m.entry(EntryKind::Step, ports);
        let msg = msgs.slice(1, spec.slot, 1u64).reshape([Rows, Hidden]);
        h.rms(1e-6).concat(&msg.rms(1e-6))
    } else {
        let [h, msg] = m.entry(
            EntryKind::Step,
            [port(&[Rows, dim_a]), port(&[Rows, dim_b])],
        );
        h.rms(1e-6).concat(&msg.rms(1e-6))
    };
    let mut path = vec![PathSeg::Field("down".into())];
    let w = Linear::declare(&m, &mut path, &[GATE_IN.into(), GATE_RANK.into()]);
    let out = both.reshape([Rows, GATE_IN]).matmul(&w);
    m.finish([(Role::Logits, &out)])
}
