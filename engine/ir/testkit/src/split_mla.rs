//! MLA steps whose query arrives as head-major nope and rope.

use crate::graphs::push_node;
use serde::Deserialize;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    Attend, DType, Dim, DimExpr, DimName, Entry, EntryKind, Graph, Mask, Op, Output, Port, Role,
    Shape, TensorType, View,
};

/// One split-query MLA step graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitMla {
    pub seqs: u64,
    pub context: u64,
    pub max_rows: u64,
    pub heads: u64,
    /// Query lanes without rotation. The output keeps these.
    pub nope: u64,
    /// Rotated query lanes after `nope`.
    pub rope: u64,
    pub mask: Mask,
    pub scale: f32,
}

/// The graph `spec` names.
pub fn split_mla(spec: &SplitMla) -> Graph {
    let width = spec.nope + spec.rope;
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, spec.seqs),
        Dim::bounded(Rows, spec.max_rows),
        Dim::bounded(Context, spec.context),
        Dim::fixed(Heads, spec.heads),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, width),
    ]);
    let sh = |a: DimName, b: DimName, c: u64| {
        TensorType::new(
            Shape(vec![a.into(), b.into(), DimExpr::Const(c)]),
            DType::F32,
        )
    };
    let kv_ty = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
    let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let id_ty = TensorType::new([Rows], DType::U32);
    let ports = [
        (Role::Tokens, sh(Heads, Rows, spec.nope)),
        (Role::Tokens, kv_ty),
        (Role::Slots, id_ty.clone()),
        (Role::Positions, id_ty),
        (Role::Tokens, sh(Heads, Rows, spec.rope)),
    ];
    let mut ins = Vec::new();
    for (port, (_, ty)) in ports.iter().enumerate() {
        let op = Op::Input {
            entry: 0,
            port: port as u32,
        };
        ins.push(push_node(&mut g, op, vec![], ty.clone()));
    }
    let [nope, k_in, slots, pos, rope] = ins[..] else {
        unreachable!("five ports above");
    };
    g.kept.push(kept_ty.clone());
    let k = push_node(&mut g, Op::Append(0), vec![k_in, slots, pos], kept_ty);
    let swap = || Op::View(View::Permute(vec![1, 0, 2]));
    let nope = push_node(&mut g, swap(), vec![nope], sh(Rows, Heads, spec.nope));
    let rope = push_node(&mut g, swap(), vec![rope], sh(Rows, Heads, spec.rope));
    let q_ty = sh(Rows, Heads, width);
    let q = push_node(
        &mut g,
        Op::View(View::Concat),
        vec![nope, rope],
        q_ty.clone(),
    );
    let attend = Op::Attend(Attend {
        mask: spec.mask,
        scale: spec.scale,
        picked: false,
        ragged: true,
        sinks: false,
        rel_bias: false,
    });
    let att = push_node(&mut g, attend, vec![q, k, k, slots, pos], q_ty);
    let slice = Op::View(View::Slice {
        axis: 2,
        start: 0u64.into(),
        len: spec.nope.into(),
    });
    let out = push_node(&mut g, slice, vec![att], sh(Rows, Heads, spec.nope));
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ports.map(|(role, ty)| Port { role, ty }).into(),
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}
