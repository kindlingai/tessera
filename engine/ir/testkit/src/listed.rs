//! Attention over picked key ids: ragged steps or forwards.

use serde::Deserialize;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, DimName, Graph, Mask, PathSeg, TensorType};
use tessera_trace::{EntryKind, Model, Port, Role};

/// Where query rows come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Queries {
    /// Ragged step rows, appended to kept keys and values.
    Step(u64),
    /// One query per key in each sequence.
    Whole,
    /// Query rows per sequence, ends aligned with the keys.
    Rows(u64),
}

/// One attention graph over picked key ids.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Listed {
    pub queries: Queries,
    pub seqs: u64,
    pub context: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// Key ids per query row.
    pub picks: u64,
    /// A per-head sink weight. Steps only.
    pub sinks: bool,
    pub scale: f32,
    pub mask: Mask,
}

fn port<const N: usize>(role: Role, shape: [DimName; N], dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

/// The graph `spec` names.
pub fn listed(spec: &Listed) -> Graph {
    let mut dims = vec![
        Dim::fixed(HeadDim, spec.head_dim),
        Dim::fixed(Heads, spec.heads),
        Dim::fixed(KvHeads, spec.kv_heads),
        Dim::fixed(Picks, spec.picks),
        Dim::bounded(Seqs, spec.seqs),
        Dim::bounded(Context, spec.context),
    ];
    if let Queries::Step(rows) | Queries::Rows(rows) = spec.queries {
        dims.push(Dim::bounded(Rows, rows));
    }
    let m = Model::new(dims);
    let out = match spec.queries {
        Queries::Step(_) => step(spec, &m),
        Queries::Whole | Queries::Rows(_) => {
            assert!(!spec.sinks, "sinks need a step");
            let q_dim = match spec.queries {
                Queries::Rows(_) => Rows,
                _ => Context,
            };
            let kv = || port(Role::Tokens, [Seqs, Context, KvHeads, HeadDim], DType::F32);
            let [q, k, v, ids] = m.entry(
                EntryKind::Forward,
                [
                    port(Role::Tokens, [Seqs, q_dim, Heads, HeadDim], DType::F32),
                    kv(),
                    kv(),
                    port(Role::Keys, [Seqs, q_dim, Picks], DType::U32),
                ],
            );
            m.attend(spec.mask, spec.scale, [&q, &k, &v], Some(&ids))
        }
    };
    m.finish([(Role::Tokens, &out)])
}

fn step(spec: &Listed, m: &Model) -> tessera_trace::Tensor {
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (kk, vk) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
    let kv = || port(Role::Tokens, [Rows, KvHeads, HeadDim], DType::F32);
    let [q, k, v, ids, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, [Rows, Heads, HeadDim], DType::F32),
            kv(),
            kv(),
            port(Role::Keys, [Rows, Picks], DType::U32),
            port(Role::Slots, [Rows], DType::U32),
            port(Role::Positions, [Rows], DType::U32),
        ],
    );
    let by = [&slots, &pos];
    let qkv = [&q, &k.append(&kk, by), &v.append(&vk, by)];
    if !spec.sinks {
        return m.attend_rows(spec.mask, spec.scale, qkv, by, Some(&ids));
    }
    let sinks = m.weight(
        &[PathSeg::Field("sinks".into())],
        TensorType::new([Heads], DType::F32),
    );
    m.attend_rows_sinks(spec.mask, spec.scale, qkv, by, Some(&ids), &sinks)
}
