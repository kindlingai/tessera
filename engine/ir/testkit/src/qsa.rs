//! QSA indexer graphs: whole sequences or ragged step rows.

use serde::Deserialize;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, DimName, Graph, PathSeg, Qsa, QsaMrope, TensorType};
use tessera_trace::{EntryKind, Model, Port, Role};

const HEADS: DimName = DimName::named("IndexHeads");
const DIM: DimName = DimName::named("IndexDim");

/// One QSA indexer graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QsaIndex {
    pub seqs: u64,
    pub context: u64,
    /// Ragged step rows. A null builds a whole forward.
    #[serde(deserialize_with = "Option::deserialize")]
    pub max_rows: Option<u64>,
    /// Ragged input rows per `Rows`.
    pub row_scale: u64,
    pub heads: u64,
    pub dim: u64,
    pub compress: u32,
    pub budget: u32,
    pub rotary: u32,
    pub theta: f32,
    pub eps: f32,
    #[serde(deserialize_with = "Option::deserialize")]
    pub mrope: Option<QsaMrope>,
    /// A kept cache of block keys. Ragged only.
    pub block_cache: bool,
}

fn port(role: Role, shape: Vec<DimExpr>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

/// The graph `spec` names.
pub fn qsa_index(spec: &QsaIndex) -> Graph {
    let mut dims = vec![
        Dim::fixed(HEADS, spec.heads),
        Dim::fixed(DIM, spec.dim),
        Dim::bounded(Seqs, spec.seqs),
        Dim::bounded(Context, spec.context),
    ];
    if let Some(rows) = spec.max_rows {
        dims.push(Dim::bounded(Rows, rows));
    }
    let m = Model::new(dims);
    let k_norm = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([DIM], DType::F32),
    );
    let cfg = Qsa {
        compress: spec.compress,
        budget: spec.budget,
        rotary: spec.rotary,
        theta: spec.theta,
        eps: spec.eps,
        ragged: spec.max_rows.is_some(),
        mrope: spec.mrope,
        block_cache: None,
    };
    let picked = match spec.max_rows {
        None => whole(spec, &m, cfg, &k_norm),
        Some(_) => ragged(spec, &m, cfg, &k_norm),
    };
    m.finish([(Role::Keys, &picked)])
}

fn whole(
    spec: &QsaIndex,
    m: &Model,
    cfg: Qsa,
    k_norm: &tessera_trace::Tensor,
) -> tessera_trace::Tensor {
    assert!(!spec.block_cache, "a block cache needs ragged rows");
    assert_eq!(spec.row_scale, 1, "a row scale needs ragged rows");
    let seq = |rest: &[DimExpr]| [vec![Seqs.into(), Context.into()], rest.to_vec()].concat();
    let mut ports = vec![
        port(Role::Tokens, seq(&[HEADS.into(), DIM.into()]), DType::F32),
        port(Role::Tokens, seq(&[DIM.into()]), DType::F32),
    ];
    if spec.mrope.is_some() {
        ports.push(port(Role::Mrope, seq(&[3u64.into()]), DType::U32));
    }
    let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let (q, k) = (ins.next().expect("q"), ins.next().expect("k"));
    m.qsa_mrope(cfg, [&q, &k, k_norm], ins.next().as_ref())
}

fn ragged(
    spec: &QsaIndex,
    m: &Model,
    cfg: Qsa,
    k_norm: &tessera_trace::Tensor,
) -> tessera_trace::Tensor {
    let rows = match spec.row_scale {
        1 => DimExpr::from(Rows),
        n => DimExpr::Mul(Box::new(Rows.into()), Box::new(n.into())),
    };
    let mut ports = vec![
        port(
            Role::Tokens,
            vec![rows.clone(), HEADS.into(), DIM.into()],
            DType::F32,
        ),
        port(Role::Tokens, vec![rows.clone(), DIM.into()], DType::F32),
        port(Role::Slots, vec![rows.clone()], DType::U32),
        port(Role::Positions, vec![rows.clone()], DType::U32),
    ];
    if spec.mrope.is_some() {
        ports.push(port(Role::Mrope, vec![rows, 3u64.into()], DType::U32));
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut next = |what| ins.next().expect(what);
    let (q, k, slots, pos) = (next("q"), next("k"), next("slots"), next("positions"));
    let mr = ins.next();
    let by = [&slots, &pos];
    let k_all = k.append(
        &m.kept(TensorType::new([Seqs, Context, DIM], DType::F32)),
        by,
    );
    let mr_all = mr.map(|mr| {
        let shape: Vec<DimExpr> = vec![Seqs.into(), Context.into(), 3u64.into()];
        mr.append(&m.kept(TensorType::new(shape, DType::U32)), by)
    });
    let qkn = [&q, &k_all, k_norm];
    if !spec.block_cache {
        return m.qsa_rows_mrope(cfg, qkn, by, mr_all.as_ref());
    }
    let blocks = DimExpr::Const(spec.dim / u64::from(spec.compress));
    let cache = m.kept(TensorType::new(
        vec![Seqs.into(), Context.into(), blocks],
        DType::F32,
    ));
    m.qsa_rows_mrope_cached(cfg, qkn, by, mr_all.as_ref(), &cache)
}
