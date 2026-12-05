//! Shared listed GQA-256 graph and parity helpers.

#![allow(dead_code)]

use tessera_device::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Compute, Device, Limits, Plan, lower};

pub const SKIP: u32 = u32::MAX;
pub const SCALE: f32 = 1.0 / 16.0;

pub fn gqa_model(
    seqs: u64,
    ctx: u64,
    rows: Option<u64>,
    heads: u64,
    kv_heads: u64,
    picks: u64,
) -> tessera_trace::Model {
    let mut dims = vec![
        Dim::fixed(HeadDim, 256),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(Picks, picks),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
    ];
    if let Some(r) = rows {
        dims.push(Dim::bounded(Rows, r));
    }
    tessera_trace::Model::new(dims)
}

pub fn ragged_gqa256_graph(
    seqs: u64,
    ctx: u64,
    rows: u64,
    heads: u64,
    kv_heads: u64,
    picks: u64,
    with_sinks: bool,
) -> Graph {
    let m = gqa_model(seqs, ctx, Some(rows), heads, kv_heads, picks);
    let kk = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let vk = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let [q, k, v, ids, slots, pos] = m.entry(
        EntryKind::Step,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Keys,
                ty: TensorType::new([Rows, Picks], DType::U32),
            },
            Port {
                role: Role::Slots,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
    );
    let ka = k.append(&kk, [&slots, &pos]);
    let va = v.append(&vk, [&slots, &pos]);
    let out = if with_sinks {
        let sinks = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::F32),
        );
        m.attend_rows_sinks(
            Mask::Causal,
            SCALE,
            [&q, &ka, &va],
            [&slots, &pos],
            Some(&ids),
            &sinks,
        )
    } else {
        m.attend_rows(
            Mask::Causal,
            SCALE,
            [&q, &ka, &va],
            [&slots, &pos],
            Some(&ids),
        )
    };
    m.finish([(Role::Tokens, &out)])
}

pub fn forward_gqa256_graph(
    mask: Mask,
    seqs: u64,
    queries: Option<u64>,
    keys: u64,
    heads: u64,
    kv_heads: u64,
    picks: u64,
) -> Graph {
    let q_dim = if queries.is_some() { Rows } else { Context };
    let m = gqa_model(seqs, keys, queries, heads, kv_heads, picks);
    let [q, k, v, ids] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, q_dim, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Keys,
                ty: TensorType::new([Seqs, q_dim, Picks], DType::U32),
            },
        ],
    );
    let out = m.attend(mask, SCALE, [&q, &k, &v], Some(&ids));
    m.finish([(Role::Tokens, &out)])
}

pub fn whole_gqa256_graph(seqs: u64, ctx: u64, heads: u64, kv_heads: u64, picks: u64) -> Graph {
    forward_gqa256_graph(Mask::Causal, seqs, None, ctx, heads, kv_heads, picks)
}

pub fn make_ids(positions: &[u32], picks: usize, ctx: usize, scatter: bool) -> Vec<u32> {
    let mut ids = vec![SKIP; positions.len() * picks];
    for (r, &pos) in positions.iter().enumerate() {
        let row = &mut ids[r * picks..(r + 1) * picks];
        if scatter && r == positions.len() - 1 {
            continue;
        }
        let avail = (pos as usize + 1).min(ctx);
        let take = if scatter && r % 3 == 1 {
            avail.min(picks / 2)
        } else {
            avail.min(picks)
        };
        for (i, dst) in row.iter_mut().take(take).enumerate() {
            let k = if avail <= take {
                i
            } else {
                (i * 13 + r * 7) % avail
            };
            *dst = k as u32;
        }
        if scatter && r == 0 && picks >= 4 && pos + 2 < ctx as u32 {
            row[1] = pos + 2;
        }
    }
    ids
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    assert_eq!(a.len(), b.len());
    let mut best = 0.0f32;
    let mut at = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite at {i}: {x} vs {y}"
        );
        let d = (x - y).abs();
        if d > best {
            best = d;
            at = i;
        }
    }
    (best, at)
}

pub struct EmptySinkCase {
    pub graph: Graph,
    pub weight: Tensor,
    pub f0: [Tensor; 6],
    pub f1: [Tensor; 6],
    pub w0: Vec<Tensor>,
    pub w1: Vec<Tensor>,
}

pub fn empty_sink_case() -> EmptySinkCase {
    let graph = ragged_gqa256_graph(1, 64, 1, 24, 2, 32, true);
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
    let weight = Tensor::f32(vec![24], vec![0.0f32; 24]);
    let mut ids0 = vec![SKIP; 32];
    ids0[0] = 0;
    let mut ids1 = vec![SKIP; 32];
    ids1[23] = 0;
    let f0 = [
        z1(24, 0.0),
        z1(2, 0.0),
        z1(2, 2.0),
        Tensor::u32(vec![1, 32], ids0),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];
    let f1 = [
        z1(24, 0.0),
        z1(2, 0.0),
        z1(2, 2.0),
        Tensor::u32(vec![1, 32], ids1),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![1]),
    ];
    let mut store = Store::default();
    let w0 = run_kept(&graph, std::slice::from_ref(&weight), &mut store, 0, &f0).unwrap();
    let w1 = run_kept(&graph, std::slice::from_ref(&weight), &mut store, 0, &f1).unwrap();
    EmptySinkCase {
        graph,
        weight,
        f0,
        f1,
        w0,
        w1,
    }
}

pub fn cuda_dev(arch: &str, compute: Compute) -> Device {
    let mut lim = Limits::assumed();
    lim.group_bytes = 96 * 1024;
    Device::default()
        .on(Platform::new(Asked {
            backend: "cuda",
            arch: arch.into(),
            name: arch.into(),
            driver: String::new(),
            limits: lim,
            units: 48,
            bandwidth: 273e9,
            integrated: true,
            memory: 128 << 30,
        }))
        .with_compute(compute)
}

pub fn double_rows(g: &mut Graph) {
    let two = DimExpr::Mul(Box::new(Rows.into()), Box::new(2.into()));
    let shapes = g.entries[0]
        .inputs
        .iter_mut()
        .map(|p| &mut p.ty.shape.0)
        .chain(g.nodes.iter_mut().map(|n| &mut n.ty.shape.0));
    for s in shapes {
        for d in s {
            if *d == DimExpr::Dim(Rows) {
                *d = two.clone();
            }
        }
    }
}

pub fn cuda_text(s: &tessera_lower::Step) -> &'static str {
    match s.kernel.source() {
        tessera_lower::Source::Fixed { text, .. } => text[Backend::Cuda],
        tessera_lower::Source::Made(_) => "",
    }
}

pub fn step_named<'a>(p: &'a Plan, name: &str) -> &'a tessera_lower::Step {
    p.steps.iter().find(|s| s.kernel.name() == name).unwrap()
}

pub fn assert_rows_scope(
    g: &Graph,
    sz: &[(tessera_graph::DimName, u64)],
    base: &Device,
    step: &str,
    specs: &[&str],
    needle: &str,
    plan_rows: u64,
) {
    for (scope, hit) in [(plan_rows, true), (plan_rows * 2, false)] {
        let mut d = base.clone();
        for spec in specs {
            d.knobs
                .parse(&format!("{spec},rows={scope}..{scope}"))
                .unwrap();
        }
        let p = lower(g, 0, sz, &d).unwrap();
        assert_eq!(
            cuda_text(step_named(&p, step)).starts_with(needle),
            hit,
            "{step} scope={scope}"
        );
    }
}

pub fn assert_min_blocks_knob(
    g: &Graph,
    sz: &[(tessera_graph::DimName, u64)],
    dev: &Device,
    target: (&str, &[&str]),
    spec: &str,
    bad: &[&str],
    expect: (&str, u32),
) {
    let (step, untouched) = target;
    let prefix = format!("#define {}", expect.0);
    let needle = format!("{prefix} {}\n", expect.1);
    for b in bad {
        assert!(dev.clone().knobs.parse(b).is_err(), "{b} should fail");
    }
    let p_def = lower(g, 0, sz, dev).unwrap();
    let mut ovr = dev.clone();
    ovr.knobs.parse(spec).unwrap();
    let p_ovr = lower(g, 0, sz, &ovr).unwrap();
    let (s_def, s_ovr) = (step_named(&p_def, step), step_named(&p_ovr, step));
    assert!(!cuda_text(s_def).starts_with(&prefix));
    assert!(cuda_text(s_ovr).starts_with(&needle));
    assert_ne!(s_def.kernel.load_key(), s_ovr.kernel.load_key());
    for other in untouched {
        assert!(!cuda_text(step_named(&p_ovr, other)).starts_with(&prefix));
    }
}
