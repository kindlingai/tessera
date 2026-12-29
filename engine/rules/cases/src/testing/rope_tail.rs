//! Shared partial-RoPE tail graph builder for rule tests.

use tessera_graph::DimName::{HeadDim, Heads, Rows};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row, Stage,
    TensorType, View,
};

fn add(g: &mut Graph, op: Op, args: Vec<NodeId>, shape: Vec<DimExpr>) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    let ty = TensorType::new(shape, DType::F32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

pub fn rope_graph(
    heads: Option<u64>,
    nope: u64,
    rope: u64,
    inv: bool,
    shared: bool,
    expand_slice: Option<u64>,
) -> Graph {
    let (half, dim, sg) = (rope / 2, nope + rope, if inv { 1.0f32 } else { -1.0f32 });
    let mut dims = vec![Dim::bounded(Rows, 64), Dim::fixed(HeadDim, dim)];
    if let Some(h) = heads {
        dims.push(Dim::fixed(Heads, h));
    }
    let (mut g, mut ins) = (Graph::new(dims), Vec::new());
    let mut port = |sh: Vec<DimExpr>| {
        let p = ins.len() as u32;
        ins.push(Port {
            role: Role::Tokens,
            ty: TensorType::new(sh.clone(), DType::F32),
        });
        add(&mut g, Op::Input { entry: 0, port: p }, vec![], sh)
    };
    let x_sh = match heads {
        Some(_) => vec![Rows.into(), Heads.into(), HeadDim.into()],
        None => vec![Rows.into(), HeadDim.into()],
    };
    let cs_rows: DimExpr = match expand_slice {
        Some(off) => DimExpr::Add(Box::new(Rows.into()), Box::new(off.into())),
        None => Rows.into(),
    };
    let cs_in = vec![cs_rows.clone(), half.into()];
    let (x0, cos, sin) = (port(x_sh.clone()), port(cs_in.clone()), port(cs_in));
    let x = add(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(1.0)])),
        vec![x0],
        x_sh.clone(),
    );
    let perm = Op::View(View::Permute(vec![1, 0, 2]));
    let use_expand = heads.is_some() && expand_slice.is_some();
    let (xw, pre, ax) = match (heads, use_expand) {
        (Some(_), true) => (x, vec![Rows.into(), Heads.into()], 2),
        (Some(_), false) => {
            let sh = vec![Heads.into(), Rows.into(), HeadDim.into()];
            (
                add(&mut g, perm.clone(), vec![x], sh),
                vec![Heads.into(), Rows.into()],
                2,
            )
        }
        (None, _) => (x, vec![Rows.into()], 1),
    };
    let cat = |t: &[DimExpr]| {
        pre.iter()
            .cloned()
            .chain(t.iter().cloned())
            .collect::<Vec<_>>()
    };
    let sl = |axis, start: u64, len: u64| {
        Op::View(View::Slice {
            axis,
            start: start.into(),
            len: len.into(),
        })
    };
    let rsh = |sh: &Vec<DimExpr>| Op::View(View::Reshape(sh.clone().into()));
    let (last, p_sh) = (pre.len() as u32 + 1, cat(&[half.into(), 2u64.into()]));
    let (h_sh, r_sh) = (cat(&[half.into(), 1u64.into()]), cat(&[rope.into()]));
    let rsl = add(&mut g, sl(ax, nope, rope), vec![xw], r_sh.clone());
    let pairs = add(&mut g, rsh(&p_sh), vec![rsl], p_sh.clone());
    let ev = add(&mut g, sl(last, 0, 1), vec![pairs], h_sh.clone());
    let od = add(&mut g, sl(last, 1, 1), vec![pairs], h_sh.clone());
    let mut wrap_cs = |src| {
        let mut t = if use_expand {
            let s1 = vec![cs_rows.clone(), 1u64.into(), half.into()];
            let e1 = add(&mut g, rsh(&s1), vec![src], s1);
            let s2 = vec![cs_rows.clone(), Heads.into(), half.into()];
            let e2 = add(
                &mut g,
                Op::View(View::Expand {
                    axis: 1,
                    to: Heads.into(),
                }),
                vec![e1],
                s2,
            );
            let s3 = vec![cs_rows.clone(), Heads.into(), half.into(), 1u64.into()];
            add(&mut g, rsh(&s3), vec![e2], s3)
        } else {
            let cs_sh = vec![cs_rows.clone(), half.into(), 1u64.into()];
            add(&mut g, rsh(&cs_sh), vec![src], cs_sh)
        };
        if let Some(off) = expand_slice {
            let sl_sh = if use_expand {
                vec![Rows.into(), Heads.into(), half.into(), 1u64.into()]
            } else {
                vec![Rows.into(), half.into(), 1u64.into()]
            };
            t = add(
                &mut g,
                Op::View(View::Slice {
                    axis: 0,
                    start: off.into(),
                    len: Rows.into(),
                }),
                vec![t],
                sl_sh,
            );
        }
        t
    };
    let (cv, sv) = (wrap_cs(cos), wrap_cs(sin));
    let mut rot_pair = |a, b, sc| {
        let p0 = add(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![a, cv],
            h_sh.clone(),
        );
        let p1 = add(
            &mut g,
            Op::Row(Row(vec![Stage::Mul, Stage::Scale(sc)])),
            vec![b, sv],
            h_sh.clone(),
        );
        add(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![p0, p1],
            h_sh.clone(),
        )
    };
    let (re, ro) = (rot_pair(ev, od, sg), rot_pair(od, ev, -sg));
    let rr = add(&mut g, Op::View(View::Concat), vec![re, ro], p_sh);
    let rot = add(&mut g, rsh(&r_sh), vec![rr], r_sh);
    let nsl = add(&mut g, sl(ax, 0, nope), vec![xw], cat(&[nope.into()]));
    let jn = add(
        &mut g,
        Op::View(View::Concat),
        vec![nsl, rot],
        cat(&[HeadDim.into()]),
    );
    let out = if heads.is_some() && !use_expand {
        add(&mut g, perm, vec![jn], x_sh)
    } else {
        jn
    };
    let mut outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    if shared {
        outputs.push(Output {
            role: Role::Logits,
            node: x,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs,
    });
    g
}
