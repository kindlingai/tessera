//! Graph builder for DeepSeek-V4.1 sqrt-softplus router tests.

use tessera_graph::DimName::{Experts, Rows, TopK};
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row,
    Select, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, Limits, LowerPlatform, Settings, lower};
use tessera_run::open;
use tessera_testkit::Noise;

pub struct B(pub Graph);

impl B {
    pub fn n(&mut self, op: Op, args: Vec<NodeId>, sh: &[DimExpr], dt: DType) -> NodeId {
        let id = NodeId(self.0.nodes.len() as u32);
        let ty = TensorType::new(sh.to_vec(), dt);
        self.0.nodes.push(Node {
            op,
            args,
            ty,
            numerics: None,
        });
        id
    }
    pub fn f(&mut self, op: Op, args: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.n(op, args, sh, DType::F32)
    }
    pub fn rs(&mut self, s: Vec<Stage>, a: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.f(Op::Row(Row(s)), a, sh)
    }
    pub fn r(&mut self, s: Stage, a: Vec<NodeId>, sh: &[DimExpr]) -> NodeId {
        self.rs(vec![s], a, sh)
    }
}

pub fn route_graph(
    ek: (u64, u64),
    fl: (bool, bool, bool),
    temp: f32,
    bos: Option<(u32, u64)>,
) -> Graph {
    let ((e, k), (vl, fused, norm)) = (ek, fl);
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Experts, e),
        Dim::fixed(TopK, k),
    ];
    let (mut b, mut ins) = (B(Graph::new(dims)), Vec::new());
    let (re, rk) = ([Rows.into(), Experts.into()], [Rows.into(), TopK.into()]);
    let (ev, r1) = ([Experts.into()], [Rows.into(), 1u64.into()]);
    let off = bos.map_or(0, |(_, o)| o);
    let t_row = if off > 0 {
        DimExpr::Const(64 + off)
    } else {
        Rows.into()
    };
    let (t0, t1) = ([t_row.clone()], [t_row, 1u64.into()]);
    let mut port = |sh: &[DimExpr], dt: DType| {
        let (p, ty) = (ins.len() as u32, TensorType::new(sh.to_vec(), dt));
        ins.push(Port {
            role: Role::Tokens,
            ty,
        });
        b.n(Op::Input { entry: 0, port: p }, vec![], sh, dt)
    };
    let (raw, bt) = (port(&re, DType::F32), port(&ev, DType::F32));
    let vl_in = vl.then(|| (port(&ev, DType::F32), port(&r1, DType::F32)));
    let gd_in = bos.map(|(id, o)| (port(&ev, DType::F32), port(&t0, DType::U32), id, o));
    let mut st = Vec::new();
    if (temp - 1.0).abs() > f32::EPSILON {
        st.push(Stage::Scale(1.0 / temp));
    }
    st.extend([
        Stage::Act(Act::Softplus),
        Stage::Scale(f32::from_bits(227u32 << 23)),
        Stage::Act(Act::SignedSqrt),
        Stage::Scale(f32::from_bits(77u32 << 23)),
    ]);
    let sc = b.rs(st, vec![raw], &re);
    let exp = Op::View(View::Expand {
        axis: 1,
        to: Experts.into(),
    });
    let biased = if let Some((bv, mk)) = vl_in {
        let tm = b.f(exp.clone(), vec![mk], &re);
        let inv = b.rs(vec![Stage::Scale(-1.0), Stage::Shift(1.0)], vec![mk], &r1);
        let vm = b.f(exp.clone(), vec![inv], &re);
        if fused {
            let p1 = b.rs(vec![Stage::Add, Stage::Mul], vec![sc, bv, vm], &re);
            let s = vec![Stage::Add, Stage::Mul, Stage::Add];
            b.rs(s, vec![sc, bt, tm, p1], &re)
        } else {
            let a0 = b.r(Stage::Add, vec![sc, bt], &re);
            let a1 = b.r(Stage::Add, vec![sc, bv], &re);
            let p0 = b.r(Stage::Mul, vec![a0, tm], &re);
            let p1 = b.r(Stage::Mul, vec![a1, vm], &re);
            b.r(Stage::Add, vec![p0, p1], &re)
        }
    } else {
        b.r(Stage::Add, vec![sc, bt], &re)
    };
    let biased = if let Some((gd, tok, bos_id, tok_off)) = gd_in {
        let tf = b.f(Op::Cast(DType::F32), vec![tok], &t0);
        let d = if bos_id == 0 {
            tf
        } else {
            let s = b.r(Stage::Shift(-(bos_id as f32)), vec![tf], &t0);
            b.r(Stage::Mul, vec![s, s], &t0)
        };
        let cl = b.r(Stage::Min(1.0), vec![d], &t0);
        let mut nb = b.f(Op::View(View::Reshape(t1.to_vec().into())), vec![cl], &t1);
        if tok_off > 0 {
            let sl = View::Slice {
                axis: 0,
                start: DimExpr::Const(tok_off),
                len: Rows.into(),
            };
            nb = b.f(Op::View(sl), vec![nb], &r1);
        }
        let nbe = b.f(exp, vec![nb], &re);
        let pen = b.r(Stage::Mul, vec![nbe, gd], &re);
        b.r(Stage::Add, vec![biased, pen], &re)
    } else {
        biased
    };
    let topk = Op::Select(Select::TopK { k: TopK.into() });
    let ids = b.n(topk, vec![biased], &rk, DType::U32);
    let pk = b.f(Op::Select(Select::Take), vec![sc, ids], &rk);
    let pk = if norm {
        b.r(Stage::UnitSum, vec![pk], &rk)
    } else {
        pk
    };
    let gates = b.r(Stage::Scale(1.5), vec![pk], &rk);
    let out = |role, node| Output { role, node };
    let outputs = vec![out(Role::Logits, gates), out(Role::Tokens, ids)];
    let kind = EntryKind::Step;
    b.0.entries.push(Entry {
        kind,
        inputs: ins,
        outputs,
    });
    b.0
}

pub fn fill(rng: &mut Noise, n: usize, s: f32, bias: f32, bf16: bool) -> Vec<f32> {
    let v: Vec<f32> = (0..n).map(|_| rng.draw() * s + bias).collect();
    if bf16 { BF16_FORM.roundtrip(&v) } else { v }
}

pub fn dev(plat: LowerPlatform, bf16: bool) -> Device {
    let io = if bf16 { BF16_FORM } else { F32_FORM };
    Device::default()
        .on(plat)
        .pinned(Pins::default().activations(io).outputs(io))
}

/// Builds the router inputs for one parity case.
fn route_inputs(
    rng: &mut Noise,
    e: usize,
    rows: usize,
    vl: bool,
    bos: Option<u32>,
    bf16: bool,
    tie: bool,
) -> Vec<Tensor> {
    let off = u64::from(bos == Some(5)) * 3;
    let mut rv = if tie {
        vec![1.0f32; rows * e]
    } else {
        let mut v = fill(rng, rows * e, 6.0, -2.0, bf16);
        v[0] = -40.0;
        v
    };
    if tie {
        rv = BF16_FORM.roundtrip(&rv);
    }
    let mut bt = if tie {
        vec![0.25f32; e]
    } else {
        fill(rng, e, 0.5, 0.0, bf16)
    };
    if bos.is_some() && !tie {
        bt[355.min(e - 1)] = 50.0;
    }
    let mut ins = vec![Tensor::f32(vec![rows, e], rv), Tensor::f32(vec![e], bt)];
    if vl {
        let mk: Vec<f32> = (0..rows).map(|r| ((r >> 1) & 1) as f32).collect();
        let mut bv = if tie {
            vec![0.25f32; e]
        } else {
            fill(rng, e, 0.5, 0.0, bf16)
        };
        if bos.is_some() && !tie {
            bv[355.min(e - 1)] = 50.0;
        }
        ins.extend([Tensor::f32(vec![e], bv), Tensor::f32(vec![rows, 1], mk)]);
    }
    if let Some(bos_id) = bos {
        let mut gd = vec![0.0f32; e];
        if !tie {
            gd[355.min(e - 1)] = -1.0e9;
        }
        let ntok = if off > 0 { 64 + off as usize } else { rows };
        let f = |r| {
            if r % 2 == 0 {
                bos_id
            } else {
                bos_id + 1 + u32::from(r > 1) * r as u32
            }
        };
        let toks: Vec<u32> = (0..ntok).map(f).collect();
        ins.extend([Tensor::f32(vec![e], gd), Tensor::u32(vec![ntok], toks)]);
    }
    ins
}

fn metal_plat() -> LowerPlatform {
    let mut p = LowerPlatform::host(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = ("metal".into(), "applegpu_g15s".into(), 80, 800e9);
    p.limits.msl_bfloat = true;
    p
}

pub fn check_metal_route_lowers(rule: &str) {
    let p = metal_plat();
    let cases = [
        (384, 6, true, true, 1.0, 1, None),
        (384, 6, true, true, 1.0, 3, Some(0)),
        (384, 6, true, true, 1.0, 48, Some(0)),
        (384, 6, false, true, 1.0, 3, Some(5)),
        (128, 3, false, true, 1.0, 5, None),
        (384, 6, true, false, 0.7, 2, None),
    ];
    for bf16 in [false, true] {
        let dev = dev(p.clone(), bf16);
        for (e, k, vl, norm, temp, rows, bos) in cases {
            let b = bos.map(|id| (id, u64::from(rows == 3 && !vl) * 3));
            let g = route_graph((e, k), (vl, false, norm), temp, b);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, [rule], "e={e} vl={vl} bf16={bf16} bos={bos:?}");
        }
    }
}

/// One parity case for a fused router rule.
pub struct Case {
    pub e: usize,
    pub k: usize,
    pub vl: bool,
    pub norm: bool,
    pub temp: f32,
    pub rows: usize,
    pub bos: Option<u32>,
    pub bf16: bool,
    pub tie: bool,
}

/// Runs each case through `rule` and compares with the interpreter.
pub fn check_route_parity(settings: &Settings, rule: &str, cases: &[Case]) {
    let g0 = route_graph((384, 6), (true, false, true), 1.0, None);
    let p0 = lower(&g0, 0, &[(Rows, 3)], &Device::guess(settings)).unwrap();
    let plat = open(p0, settings).unwrap().platform();
    let mut rng = Noise(0x524F_5554);
    for c in cases {
        let off = u64::from(c.bos == Some(5)) * 3;
        let b = c.bos.map(|id| (id, off));
        let g = route_graph((c.e as u64, c.k as u64), (c.vl, false, c.norm), c.temp, b);
        let dev = dev(plat.clone().into(), c.bf16);
        let plan = lower(&g, 0, &[(Rows, c.rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let ins = route_inputs(&mut rng, c.e, c.rows, c.vl, c.bos, c.bf16, c.tie);
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let want = if c.bf16 {
            let base = dev.without(rule);
            let bp = lower(&g, 0, &[(Rows, c.rows as u64)], &base).unwrap();
            open(bp, settings).unwrap().run(&vs).unwrap()
        } else {
            run(&g, &[], 0, &ins).unwrap()
        };
        let got = open(plan, settings).unwrap().run(&vs).unwrap();
        let (gi, wi) = (got[1].view(), want[1].view());
        assert_eq!(gi.as_u32().unwrap(), wi.as_u32().unwrap());
        if c.tie {
            assert_eq!(gi.as_u32().unwrap(), [0, 1, 2, 3, 4, 5]);
        }
        let (tol, ga, wa) = (
            if c.bf16 { 2e-2 } else { 1e-5 },
            got[0].floats().unwrap(),
            want[0].floats().unwrap(),
        );
        for (a, b) in ga.iter().zip(wa) {
            let d = (a - b).abs();
            assert!(
                !d.is_nan() && d < tol,
                "e={} vl={} bf16={} rows={} tie={} err={d}",
                c.e,
                c.vl,
                c.bf16,
                c.rows,
                c.tie
            );
        }
    }
}

pub fn check_metal_route_parity(settings: &Settings, rule: &str) {
    let cases = [
        (true, true, 1.0f32, 1usize, None, false),
        (true, true, 1.0, 6, Some(0u32), false),
        (true, true, 1.0, 7, Some(0u32), false),
        (false, true, 1.0, 64, Some(5u32), false),
        (true, true, 1.0, 64, None, false),
        (false, true, 1.0, 6, Some(5u32), false),
        (true, false, 0.7, 7, None, false),
        (true, true, 1.0, 1, None, true),
    ];
    let mut all = Vec::new();
    for bf16 in [false, true] {
        for (vl, norm, temp, rows, bos, tie) in cases {
            all.push(Case {
                e: 384,
                k: 6,
                vl,
                norm,
                temp,
                rows,
                bos,
                bf16,
                tie,
            });
        }
    }
    check_route_parity(settings, rule, &all);
}
