//! Split-batch overlap checks on ranked graphs.

use tessera_graph::Graph;

/// Verifies OwnRows sits after split-batch PLE slices, never on Op::Input.
pub fn ranks_ple_slices() {
    use tessera_graph::DimName::{self, Hidden, Rows};
    use tessera_graph::{
        Act, DType, Dim, DimExpr, Entry, EntryKind, Node, Op, Output, Parts, PathSeg, Placement,
        Port, Role, Row as GraphRow, Shape, Stage, TensorType, View, Weight,
    };
    use tessera_graph_passes::{MoeShard, own_rows_attn, shard_with};
    use tessera_testkit::graphs::push_typed as push;

    let h = DimName::named("HalfRows");
    let dims = vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 1024),
        Dim::bounded(h, 4),
    ];
    let rd = DimExpr::Const(2) * DimExpr::Dim(h);
    let ty = TensorType::new(Shape(vec![rd, Hidden.into()]), DType::F32);
    let wt = TensorType::new([Hidden, Hidden], DType::F32);
    let mut g = Graph::new(dims);
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![
            Port {
                role: Role::Tokens,
                ty: ty.clone(),
            },
            Port {
                role: Role::Ple,
                ty,
            },
        ],
        outputs: vec![],
    });
    g.weights = (0..3)
        .map(|i| Weight {
            path: vec![PathSeg::Index(i)],
            ty: wt.clone(),
        })
        .collect();
    let [x, ple] = [0, 1].map(|port| push(&mut g, Op::Input { entry: 0, port }, &[]));
    let wn = [0, 1, 2].map(|i| push(&mut g, Op::Weight(i), &[]));
    let blk = |g: &mut Graph, x, pl| {
        let (r, up) = (
            |s| Op::Row(GraphRow(vec![s])),
            push(g, Op::Matmul, &[x, wn[0]]),
        );
        let act = push(g, r(Stage::Act(Act::Silu)), &[up]);
        let dn = push(g, Op::Matmul, &[act, wn[1]]);
        let res = push(g, r(Stage::Add), &[x, dn]);
        let pm = push(g, Op::Matmul, &[pl, wn[2]]);
        push(g, r(Stage::Add), &[res, pm])
    };
    let sl = |g: &mut Graph, start, a| {
        let v = View::Slice {
            axis: 0,
            start,
            len: h.into(),
        };
        push(g, Op::View(v), &[a])
    };
    let (z, hd) = (DimExpr::Const(0), DimExpr::Dim(h));
    let (xa, pa) = (sl(&mut g, z.clone(), x), sl(&mut g, z, ple));
    let (xb, pb) = (sl(&mut g, hd.clone(), x), sl(&mut g, hd, ple));
    let (ha, hb) = (blk(&mut g, xa, pa), blk(&mut g, xb, pb));
    let node = push(&mut g, Op::View(View::Concat), &[ha, hb]);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node,
    });
    let sh = shard_with(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp, 0)
        .unwrap()
        .graph;
    let oa = own_rows_attn(&sh).unwrap();
    let ow = Op::Row(GraphRow(vec![Stage::OwnRows]));
    let ag = Op::Row(GraphRow(vec![Stage::AllGather]));
    let owns: Vec<_> = oa.nodes.iter().filter(|n| n.op == ow).collect();
    // OwnRows sits after each slice, never on Op::Input.
    let is_sl = |n: &&Node| matches!(oa.node(n.args[0]).op, Op::View(View::Slice { axis: 0, .. }));
    let is_in = |n: &&Node| matches!(oa.node(n.args[0]).op, Op::Input { port: 1, .. });
    assert_eq!(owns.iter().filter(|n| is_sl(n)).count(), 2);
    assert!(owns.iter().all(|n| !is_in(n)) && oa.weights[2].ty.placement == Placement::Replicated);
    assert!(!oa.nodes.iter().any(|n| n.op == ag));
}

/// Verifies DS4.1 split-batch comm/compute overlap on 2 and 4 ranks.
pub fn ranks_split_ds41() {
    use tessera_engine_forward::{HALF_ROWS, split_batch};
    use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
    use tessera_graph::{DType, Parts, trim};
    use tessera_graph_passes::{DEFAULT_MIN_GATHER_ELEMS as MG, MoeShard, OwnOpts};
    use tessera_graph_passes::{own_rows_opts, shard_with};
    use tessera_lower::{self as tl, Cluster, Device, Dtype, Platform, Recipe, Settings, Wants};
    use tessera_models::ds41::{Config, Moe, stepper};
    use tessera_rules as _;

    let mut c = Config::ds41_small();
    let mut eg = Config::ds41_flash(2, 16).engram.unwrap();
    (c.stack.hidden, c.stack.ffn, c.stack.max_context) = (128, 512, 6);
    (eg.layers, eg.max_ngram, eg.heads, eg.head_dim) = (vec![1], 2, 2, 16);
    c.engram = Some(eg);
    let base = trim(&stepper::<Moe>(&c), 0).unwrap();
    let opts = OwnOpts::attn(16_000_000, false);
    let mut rec = Recipe {
        kept: tl::kept::named("paged16").unwrap(),
        ..Default::default()
    };
    rec.dtype.push(Dtype::parse("@residual=bf16").unwrap());
    rec.dtype.push(Dtype::parse("@kept=nvfp4").unwrap());
    rec.settle();
    let plat = Platform::preset("cuda", "sm_121").unwrap();
    let su = [(Seqs, 2), (Rows, 64), (Context, 16), (Picks, 1)];
    let ss = [su[0], su[1], (HALF_ROWS, 32), su[2], su[3]];
    for rks in [2usize, 4] {
        let p = Parts::even(rks);
        let sh = shard_with(&base, &p, &|_, _, _, _| true, MoeShard::Tp, MG);
        let f8 = sh.unwrap().graph.wired(DType::Fp8);
        let ow = own_rows_opts(&f8, opts).unwrap();
        let sp = own_rows_opts(&split_batch(&f8, 0).unwrap(), opts).unwrap();
        let d = Device::guess(&Settings::default()).on(plat.clone());
        let dc = d.with(&rec).zoned(Cluster::mesh(rks, tl::ZoneKind::Gpu));
        let dc = dc.ranked((0..rks as u32).collect()).as_rank(0);
        let pu = tl::lower_upto(&ow, 0, Wants::NONE, &su, &[], &dc).unwrap();
        let ps = tl::lower_upto(&sp, 0, Wants::NONE, &ss, &[], &dc).unwrap();
        assert!(ps.steps.iter().filter(|s| s.lane == 1).count() >= 4);
        let it = ps.steps.iter();
        let kv: Vec<_> = it.filter(|s| s.rule.contains("pool")).collect();
        assert!(kv.len() == 2 && kv[0].covers[0] < kv[1].covers[0]);
        for r in ["cuda_mhc", "cuda_ds41_engram"] {
            let n = |x: &tl::Plan| x.steps.iter().filter(|s| s.rule == r).count();
            assert_eq!(n(&ps), 2 * n(&pu));
        }
    }
}

/// Small windowed DS4.1 graph with its weights.
fn ds41_window() -> (Graph, Vec<tessera_interp::Tensor>) {
    use tessera_graph::PathSeg;
    use tessera_interp::Tensor;
    use tessera_models::ds41::{Config, Moe, rope_tables, stepper};
    use tessera_testkit::{Noise, weights};

    let mut c = Config::ds41_small();
    (c.stack.max_seqs, c.stack.max_context, c.sliding_window) = (2, 32, 4);
    let (g, tables) = (stepper::<Moe>(&c), rope_tables(&c));
    let names = "plain_cos plain_sin yarn_cos yarn_sin yarn_cos_r2 yarn_sin_r2";
    let mut ws = weights(&g, &mut Noise(7));
    for (w, t) in g.weights.iter().zip(&mut ws) {
        let nm = PathSeg::dotted(&w.path);
        if let Some(i) = names.split(' ').position(|n| n == nm) {
            *t = Tensor::f32(t.shape.clone(), tables[i / 2][i % 2].clone());
        } else if nm.ends_with(".scale") {
            *t = Tensor::f32(t.shape.clone(), vec![0.1; t.len()]);
        }
    }
    (g, ws)
}

/// Verifies a two-rank split prefill matches one rank on DS4.1.
pub fn ranks_split_parity() {
    use tessera_engine::comm::Sockets;
    use tessera_engine::testing::{host_settings, loopback_links, open_engine, row, two_place};
    use tessera_engine::{Engine, Recipe, Weight};
    use tessera_engine_forward::probe::{Launch, Picked};

    let open = |lk: Option<[Sockets; 2]>| {
        let (g, ws) = ds41_window();
        let (mut r, s) = (Recipe::default(), host_settings());
        let Some([sm, ct]) = lk else {
            return open_engine(&g, &ws, 32, &r, &s);
        };
        r.shape.parse("ranks:own_rows=4").unwrap();
        r.shape.parse("ranks:split_rows=8").unwrap();
        let mut e =
            Engine::open_ranked(g, 32, (&r, &s), two_place(true), sm, Box::new(ct)).unwrap();
        let st: Vec<_> = ws.into_iter().map(Weight::Floats).collect();
        e.load(&st).unwrap();
        e
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let f = std::thread::spawn(move || open(Some([s1, c1])).follow().unwrap());
    let (mut lead, mut alone) = (open(Some([s0, c0])), open(None));
    // Test SplitOwned+zigzag+SWA, padded carryover, odd PoolKv, decode.
    for (a, b, k, d) in [(0, 16, 5, 3), (16, 26, 7, 1), (26, 29, 3, 5)] {
        let ch: Vec<_> = (a..b).map(|p| row(0, (p * k + d) % 32, p)).collect();
        let gl = lead.last_logits(&ch).unwrap().0;
        let wl = alone.last_logits(&ch).unwrap().0;
        let sq = gl.iter().zip(&wl).map(|(x, y)| (x - y).powi(2));
        assert!(sq.sum::<f32>().sqrt() / wl.iter().map(|x| x * x).sum::<f32>().sqrt() < 1e-4);
    }
    let last = [row(0, 7, 29)];
    assert_eq!(lead.last(&last).unwrap(), alone.last(&last).unwrap());
    let pr = lead.probe();
    let lo = pr.explain(&Recipe::default(), Launch::Prefill(16)).unwrap();
    assert_eq!(lo.picked, Picked::SplitOwned);
    lead.dismiss().unwrap();
    f.join().unwrap();
}
