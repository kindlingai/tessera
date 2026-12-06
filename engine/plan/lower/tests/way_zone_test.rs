//! Per-way zone fitness checks for mixed CPU/GPU rules.

use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row, Stage,
    TensorType, Weight,
};
use tessera_lower::form::named;
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::rule::ProposeFn;
use tessera_lower::{
    ByBackend, Cluster, Device, Draft, Error, Kernel, KernelRef, Launch, Limits, Link, Load,
    Loaded, Needs, Pins, Plan, Platform, Rule, Slot, Source, Step, T, Term, Tree, Uncovered,
    Unsupported, Wants, Zone, ZoneKind, lower,
};
use tessera_sim::Tag;

#[derive(Clone, Copy, Debug)]
struct FixedGpu(bool);

impl Kernel for FixedGpu {
    fn name(&self) -> &'static str {
        if self.0 {
            "heavy_gpu_only"
        } else {
            "fixed_gpu_only"
        }
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: self.name(),
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn needs(&self) -> Needs {
        Needs::text()
    }
    fn guess(&self) -> f64 {
        if self.0 { 0.0 } else { 1e-9 }
    }
    fn load(&self, len: usize) -> Option<Load> {
        self.0.then(|| Load {
            threads: len,
            group: 256,
            trips: 1.0,
            reads: vec![512e6],
            written: (len * 4) as f64,
            ..Load::default()
        })
    }
}

fn propose_mixed(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    matches!(n.term, Term::Stage(Stage::Softmax)).then(|| {
        let (len, x) = (tree.elements(at), n.args[0]);
        vec![
            Draft::new(Map::plain(vec![MapStage::Scale(1.0)]), [x], len).choice(0),
            Draft::new(FixedGpu(false), [x], len).choice(1),
        ]
    })
}

fn propose_heavy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    matches!(n.term, Term::Stage(Stage::Softmax))
        .then(|| vec![Draft::new(FixedGpu(true), [n.args[0]], tree.elements(at))])
}

fn stage_chain(dims: Vec<Dim>, stages: &[Stage]) -> Graph {
    let mut g = Graph::new(dims);
    let ty = TensorType::new(vec![Rows.into(), 16u64.into()], DType::F32);
    let mk = |op, args, ty| Node {
        op,
        args,
        ty,
        numerics: None,
    };
    g.nodes
        .push(mk(Op::Input { entry: 0, port: 0 }, vec![], ty.clone()));
    for (i, s) in stages.iter().enumerate() {
        g.nodes.push(mk(
            Op::Row(Row(vec![s.clone()])),
            vec![NodeId(i as u32)],
            ty.clone(),
        ));
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: NodeId(stages.len() as u32),
        }],
    });
    g
}

fn propose_fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    let mid = matches!(n.term, Term::Stage(Stage::UnitSum)).then_some(n.args[0])?;
    let m = tree.node(mid);
    matches!(m.term, Term::Stage(Stage::Center)).then(|| {
        vec![Draft::new(
            Map::plain(vec![MapStage::Scale(1.0)]),
            [m.args[0]],
            tree.elements(at),
        )]
    })
}

fn gb10_platform() -> Platform {
    let mut p = Platform::assumed(Limits::assumed());
    (p.backend, p.name) = ("cuda".into(), "NVIDIA GB10".into());
    p
}

#[test]
fn cpu_keeps_made() {
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], &[Stage::Softmax]);
    let dev = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(mk_rule("mixed_ways", propose_mixed));
    for d in [dev.clone(), dev.favoring("mixed_ways")] {
        let p = lower(&g, 0, &[(Rows, 4)], &d).unwrap();
        assert_eq!((p.steps.len(), p.steps[0].kernel.name()), (1, "map"));
    }
}

fn mk_rule(name: &'static str, f: ProposeFn) -> &'static Rule {
    Rule::made(name, "way_zone_test", f)
}

fn check_zone0(g: &Graph, dev: &Device) {
    let plan = lower(g, 0, &[(Seqs, 30), (Rows, 240)], dev).unwrap();
    assert!(!plan.zoned() && plan.zones.iter().all(|&z| z == 0));
}

#[test]
fn gpu_zones_match() {
    let dims = vec![Dim::bounded(Seqs, 30), Dim::bounded(Rows, 240)];
    let g = stage_chain(dims, &[Stage::Softmax]);
    let dev = Device::default()
        .on(gb10_platform())
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .adding(mk_rule("heavy_gpu", propose_heavy));
    let s = |z| dev.seconds_in(z, &FixedGpu(true), 240 * 16, false);
    assert_eq!(s(0), s(1), "peer GPU zones match zone 0");
    check_zone0(&g, &dev);
}

#[test]
fn ranked_plans_one_zone() {
    let dims = vec![Dim::bounded(Seqs, 30), Dim::bounded(Rows, 240)];
    let g = stage_chain(dims, &[Stage::Softmax]);
    let dev_on = |z, r| {
        Device::default()
            .on(gb10_platform())
            .zoned(z)
            .ranked(vec![0, 1])
            .adding(r)
    };
    check_zone0(
        &g,
        &dev_on(
            Cluster::mesh(2, ZoneKind::Gpu),
            mk_rule("heavy_gpu", propose_heavy),
        ),
    );
    // Zero-latency host links still stay on zone 0.
    let mut mixed = Cluster::one("gpu");
    let host = mixed.add(Zone {
        name: "host".into(),
        kind: ZoneKind::Cpu,
        parent: None,
    });
    for (from, to) in [(0, host), (host, 0)] {
        mixed.links.push(Link {
            from,
            to,
            latency: 0.0,
            rate: 1e12,
            tag: Tag::Assumed,
        });
    }
    check_zone0(&g, &dev_on(mixed, mk_rule("mixed_ways", propose_mixed)));
}

#[test]
fn deep_chain_stack() {
    let depth = 1500;
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], &vec![Stage::Softmax; depth]);
    let cpu = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(mk_rule("mixed_ways", propose_mixed));
    let handle = std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || lower(&g, 0, &[(Rows, 4)], &cpu).unwrap())
        .unwrap();
    assert_eq!(
        handle.join().expect("deep chain overflow").steps.len(),
        depth
    );
}

fn uncovered(stages: &[Stage], device: &Device) -> Box<Uncovered> {
    let g = stage_chain(vec![Dim::bounded(Rows, 8)], stages);
    match lower(&g, 0, &[(Rows, 4)], device) {
        Err(Error::Unsupported(Unsupported::Uncovered(u))) => u,
        other => panic!("expected Uncovered, got {other:?}"),
    }
}

#[test]
fn uncovered_skips_covered() {
    let stages = [Stage::Center, Stage::UnitSum, Stage::Softmax];
    let cpu = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(mk_rule("fused_center", propose_fused));
    assert_eq!(uncovered(&stages, &cpu).term, Term::Stage(Stage::Softmax));
}

/// Names the refused node under an absorbed one.
#[test]
fn uncovered_names_refusal() {
    let stages = [Stage::Softmax, Stage::Center, Stage::UnitSum];
    let mut plat = gb10_platform();
    plat.limits.compiler = false;
    let gpu = Device::default()
        .on(plat)
        .zoned(Cluster::one("gpu"))
        .adding(mk_rule("heavy_gpu", propose_heavy))
        .adding(mk_rule("fused_center", propose_fused));
    let u = uncovered(&stages, &gpu);
    assert_eq!(u.term, Term::Stage(Stage::Softmax));
    assert_eq!(u.under, Some(Term::Stage(Stage::UnitSum)));
    assert_eq!(u.refused.len(), 1);
    assert_eq!(
        (u.refused[0].rule, &*u.refused[0].reason),
        ("heavy_gpu", "requires kernel compiler")
    );
}

#[test]
fn turned_weight_rank() {
    let rot = named("trellis_k4_rot").expect("trellis_k4_rot registered");
    let dev = Device::default().pinned(Pins::all(rot));
    let parts = dev.division();
    for dims in [&[][..], &[128][..], &[2, 128, 128][..]] {
        let g = weight_only(dims, Vec::new());
        let err = Tree::upto(&g, 0, Wants::ALL, &[], &[], &dev.pins, dev.kept, &parts, 0)
            .err()
            .expect("non-2D rotated weight should fail");
        let ok = matches!(
            err,
            Error::Unsupported(Unsupported::TurnedRank { node: 0, form: "trellis_k4_rot", rank })
                if rank == dims.len()
        );
        assert!(ok, "unexpected error for {dims:?}: {err:?}");
    }
}

tessera_knobs::knob_table! {
    kernel "trace_k" as TraceTune;
    def_k = 16, knob 1..=64;
    dyn_k, knob 1..=64, dynamic;
    raw_k, knob 1..=64, unset;
    def_k = 20, rows 1..=3;
    def_k = 24, chip "sm_100";
}

fn propose_trace_win(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    matches!(n.term, Term::Stage(Stage::Softmax)).then(|| {
        let target = tessera_lower::module::Target {
            rows: tree.size(Rows).unwrap_or(0),
            chip: &tree.chip,
        };
        let (tune, at_t) = (
            TraceTune::of(&tree.knobs),
            TraceTune::at(&tree.knobs, target),
        );
        assert_eq!(tune.def_k(), at_t.def_k());
        let _ = (tune.dyn_k(|| 12), at_t.dyn_k(|| 12), tune.raw_k());
        vec![Draft::new(
            Map::plain(vec![MapStage::Scale(1.0)]),
            [n.args[0]],
            tree.elements(at),
        )]
    })
}

fn propose_trace_lose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if matches!(tree.node(at).term, Term::Stage(Stage::Softmax)) {
        let _ = TraceTune::of(&tree.knobs).def_k();
    }
    None
}

#[test]
fn knob_explain_trace() {
    use tessera_lower::{explain, find_knob, knob_faults};

    assert_eq!(find_knob("trace_k", "def_k").unwrap().default, Some(16));
    assert_eq!(find_knob("trace_k", "dyn_k").unwrap().default, None);
    assert!(knob_faults().is_empty());

    let g = stage_chain(vec![Dim::bounded(Rows, 16)], &[Stage::Softmax]);
    let mut dev = Device::default()
        .zoned(Cluster::cpu("cpu"))
        .adding(mk_rule("trace_win", propose_trace_win))
        .adding(mk_rule("trace_lose", propose_trace_lose))
        .favoring("trace_win");
    let rep = explain(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let got: Vec<_> = rep
        .knobs
        .iter()
        .map(|r| (r.rule, &*r.name, r.value, r.default, r.from, r.chosen))
        .collect();
    assert_eq!(
        got,
        [
            ("trace_lose", "def_k", Some(16), Some(16), "default", false),
            ("trace_win", "def_k", Some(16), Some(16), "default", true),
            ("trace_win", "dyn_k", Some(12), None, "dynamic", true),
            ("trace_win", "raw_k", None, None, "unset", true),
        ]
    );
    dev.knobs.parse("trace_k:def_k=32,rows=4..12").unwrap();
    dev.knobs.parse("trace_k:dyn_k=24").unwrap();
    let has = |rep: &tessera_lower::Report, k, v, from| {
        rep.knobs
            .iter()
            .any(|r| r.rule == "trace_win" && r.name == k && r.value == Some(v) && r.from == from)
    };
    let hit = explain(&g, 0, &[(Rows, 8)], &dev).unwrap();
    assert!(has(&hit, "def_k", 32, "recipe") && has(&hit, "dyn_k", 24, "recipe"));
    let miss = explain(&g, 0, &[(Rows, 2)], &dev).unwrap();
    assert!(has(&miss, "def_k", 20, "entry"));
    let mut plat = Platform::host(Limits::host(32));
    plat.arch = "sm_100".into();
    let chip_hit = explain(&g, 0, &[(Rows, 2)], &dev.clone().on(plat)).unwrap();
    assert!(has(&chip_hit, "def_k", 24, "entry"));
    assert!(lower(&g, 0, &[(Rows, 8)], &dev).is_ok());
}

/// A graph whose step returns one weight of shape `dims`.
fn weight_only(dims: &[u64], path: Vec<tessera_graph::PathSeg>) -> Graph {
    let s: Vec<_> = dims.iter().copied().map(Into::into).collect();
    let ty = TensorType::new(s, DType::F32);
    let mut g = Graph::new(Vec::new());
    g.weights.push(Weight {
        path,
        ty: ty.clone(),
    });
    g.nodes.push(Node {
        op: Op::Weight(0),
        args: Vec::new(),
        ty,
        numerics: None,
    });
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: Vec::new(),
        outputs: vec![Output {
            role: Role::Logits,
            node: NodeId(0),
        }],
    });
    g
}

/// Streaming follows a mixed weight's exact span, not its bound.
#[test]
fn mixed_span_streams() {
    let g = weight_only(
        &[32, 1024, 2048],
        vec![tessera_graph::PathSeg::Field("w".into())],
    );
    let mut pins = Pins::default().pin("w", named("trellis_mix_pmcgx").expect("mixed form"));
    pins.mixed.insert("w".into(), vec![2; 32]);
    let dev = Device::guess(&tessera_lower::Settings::default())
        .on(gb10_platform())
        .pinned(pins);
    let parts = dev.division();
    let tree = Tree::upto(&g, 0, Wants::ALL, &[], &[], &dev.pins, dev.kept, &parts, 0).unwrap();
    let (exact, bound) = (tree.weight_bytes(&dev.pins), tree.bytes(T(0)));
    assert!(!dev.streams(exact) && dev.streams(bound), "{exact} {bound}");
}

/// Weight reads report a mixed weight's exact span.
#[test]
fn weight_reads_exact() {
    let (slot, write) = (Slot::floats(1, 256), Slot::floats(2, 4));
    let step = Step {
        kernel: KernelRef::new(FixedGpu(false)),
        rule: "reads",
        site: None,
        reads: vec![slot],
        write,
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    };
    let mut plan = Plan::default();
    plan.weights.push(Loaded {
        weight: 0,
        slot,
        share: None,
        part: None,
        bytes: Some(100),
    });
    assert_eq!(plan.weight_reads(&step), [100]);
}
