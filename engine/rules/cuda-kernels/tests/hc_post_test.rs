//! Selection and CUDA parity tests for `cuda_hc_post` kernels.

use tessera_cuda_kernels as _;
use tessera_gpukit::{
    backend::{Backend, picked},
    platform::Platform,
};
use tessera_graph::{
    Act, DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, Node, NodeId, Op, Output,
    PathSeg, Port, Role, Row, Shape, Stage, TensorType, View, Weight,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{
    Device, Limits, Pins, Settings, explain,
    form::{BF16_FORM, F32_FORM},
    lower,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

struct Gb {
    g: Graph,
    dt: DType,
}

impl Gb {
    fn new(dt: DType) -> Self {
        Self {
            g: Graph::new(vec![Dim::bounded(Rows, u64::MAX)]),
            dt,
        }
    }
    fn add(&mut self, op: Op, args: Vec<NodeId>, dims: Vec<DimExpr>, dt: DType) -> NodeId {
        let id = NodeId(self.g.nodes.len() as u32);
        self.g.nodes.push(Node {
            op,
            args,
            ty: TensorType::new(dims, dt),
            numerics: None,
        });
        id
    }
    fn inp(&mut self, port: u32, d: &[DimExpr]) -> NodeId {
        self.add(Op::Input { entry: 0, port }, vec![], d.to_vec(), self.dt)
    }
    fn row(&mut self, s: Stage, a: &[NodeId], d: &[DimExpr]) -> NodeId {
        self.add(Op::Row(Row(vec![s])), a.to_vec(), d.to_vec(), self.dt)
    }
    fn exp(&mut self, axis: u32, to: u64, a: NodeId, d: &[DimExpr]) -> NodeId {
        self.add(
            Op::View(View::Expand {
                axis,
                to: to.into(),
            }),
            vec![a],
            d.to_vec(),
            self.dt,
        )
    }
    fn rsh(&mut self, a: NodeId, d: &[DimExpr]) -> NodeId {
        self.add(
            Op::View(View::Reshape(Shape(d.to_vec()))),
            vec![a],
            d.to_vec(),
            self.dt,
        )
    }
}

#[derive(Clone, Copy)]
struct InjectCfg {
    n_inj: u64,
    w_dt: DType,
    s1: Option<f32>,
    s2: Option<f32>,
    export_mid: bool,
    extra_hn: bool,
}

impl Default for InjectCfg {
    fn default() -> Self {
        Self {
            n_inj: 4,
            w_dt: B,
            s1: Some(0.25),
            s2: Some(2.0),
            export_mid: false,
            extra_hn: false,
        }
    }
}

#[derive(Clone, Copy)]
struct HcSpec {
    hc: u64,
    hidden: u64,
    dt: DType,
    swap: (bool, bool),
    export_mul: bool,
    export_rms: bool,
    gated: bool,
    with_norm: bool,
    inject: Option<InjectCfg>,
}

impl Default for HcSpec {
    fn default() -> Self {
        Self {
            hc: 4,
            hidden: 2560,
            dt: F,
            swap: (false, false),
            export_mul: false,
            export_rms: false,
            gated: false,
            with_norm: false,
            inject: None,
        }
    }
}

fn hc_graph(s: HcSpec) -> Graph {
    let r = DimExpr::from(Rows);
    let mut b = Gb::new(s.dt);
    let hd = [r.clone(), s.hc.into(), s.hidden.into()];
    let yd = [r.clone(), s.hidden.into()];
    let id = [r.clone(), s.hc.into()];
    let mut ports = vec![hd.to_vec(), yd.to_vec(), id.to_vec()];
    let (hyper, y0, inj) = (b.inp(0, &hd), b.inp(1, &yd), b.inp(2, &id));
    let y = if s.gated {
        let gd = [r.clone(), 1u64.into()];
        let p = ports.len() as u32;
        ports.extend([yd.to_vec(), gd.to_vec()]);
        let (y2, gate) = (b.inp(p, &yd), b.inp(p + 1, &gd));
        let sig = b.row(Stage::Act(Act::Sigmoid), &[gate], &gd);
        let exp = b.exp(1, s.hidden, sig, &yd);
        let sc = b.row(Stage::Mul, &[y2, exp], &yd);
        b.row(Stage::Add, &[y0, sc], &yd)
    } else {
        y0
    };
    let y_r = b.rsh(y, &[r.clone(), 1u64.into(), s.hidden.into()]);
    let y_ex = b.exp(1, s.hc, y_r, &hd);
    let i_r = b.rsh(inj, &[r.clone(), s.hc.into(), 1u64.into()]);
    let i_ex = b.exp(2, s.hidden, i_r, &hd);
    let m_args = if s.swap.1 { [i_ex, y_ex] } else { [y_ex, i_ex] };
    let mul = b.row(Stage::Mul, &m_args, &hd);
    let a_args = if s.swap.0 { [mul, hyper] } else { [hyper, mul] };
    let post = b.row(Stage::Add, &a_args, &hd);

    let mut out_ids = Vec::new();
    if s.with_norm || s.inject.is_some() {
        let k_dim = s.hc * s.hidden;
        let flat = [r.clone(), k_dim.into()];
        let g_dim = [k_dim.into()];
        let p = ports.len() as u32;
        ports.push(g_dim.to_vec());
        let gain = b.inp(p, &g_dim);
        let rms = b.row(Stage::Rms { eps: 1e-6 }, &[post], &hd);
        let rf = b.rsh(rms, &flat);
        let sc = b.row(Stage::Mul, &[rf, gain], &flat);
        let hn = b.row(Stage::Add, &[rf, sc], &flat);
        if let Some(ic) = s.inject {
            let ex = ic.extra_hn.then(|| b.row(Stage::Scale(0.5), &[hn], &flat));
            let wd = vec![ic.n_inj.into(), k_dim.into()];
            b.g.weights.push(Weight {
                path: vec![PathSeg::Field("w_inj".into())],
                ty: TensorType::new(wd.clone(), ic.w_dt),
            });
            let wn = b.add(Op::Weight(0), vec![], wd, ic.w_dt);
            let od = [r, ic.n_inj.into()];
            let mat = b.add(Op::Matmul, vec![hn, wn], od.to_vec(), s.dt);
            let sc1 = ic.s1.map_or(mat, |v| b.row(Stage::Scale(v), &[mat], &od));
            let sig = b.row(Stage::Act(Act::Sigmoid), &[sc1], &od);
            let fin = ic.s2.map_or(sig, |v| b.row(Stage::Scale(v), &[sig], &od));
            out_ids.extend([fin, hn, post]);
            if ic.export_mid {
                out_ids.push(sc1);
            }
            if let Some(e) = ex {
                out_ids.push(e);
            }
        } else {
            out_ids.extend([hn, post]);
        }
        if s.export_rms {
            out_ids.push(rms);
        }
    } else {
        out_ids.push(post);
    }
    if s.export_mul {
        out_ids.push(mul);
    }
    let inputs = ports
        .into_iter()
        .map(|d| Port {
            role: Role::Tokens,
            ty: TensorType::new(d, s.dt),
        })
        .collect();
    let outputs = out_ids
        .into_iter()
        .map(|node| Output {
            role: Role::Logits,
            node,
        })
        .collect();
    b.g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    b.g
}

fn to_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::Bf16 {
        t.bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
            .collect()
    } else {
        t.floats().unwrap().to_vec()
    }
}

fn make_scaled(shape: Vec<usize>, dt: DType, scale: f32, rng: &mut Noise) -> Tensor {
    let vals: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * scale)
        .collect();
    if dt == DType::Bf16 {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            let bits = v.to_bits();
            let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
            bytes.extend_from_slice(&((rounded >> 16) as u16).to_le_bytes());
        }
        Tensor::from_bytes(shape, DType::Bf16, &bytes)
    } else {
        Tensor::f32(shape, vals)
    }
}

fn device_for(s: &Settings, plat: Platform, bf16: bool, w_bf16: bool) -> Device {
    let mut pins = Pins::default();
    if bf16 {
        pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
    }
    if w_bf16 {
        pins = pins.pin("w_inj", BF16_FORM);
    }
    Device::guess(s).pinned(pins).on(plat)
}

fn gb10() -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        })
    }
}

fn live_cuda() -> Option<(Settings, Platform)> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let s = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let g = hc_graph(HcSpec {
        hidden: 64,
        ..HcSpec::default()
    });
    let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(&s)).unwrap();
    let plat = open(plan, &s).ok()?.platform();
    Some((s, plat))
}

fn make_inputs(
    r: usize,
    hc: usize,
    h: usize,
    dt: DType,
    g: bool,
    n: bool,
    rng: &mut Noise,
) -> Vec<Tensor> {
    let mut v = vec![
        make_scaled(vec![r, hc, h], dt, 0.5, rng),
        make_scaled(vec![r, h], dt, 0.5, rng),
        make_scaled(vec![r, hc], dt, 0.5, rng),
    ];
    if g {
        v.push(make_scaled(vec![r, h], dt, 0.5, rng));
        v.push(make_scaled(vec![r, 1], dt, 0.5, rng));
    }
    if n {
        v.push(make_scaled(vec![hc * h], dt, 0.5, rng));
    }
    v
}

fn sp_post(
    hc: u64,
    hidden: u64,
    dt: DType,
    swap: (bool, bool),
    gated: bool,
    with_norm: bool,
) -> HcSpec {
    HcSpec {
        hc,
        hidden,
        dt,
        swap,
        gated,
        with_norm,
        ..HcSpec::default()
    }
}

#[test]
fn hc_post_select() {
    let src = tessera_lower::module::MODULES
        .iter()
        .find(|m| m.file == "hc_post.cu")
        .unwrap()
        .text();
    for p in [
        "cuda_hc_post",
        "cuda_hc_post_norm",
        "cuda_hc_post_norm_inject",
    ] {
        for s in ["f32", "bf16", "mixed", "gated_bf16", "gated_mixed"] {
            assert!(src.contains(&format!("{p}_{s}")), "missing {p}_{s}");
        }
    }
    let (plat, s) = (gb10(), Settings::default());
    let mut keys = Vec::new();
    let cases = [
        (1u64, 4u64, 2560u64, F, false, (false, false), false, false),
        (2048, 4, 2560, F, false, (true, true), false, false),
        (8, 4, 2560, B, true, (false, false), false, false),
        (8, 4, 2560, B, true, (false, false), true, false),
        (8, 4, 2560, F, false, (false, false), false, true),
        (8, 4, 2560, B, true, (false, false), true, true),
        (8, 3, 12, F, false, (false, false), false, false),
        (8, 4, 13, F, false, (false, false), false, true),
    ];
    for (rows, hc, hidden, dt, bf16, swap, gated, with_norm) in cases {
        let dev = device_for(&s, plat.clone(), bf16, false);
        let g = hc_graph(sp_post(hc, hidden, dt, swap, gated, with_norm));
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let want = if with_norm {
            "cuda_hc_post_norm"
        } else {
            "cuda_hc_post"
        };
        assert_eq!((plan.steps.len(), plan.steps[0].rule), (1, want));
        let reads = 3 + usize::from(with_norm) + 2 * usize::from(gated);
        assert_eq!(plan.steps[0].kernel.load(1).unwrap().reads.len(), reads);
        keys.push(plan.steps[0].kernel.load_key().unwrap());
        assert!(
            !explain(&g, 0, &[(Rows, rows)], &dev)
                .unwrap()
                .has_fallbacks()
        );
    }
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), 8);
    let dev = device_for(&s, plat, false, false);
    let shared = hc_graph(HcSpec {
        export_mul: true,
        ..HcSpec::default()
    });
    let sp = lower(&shared, 0, &[(Rows, 8)], &dev).unwrap();
    assert!(!sp.steps.iter().any(|x| x.rule == "cuda_hc_post"));

    // Reject u32 truncation and CUDA grid-bound overflows.
    const U32_O: u64 = (1u64 << 32) + 8;
    const ROW_O: u64 = (1u64 << 32) + 1;
    for (rows, hidden, with_norm, banned) in [
        (1u64, U32_O, false, "cuda_hc_post"),
        (1, U32_O, true, "cuda_hc_post_norm"),
        (1, U32_O, true, "cuda_hc_post"),
        (1, (u32::MAX as u64) - 16, true, "cuda_hc_post_norm"),
        (ROW_O, 8, false, "cuda_hc_post"),
        (ROW_O, 8, true, "cuda_hc_post_norm"),
        (ROW_O, 8, true, "cuda_hc_post"),
        ((1u64 << 29) + 1, 8, true, "cuda_hc_post_norm"),
        (1u64 << 31, 2048, false, "cuda_hc_post"),
    ] {
        let g = hc_graph(HcSpec {
            hidden,
            with_norm,
            ..HcSpec::default()
        });
        let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert!(!p.steps.iter().any(|st| st.rule == banned));
    }
}

#[test]
fn hc_post_parity() {
    let Some((s, plat)) = live_cuda() else { return };
    let mut rng = Noise(4242);
    let cases: &[(usize, usize, usize, DType, bool, bool, bool)] = &[
        (1, 4, 2560, F, false, false, false),
        (8, 4, 2560, B, true, false, false),
        (8, 4, 2560, B, false, false, false),
        (8, 4, 2560, F, true, true, false),
        (8, 4, 2560, B, true, true, false),
        (8, 3, 12, F, false, false, false),
        (8, 4, 13, F, false, true, false),
        (4, 4, 2560, F, false, false, true),
        (8, 4, 2560, B, true, false, true),
        (8, 4, 2560, B, true, true, true),
        (4, 4, 2560, F, true, true, true),
        (4, 4, 3072, B, true, true, true),
        (8, 4, 13, F, false, true, true),
    ];
    for &(rows, hc, hidden, dt, bf16, gated, with_norm) in cases {
        let sp = sp_post(
            hc as u64,
            hidden as u64,
            dt,
            (false, false),
            gated,
            with_norm,
        );
        let g = hc_graph(sp);
        let gp = hc_graph(HcSpec {
            export_mul: true,
            export_rms: with_norm,
            ..sp
        });
        let gr = hc_graph(HcSpec { dt: F, ..sp });
        let dev = device_for(&s, plat.clone(), bf16, false);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let want_r = if with_norm {
            "cuda_hc_post_norm"
        } else {
            "cuda_hc_post"
        };
        assert_eq!((plan.steps.len(), plan.steps[0].rule), (1, want_r));
        let pp = lower(&gp, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(
            !pp.steps
                .iter()
                .any(|x| x.rule == "cuda_hc_post" || x.rule == "cuda_hc_post_norm")
        );
        let ins = make_inputs(rows, hc, hidden, dt, gated, with_norm, &mut rng);
        let want = run(&gr, &[], 0, &to_ref(&ins)).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = open(plan, &s).unwrap().run(&views).unwrap();
        let got_p = open(pp, &s).unwrap().run(&views).unwrap();
        let (tf, tp, mc) = if dt == B || bf16 {
            (3e-2, 5e-2, 0.9999)
        } else {
            (1e-4, 1e-4, 0.999999)
        };
        for ((go, po), wo) in got.iter().zip(got_p.iter()).zip(want.iter()) {
            let (gv, pv, wv) = (to_f32(go), to_f32(po), wo.floats().unwrap());
            assert!(max_abs_diff(&gv, wv) <= tf && cosine_f32(&gv, wv) >= mc);
            assert!(max_abs_diff(&gv, &pv) <= tp && cosine_f32(&gv, &pv) >= mc);
        }
    }
}

const B: DType = DType::Bf16;
const F: DType = DType::F32;
const PNI: &str = "cuda_hc_post_norm_inject";

fn with_ic(ic: InjectCfg) -> HcSpec {
    sp_inj(4, 2560, B, false, ic)
}

fn sp_inj(hc: u64, hidden: u64, dt: DType, gated: bool, ic: InjectCfg) -> HcSpec {
    HcSpec {
        hc,
        hidden,
        dt,
        gated,
        with_norm: true,
        inject: Some(ic),
        ..HcSpec::default()
    }
}

fn run_inj(g: &Graph, r: u64, d: &Device, s: &Settings, w: &Tensor, ins: &[Tensor]) -> Vec<Tensor> {
    let plan = lower(g, 0, &[(Rows, r)], d).unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let mut run_p = open(plan, s).unwrap();
    run_p.load(0, w.view()).unwrap();
    run_p.run(&views).unwrap()
}

fn to_ref(ins: &[Tensor]) -> Vec<Tensor> {
    ins.iter()
        .map(|t| Tensor::f32(t.shape.to_vec(), to_f32(t)))
        .collect()
}

type InjCase = (
    usize,
    usize,
    usize,
    usize,
    DType,
    bool,
    bool,
    Option<f32>,
    Option<f32>,
);

const INJ_CASES: &[InjCase] = &[
    (33, 4, 2560, 4, B, true, false, Some(0.25), Some(2.0)),
    (33, 4, 2560, 4, B, true, true, Some(0.25), Some(2.0)),
    (37, 4, 2560, 4, F, false, false, Some(0.25), Some(2.0)),
    (40, 4, 2560, 4, F, true, true, Some(0.25), Some(2.0)),
    (36, 4, 3072, 4, B, true, true, Some(0.25), Some(2.0)),
    (41, 4, 13, 3, F, false, true, Some(0.5), Some(1.5)),
    (35, 2, 64, 16, B, true, false, None, None),
    (38, 4, 2560, 7, B, true, true, Some(0.25), Some(2.0)),
    (64, 4, 2560, 8, B, true, true, Some(0.25), Some(2.0)),
];

#[test]
fn hc_inject_select() {
    let (plat, s) = (gb10(), Settings::default());
    let mut keys = Vec::new();
    for &(rows, hc, hidden, n_inj, dt, bf16, gated, s1, s2) in INJ_CASES {
        let dev = device_for(&s, plat.clone(), bf16, true);
        let ic = InjectCfg {
            n_inj: n_inj as u64,
            s1,
            s2,
            ..InjectCfg::default()
        };
        let g = hc_graph(sp_inj(hc as u64, hidden as u64, dt, gated, ic));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!((plan.steps.len(), plan.steps[0].rule), (1, PNI));
        if n_inj > 4 {
            assert!(plan.steps[0].kernel.entry().ends_with("_mixed"));
        }
        let reads = plan.steps[0].kernel.load(1).unwrap().reads.len();
        assert_eq!(reads, 5 + 2 * usize::from(gated));
        keys.push(plan.steps[0].kernel.load_key().unwrap());
    }
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), INJ_CASES.len());

    // Reject below min rows, bad shapes, bad dtypes, or escapes.
    let dev_bf = device_for(&s, plat.clone(), true, true);
    let dev_fw = Device::guess(&s)
        .pinned(Pins::default().pin("w_inj", F32_FORM))
        .on(plat);
    let ic = InjectCfg::default();
    let sp = with_ic(ic);
    let (mut sp_rms, mut sp_big) = (sp, sp);
    (sp_rms.export_rms, sp_big.hidden) = (true, (1u64 << 30) + 8);
    let (mut ic_nan, mut ic_inf, mut ic_mid, mut ic_ex) = (ic, ic, ic, ic);
    (ic_nan.s1, ic_inf.s2) = (Some(f32::NAN), Some(f32::INFINITY));
    (ic_mid.export_mid, ic_ex.extra_hn) = (true, true);
    let rejects = [
        (1u64, sp, &dev_bf),
        (32, sp, &dev_bf),
        (64, with_ic(InjectCfg { n_inj: 17, ..ic }), &dev_bf),
        (64, with_ic(InjectCfg { w_dt: F, ..ic }), &dev_fw),
        (64, with_ic(ic_nan), &dev_bf),
        (64, with_ic(ic_inf), &dev_bf),
        (64, with_ic(ic_mid), &dev_bf),
        (64, with_ic(ic_ex), &dev_bf),
        (64, sp_rms, &dev_bf),
        (1u64 << 31, HcSpec { hidden: 64, ..sp }, &dev_bf),
        (64, sp_big, &dev_bf),
    ];
    for (rows, spec, dev) in rejects {
        let p = lower(&hc_graph(spec), 0, &[(Rows, rows)], dev).unwrap();
        assert!(!p.steps.iter().any(|st| st.rule == PNI));
    }
}

#[test]
fn hc_inject_parity() {
    let Some((s, plat)) = live_cuda() else { return };
    let mut rng = Noise(9090);
    for &(rows, hc, hidden, n_inj, dt, bf16, gated, s1, s2) in INJ_CASES {
        let ic = InjectCfg {
            n_inj: n_inj as u64,
            s1,
            s2,
            ..InjectCfg::default()
        };
        let g = hc_graph(sp_inj(hc as u64, hidden as u64, dt, gated, ic));
        let ic_f = InjectCfg { w_dt: F, ..ic };
        let gr = hc_graph(sp_inj(hc as u64, hidden as u64, F, gated, ic_f));
        let dev = device_for(&s, plat.clone(), bf16, true);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!((plan.steps.len(), plan.steps[0].rule), (1, PNI));
        if n_inj > 4 {
            assert!(plan.steps[0].kernel.entry().ends_with("_mixed"));
        }
        let k_dim = hc * hidden;
        let sc = (k_dim as f32).sqrt().recip();
        let w = make_scaled(vec![n_inj, k_dim], B, sc, &mut rng);
        let ins = make_inputs(rows, hc, hidden, dt, gated, true, &mut rng);
        let wf = Tensor::f32(vec![n_inj, k_dim], to_f32(&w));
        let want = run(&gr, &[wf], 0, &to_ref(&ins)).unwrap();
        let got = run_inj(&g, rows as u64, &dev, &s, &w, &ins);
        let got_p = run_inj(&g, rows as u64, &dev.without(PNI), &s, &w, &ins);
        let (tf, tp, mc) = if dt == B || bf16 {
            (4e-2, 4e-2, 0.9999)
        } else {
            (2e-4, 2e-4, 0.999999)
        };
        for (i, ((go, po), wo)) in got.iter().zip(got_p.iter()).zip(want.iter()).enumerate() {
            let (gv, pv, wv) = (to_f32(go), to_f32(po), wo.floats().unwrap());
            // Parent BF16 tensor-core GEMM rounds F32 `hn` to BF16.
            let (op, oc) = if i == 0 && dt == F && !bf16 {
                (5e-3, 0.99999)
            } else {
                (tp, mc)
            };
            assert!(gv.iter().all(|v| v.is_finite()));
            assert!(max_abs_diff(&gv, wv) <= tf && cosine_f32(&gv, wv) >= mc);
            assert!(max_abs_diff(&gv, &pv) <= op && cosine_f32(&gv, &pv) >= oc);
        }
    }
}

#[test]
fn hc_inject_bounds() {
    let Some((s, plat)) = live_cuda() else { return };
    let mut rng = Noise(1357);
    // Extreme 1e20f pre-scale stability for fast and wide paths.
    for hidden in [2560usize, 3072usize] {
        let (rows, hc, n_inj, k_dim) = (33usize, 4usize, 4usize, 4 * hidden);
        let ic = InjectCfg::default();
        let ic_f = InjectCfg { w_dt: F, ..ic };
        let g = hc_graph(sp_inj(4, hidden as u64, F, false, ic));
        let gr = hc_graph(sp_inj(4, hidden as u64, F, false, ic_f));
        let dev = device_for(&s, plat.clone(), false, true);
        assert_eq!(
            lower(&g, 0, &[(Rows, 33)], &dev).unwrap().steps[0].rule,
            PNI
        );
        let sc = (k_dim as f32).sqrt().recip();
        let w = make_scaled(vec![n_inj, k_dim], B, sc, &mut rng);
        let base = vec![
            make_scaled(vec![rows, hc, hidden], F, 1.0, &mut rng),
            make_scaled(vec![rows, hidden], F, 1.0, &mut rng),
            make_scaled(vec![rows, hc], F, 0.5, &mut rng),
            make_scaled(vec![k_dim], F, 0.5, &mut rng),
        ];
        let up = |t: &Tensor| {
            let v = to_f32(t).into_iter().map(|x| x * 1e20).collect();
            Tensor::f32(t.shape.to_vec(), v)
        };
        let big = vec![up(&base[0]), up(&base[1]), base[2].clone(), base[3].clone()];
        let wf = Tensor::f32(vec![n_inj, k_dim], to_f32(&w));
        let want = run(&gr, &[wf], 0, &base).unwrap();
        let got = run_inj(&g, 33, &dev, &s, &w, &big);
        for (i, (go, wo)) in got.iter().zip(want.iter()).take(2).enumerate() {
            let (gv, wv) = (to_f32(go), wo.floats().unwrap());
            let tol = if i == 0 { 5e-4 } else { 5e-3 };
            assert!(gv.iter().all(|v| v.is_finite()) && max_abs_diff(&gv, wv) <= tol);
        }
    }
    // BF16 RNE tie-to-even, saturation, and pinned intermediate rounding.
    let (rows, hc, hidden, n_inj, k_dim) = (33usize, 2usize, 16usize, 2usize, 32usize);
    let ic = InjectCfg {
        n_inj: 2,
        s1: Some(0.5),
        ..InjectCfg::default()
    };
    let g = hc_graph(sp_inj(2, 16, F, false, ic));
    let dev = device_for(&s, plat, true, true);
    let w = make_scaled(vec![n_inj, k_dim], B, 0.25, &mut rng);
    let mut hv = vec![1.0f32; rows * hc * hidden];
    (hv[0], hv[1], hv[2]) = (1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, 3.4e38);
    let ins = vec![
        Tensor::f32(vec![rows, hc, hidden], hv),
        Tensor::f32(vec![rows, hidden], vec![0.0; rows * hidden]),
        Tensor::f32(vec![rows, hc], vec![0.0; rows * hc]),
        Tensor::f32(vec![k_dim], vec![0.0; k_dim]),
    ];
    let got = run_inj(&g, 33, &dev, &s, &w, &ins);
    let got_p = run_inj(&g, 33, &dev.without(PNI), &s, &w, &ins);
    let hyp = to_f32(&got[2]);
    assert_eq!((hyp[0], hyp[1]), (1.0, 1.015_625));
    assert!(hyp[2].is_infinite() && hyp[2].is_sign_positive());
    assert!(max_abs_diff(&to_f32(&got[0]), &to_f32(&got_p[0])) <= 2e-2);
}
