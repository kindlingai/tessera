//! ROCm lowering and live parity for `rocm_dspark_markov`.

use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load};
use tessera_lower::{Compute, Device, Pins, Plan, Source, knob_faults, lower, module::*};
use tessera_rocm_dflash::{MARKOV_ENTRIES as ALL, MARKOV_RULE as RULE};
use tessera_rules as _;
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Tensor, Vector};

const SP: &str = "rocm_dspark_markov:single_max=4096;rocm_dspark_markov:peaks_parts=16";
const NO_TC: &str = "rocm_dspark_markov:step_tc=0";

fn pt(xs: &[u64], dt: DType) -> Port {
    let ds: Vec<_> = xs.iter().map(|&v| DimExpr::from(v)).collect();
    let (role, ty) = (Role::Tokens, TensorType::new(ds, dt));
    Port { role, ty }
}
fn rs(t: &Tensor, xs: &[u64]) -> Tensor {
    t.reshape(xs.iter().map(|&v| DimExpr::from(v)).collect::<Vec<_>>())
}
fn cfg_dev(mut d: Device, act: &'static dyn Load, spec: &str) -> Device {
    for s in spec.split(';').filter(|s| !s.is_empty()) {
        d.knobs.parse(s).unwrap();
    }
    let pins = Pins::all(act).activations(act).outputs(F3);
    d.pinned(pins).with_compute(Compute::Bf16)
}
fn topk_g(rows: u64, width: u64) -> Graph {
    let m = Model::new(vec![Dim::fixed(Vocab, width)]);
    let [x] = m.entry(EntryKind::Forward, [pt(&[rows, width], DType::F32)]);
    m.finish([(Role::Tokens, &x.scale(1.0).top_k(1u64))])
}
fn step_g(p: u64, r: u64, w: u64, pair: bool) -> Graph {
    let (ef, f, u) = (EntryKind::Forward, DType::F32, DType::U32);
    let m = Model::new(vec![Dim::fixed(Vocab, w)]);
    let [emb, b3] = m.entry(ef, [pt(&[p, r], f), pt(&[p, 3, w], f)]);
    let w2 = Linear::of(m.weight(&[PathSeg::Field("w2".into())], pt(&[w, r], f).ty));
    let cur = rs(&b3.scale(1.0).slice(1, 1u64, 1u64), &[p, w]).add(&emb.scale(1.0).matmul(&w2));
    let li = cur.top_k(1u64);
    if !pair {
        return m.finish([(Role::Tokens, &li)]);
    }
    let lif = li.cast(f);
    let pm = lif.shift(-((w - 1) as f32)).max(0.0).min(1.0);
    let lv = cur.take(&li).add(&pm.scale(-1e30).scale(1e10));
    let pr = rs(&lv, &[p, 1, 1]).concat(&rs(&lif, &[p, 1, 1]));
    let sl = |c| rs(&pr.slice(2, c, 1u64), &[p, 1]);
    m.finish([(Role::Tokens, &sl(1u64).take(&sl(0u64).top_k(1u64)).cast(u))])
}
fn case_g(id: usize) -> Graph {
    let (p, b, r, h, v, nr) = (2u64, 4u64, 16u64, 32u64, 64u64, 6u64);
    let (ef, f, u) = (EntryKind::Forward, DType::F32, DType::U32);
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
    let wt = |k: &str, xs| m.weight(&[PathSeg::Field(k.into())], pt(xs, f).ty);
    let p1 = |t: &Tensor| t.permute(&[0, 2, 1]);
    let j1 = |a: &Tensor, c: &Tensor| p1(&p1(a).concat(&p1(c)));
    let out = match id {
        0 => {
            let [bt] = m.entry(ef, [pt(&[p * b], u)]);
            rs(&wt("w1", &[v, r]).gather(&bt), &[p, b, r]).slice(1, 0u64, 1u64)
        }
        1 => return topk_g(p, 8201),
        2 => {
            let x = m.entry(ef, [pt(&[p, 4200], f)])[0].scale(1.0);
            let li = x.top_k(1u64);
            let a = rs(&x.take(&li), &[p, 1, 1]);
            a.concat(&rs(&li.cast(f), &[p, 1, 1])).cast(u)
        }
        3 => {
            let [gv, gi] = m.entry(ef, [pt(&[p, 1, nr], f), pt(&[p, 1, nr], u)]);
            let g = j1(&gv, &gi.cast(f));
            let s1 = |c| rs(&g.slice(1, c, 1u64), &[p, nr]);
            let (av, ai) = (s1(0u64), s1(1u64));
            let pad = ai.slice(1, 0u64, 1u64).scale(0.0).shift(129_536.0);
            ai.concat(&pad).take(&av.top_k(1u64)).cast(u)
        }
        4 => {
            let [t0, t1, t2, t3] = m.entry(ef, [(); 4].map(|_| pt(&[p, 1], u)));
            let c = t0.cast(f).concat(&t1.cast(f)).concat(&t2.cast(f));
            rs(&c.concat(&t3.cast(f)), &[p * 4]).cast(u)
        }
        7 => return step_g(p, r, 512, true),
        _ => {
            let (feat, dim) = if id == 5 {
                let e = pt(&[p, 1, r], f);
                let [dr, e0, e1, e2] = m.entry(ef, [pt(&[p * 3, h], f), e.clone(), e.clone(), e]);
                let st = j1(&j1(&e0.scale(1.0), &e1.scale(1.0)), &e2.scale(1.0));
                (dr.concat(&rs(&st, &[p * 3, r])), h + r)
            } else {
                (m.entry(ef, [pt(&[p * 3, h], f)])[0].scale(1.0), h)
            };
            let (pr, bi) = (Linear::of(wt("pr", &[1, dim])), Vector::of(wt("bi", &[1])));
            feat.matmul(&pr).add_vector(&bi).act(Act::Sigmoid)
        }
    };
    let role = [Role::Tokens, Role::Logits][usize::from(matches!(id, 0 | 5 | 6))];
    m.finish([(role, &out)])
}
fn find(p: &Plan, n: &str) -> Option<(&'static str, &'static str)> {
    p.steps.iter().find_map(|s| match s.kernel.source() {
        Source::Fixed { text, entry, .. } if s.rule == RULE && s.kernel.name() == n => {
            Some((text[Backend::Rocm], entry))
        }
        _ => None,
    })
}

#[test]
fn rocm_dspark_markov_lowering() {
    let cu = include_str!("../src/dflash_markov.cu");
    assert!(faults().is_empty() && knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let gs: Vec<Graph> = (0..8).map(case_g).collect();
    let want: [&[usize]; 8] = [&[0], &[1], &[2], &[6], &[7], &[8], &[8], &[9, 5]];
    let plat = |b, a| Device::default().on(Platform::preset(b, a).unwrap());
    let rdev = |a, f, s| cfg_dev(plat("rocm", a), f, s);
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let has = |p: &Plan, n| find(p, n).is_some();
    let e9 = |p: &Plan| find(p, ALL[9]).unwrap();
    for arch in ["gfx1151", "gfx1201", "gfx942"] {
        for (bf, act) in [(true, BF), (false, F3)] {
            let (dev, split) = (rdev(arch, act, ""), rdev(arch, act, SP));
            for (i, g) in gs.iter().enumerate() {
                if bf || !matches!(i, 1 | 7) {
                    let plan = lo(g, &dev);
                    assert!(want[i].iter().all(|&ei| has(&plan, ALL[ei])));
                    if matches!(i, 1 | 2) {
                        let ps = lo(g, &split);
                        assert!(has(&ps, ALL[3]) && has(&ps, ALL[if i == 1 { 4 } else { 5 }]));
                    }
                }
            }
        }
        let d = rdev(arch, BF, "");
        let (p0, p1) = (lo(&topk_g(2, 8200), &d), lo(&topk_g(2, 151_936), &d));
        assert!(has(&p0, ALL[1]) && has(&p1, ALL[3]) && has(&p1, ALL[4]));
        assert!(has(&lo(&topk_g(32, 151_936), &d), ALL[1]));
        let (src, e0) = e9(&lo(&gs[7], &d));
        let tc = [ALL[9], "rocm_dspark_step_tc"][usize::from(arch != "gfx942")];
        assert!(e0 == tc && e9(&lo(&gs[7], &rdev(arch, BF, NO_TC))).1 == ALL[9]);
        assert!(arch != "gfx942" || src.contains("#define TESSERA_LANES 64"));
    }
    let d11 = |s| rdev("gfx1151", BF, s);
    for (np, rk) in [(1u64, 64u64), (4, 8), (10, 72)] {
        let p = lo(&step_g(np, rk, 600, false), &d11(""));
        let we = [ALL[9], "rocm_dspark_step_tc"][usize::from(np >= 2 && rk >= 16)];
        assert!(p.steps.iter().all(|s| s.kernel.name() != "strided") && e9(&p).1 == we);
    }
    let off = lo(&gs[5], &d11("rocm_dspark_markov:enabled=0"));
    let nf = lo(&gs[7], &d11("rocm_dspark_markov:step_fuse=0"));
    assert!(off.steps.iter().all(|s| s.rule != RULE) && !has(&nf, ALL[9]) && has(&nf, ALL[2]));
    for (b, a) in [("metal", "applegpu_g15s"), ("cuda", "sm_121")] {
        assert!(lo(&gs[5], &plat(b, a)).steps.iter().all(|s| s.rule != RULE));
    }
    #[cfg(feature = "rocm")]
    rocm_live_parity(&gs);
}

#[cfg(feature = "rocm")]
fn rocm_live_parity(gs: &[Graph]) {
    use tessera_interp::{Tensor as IT, run};
    let (mut rng, rk, h) = (tessera_testkit::Noise(27182), 16, 32);
    let mut f = |s: &[usize]| {
        let xs = (0..s.iter().product()).map(|_| rng.draw() * 0.3).collect();
        IT::f32(s.into(), xs)
    };
    let mk_x = |w: usize| {
        let mut x = vec![-2.0f32; 2 * w];
        (x[5], x[11]) = (3.5, 3.5);
        x[w..].fill(f32::NEG_INFINITY);
        IT::f32(vec![2, w], x)
    };
    let mut vp = vec![1.0, 3.0, 3.0, 2.0, -1.0, 0.5];
    let mut b3 = vec![-3.0f32; 6 * 512];
    vp.resize(12, f32::NEG_INFINITY);
    b3[512 + 73] = 8.0;
    b3[4 * 512..5 * 512].fill(f32::NEG_INFINITY);
    let ti = |a, c| IT::u32(vec![2, 1], vec![a, c]);
    let gi = IT::u32(vec![2, 1, 6], (10..22).collect());
    let bt = IT::u32(vec![8], vec![3, 7, 9, 1, 99, 2, 4, 5]);
    let tb = IT::f32(vec![2, 3, 512], b3);
    let e5 = vec![f(&[6, h]), f(&[2, 1, rk]), f(&[2, 1, rk]), f(&[2, 1, rk])];
    let data = [
        (vec![f(&[64, rk])], vec![bt]),
        (vec![], vec![mk_x(8201)]),
        (vec![], vec![mk_x(4200)]),
        (vec![], vec![IT::f32(vec![2, 1, 6], vp), gi]),
        (vec![], vec![ti(5, 12), ti(9, 44), ti(100, 7), ti(0, 63)]),
        (vec![f(&[1, h + rk]), f(&[1])], e5),
        (vec![f(&[1, h]), f(&[1])], vec![f(&[6, h])]),
        (vec![f(&[512, rk])], vec![f(&[2, rk]), tb]),
    ];
    let modes: [&[&str]; 3] = [&[""], &["", SP], &["", NO_TC]];
    let mut cfgs = tessera_run_device::testing::runs();
    cfgs.retain(|c| c.gpu() == Some(Backend::Rocm));
    for cfg in cfgs {
        let chk = |g: &Graph, a, s, ws: &[IT], xs: &[IT], tol: f32, w: Option<&IT>| {
            let d = cfg_dev(Device::guess(&cfg), a, s);
            let vs: Vec<_> = xs.iter().map(IT::view).collect();
            let go = |dev: &Device| {
                let mut rt = tessera_run::open(lower(g, 0, &[], dev).unwrap(), &cfg).unwrap();
                (0..ws.len()).for_each(|i| rt.load(i as u32, ws[i].view()).unwrap());
                rt.run(&vs).unwrap().pop().unwrap()
            };
            let off = ALL.iter().fold(d.clone(), |acc, &e| acc.without(e));
            let (g0, b0) = (go(&d), go(&off));
            if tol > 0.0 {
                let (x, y) = (g0.view().to_f32().unwrap(), b0.view().to_f32().unwrap());
                assert!(tessera_testkit::max_abs_diff(&x, &y) <= tol);
            } else {
                let (x, y) = (g0.indices().unwrap(), b0.indices().unwrap());
                assert!(x == y && w.is_none_or(|r| x == r.indices().unwrap()));
            }
        };
        for (bf, act) in [(true, BF), (false, F3)] {
            let tol = if bf { 2e-2 } else { 1e-4 };
            for (i, (ws, xs)) in data.iter().enumerate() {
                if bf || !matches!(i, 1 | 7) {
                    let w = &run(&gs[i], ws, 0, xs).unwrap()[0];
                    let t = [0.0, tol][usize::from(matches!(i, 0 | 5 | 6))];
                    for &s in modes[usize::from(matches!(i, 1 | 2)) + 2 * usize::from(i == 7)] {
                        chk(&gs[i], act, s, ws, xs, t, Some(w));
                    }
                }
            }
        }
        for (np, rk) in [(1usize, 64usize), (10, 72), (4, 8)] {
            let mut bv = vec![-2.0f32; np * 1800];
            (0..np).for_each(|i| bv[(i * 3 + 1) * 600 + (i * 37 + 19) % 600] = 6.0);
            let g = step_g(np as u64, rk as u64, 600, false);
            let xs = [f(&[np, rk]), IT::f32(vec![np, 3, 600], bv)];
            chk(&g, BF, "", &[f(&[600, rk])], &xs, 0.0, None);
        }
    }
}
