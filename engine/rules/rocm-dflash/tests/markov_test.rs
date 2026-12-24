//! ROCm lowering and live parity for `rocm_dspark_markov`.

use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load};
use tessera_lower::module::{bare_bounds, faults};
use tessera_lower::{Compute, Device, Pins, Plan, Source, knob_faults, lower};
use tessera_rocm_dflash::{MARKOV_ENTRIES as ALL, MARKOV_RULE as RULE};
use tessera_rules as _;
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Tensor, Vector};

fn de(xs: &[u64]) -> Vec<DimExpr> {
    xs.iter().map(|&v| v.into()).collect()
}
fn pt(xs: &[u64], dt: DType) -> Port {
    let (role, ty) = (Role::Tokens, TensorType::new(de(xs), dt));
    Port { role, ty }
}
fn wt(m: &Model, k: &str, xs: &[u64]) -> Tensor {
    m.weight(&[PathSeg::Field(k.into())], pt(xs, DType::F32).ty)
}
fn rs(t: &Tensor, xs: &[u64]) -> Tensor {
    t.reshape(de(xs))
}
fn j1(a: &Tensor, b: &Tensor) -> Tensor {
    let sw = |t: &Tensor| t.permute(&[0, 2, 1]);
    sw(&sw(a).concat(&sw(b)))
}
fn set_knobs(d: &mut Device, spec: &str) {
    for s in spec.split(';').filter(|s| !s.is_empty()) {
        d.knobs.parse(s).unwrap();
    }
}
fn rdev(arch: &str, act: &'static dyn Load, spec: &str) -> Device {
    let p = Platform::preset("rocm", arch).unwrap();
    let pins = Pins::all(act).activations(act).outputs(F3);
    let mut d = Device::default().on(p).pinned(pins);
    d = d.with_compute(Compute::Bf16);
    set_knobs(&mut d, spec);
    d
}
fn entry_of(plan: &Plan, name: &str) -> (&'static str, &'static str) {
    let hit = plan.steps.iter().find_map(|s| {
        let ok = s.kernel.name() == name;
        match (ok, s.kernel.source()) {
            (true, Source::Fixed { text, entry, .. }) => Some((text[Backend::Rocm], entry)),
            _ => None,
        }
    });
    hit.unwrap_or_else(|| panic!("missing step {name}"))
}

fn step_graph(p: u64, r: u64, w: u64, pair: bool) -> Graph {
    let (ef, f, u) = (EntryKind::Forward, DType::F32, DType::U32);
    let m = Model::new(vec![Dim::fixed(Vocab, w)]);
    let [emb, b3] = m.entry(ef, [pt(&[p, r], f), pt(&[p, 3, w], f)]);
    let w2 = Linear::of(wt(&m, "w2", &[w, r]));
    let b1 = rs(&b3.scale(1.0).slice(1, 1u64, 1u64), &[p, w]);
    let cur = b1.add(&emb.scale(1.0).matmul(&w2));
    let li = cur.top_k(1u64);
    if !pair {
        return m.finish([(Role::Tokens, &li)]);
    }
    let lif = li.cast(f);
    let pm = lif.shift(-((w - 1) as f32)).max(0.0).min(1.0);
    let lv = cur.take(&li).add(&pm.scale(-1e30).scale(1e10));
    let pr = rs(&lv, &[p, 1, 1]).concat(&rs(&lif, &[p, 1, 1]));
    let pv = rs(&pr.slice(2, 0u64, 1u64), &[p, 1]).top_k(1u64);
    let y = rs(&pr.slice(2, 1u64, 1u64), &[p, 1]).take(&pv).cast(u);
    m.finish([(Role::Tokens, &y)])
}

fn markov_graph(id: usize) -> Graph {
    let (p, b, r, h, v, nr) = (2u64, 4u64, 16u64, 32u64, 64u64, 6u64);
    let (ef, f, u) = (EntryKind::Forward, DType::F32, DType::U32);
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
    let out = match id {
        0 => {
            let [bt] = m.entry(ef, [pt(&[p * b], u)]);
            rs(&wt(&m, "w1", &[v, r]).gather(&bt), &[p, b, r]).slice(1, 0u64, 1u64)
        }
        1 => m.entry(ef, [pt(&[p, 8200], f)])[0].scale(1.0).top_k(1u64),
        2 => {
            let x = m.entry(ef, [pt(&[p, 4201], f)])[0].scale(1.0);
            let li = x.top_k(1u64);
            rs(&x.take(&li), &[p, 1, 1])
                .concat(&rs(&li.cast(f), &[p, 1, 1]))
                .cast(u)
        }
        3 => {
            let [gv, gi] = m.entry(ef, [pt(&[p, 1, nr], f), pt(&[p, 1, nr], u)]);
            let g = j1(&gv, &gi.cast(f));
            let av = rs(&g.slice(1, 0u64, 1u64), &[p, nr]);
            let ai = rs(&g.slice(1, 1u64, 1u64), &[p, nr]);
            let pad = ai.slice(1, 0u64, 1u64).scale(0.0).shift(129_536.0);
            ai.concat(&pad).take(&av.top_k(1u64)).cast(u)
        }
        4 => {
            let [t0, t1, t2, t3] = m.entry(ef, [(); 4].map(|_| pt(&[p, 1], u)));
            let c = t0.cast(f).concat(&t1.cast(f));
            rs(&c.concat(&t2.cast(f)).concat(&t3.cast(f)), &[p * 4]).cast(u)
        }
        5 | 6 => {
            let (feat, dim) = if id == 5 {
                let e = pt(&[p, 1, r], f);
                let [dr, e0, e1, e2] = m.entry(ef, [pt(&[p * 3, h], f), e.clone(), e.clone(), e]);
                let st = j1(&j1(&e0.scale(1.0), &e1.scale(1.0)), &e2.scale(1.0));
                (dr.concat(&rs(&st, &[p * 3, r])), h + r)
            } else {
                (m.entry(ef, [pt(&[p * 3, h], f)])[0].scale(1.0), h)
            };
            let (pr, bi) = (
                Linear::of(wt(&m, "pr", &[1, dim])),
                Vector::of(wt(&m, "bi", &[1])),
            );
            feat.matmul(&pr).add_vector(&bi).act(Act::Sigmoid)
        }
        _ => return step_graph(p, r, 512, true),
    };
    let role = [Role::Tokens, Role::Logits][usize::from(matches!(id, 0 | 5 | 6))];
    m.finish([(role, &out)])
}

#[test]
fn rocm_dspark_markov_lowering() {
    let cu = include_str!("../src/dflash_markov.cu");
    assert!(faults().is_empty() && knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let gs: Vec<Graph> = (0..8).map(markov_graph).collect();
    let want: [&[usize]; 8] = [&[0], &[1], &[2], &[6], &[7], &[8], &[8], &[9, 5]];
    let hi = "rocm_dspark_markov:single_max=16384";
    let sp = "rocm_dspark_markov:single_max=4096;rocm_dspark_markov:peaks_parts=16";
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let has = |p: &Plan, e: &str| {
        p.steps
            .iter()
            .any(|s| s.rule == RULE && s.kernel.name() == e)
    };
    for arch in ["gfx1151", "gfx1201", "gfx942"] {
        for (bf, act) in [(true, BF), (false, F3)] {
            let (dev, split) = (rdev(arch, act, hi), rdev(arch, act, sp));
            for (i, g) in gs.iter().enumerate() {
                if !bf && matches!(i, 1 | 7) {
                    continue;
                }
                let plan = lo(g, &dev);
                assert!(want[i].iter().all(|&ei| has(&plan, ALL[ei])), "{arch} {i}");
                if matches!(i, 1 | 2) {
                    let ps = lo(g, &split);
                    assert!(has(&ps, ALL[3]) && has(&ps, ALL[if i == 1 { 4 } else { 5 }]));
                }
            }
        }
    }
    let g7 = &gs[7];
    let no_tc = "rocm_dspark_markov:step_tc=0";
    for arch in ["gfx1151", "gfx1201"] {
        let tc = entry_of(&lo(g7, &rdev(arch, BF, "")), ALL[9]).1;
        let wv = entry_of(&lo(g7, &rdev(arch, BF, no_tc)), ALL[9]).1;
        assert_eq!((tc, wv), ("rocm_dspark_step_tc", ALL[9]));
    }
    let (s64, e64) = entry_of(&lo(g7, &rdev("gfx942", BF, "")), ALL[9]);
    assert!(e64 == ALL[9] && s64.contains("#define TESSERA_LANES 64"));
    for (np, rk) in [(1u64, 64u64), (4, 8), (10, 64)] {
        let p = lo(&step_graph(np, rk, 600, false), &rdev("gfx1151", BF, ""));
        let we = if np >= 2 && rk >= 16 {
            "rocm_dspark_step_tc"
        } else {
            ALL[9]
        };
        assert!(
            p.steps.iter().all(|s| s.kernel.name() != "strided") && entry_of(&p, ALL[9]).1 == we
        );
    }
    let off = lo(&gs[5], &rdev("gfx1151", BF, "rocm_dspark_markov:enabled=0"));
    let nf = lo(g7, &rdev("gfx1151", BF, "rocm_dspark_markov:step_fuse=0"));
    assert!(off.steps.iter().all(|s| s.rule != RULE) && !has(&nf, ALL[9]) && has(&nf, ALL[2]));
    for (b, a) in [("metal", "applegpu_g15s"), ("cuda", "sm_121")] {
        let d = Device::default().on(Platform::preset(b, a).unwrap());
        assert!(lo(&gs[5], &d).steps.iter().all(|s| s.rule != RULE));
    }
    #[cfg(feature = "rocm")]
    rocm_live_parity(&gs);
}

#[cfg(feature = "rocm")]
fn rocm_live_parity(gs: &[Graph]) {
    use tessera_interp::{Tensor as IT, run};
    use tessera_run::open;
    use tessera_run_device::testing::runs;
    use tessera_testkit::{Noise, max_abs_diff};

    let (mut rng, p, b, rk, h, v, nr) = (Noise(27182), 2, 4, 16, 32, 64, 6);
    let mut fv = |s: &[usize], sc: f32| {
        let vs = (0..s.iter().product()).map(|_| rng.draw() * sc).collect();
        IT::f32(s.to_vec(), vs)
    };
    let mk_x = |w: usize| {
        let mut x = vec![-2.0f32; p * w];
        (x[5], x[11]) = (3.5, 3.5);
        x[w..].fill(f32::NEG_INFINITY);
        IT::f32(vec![p, w], x)
    };
    let mut vp = vec![1.0, 3.0, 3.0, 2.0, -1.0, 0.5];
    vp.resize(p * nr, f32::NEG_INFINITY);
    let mut b3 = vec![-3.0f32; p * 3 * 512];
    b3[512 + 73] = 8.0;
    b3[4 * 512..5 * 512].fill(f32::NEG_INFINITY);
    let ti = |a, c| IT::u32(vec![p, 1], vec![a, c]);
    let gi_v = vec![10, 20, 30, 40, 50, 60, 7, 8, 9, 11, 12, 13];
    let (gi, bt) = (
        IT::u32(vec![p, 1, nr], gi_v),
        IT::u32(vec![p * b], vec![3, 7, 9, 1, 99, 2, 4, 5]),
    );
    let tb = IT::f32(vec![p, 3, 512], b3);
    let e5 = vec![
        fv(&[p * 3, h], 0.5),
        fv(&[p, 1, rk], 0.5),
        fv(&[p, 1, rk], 0.5),
        fv(&[p, 1, rk], 0.5),
    ];
    let data = [
        (vec![fv(&[v, rk], 0.5)], vec![bt]),
        (vec![], vec![mk_x(8200)]),
        (vec![], vec![mk_x(4201)]),
        (vec![], vec![IT::f32(vec![p, 1, nr], vp), gi]),
        (vec![], vec![ti(5, 12), ti(9, 44), ti(100, 7), ti(0, 63)]),
        (vec![fv(&[1, h + rk], 0.5), fv(&[1], 0.5)], e5),
        (
            vec![fv(&[1, h], 0.5), fv(&[1], 0.5)],
            vec![fv(&[p * 3, h], 0.5)],
        ),
        (vec![fv(&[512, rk], 0.5)], vec![fv(&[p, rk], 0.5), tb]),
    ];
    let exec = |g: &Graph, d: &Device, ws: &[IT], xs: &[IT], c: &tessera_lower::Settings| {
        let mut rt = open(lower(g, 0, &[], d).unwrap(), c).unwrap();
        for (i, w) in ws.iter().enumerate() {
            rt.load(i as u32, w.view()).unwrap();
        }
        let vs: Vec<_> = xs.iter().map(IT::view).collect();
        rt.run(&vs).unwrap().pop().unwrap()
    };
    let check = |(g, d, c): (&Graph, &Device, &tessera_lower::Settings),
                 (ws, xs): (&[IT], &[IT]),
                 tol,
                 w: Option<&IT>| {
        let off = ALL.iter().fold(d.clone(), |acc, &e| acc.without(e));
        let (got, base) = (exec(g, d, ws, xs, c), exec(g, &off, ws, xs, c));
        if let Some(t) = tol {
            let (gv, bv) = (got.view().to_f32().unwrap(), base.view().to_f32().unwrap());
            assert!(max_abs_diff(&gv, &bv) <= t);
        } else {
            let gi = got.indices().unwrap();
            assert!(gi == base.indices().unwrap() && w.is_none_or(|r| gi == r.indices().unwrap()));
        }
    };
    let hi = "rocm_dspark_markov:single_max=16384";
    let sp = "rocm_dspark_markov:single_max=4096;rocm_dspark_markov:peaks_parts=16";
    let (tc, wv) = (
        "rocm_dspark_markov:step_tc=1",
        "rocm_dspark_markov:step_tc=0",
    );
    for cfg in runs() {
        if cfg.gpu() != Some(Backend::Rocm) {
            continue;
        }
        for (bf, act) in [(true, BF), (false, F3)] {
            let pins = Pins::all(act).activations(act).outputs(F3);
            let d0 = Device::guess(&cfg).pinned(pins).with_compute(Compute::Bf16);
            for (i, (ws, xs)) in data.iter().enumerate() {
                if !bf && matches!(i, 1 | 7) {
                    continue;
                }
                let want = run(&gs[i], ws, 0, xs).unwrap();
                let tol = matches!(i, 0 | 5 | 6).then_some(if bf { 2e-2 } else { 1e-4 });
                let specs: &[&str] = match i {
                    1 | 2 => &[hi, sp],
                    7 => &[tc, wv],
                    _ => &[""],
                };
                for &s in specs {
                    let mut d = d0.clone();
                    set_knobs(&mut d, s);
                    check((&gs[i], &d, &cfg), (ws, xs), tol, Some(&want[0]));
                }
            }
        }
        let pins = Pins::all(BF).activations(BF).outputs(F3);
        let d = Device::guess(&cfg).pinned(pins).with_compute(Compute::Bf16);
        for (np, rk) in [(1usize, 64usize), (10, 64), (4, 8)] {
            let mut bv = vec![-2.0f32; np * 1800];
            (0..np).for_each(|i| bv[(i * 3 + 1) * 600 + (i * 37 + 19) % 600] = 6.0);
            let g = step_graph(np as u64, rk as u64, 600, false);
            let ws = [fv(&[600, rk], 0.2)];
            let xs = [fv(&[np, rk], 0.2), IT::f32(vec![np, 3, 600], bv)];
            check((&g, &d, &cfg), (&ws, &xs), None, None);
        }
    }
}
