//! ROCm lowering and live GPU parity for `rocm_dspark_shortlist`.

use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load};
use tessera_lower::module::{bare_bounds, faults};
use tessera_lower::{Compute, Device, Pins, Plan, Source, Step, knob_faults, lower};
use tessera_rocm_dflash::{SHORTLIST_ENTRIES as ALL, SHORTLIST_RULE as RULE};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights_with};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Tensor, Vector};

fn mk_graph(gum: bool) -> Graph {
    let de = |d: &[u64]| d.iter().map(|&x| DimExpr::from(x)).collect::<Vec<_>>();
    let ty = |d: &[u64], dt| TensorType::new(de(d), dt);
    let (ef, u, f, role) = (EntryKind::Forward, DType::U32, DType::F32, Role::Tokens);
    let pt = |ty| Port { role, ty };
    let (pu, pf) = (|d: &[u64]| pt(ty(d, u)), |d: &[u64]| pt(ty(d, f)));
    let wt = |m: &Model, k: &str, d: &[u64]| m.weight(&[PathSeg::Field(k.into())], ty(d, f));
    let rs = |t: &Tensor, d: &[u64]| t.reshape(de(d));
    let sl = |t: &Tensor, s, d: &[u64]| rs(&t.slice(1, s, 1u64), d);
    let (p, b, st, k, r, v, n) = (2, 4, 4, 64, 32, 512, 8);
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, k)]);
    let w1 = wt(&m, "w1", &[v, r]);
    let (p0, p1, p2) = (pu(&[n]), pf(&[n, k]), pu(&[n, k]));
    let (bt, w2s, bi, cs, aux) = if gum {
        let (pg, q1, q2) = (pu(&[p, 8]), pf(&[1, k]), pf(&[1, k, r]));
        let [bt, bi, cs, g, bs, ws] = m.entry(ef, [p0, p1, p2, pg, q1, q2]);
        let w2 = wt(&m, "w2", &[v, r]).gather(&rs(&cs, &[n * k]));
        (bt, rs(&w2, &[p, st, k, r]), bi, cs, vec![g, bs, ws])
    } else {
        let [bt, w2, bi, cs, dr] = m.entry(ef, [p0, pf(&[n * k, r]), p1, p2, pf(&[n, k])]);
        (bt, rs(&w2, &[p, st, k, r]), bi, cs, vec![dr])
    };
    let (b3, cf3) = (rs(&bi, &[p, st, k]), rs(&cs.cast(f), &[p, st, k]));
    let pm = cs.cast(f).shift(-((v - 1) as f32)).max(0.0).min(1.0);
    let pad3 = rs(&pm.scale(-1e30).scale(1e10), &[p, st, k]);
    let anc = sl(&rs(&w1.gather(&bt), &[p, b, r]), 0u64, &[p, r]);
    let (mut prev, mut toks) = (None::<Tensor>, Vec::new());
    let g1 = |t: &Tensor| rs(&w1.gather(t), &[p, r]);
    for s in 0..st {
        let (bs, ws) = (sl(&b3, s, &[p, k]), sl(&w2s, s, &[p, k, r]));
        let emb = prev.as_ref().map_or_else(|| anc.clone(), g1);
        let mut cur = bs.add(&rs(&rs(&emb, &[p, 1, r]).matmul_rows(&ws), &[p, k]));
        if !gum {
            let c = cur.scale(0.9).scale(1.0 / 15.0).act(Act::Tanh).scale(15.0);
            cur = c.add(&sl(&pad3, s, &[p, k]));
        }
        let tf = sl(&cf3, s, &[p, k]).take(&cur.top_k(1u64));
        (prev, _) = (Some(tf.cast(u)), toks.push(tf));
    }
    let out = rs(&toks.into_iter().reduce(|a, c| a.concat(&c)).unwrap(), &[n]);
    if gum {
        let z = aux[0].cast(f).slice(1, 0u64, 1u64).scale(0.0).expand(1, st);
        let ids = out.add(&rs(&z, &[n])).cast(u);
        let mm = rs(&w1.gather(&bt), &[n, 1, r]).matmul_rows(&aux[2].expand(0, n));
        let br = aux[1].expand(0, n).add(&rs(&mm, &[n, k]));
        return m.finish([(role, &ids), (Role::Logits, &br)]);
    }
    let ids = out.cast(u);
    let a = rs(&bt.cast(f), &[p, b]).slice(1, 0u64, 1u64);
    let t = rs(&ids.cast(f), &[p, st]).slice(1, 0u64, st - 1);
    let feat = aux[0].concat(&w1.gather(&rs(&a.concat(&t), &[n]).cast(u)));
    let pr = Linear::of(wt(&m, "proj", &[1, k + r]));
    let cb = Vector::of(wt(&m, "bias", &[1]));
    let conf = rs(&feat.matmul(&pr).add_vector(&cb).act(Act::Sigmoid), &[n]);
    let mm = rs(&w1.gather(&bt), &[n, 1, r]).matmul_rows(&rs(&w2s, &[n, k, r]));
    let br = aux[0].add(&rs(&mm, &[n, k])).scale(0.85);
    let br = br.scale(1.0 / 12.0).act(Act::Tanh).scale(12.0);
    m.finish([(role, &ids), (Role::Taps, &conf), (Role::Logits, &br)])
}

fn host_gumbel(bt: &[usize], w: [&[f32]; 3], cs: &[u32], gp: &[u32]) -> Vec<usize> {
    let ([w1, w2, b], mut out) = (w, Vec::with_capacity(8));
    let sc = |n: usize| f32::from_bits((127 + 31 + (n.max(1) as u32).leading_zeros()) << 23);
    for p in 0..2 {
        let (g, mut prev) = (&gp[p * 8..p * 8 + 8], bt[p * 4] as u32);
        let (t, tk, tp) = (f32::from_bits(g[4]), g[5] as usize, f32::from_bits(g[6]));
        let wt = |v: f32, mv: f32| {
            let x = ((v - mv) / t).max(-87.0);
            let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
            let r = (x - n * 0.6933594) - n * -2.1219444e-4;
            let poly = [1.3981999e-3, 8.333452e-3, 4.1665796e-2, 0.16666666, 0.5];
            let y = poly.iter().fold(1.9875691e-4 * r, |a, &c| a * r + c);
            let e = (y * r * r + r + 1.0) * f32::from_bits(((n as i32 + 127) as u32) << 23);
            if v == mv { 1.0 } else { e }
        };
        for s in 0..4 {
            let (base, mut kp, mut mv) = ((p * 4 + s) * 64, Vec::new(), f32::NEG_INFINITY);
            for j in 0..64 {
                let (cid, pr, cr) = (cs[base + j], prev as usize * 32, cs[base + j] as usize * 32);
                let v = b[base + j] + (0..32).map(|c| w2[cr + c] * w1[pr + c]).sum::<f32>();
                (mv, _) = (mv.max(v), kp.push((cid, v)));
            }
            kp.retain(|&(_, v)| v >= (mv - 20.0 * t).max(mv + t * f32::from_bits(g[7])));
            let n0 = kp.len();
            if (tk > 0 && n0 > tk) || tp < 1.0 {
                kp.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                kp.truncate(if tk > 0 { tk } else { n0 });
                if tp < 1.0 && kp.len() > 1 {
                    let (s0, mut acc, mut k) = (sc(n0), 0u64, 0usize);
                    let qs: Vec<_> = kp.iter().map(|&(_, v)| (wt(v, mv) * s0) as u64).collect();
                    let lim = (f64::from(tp) * qs.iter().sum::<u64>() as f64).ceil() as u64;
                    while k < qs.len() && acc < lim {
                        (acc, k) = (acc + qs[k], k + 1);
                    }
                    kp.truncate(k.max(1));
                }
            }
            let (s1, mut bg, mut bi) = (sc(kp.len()), f64::NEG_INFINITY, kp[0].0);
            for &(cid, v) in &kp {
                let (q, mut c) = ((wt(v, mv) * s1) as u64, [cid, g[2] + s as u32, g[3], 0]);
                let (mut k0, mut k1) = (g[0], g[1]);
                for _ in 0..10 {
                    let (p0, p1) = (0xD251_1F53 * u64::from(c[0]), 0xCD9E_8D57 * u64::from(c[2]));
                    let (h0, h1) = ((p0 >> 32) as u32, (p1 >> 32) as u32);
                    c = [h1 ^ c[1] ^ k0, p1 as u32, h0 ^ c[3] ^ k1, p0 as u32];
                    (k0, k1) = (k0.wrapping_add(0x9E37_79B9), k1.wrapping_add(0xBB67_AE85));
                }
                let u = ((u64::from(c[0]) << 20) ^ (u64::from(c[1]) >> 12)) & ((1u64 << 52) - 1);
                let gv = (q as f64).ln() - (-((u as f64 + 0.5) / ((1u64 << 52) as f64)).ln()).ln();
                if q > 0 && (gv > bg || (gv == bg && cid < bi)) {
                    (bg, bi) = (gv, cid);
                }
            }
            (prev, _) = (bi, out.push(bi as usize));
        }
    }
    out
}

fn has(p: &Plan, e: &str, k: &str) -> bool {
    let ok = |s: &Step| s.rule == RULE && s.kernel.name() == e;
    match p.steps.iter().find(|s| ok(s)).unwrap().kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Rocm].contains(k),
        _ => false,
    }
}

#[test]
fn rocm_dspark_shortlist_suite() {
    let cu = include_str!("../src/dflash_shortlist.cu");
    assert!(faults().is_empty() && knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let (g0, g1) = (mk_graph(false), mk_graph(true));
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let no_r = |g: &Graph, d: &Device| lo(g, d).steps.iter().all(|s| s.rule != RULE);
    let pi = |a: &'static dyn Load| Pins::default().activations(a);
    let on = |a, act: &'static dyn Load, sp: &str| {
        let mut d = Device::default().on(Platform::preset("rocm", a).unwrap());
        for s in sp.split_whitespace() {
            d.knobs.parse(&format!("{RULE}:{s}")).unwrap();
        }
        d.pinned(pi(act)).with_compute(Compute::Bf16)
    };
    for (arch, lanes) in [("gfx1151", "32"), ("gfx1201", "32"), ("gfx942", "64")] {
        let def = format!("#define TESSERA_LANES {lanes}");
        for act in [F3, BF] {
            let (p0, p1) = (lo(&g0, &on(arch, act, "")), lo(&g1, &on(arch, act, "")));
            assert!(ALL.iter().all(|e| has(&p0, e, &def)));
            assert!(has(&p1, ALL[0], &def) && has(&p1, ALL[2], &def));
        }
    }
    let off = on("gfx1151", BF, "enabled=0");
    let other = |b, a| Device::default().on(Platform::preset(b, a).unwrap());
    assert!(no_r(&g0, &off) && no_r(&g1, &off));
    assert!(no_r(&g0, &other("metal", "applegpu_g15s")) && no_r(&g0, &other("cuda", "sm_121")));
    let ks = "walk_waves=32 conf_waves=4 branch_waves=4 branch_k_tile=32 waves_per_eu=4";
    let d9 = on("gfx942", BF, ks);
    let (t0, t1) = (lo(&g0, &d9), lo(&g1, &d9));
    assert!(has(&t1, ALL[0], "RDS_WALK_WAVES 16") && has(&t1, ALL[0], "RDS_GUMBEL_K 64"));
    assert!(has(&t1, ALL[0], "RDS_WAVES_PER_EU 4") && has(&t0, ALL[1], "RDS_CONF_WAVES 4"));
    assert!(has(&t1, ALL[2], "RDS_BRANCH_WAVES 4"));
    let mut rng = Noise(73);
    let w0 = weights_with(&g0, &mut rng, |_| (0.0, 0.4));
    let gw = weights_with(&g1, &mut rng, |_| (0.0, 0.4));
    let mut b1: Vec<f32> = (0..512).map(|_| rng.draw() * 0.4 - 5.0).collect();
    let mut vf = |n| (0..n).map(|_| rng.draw() * 0.4).collect::<Vec<_>>();
    let tf = |d: &[usize], v| IT::f32(d.into(), v);
    let tu = |d: &[usize], v| IT::u32(d.into(), v);
    let bt = tu(&[8], (0..8).map(|i| ((i * 7 + 3) % 512) as u32).collect());
    let cf = |i| 100 + ((i / 64 * 17 + i % 64 * 5) % 400) as u32;
    let mut c1: Vec<u32> = (0..512).map(cf).collect();
    let (gcv, gbi) = (c1.clone(), tf(&[8, 64], vf(512)));
    (b1[0], c1[1], b1[1]) = (f32::NAN, 512, 9.0);
    b1[64..128].fill(f32::NEG_INFINITY);
    let mut x0 = vec![bt.clone(), tf(&[512, 32], vf(16384))];
    x0.extend([tf(&[8, 64], b1), tu(&[8, 64], c1), gbi.clone()]);
    let tb = f32::to_bits;
    let gr = |s, t, k, p, m| [0x9abc_def0, 0x1234_5678, s, 0, tb(t), k, tb(p), tb(m)];
    let mut gp = gr(42, 0.6, 0, 1.0, f32::NEG_INFINITY).to_vec();
    gp.extend(gr(99, 0.8, 12, 0.75, 0.05f32.ln()));
    let z = tu(&[2, 8], vec![0; 16]);
    let mut gx = vec![bt.clone(), gbi.clone(), tu(&[8, 64], gcv.clone())];
    gx.extend([z, tf(&[1, 64], vf(64)), tf(&[1, 64, 32], vf(2048))]);
    let id0 = |g: &Graph, w, x| run(g, w, 0, x).unwrap()[0].indices().unwrap();
    let (r0, r1) = (id0(&g0, &w0, &x0), id0(&g1, &gw, &gx));
    let (w1f, w2f) = (gw[0].floats().unwrap(), gw[1].floats().unwrap());
    let ws = [w1f, w2f, gbi.floats().unwrap()];
    let gm = host_gumbel(&bt.indices().unwrap(), ws, &gcv, &gp);
    let f3 = |t: &IT| t.view().to_f32().unwrap();
    let mut live = runs();
    live.retain(|c| c.gpu() == Some(Backend::Rocm));
    for cfg in live {
        let gd = Device::guess(&cfg).with_compute(Compute::Bf16);
        let mk = |a| gd.clone().pinned(pi(a));
        let go = |p: Plan, ws: &[IT], xs: &[IT]| {
            let mut r = open(p, &cfg).unwrap();
            for (i, w) in ws.iter().enumerate() {
                r.load(i as u32, w.view()).unwrap();
            }
            r.run(&xs.iter().map(IT::view).collect::<Vec<_>>()).unwrap()
        };
        let chk = |a: &IT, b: &IT, tol| assert!(max_abs_diff(&f3(a), &f3(b)) <= tol);
        for (bf, act) in [(false, F3), (true, BF)] {
            let (dev, tol) = (mk(act), [1e-4, 3e-2][usize::from(bf)]);
            let off_d = ALL.iter().fold(dev.clone(), |d, &e| d.without(e));
            let (got, base) = (go(lo(&g0, &dev), &w0, &x0), go(lo(&g0, &off_d), &w0, &x0));
            let gi = got[0].indices().unwrap();
            assert!(gi == base[0].indices().unwrap() && (bf || gi == r0));
            chk(&got[1], &base[1], tol);
            chk(&got[2], &base[2], tol);
            let (a1, b1) = (go(lo(&g1, &dev), &gw, &gx), go(lo(&g1, &off_d), &gw, &gx));
            chk(&a1[1], &b1[1], tol);
        }
        for w in [4u64, 8] {
            let mut d = mk(F3);
            d.knobs.set(&format!("{RULE}:walk_waves"), w).unwrap();
            let pg = lo(&g1, &d);
            gx[3] = tu(&[2, 8], vec![0; 16]);
            assert_eq!(go(pg.clone(), &gw, &gx)[0].indices().unwrap(), r1);
            gx[3] = tu(&[2, 8], gp.clone());
            assert_eq!(go(pg, &gw, &gx)[0].indices().unwrap(), gm);
        }
    }
}
