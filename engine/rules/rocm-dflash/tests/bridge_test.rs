//! ROCm lowering and live parity for fused DFlash bridge.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Hidden, Vocab};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::module::{bare_bounds, faults};
use tessera_lower::{Compute, Device, Knobs, Pins, Plan, Source, knob_faults, lower};
use tessera_rocm_dflash::{ENTRIES, RULE};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::{EntryKind, Linear, Model, Norm, Port, Role, Tensor, Vector};

fn rocm_dev(arch: &str, pins: Pins, specs: &[&str]) -> Device {
    let mut knobs = Knobs::default();
    for s in specs {
        knobs.parse(s).unwrap();
    }
    let plat = Platform::preset("rocm", arch).unwrap();
    let mut d = Device::default().on(plat).pinned(pins);
    (d.compute, d.knobs) = (Compute::Bf16, knobs);
    d
}

fn rocm_src(plan: &Plan, name: &str) -> (&'static str, &'static str) {
    for step in &plan.steps {
        if step.kernel.name() == name
            && let Source::Fixed { text, entry, .. } = step.kernel.source()
        {
            return (text[Backend::Rocm], entry);
        }
    }
    panic!("missing step {name}");
}

fn full_bridge(b: u64, k: u64, w: u64, h: u64, v: u64, dt: DType) -> Graph {
    let de = |d: &[u64]| d.iter().map(|&x| DimExpr::from(x)).collect::<Vec<_>>();
    let ty = |d: &[u64], t| TensorType::new(de(d), t);
    let pt = |d: &[u64], t| Port {
        role: Role::Tokens,
        ty: ty(d, t),
    };
    let wt = |m: &Model, s: &str, d: &[u64]| m.weight(&[PathSeg::Field(s.into())], ty(d, dt));
    let rs = |t: &Tensor, d: &[u64]| t.reshape(de(d));
    let j1 = |a: &Tensor, c: &Tensor| {
        let p = |x: &Tensor| x.permute(&[0, 2, 1]);
        p(&p(a).concat(&p(c)))
    };
    let sl =
        |t: &Tensor, d: [u64; 3], st: u64| rs(&rs(t, &d).slice(1, st, d[1] - 1), &[d[1] - 1, d[2]]);
    let tk = |t: &Tensor, d: [u64; 4]| {
        rs(&sl(t, [d[0], d[1], d[3]], 1), &[d[1] - 1, 1, d[3]]).expand(1, d[2])
    };
    let gm = |a: &Tensor, c: &Tensor, bi: &Vector, vv: &Tensor| {
        a.add(c).add_vector(bi).act(Act::Sigmoid).mul(vv)
    };
    let (n, d3) = (b - 1, [1, b, w]);
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
    let ins = [
        pt(&[b, h], dt),
        pt(&[b], DType::U32),
        pt(&[n * k], DType::U32),
    ];
    let [cur, bt, ca] = m.entry(EntryKind::Forward, ins);
    let (cb, hd) = (wt(&m, "cb", &[v, w]), wt(&m, "head", &[v, h]));
    let lin = |s: &str, d: &[u64]| Linear::of(wt(&m, s, d));
    let (gw, sw, vw) = (lin("gw", &[w, w]), lin("sw", &[w, w]), lin("vw", &[w, w]));
    let (rw, lw, bi) = (
        lin("rw", &[w, h]),
        lin("lw", &[h, w]),
        Vector::of(wt(&m, "b", &[w])),
    );
    let norm = cur.rms(1e-5);
    let rms = rs(&cur.mul(&norm).mean(1), &[b, 1]);
    let a0 = rs(&cb.gather(&bt), &d3).slice(1, 0u64, 1u64);
    let pr = rs(&norm.matmul(&rw).rms(1e-6), &d3);
    let codes = rs(&j1(&a0.scale(0.5), &pr.slice(1, 1u64, n)), &[b, w]);
    let (q, s, vv) = (codes.matmul(&gw), codes.matmul(&sw), codes.matmul(&vw));
    let dl = gm(&sl(&q, d3, 1), &sl(&s, d3, 0), &bi, &sl(&vv, d3, 0)).matmul(&lw);
    let r3 = rs(&cur, &[1, b, h]);
    let tail =
        rs(&r3.slice(1, 1u64, n), &[n, h]).add(&sl(&rms, [1, b, 1], 1).expand(1, h).mul(&dl));
    let out0 = rs(
        &j1(&r3.slice(1, 0u64, 1u64), &rs(&tail, &[1, n, h])),
        &[b, h],
    );
    let a0p = rs(&cb.gather(&bt), &d3).slice(1, 0u64, 1u64);
    let rh = rs(&cb.gather(&ca), &[1, n, k * w]).slice(1, 0u64, n - 1);
    let pred = rs(&j1(&rs(&a0p.expand(1, k), &[1, 1, k * w]), &rh), &[n, k, w]).scale(0.5);
    let (ps, nw) = (pred.matmul(&sw), Norm::of(wt(&m, "nw", &[h])));
    let rdl = gm(&tk(&q, [1, b, k, w]), &ps, &bi, &pred.matmul(&vw)).matmul(&lw);
    let rn = tk(&out0, [1, b, k, h])
        .add(&tk(&rms, [1, b, k, 1]).expand(2, h).mul(&rdl))
        .rms_norm(&nw, 1e-5);
    let sc = rn.matmul_rows(&rs(&hd.gather(&ca), &[n, k, h]));
    m.finish([(Role::Logits, &sc.add(&pred.matmul_rows(&ps)))])
}

#[test]
fn rocm_dflash_bridge_lowering() {
    assert!(knob_faults().is_empty() && faults().iter().all(|f| !f.contains("dflash")));
    assert_eq!(
        bare_bounds(include_str!("../src/dflash_bridge.cu"), Backend::Rocm),
        0
    );
    let g_bf = full_bridge(12, 16, 128, 256, 32, DType::Bf16);
    let g_f3 = full_bridge(8, 8, 64, 128, 24, DType::F32);
    let bf = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let f3 = Pins::all(F32_FORM).activations(F32_FORM).outputs(F32_FORM);
    let (dot, gdot) = ("rocm_dflash_dot", "rocm_dflash_gather_dot");

    for arch in ["gfx1151", "gfx1201", "gfx942"] {
        for (g, pins) in [(&g_bf, bf.clone()), (&g_f3, f3.clone())] {
            let dev = rocm_dev(arch, pins, &[]);
            let plan = lower(g, 0, &[], &dev).unwrap();
            let off = ENTRIES.iter().fold(dev, |d, &e| d.without(e));
            let base = lower(g, 0, &[], &off).unwrap();
            for name in ENTRIES {
                let hit = plan
                    .steps
                    .iter()
                    .any(|s| s.rule == RULE && s.kernel.name() == name);
                assert!(hit, "{arch}: missing {name}");
            }
            assert!(plan.steps.len() + 15 < base.steps.len());
        }
    }
    for arch in ["gfx1151", "gfx1201"] {
        let tc = lower(&g_bf, 0, &[], &rocm_dev(arch, bf.clone(), &[])).unwrap();
        assert_eq!(
            (rocm_src(&tc, dot).1, rocm_src(&tc, gdot).1),
            ("rocm_dflash_dot_tc", "rocm_dflash_gdot_tc")
        );
        let off = rocm_dev(arch, bf.clone(), &["rocm_dflash_bridge:dot_tc=0"]);
        let wave = lower(&g_bf, 0, &[], &off).unwrap();
        assert_eq!(
            (rocm_src(&wave, dot).1, rocm_src(&wave, gdot).1),
            (dot, gdot)
        );
    }
    let d64 = rocm_dev("gfx942", bf.clone(), &["rocm_dflash_bridge:rn_warps=32"]);
    let (src64, e64) = rocm_src(&lower(&g_bf, 0, &[], &d64).unwrap(), gdot);
    assert!(e64 == gdot && src64.contains("#define TESSERA_LANES 64"));
    for (qn, want_e) in [("int4_g32", "rocm_dflash_gdot_tc"), ("fp8_g128", gdot)] {
        let qp = bf.clone().pin("head", named(qn).unwrap());
        let plan = lower(&g_bf, 0, &[], &rocm_dev("gfx1151", qp, &[])).unwrap();
        assert!(
            plan.steps
                .iter()
                .all(|s| !s.kernel.name().contains("gather_x4"))
        );
        assert_eq!(rocm_src(&plan, gdot).1, want_e);
    }

    let rocms: Vec<_> = runs()
        .into_iter()
        .filter(|s| s.gpu() == Some(Backend::Rocm))
        .collect();
    if rocms.is_empty() {
        return;
    }
    let mut rng = Noise(918273);
    let wts = weights(&g_f3, &mut rng);
    let cur = IT::f32(vec![8, 128], (0..1024).map(|_| rng.draw() * 0.25).collect());
    let bt = IT::u32(vec![8], vec![1, 3, 5, 7, 99, 2, 4, 6]);
    let ca = IT::u32(
        vec![56],
        (0..56u32)
            .map(|i| if i == 5 { 77 } else { i % 24 })
            .collect(),
    );
    let ins = [cur, bt, ca];
    let want = run(&g_f3, &wts, 0, &ins).unwrap();
    for cfg in &rocms {
        let mut dev = Device::guess(cfg).pinned(f3.clone());
        dev.compute = Compute::Bf16;
        let mut r = open(lower(&g_f3, 0, &[], &dev).unwrap(), cfg).unwrap();
        for (i, w) in wts.iter().enumerate() {
            r.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = ins.iter().map(IT::view).collect();
        let got = r.run(&views).unwrap()[0].view().to_f32().unwrap();
        assert!(
            got.iter().all(|v| v.is_finite())
                && max_abs_diff(&got, want[0].floats().unwrap()) <= 1e-3
        );
    }
}
