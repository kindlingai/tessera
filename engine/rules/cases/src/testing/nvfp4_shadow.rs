//! Coverage, override, and Blackwell parity helpers for NVFP4 shadows.

use super::trellis::{
    entries, fill_f32, first_out, gb10, live_cuda, low, pack_form, pinned, set_knobs, sm120,
};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_graph::{Act, Dim, DimName, EntryKind, Graph, PathSeg, Role};
use tessera_lower::form::{ActDtype, BF16_FORM, PrefillShadow, Weight, named};
use tessera_lower::{Arg, Compute, Device, Plan, Platform, ShadowFormat};
use tessera_mem::trellis::INPUT_SIDE;
use tessera_testkit::graphs::{floats, linear};
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{Model, Norm, Rotated, Tensor, Vector, part};

fn shadows(plan: &Plan) -> usize {
    let ok = |a: &Arg| matches!(a, Arg::Fp4Shadow(s) if s.format == ShadowFormat::Nvfp4);
    let ls = plan.steps.iter().flat_map(|s| s.launches());
    ls.flat_map(|l| l.args).filter(ok).count()
}

fn hits(plan: &Plan, prefix: &str) -> usize {
    plan.steps
        .iter()
        .filter(|s| s.kernel.name().starts_with(prefix))
        .count()
}

fn bf16_dev(plat: &Platform, form: &str, mode: PrefillShadow) -> Device {
    let mut d = pinned(plat, Compute::Bf16, form);
    let wf = named(form).expect(form);
    let pins = d.pins.activations(BF16_FORM).outputs(BF16_FORM);
    d.pins = pins.pin("*.w", wf).with_prefill_shadow(mode);
    d
}

fn rot(x: &Tensor, w: &Rotated) -> Tensor {
    let h = x.mul_vector(&w.suh).hadamard(128).matmul(&w.w);
    h.hadamard(128).mul_vector(&w.svh)
}

fn clamped_relu2(x: Tensor, cap: f32) -> Tensor {
    let r = x
        .scale(cap.recip())
        .act(Act::Tanh)
        .scale(cap)
        .act(Act::Relu);
    r.mul(&r)
}

fn is_blackwell(arch: &str) -> bool {
    arch.strip_prefix("sm_")
        .and_then(|s| {
            s.trim_end_matches(|c: char| !c.is_ascii_digit())
                .parse::<u32>()
                .ok()
        })
        .is_some_and(|v| v >= 120)
}

/// Builds shared projections, clamped-ReLU^2, residual add, sigmoid, and LayerNorm.
fn cover_graph() -> Graph {
    let [lat, nar, big] = ["Lat", "Nar", "Big"].map(DimName::named);
    let fixed = [
        (Hidden, 3072),
        (Ffn, 4096),
        (lat, 768),
        (nar, 512),
        (big, 9216),
    ];
    let dims: Vec<_> = [Dim::bounded(Rows, 4096)]
        .into_iter()
        .chain(fixed.map(|(d, v)| Dim::fixed(d, v)))
        .collect();
    let (m, mut r) = (Model::new(dims), Vec::new());
    let mut w = |s, a: DimName, b: DimName| part::<Rotated>(&m, &mut r, s, &[a.into(), b.into()]);
    let (p0, p1) = (w("p0", Hidden, big), w("p1", Hidden, lat));
    let (w1, w2) = (w("w1", Hidden, Ffn), w("w2", Ffn, Hidden));
    let (up, gate, q_ln) = (
        w("up", lat, Hidden),
        w("gate", Hidden, nar),
        w("q_ln", Hidden, nar),
    );
    let ln_w: Norm = part(&m, &mut r, "ln_w", &[Hidden.into()]);
    let ln_b: Vector = part(&m, &mut r, "ln_b", &[Hidden.into()]);
    let [x, z] = m.entry(
        EntryKind::Forward,
        [floats([Rows, Hidden]), floats([Rows, lat])],
    );
    let mlp = rot(&clamped_relu2(rot(&x, &w1), 16.0), &w2);
    let merged = rot(&z, &up).add(&mlp);
    let sig = rot(&x, &gate).act(Act::Sigmoid);
    let q = rot(&x.center().rms_norm(&ln_w, 1e-6).add_vector(&ln_b), &q_ln);
    let out = rot(&x, &p0)
        .concat(&rot(&x, &p1))
        .concat(&merged)
        .concat(&sig)
        .concat(&q);
    m.finish([(Role::Logits, &out)])
}

/// Builds a Qwen4-style RMSNorm + QKV + SwiGLU + residual dense graph.
fn qwen4_dense_graph() -> Graph {
    let dims = vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Hidden, 2048),
        Dim::fixed(Ffn, 512),
    ];
    let (m, mut r) = (Model::new(dims), Vec::new());
    let norm: Norm = part(&m, &mut r, "norm", &[Hidden.into()]);
    let mut w = |s, a: DimName, b: DimName| part::<Rotated>(&m, &mut r, s, &[a.into(), b.into()]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let xn = x.rms_norm(&norm, 1e-6);
    let q = rot(&xn, &w("q", Hidden, Ffn));
    let k = rot(&xn, &w("k", Hidden, Hidden));
    let v = rot(&xn, &w("v", Hidden, Hidden));
    let mid = rot(&xn, &w("gate", Hidden, Ffn))
        .act(Act::Silu)
        .mul(&rot(&xn, &w("up", Hidden, Ffn)));
    let dn = rot(&mid, &w("down", Ffn, Hidden)).add(&x);
    let out = q.concat(&k).concat(&v).concat(&dn);
    m.finish([(Role::Logits, &out)])
}

/// Builds a 3-linear shared-input, clamped-ReLU^2, residual-add parity graph.
fn parity_graph(max_m: u64, dim: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_m),
        Dim::fixed(Hidden, dim),
        Dim::fixed(Ffn, dim),
    ]);
    let mut r = Vec::new();
    let wa: Rotated = part(&m, &mut r, "wa", &[Hidden.into(), Ffn.into()]);
    let wb: Rotated = part(&m, &mut r, "wb", &[Hidden.into(), Ffn.into()]);
    let wc: Rotated = part(&m, &mut r, "wc", &[Ffn.into(), Hidden.into()]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let ha = clamped_relu2(rot(&x, &wa), 16.0);
    let lin = rot(&x, &wb);
    let mlp = rot(&ha, &wc).add(&lin);
    m.finish([(Role::Logits, &lin.concat(&mlp))])
}

fn split_halves(v: &[f32], dim: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut lo, mut hi) = (
        Vec::with_capacity(v.len() / 2),
        Vec::with_capacity(v.len() / 2),
    );
    for row in v.chunks_exact(2 * dim) {
        lo.extend_from_slice(&row[..dim]);
        hi.extend_from_slice(&row[dim..]);
    }
    (lo, hi)
}

fn check_overrides(g: &Graph, all: &Device) {
    let tf = "trellis_turned_pf";
    let mut dis = all.clone();
    set_knobs(&mut dis, "trellis_nvfp4_shadow", ["enabled=0"]);
    let devs = [
        all.clone().favoring("trellis_mma"),
        all.clone().without("trellis_nvfp4_shadow"),
        all.clone().without("trellis_nvfp4_shadow_pack"),
        all.clone().without("trellis_nvfp4_shadow_mm"),
        dis,
    ];
    for dev in devs {
        let p = low(g, 4096, &dev);
        assert_eq!((shadows(&p), hits(&p, tf)), (0, 7));
    }
    assert_eq!(
        shadows(&low(g, 256, &all.clone().with_compute(Compute::Exact))),
        0
    );
    let b = [Dim::bounded(Rows, 512)];
    assert_eq!(shadows(&low(&linear(&b, 256, 256), 256, all)), 1);
    assert_eq!(shadows(&low(&linear(&b, 256, 64), 256, all)), 0);
    let pm = Model::new(vec![b[0], Dim::fixed(Hidden, 256), Dim::fixed(Ffn, 256)]);
    let pw = Rotated::declare_turned(&pm, Hidden, Ffn);
    let [px] = pm.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let py = px
        .mul_vector(&pw.suh)
        .matmul(&pw.w)
        .hadamard(128)
        .mul_vector(&pw.svh);
    assert_eq!(
        shadows(&low(&pm.finish([(Role::Logits, &py)]), 256, all)),
        0
    );
}

fn check_qwen4_dense() {
    let g = qwen4_dense_graph();
    let (mm, pk) = ("trellis_nvfp4_shadow_mm", "trellis_nvfp4_shadow_pack");
    for plat in [gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9)] {
        let mk = |mode| {
            let mut d = bf16_dev(&plat, "trellis_k4_pmul1x_f16", mode);
            d.pins.act_dtypes.dense = ActDtype::Int8;
            set_knobs(&mut d, "trellis_turned", ["a8_scale=1"]);
            d
        };
        assert_eq!(shadows(&low(&g, 4096, &mk(PrefillShadow::Off))), 0);
        assert_eq!(shadows(&low(&g, 4096, &mk(PrefillShadow::Moe))), 0);
        let all = mk(PrefillShadow::All);
        assert_eq!(shadows(&low(&g, 16, &all)), 0);
        let pf = low(&g, 4096, &all);
        assert_eq!((hits(&pf, mm), hits(&pf, pk), shadows(&pf)), (6, 2, 6));
        assert!(
            pf.steps
                .iter()
                .all(|s| s.rule != "trellis_mma" && s.rule != "trellis_geglu")
        );
    }
}

/// Checks dense NVFP4 shadow coverage, shared packing, and guard overrides.
pub fn check_shadow_coverage() {
    let g = cover_graph();
    let (mm, lm, pk, tf) = (
        "trellis_nvfp4_shadow_mm",
        "trellis_nvfp4_shadow_mm_lm",
        "trellis_nvfp4_shadow_pack",
        "trellis_turned_pf",
    );
    for form in ["trellis_k4_pmcgx", "trellis_k4_mul1"] {
        for plat in [gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9)] {
            let all = bf16_dev(&plat, form, PrefillShadow::All);
            assert_eq!(shadows(&low(&g, 64, &all)), 0);
            let pf256 = low(&g, 256, &all);
            assert_eq!(
                (
                    hits(&pf256, mm),
                    hits(&pf256, lm),
                    hits(&pf256, pk),
                    hits(&pf256, tf)
                ),
                (7, 0, 4, 0),
                "{form} m=256"
            );
            assert_eq!(shadows(&pf256), 7);
            assert!(entries(&pf256, |_| true).contains(&"tessera_nvfp4_a4"));
            let pf = low(&g, 4096, &all);
            assert_eq!(
                (hits(&pf, mm), hits(&pf, lm), hits(&pf, pk), hits(&pf, tf)),
                (7, 7, 4, 0),
                "{form} m=4096"
            );
            assert!(pf.steps.iter().all(|s| s.rule != "trellis_shared_relu2"));
            assert_eq!(shadows(&pf), 7);
            let ents = entries(&pf, |_| true);
            assert!(
                ents.contains(&"tessera_nvfp4_large_m")
                    && ents.contains(&"tessera_nvfp4_tail_128x64")
                    && !ents.contains(&"tessera_nvfp4_a4"),
                "{form} m=4096: {ents:?}"
            );
            let (mut n_lm, mut n_tail) = (0usize, 0usize);
            for s in pf.steps.iter().filter(|s| s.kernel.name() == lm) {
                let (want_smem, want_t) = match s.kernel.source().entry() {
                    "tessera_nvfp4_large_m" => {
                        n_lm += 1;
                        (90_752usize, 384usize)
                    }
                    "tessera_nvfp4_tail_128x64" => {
                        n_tail += 1;
                        (47_232usize, 256usize)
                    }
                    other => panic!("unexpected entry {other}"),
                };
                assert_eq!(s.kernel.needs().dynamic_shared, want_smem);
                assert_eq!(s.kernel.needs().group_threads, want_t);
                let ls = s.launches();
                assert_eq!(ls.len(), 1);
                assert_eq!(ls[0].args.len(), 8);
                assert_eq!(ls[0].args.last().and_then(Arg::f32), Some(0.0));
            }
            assert_eq!((n_lm, n_tail), (5, 2), "{form} m=4096");
        }
    }
    let all = bf16_dev(&gb10(), "trellis_k4_pmcgx", PrefillShadow::All);
    // Small-L2 K>=12288 streams at M<=2048 only.
    let g_k12 = linear(&[Dim::bounded(Rows, 4096)], 12_288, 3072);
    for (m, want_smem) in [(2048u64, 94_336usize), (4096, 90_752)] {
        let p = low(&g_k12, m, &all);
        let s = p.steps.iter().find(|s| s.kernel.name() == lm).unwrap();
        assert_eq!(s.kernel.source().entry(), "tessera_nvfp4_large_m");
        assert_eq!(s.kernel.needs().dynamic_shared, want_smem);
    }
    let mut no_lm = all.clone();
    set_knobs(&mut no_lm, "trellis_nvfp4_shadow", ["large_m=0"]);
    for dev in [no_lm, all.clone().without(lm)] {
        let p_a4 = low(&g, 4096, &dev);
        assert_eq!(
            (
                hits(&p_a4, mm),
                hits(&p_a4, lm),
                hits(&p_a4, pk),
                hits(&p_a4, tf)
            ),
            (7, 0, 4, 0)
        );
        let e_a4 = entries(&p_a4, |_| true);
        assert!(e_a4.contains(&"tessera_nvfp4_a4"));
        assert!(!e_a4.contains(&"tessera_nvfp4_large_m"));
    }
    let mut a16 = all.clone();
    set_knobs(&mut a16, "trellis_nvfp4_shadow", ["a4=0"]);
    let p16 = low(&g, 4096, &a16);
    assert_eq!(
        (
            hits(&p16, mm),
            hits(&p16, lm),
            hits(&p16, pk),
            hits(&p16, tf)
        ),
        (7, 0, 4, 0)
    );
    assert!(entries(&p16, |_| true).contains(&"tessera_nvfp4_pack_bf16"));
    check_overrides(&g, &all);
    check_qwen4_dense();
}

/// Checks live Blackwell parity for shared dense NVFP4 shadows.
pub fn check_shadow_parity() {
    let fname = "trellis_k4_pmcgx";
    let g = parity_graph(256, 256);
    for i in 0..3 {
        assert!(PathSeg::dotted(&g.weights[i * 3].path).ends_with(".w"));
        assert!(PathSeg::dotted(&g.weights[i * 3 + 1].path).ends_with(".suh"));
        assert!(PathSeg::dotted(&g.weights[i * 3 + 2].path).ends_with(".svh"));
    }
    let mock = low(&g, 256, &bf16_dev(&gb10(), fname, PrefillShadow::All));
    assert_eq!(
        (
            hits(&mock, "trellis_nvfp4_shadow_mm"),
            hits(&mock, "trellis_nvfp4_shadow_mm_lm"),
            hits(&mock, "trellis_nvfp4_shadow_pack"),
            hits(&mock, "trellis_turned_pf")
        ),
        (3, 0, 2, 0)
    );
    let g_lm = parity_graph(1024, 1024);
    let dev_gb10 = bf16_dev(&gb10(), fname, PrefillShadow::All);
    for (rows, want_ent) in [
        (512u64, "tessera_nvfp4_tail_128x64"),
        (1024, "tessera_nvfp4_large_m"),
    ] {
        let mock_lm = low(&g_lm, rows, &dev_gb10);
        assert_eq!(
            (
                hits(&mock_lm, "trellis_nvfp4_shadow_mm_lm"),
                hits(&mock_lm, "trellis_nvfp4_shadow_pack"),
                hits(&mock_lm, "trellis_turned_pf")
            ),
            (3, 2, 0)
        );
        assert!(entries(&mock_lm, |_| true).contains(&want_ent));
    }
    let Some((target, live)) = live_cuda().filter(|(_, p)| is_blackwell(&p.arch)) else {
        return;
    };
    let (load, mut rng) = (named(fname).unwrap(), Noise(0x5A0D_0001));
    let make_ws = |dim: usize, rng: &mut Noise| -> Vec<[Weight; 3]> {
        (0..3)
            .map(|_| {
                [
                    Weight::Packed(load, pack_form([1, dim, dim], fname, None, INPUT_SIDE, rng)),
                    Weight::Floats(fill_f32(vec![dim], 0.8, rng)),
                    Weight::Floats(fill_f32(vec![dim], 0.8, rng)),
                ]
            })
            .collect()
    };
    let run_it = |graph: &Graph,
                  ws: &[[Weight; 3]],
                  rows: usize,
                  x: &tessera_mem::Tensor,
                  mode: PrefillShadow,
                  kvs: &[&str]| {
        let mut dev = bf16_dev(&live, fname, mode);
        if !kvs.is_empty() {
            set_knobs(&mut dev, "trellis_nvfp4_shadow", kvs.iter().copied());
        }
        let plan = low(graph, rows as u64, &dev);
        if mode == PrefillShadow::All && rows >= 256 {
            assert_eq!(
                (
                    hits(&plan, "trellis_nvfp4_shadow_mm"),
                    hits(&plan, "trellis_nvfp4_shadow_pack"),
                    hits(&plan, "trellis_turned_pf")
                ),
                (3, 2, 0)
            );
            if kvs.contains(&"large_m=1") {
                assert_eq!(hits(&plan, "trellis_nvfp4_shadow_mm_lm"), 3);
            }
        } else {
            assert_eq!(shadows(&plan), 0);
        }
        let mut run = tessera_run::open(plan, &target).unwrap();
        for (i, triplet) in ws.iter().enumerate() {
            for (j, w) in triplet.iter().enumerate() {
                run.load_weight((i * 3 + j) as u32, w).unwrap();
            }
        }
        first_out(&mut *run, std::slice::from_ref(x))
    };
    let ws = make_ws(256, &mut rng);
    let (x64, x256) = (
        fill_f32(vec![64, 256], 0.7, &mut rng),
        fill_f32(vec![256, 256], 0.7, &mut rng),
    );
    assert_eq!(
        run_it(&g, &ws, 64, &x64, PrefillShadow::All, &["a4=2"]),
        run_it(&g, &ws, 64, &x64, PrefillShadow::Off, &[])
    );
    let (ref_lin, ref_mlp) =
        split_halves(&run_it(&g, &ws, 256, &x256, PrefillShadow::Off, &[]), 256);
    // Check single-layer linear and 2-layer MLP floors separately.
    for (kv, lin_min, mlp_min) in [("a4=2", 0.988f32, 0.978f32), ("a4=0", 0.993f32, 0.987f32)] {
        let got = run_it(&g, &ws, 256, &x256, PrefillShadow::All, &[kv]);
        assert!(got.iter().all(|v| v.is_finite()), "{kv}: non-finite output");
        let (got_lin, got_mlp) = split_halves(&got, 256);
        let (c_lin, c_mlp) = (
            cosine_f32(&got_lin, &ref_lin),
            cosine_f32(&got_mlp, &ref_mlp),
        );
        assert!(c_lin >= lin_min, "{kv} linear: cos={c_lin:.5} < {lin_min}");
        assert!(c_mlp >= mlp_min, "{kv} mlp: cos={c_mlp:.5} < {mlp_min}");
    }
    // Check large-M persistent and wave-tail parity at dim=1024.
    let ws_lm = make_ws(1024, &mut rng);
    for rows in [512usize, 1024] {
        let x = fill_f32(vec![rows, 1024], 0.7, &mut rng);
        let (r_lin, r_mlp) = split_halves(
            &run_it(&g_lm, &ws_lm, rows, &x, PrefillShadow::Off, &[]),
            1024,
        );
        let got = run_it(
            &g_lm,
            &ws_lm,
            rows,
            &x,
            PrefillShadow::All,
            &["a4=2", "large_m=1"],
        );
        assert!(
            got.iter().all(|v| v.is_finite()),
            "lm rows={rows}: non-finite"
        );
        let (g_lin, g_mlp) = split_halves(&got, 1024);
        let (c_lin, c_mlp) = (cosine_f32(&g_lin, &r_lin), cosine_f32(&g_mlp, &r_mlp));
        assert!(c_lin >= 0.988, "lm rows={rows} linear: cos={c_lin:.5}");
        assert!(c_mlp >= 0.978, "lm rows={rows} mlp: cos={c_mlp:.5}");
    }
}
