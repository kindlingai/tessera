//! Exact T>0 screened sampling and verify parity tests.

use tessera_engine::Engine;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::{DType::F32, Dim, DimName::Rows, PathSeg::Field, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cache, Device, Pins, Settings, Slot, Wants, Weight};
use tessera_rules as _;
use tessera_run::{NO_DRAFT, Run, SampleRow as SR, VerifyRow as VR, open};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role};

const VOCAB: usize = 8448;
const K: usize = 256;

fn grid(rng: &mut Noise, n: usize, top: f32, unit: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.draw() * top).round() * unit).collect()
}

fn open_pair(d: &Device, s: &Settings, w: &[f32], x: &[f32]) -> [(Box<dyn Run>, Slot); 2] {
    let (vocab, rows) = (w.len() / K, x.len() / K);
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let wt = TT::new(vec![(vocab as u64).into(), (K as u64).into()], F32);
    let w_op = Linear::of(m.weight(&[Field("head".into())], wt));
    let ty = TT::new(vec![Rows.into(), (K as u64).into()], F32);
    let port = Port {
        role: Role::Logits,
        ty,
    };
    let [x_in] = m.entry(Forward, [port]);
    let g = m.finish([(Role::Logits, &x_in.matmul(&w_op))]);
    let plain = d.clone().pinned(Pins::all(BF16_FORM));
    let (mut c, r) = (Cache::default(), &[(Rows, rows as u64)]);
    let want = Wants::role(&g, 0, Role::Logits).screened();
    let ps = c.wanting(&g, 0, want, r, &[], d).unwrap().0.clone();
    let has = ps
        .steps
        .iter()
        .any(|st| st.kernel.name() == "cuda_dh_screen_ab");
    assert!(has);
    let p = &plain;
    let pp = c.wanting(&g, 0, Wants::ALL, r, &[], p).unwrap().0.clone();
    let xt = Tensor::f32(vec![rows, K], x.to_vec());
    let go = |plan, dev: &Device| {
        let mut run = open(plan, s).unwrap();
        let f = dev.pins.form(&[Field("head".into())]);
        run.load_weight(0, &Weight::Packed(f, f.pack(w))).unwrap();
        run.feed(&[xt.view()]).unwrap();
        run.submit(0..run.plan().steps.len()).unwrap();
        let slot = run.plan().outputs[0].slot;
        (run, slot)
    };
    [go(ps, d), go(pp, &plain)]
}

fn eq_sample(p: &mut [(Box<dyn Run>, Slot); 2], rows: &[SR]) {
    let a = p[0].0.sample_rows(p[0].1, VOCAB, rows).unwrap().unwrap();
    let b = p[1].0.sample_rows(p[1].1, VOCAB, rows).unwrap().unwrap();
    assert_eq!(a, b);
}

fn eq_verify(p: &mut [(Box<dyn Run>, Slot); 2], rows: &[VR]) {
    let a = p[0].0.verify_rows(p[0].1, VOCAB, rows).unwrap().unwrap();
    let b = p[1].0.verify_rows(p[1].1, VOCAB, rows).unwrap().unwrap();
    assert_eq!(a, b);
}

fn check_verify(d: &Device, s: &Settings, seed: u64, vrows: &[VR], edges: bool) {
    let mut rng = Noise(seed);
    let mut w = grid(&mut rng, VOCAB * K, 127.0, 1.0 / 256.0);
    let top = if edges { 4.0 } else { 8.0 };
    let mut x = grid(&mut rng, vrows.len() * K, top, 1.0 / 16.0);
    if edges {
        let base = w[..K].to_vec();
        for r in 1..512 {
            w[r * K..(r + 1) * K].copy_from_slice(&base);
        }
        (x[K + 3], x[2 * K + 7], x[3 * K + 11]) = (f32::NAN, f32::INFINITY, f32::MAX);
        (w[0], w[K]) = (0.5, 2.0);
        w[1..K].fill(0.0);
        w[K + 1..2 * K].fill(0.0);
        x[4 * K..5 * K].fill(0.0);
        x[4 * K] = f32::MAX;
    }
    let mut pair = open_pair(d, s, &w, &x);
    eq_verify(&mut pair, vrows);
    if edges {
        let bad = SR::new(0.7, 0.95, 0.05, 0.5, 20);
        let oob = [VR::new(bad, 0, vrows.len() as u32)];
        assert!(pair[0].0.verify_rows(pair[0].1, VOCAB, &oob).is_err());
    }
}

/// Exact bit parity for filtered, unfiltered, verify, and edge modes.
#[test]
fn screened_sample_parity() {
    let _ = std::any::type_name::<Engine>();
    let form = named("int4_g32_bf16").unwrap();
    let s = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = s.filter(|_| picked() == Some(Cuda)) else {
        return;
    };
    let dev = Device::guess(&s)
        .pinned(Pins::all(form))
        .favoring("cuda_screened_head");
    let (mut rng, sr) = (Noise(31), SR::new);
    let vr = |t, p, m, u, k, d, i| VR::new(SR::new(t, p, m, u, k), d, i);
    let params = [
        sr(0.6, 0.95, 0.05, 0.13, 20),
        sr(0.7, 0.95, 0.05, 0.77, 20),
        sr(1.0, 1.0, 0.05, 0.42, 0),
        sr(0.6, 0.95, 0.01, 0.89, 20),
        sr(0.7, 0.95, 0.0, 0.31, 20),
        sr(1.0, 0.90, 0.0, 0.64, 50),
        sr(0.0, 1.0, 0.0, 0.0, 0),
        sr(0.7, 0.95, 0.0, 0.55, 0),
    ];
    let w = grid(&mut rng, VOCAB * K, 127.0, 1.0 / 256.0);
    let x = grid(&mut rng, params.len() * K, 8.0, 1.0 / 16.0);
    eq_sample(&mut open_pair(&dev, &s, &w, &x), &params);
    let v1 = [
        vr(0.6, 0.95, 0.05, 0.25, 20, 0, 0),
        vr(0.7, 0.95, 0.05, 0.61, 20, 17, 1),
        vr(0.7, 0.95, 0.0, 0.44, 20, 99, 2),
        vr(0.0, 1.0, 0.0, 0.0, 0, NO_DRAFT, 3),
        vr(0.6, 1.0, 0.0, 0.83, 0, 5, 4),
        vr(0.7, 0.95, 0.01, 0.12, 40, NO_DRAFT, 5),
    ];
    check_verify(&dev, &s, 53, &v1, false);
    let mut rng = Noise(89);
    let mut wf = grid(&mut rng, VOCAB * K, 127.0, 1.0 / 256.0);
    for r in 0..1025 {
        wf[r * K] = 1.0;
        wf[r * K + 1..(r + 1) * K].fill(0.0);
    }
    let mut xf = grid(&mut rng, 4 * K, 8.0, 1.0 / 16.0);
    xf[3 * K..4 * K].fill(0.0);
    xf[3 * K] = 2f32.powi(30);
    let up = [
        sr(0.6, 1.0, 0.0, 0.11, 0),
        sr(0.7, 1.0, 0.0, 0.53, 0),
        sr(1.0, 1.0, 0.0, 0.87, 0),
        sr(1.0, 1.0, 0.0, 0.50, 0),
    ];
    let mut pair = open_pair(&dev, &s, &wf, &xf);
    eq_sample(&mut pair, &up);
    let mut v_up = Vec::new();
    for (i, &p) in up.iter().enumerate() {
        v_up.push(VR::new(p, (i * 7) as u32, i as u32));
    }
    eq_verify(&mut pair, &v_up);
    let v2 = [
        vr(0.7, 0.95, 0.05, 0.37, 0, 3, 0),
        vr(0.7, 0.95, 0.05, 0.21, 20, 0, 1),
        vr(0.7, 0.95, 0.05, 0.63, 20, 0, 2),
        vr(1.0, 1.0, 2.0, 0.81, 0, 7, 3),
        vr(0.0, 1.0, 0.0, 0.0, 0, NO_DRAFT, 4),
    ];
    check_verify(&dev, &s, 101, &v2, true);
}
