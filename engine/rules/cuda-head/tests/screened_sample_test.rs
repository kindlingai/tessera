//! Exact T>0 screened sampling and verify parity tests.

use tessera_cuda_head::SCREEN_AB_KERNEL;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Cache, Device, Pins, Settings, Slot, Wants, Weight};
use tessera_rules as _;
use tessera_run::{NO_DRAFT, Run, SampleRow, VerifyRow, open};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

const VOCAB: usize = 8448;
const K: usize = 256;

fn logits_graph(vocab: usize, k: usize) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let ty = TensorType::new(vec![(vocab as u64).into(), (k as u64).into()], DType::F32);
    let w = Linear::of(m.weight(&[PathSeg::Field("head".into())], ty));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![Rows.into(), (k as u64).into()], DType::F32),
        }],
    );
    m.finish([(Role::Logits, &x.matmul(&w))])
}

fn cuda() -> Option<(&'static dyn Stored, Settings, Device)> {
    let form = named("int4_g32_bf16").expect("screened form");
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let dev = Device::guess(&settings)
        .pinned(Pins::all(form))
        .favoring("cuda_screened_head");
    (picked() == Some(Backend::Cuda)).then_some((form, settings, dev))
}

fn grid(rng: &mut Noise, n: usize, top: f32, unit: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.draw() * top).round() * unit).collect()
}

fn run_pair(
    dev: &Device,
    settings: &Settings,
    w: &[f32],
    x: &[f32],
) -> (Box<dyn Run>, Slot, Box<dyn Run>, Slot) {
    let (vocab, rows) = (w.len() / K, x.len() / K);
    let (g, plain) = (
        logits_graph(vocab, K),
        dev.clone().pinned(Pins::all(BF16_FORM)),
    );
    let mut cache = Cache::default();
    let wants = Wants::role(&g, 0, Role::Logits).screened();
    let plan_s = cache
        .wanting(&g, 0, wants, &[(Rows, rows as u64)], &[], dev)
        .unwrap()
        .0
        .clone();
    assert!(
        plan_s
            .steps
            .iter()
            .any(|s| s.kernel.name() == SCREEN_AB_KERNEL)
    );
    let plan_p = cache
        .wanting(&g, 0, Wants::ALL, &[(Rows, rows as u64)], &[], &plain)
        .unwrap()
        .0
        .clone();
    let xt = Tensor::f32(vec![rows, K], x.to_vec());
    let launch = |plan, d: &Device| {
        let mut r = open(plan, settings).unwrap();
        let f = d.pins.form(&[PathSeg::Field("head".into())]);
        r.load_weight(0, &Weight::Packed(f, f.pack(w))).unwrap();
        r.feed(&[xt.view()]).unwrap();
        r.submit(0..r.plan().steps.len()).unwrap();
        let s = r.plan().outputs[0].slot;
        (r, s)
    };
    let (run_s, slot_s) = launch(plan_s, dev);
    let (run_p, slot_p) = launch(plan_p, &plain);
    (run_s, slot_s, run_p, slot_p)
}

fn check_sample(seed: u64, params: &[SampleRow]) {
    let Some((_, settings, dev)) = cuda() else {
        return;
    };
    let mut rng = Noise(seed);
    let w = grid(&mut rng, VOCAB * K, 127.0, 1.0 / 256.0);
    let x = grid(&mut rng, params.len() * K, 8.0, 1.0 / 16.0);
    let (mut rs, ss, mut rp, sp) = run_pair(&dev, &settings, &w, &x);
    let got = rs.sample_rows(ss, VOCAB, params).unwrap().unwrap();
    let want = rp.sample_rows(sp, VOCAB, params).unwrap().unwrap();
    assert_eq!(got, want);
}

fn check_verify(seed: u64, vrows: &[VerifyRow], edges: bool) {
    let Some((_, settings, dev)) = cuda() else {
        return;
    };
    let mut rng = Noise(seed);
    let mut w = grid(&mut rng, VOCAB * K, 127.0, 1.0 / 256.0);
    let mut x = grid(
        &mut rng,
        vrows.len() * K,
        if edges { 4.0 } else { 8.0 },
        1.0 / 16.0,
    );
    if edges {
        let base = w[..K].to_vec();
        for r in 1..512 {
            w[r * K..(r + 1) * K].copy_from_slice(&base);
        }
        (x[K + 3], x[2 * K + 7], x[3 * K + 11]) = (f32::NAN, f32::INFINITY, f32::MAX);
        w[0] = 0.5;
        w[K] = 2.0;
        for c in 1..K {
            (w[c], w[K + c]) = (0.0, 0.0);
        }
        for c in 0..K {
            x[4 * K + c] = if c == 0 { f32::MAX } else { 0.0 };
        }
    }
    let (mut rs, ss, mut rp, sp) = run_pair(&dev, &settings, &w, &x);
    let got = rs.verify_rows(ss, VOCAB, vrows).unwrap().unwrap();
    let want = rp.verify_rows(sp, VOCAB, vrows).unwrap().unwrap();
    assert_eq!(got, want);
    if edges {
        let oob = [VerifyRow::new(
            SampleRow::new(0.7, 0.95, 0.05, 0.5, 20),
            0,
            vrows.len() as u32,
        )];
        assert!(rs.verify_rows(ss, VOCAB, &oob).is_err());
    }
}

fn check_unfiltered() {
    let Some((_, settings, dev)) = cuda() else {
        return;
    };
    let mut rng = Noise(89);
    let mut w = grid(&mut rng, VOCAB * K, 127.0, 1.0 / 256.0);
    // Flat high-magnitude logits where float perturbations would round away.
    for r in 0..1025 {
        w[r * K] = 1.0;
        for c in 1..K {
            w[r * K + c] = 0.0;
        }
    }
    let mut x = grid(&mut rng, 4 * K, 8.0, 1.0 / 16.0);
    for c in 0..K {
        x[3 * K + c] = if c == 0 { 2f32.powi(30) } else { 0.0 };
    }
    let params = [
        SampleRow::new(0.6, 1.0, 0.0, 0.11, 0),
        SampleRow::new(0.7, 1.0, 0.0, 0.53, 0),
        SampleRow::new(1.0, 1.0, 0.0, 0.87, 0),
        SampleRow::new(1.0, 1.0, 0.0, 0.50, 0),
    ];
    let (mut rs, ss, mut rp, sp) = run_pair(&dev, &settings, &w, &x);
    assert_eq!(
        rs.sample_rows(ss, VOCAB, &params).unwrap().unwrap(),
        rp.sample_rows(sp, VOCAB, &params).unwrap().unwrap()
    );
    let vrows: Vec<VerifyRow> = params
        .iter()
        .enumerate()
        .map(|(i, &s)| VerifyRow::new(s, (i * 7) as u32, i as u32))
        .collect();
    assert_eq!(
        rs.verify_rows(ss, VOCAB, &vrows).unwrap().unwrap(),
        rp.verify_rows(sp, VOCAB, &vrows).unwrap().unwrap()
    );
}

/// Exact bit parity for min_p, top_k, top_p and mixed batches.
#[test]
fn screened_sample_filtered() {
    check_sample(
        31,
        &[
            SampleRow::new(0.6, 0.95, 0.05, 0.13, 20),
            SampleRow::new(0.7, 0.95, 0.05, 0.77, 20),
            SampleRow::new(1.0, 1.0, 0.05, 0.42, 0),
            SampleRow::new(0.6, 0.95, 0.01, 0.89, 20),
            SampleRow::new(0.7, 0.95, 0.0, 0.31, 20),
            SampleRow::new(1.0, 0.90, 0.0, 0.64, 50),
            SampleRow::new(0.0, 1.0, 0.0, 0.0, 0),
            SampleRow::new(0.7, 0.95, 0.0, 0.55, 0),
        ],
    );
}

/// Exact bit parity for #2021 verify_rows across all filter modes.
#[test]
fn screened_verify_exact() {
    check_verify(
        53,
        &[
            VerifyRow::new(SampleRow::new(0.6, 0.95, 0.05, 0.25, 20), 0, 0),
            VerifyRow::new(SampleRow::new(0.7, 0.95, 0.05, 0.61, 20), 17, 1),
            VerifyRow::new(SampleRow::new(0.7, 0.95, 0.0, 0.44, 20), 99, 2),
            VerifyRow::new(SampleRow::new(0.0, 1.0, 0.0, 0.0, 0), NO_DRAFT, 3),
            VerifyRow::new(SampleRow::new(0.6, 1.0, 0.0, 0.83, 0), 5, 4),
            VerifyRow::new(SampleRow::new(0.7, 0.95, 0.01, 0.12, 40), NO_DRAFT, 5),
        ],
        false,
    );
}

/// Exact same-seed parity for unfiltered T>0 and flat high logits.
#[test]
fn screened_unfiltered_exact() {
    check_unfiltered();
}

/// Fallback parity on NaN, +inf, min_p>1, ties, and row bounds.
#[test]
fn screened_fallback_edges() {
    check_verify(
        101,
        &[
            VerifyRow::new(SampleRow::new(0.7, 0.95, 0.05, 0.37, 0), 3, 0),
            VerifyRow::new(SampleRow::new(0.7, 0.95, 0.05, 0.21, 20), 0, 1),
            VerifyRow::new(SampleRow::new(0.7, 0.95, 0.05, 0.63, 20), 0, 2),
            VerifyRow::new(SampleRow::new(1.0, 1.0, 2.0, 0.81, 0), 7, 3),
            VerifyRow::new(SampleRow::new(0.0, 1.0, 0.0, 0.0, 0), NO_DRAFT, 4),
        ],
        true,
    );
}
