//! CUDA screened head: picks and logits equal the BF16 head's.

use tessera_cuda_head::SCREEN_KERNEL;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Device, Pins, Settings, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

const VOCAB: usize = 8192;
const K: usize = 256;

/// A `vocab` by `k` head: `top` ids, or logits.
fn head_graph(vocab: usize, (k, top): (usize, u64), (pick, role): (bool, Role)) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let ty = TensorType::new(vec![(vocab as u64).into(), (k as u64).into()], DType::F32);
    let w = Linear::of(m.weight(&[PathSeg::Field("head".into())], ty));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role,
            ty: TensorType::new(vec![Rows.into(), (k as u64).into()], DType::F32),
        }],
    );
    let logits = x.matmul(&w);
    let ids = match top {
        1 => logits.top_k(1u64).reshape([Rows]),
        _ => logits.top_k(top),
    };
    m.finish([if pick {
        (Role::Tokens, &ids)
    } else {
        (Role::Logits, &logits)
    }])
}

/// Small integers over powers of two: every sum is exact.
fn grid(rng: &mut Noise, n: usize, top: f32, unit: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.draw() * top).round() * unit).collect()
}

/// Random rows, then near and exact copies of row 0.
fn weights(case: usize, rng: &mut Noise) -> Vec<f32> {
    let mut w = grid(rng, VOCAB * K, 127.0, 1.0 / 256.0);
    let base = w[..K].to_vec();
    for (i, row) in w.chunks_mut(K).enumerate().skip(1).take(case * VOCAB / 8) {
        row.copy_from_slice(&base);
        row[i % K] += if i % 3 == 0 { 0.0 } else { 1.0 / 256.0 };
    }
    w
}

/// The screened form, CUDA settings and a screening device.
fn cuda() -> Option<(&'static dyn Stored, Settings, Device)> {
    let form = named("int4_g32_bf16").expect("screened form");
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let dev = dev.favoring("cuda_screened_head");
    (picked() == Some(Backend::Cuda)).then_some((form, settings, dev))
}

/// `w` padded with zero rows to a whole vocabulary.
fn whole(w: &[f32]) -> Vec<f32> {
    [w, &vec![0.0; (VOCAB * K).saturating_sub(w.len())]].concat()
}

/// Head output for weights `w` and rows `x`, and screening.
fn launch(
    dev: &Device,
    settings: &Settings,
    (w, x): (&[f32], &[f32]),
    head: (bool, Role),
) -> (Tensor, bool) {
    launch_in(dev, settings, (w, x), (K, 1), head)
}

/// `launch` over `k` columns, picking `top` ids.
fn launch_in(
    dev: &Device,
    settings: &Settings,
    (w, x): (&[f32], &[f32]),
    (k, top): (usize, u64),
    head: (bool, Role),
) -> (Tensor, bool) {
    let (vocab, rows) = (w.len() / k, x.len() / k);
    let g = head_graph(vocab, (k, top), head);
    let plan = lower(&g, 0, &[(Rows, rows as u64)], dev).unwrap();
    let screens = plan.steps.iter().any(|s| s.kernel.name() == SCREEN_KERNEL);
    let mut run = open(plan, settings).unwrap();
    let form = dev.pins.form(&[PathSeg::Field("head".into())]);
    run.load_weight(0, &Weight::Packed(form, form.pack(w)))
        .unwrap();
    let x = Tensor::f32(vec![rows, k], x.to_vec());
    (run.run(&[x.view()]).unwrap().remove(0), screens)
}

/// `launch` screens picks and drafts, and agrees with the interpreter.
fn check(dev: &Device, settings: &Settings, (w, x): (&[f32], &[f32]), head: (bool, Role)) {
    let w = &whole(w);
    let (got, screens) = launch(dev, settings, (w, x), head);
    let (pick, draft) = (head.0, head.1 == Role::Taps);
    assert_eq!(screens, pick || draft);
    let g = head_graph(w.len() / K, (K, 1), head);
    // Drafts read the INT4 copy.
    let w = match draft {
        true => named("int4_g32_screen").unwrap().roundtrip(w),
        false => w.to_vec(),
    };
    let w = Tensor::f32(vec![w.len() / K, K], w);
    let x = Tensor::f32(vec![x.len() / K, K], x.to_vec());
    let want = run(&g, &[w], 0, &[x]).unwrap().remove(0);
    match pick {
        true => assert_eq!(got.indices().unwrap(), want.indices().unwrap()),
        false => assert_eq!(got.floats().unwrap(), want.floats().unwrap()),
    }
}

#[test]
fn screened_head_cuda() {
    let Some((_, settings, dev)) = cuda() else {
        return;
    };
    let mut rng = Noise(77);
    for case in 0..3 {
        let w = weights(case, &mut rng);
        for rows in [1usize, 3, 32] {
            let mut x = grid(&mut rng, rows * K, 8.0, 1.0 / 16.0);
            x[K / 2] = 64.0;
            for head in [true, false].map(|p| [(p, Role::Logits), (p, Role::Taps)]) {
                check(&dev, &settings, (&w, &x), head[0]);
                check(&dev, &settings, (&w, &x), head[1]);
            }
        }
    }
}

/// Bounds stay sound when input norms underflow or overflow.
#[test]
fn screened_head_edges() {
    let Some((form, settings, dev)) = cuda() else {
        return;
    };
    // Two rows: one tile with 30 lanes past the head.
    let exact = (true, Role::Logits);
    let row = |a: f32, b: f32| [[a, b].as_slice(), &[0.0; K - 2]].concat();
    // INT4 prefers row 1, the BF16 rows prefer row 0.
    let w = [row(1.0625, -8.0), row(1.0, -9.0)].concat();
    check(&dev, &settings, (&w, &row(1e-30, 0.0)), exact);
    // The norm overflows: nothing certifies, no padding lane rescores.
    let w = [row(1.0, 0.0), row(0.5, 0.0)].concat();
    check(&dev, &settings, (&w, &row(3e38, 3e38)), exact);
    // Subnormal inputs: a norm of 2^-149 cannot certify the screen.
    let (d, block) = (f32::from_bits(1), |c: [f32; 3]| {
        [c.as_slice(), &[0.0; 29]].concat()
    });
    let w = [
        block([522240.0, -522240.0, -522240.0]),
        block([0.0, -520192.0, -520192.0]),
    ];
    let w = w.map(|b| b.repeat(K / 32)).concat();
    check(
        &dev,
        &settings,
        (&w, &block([0.0, -d, -d]).repeat(K / 32)),
        exact,
    );
    // Row 0's f32 dot overflows, as in plain BF16.
    let (w, x) = (
        [row(128.0, -112.0), row(16.0, 16.0)].concat(),
        row(2f32.powi(122), 2f32.powi(122)),
    );
    let plain = dev.clone().pinned(Pins::all(BF16_FORM));
    let like_plain = |w: &[f32], x: &[f32]| {
        let w = whole(w);
        for rows in [1, 3] {
            let x = x.repeat(rows);
            let want = launch(&plain, &settings, (&w, &x), exact).0;
            let (got, screens) = launch(&dev, &settings, (&w, &x), exact);
            assert!(screens && got.indices().unwrap() == want.indices().unwrap());
        }
    };
    like_plain(&w, &x);
    // GEMV order rounds -1 + 2^-25 away: all tie.
    let x = [[1.0, -1.0, 2f32.powi(-25)].as_slice(), &[0.0; K - 3]].concat();
    let ones = [[1.0; 3].as_slice(), &[0.0; K - 3]].concat();
    like_plain(&[vec![0.0; K], ones].concat(), &x);
    // BF16 logits round 1 and 1 + 2^-9 alike.
    let w = whole(&[row(1.0, 0.0), row(1.0, 1.0)].concat());
    let bf16 = dev.clone().pinned(Pins::all(form).activations(BF16_FORM));
    let (got, _) = launch(&bf16, &settings, (&w, &row(1.0, 1.0 / 512.0)), exact);
    assert_eq!(got.indices().unwrap(), [0]);
}

/// The planner screens few rows and hands many to BF16.
#[test]
fn screened_head_cutoff() {
    let Some((form, settings, _)) = cuda() else {
        return;
    };
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    let screens = |rows: u64| {
        let g = head_graph(248_320, (2048, 1), (true, Role::Logits));
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        plan.steps.iter().any(|s| s.kernel.name() == SCREEN_KERNEL)
    };
    assert!(screens(1) && !screens(32));
}

/// Unforced plans pick as plain BF16 near the cutoff.
#[test]
fn screened_head_unforced() {
    let Some((form, settings, _)) = cuda() else {
        return;
    };
    let (dev, plain) = (
        Device::guess(&settings).pinned(Pins::all(form)),
        Device::guess(&settings).pinned(Pins::all(BF16_FORM)),
    );
    let (vocab, k) = (16_384, 2048);
    let mut rng = Noise(5);
    let w = grid(&mut rng, vocab * k, 127.0, 1.0 / 256.0);
    for (rows, top) in [(6, 1), (7, 1), (6, 4)] {
        let x = grid(&mut rng, rows * k, 8.0, 1.0 / 16.0);
        let head = (true, Role::Logits);
        let got = launch_in(&dev, &settings, (&w, &x), (k, top), head).0;
        let want = launch_in(&plain, &settings, (&w, &x), (k, top), head).0;
        assert_eq!(
            got.indices().unwrap(),
            want.indices().unwrap(),
            "{rows} rows"
        );
    }
}

/// Draft logits stay exact past 32 rows, and finite.
#[test]
fn screened_head_drafts() {
    let Some((_, settings, dev)) = cuda() else {
        return;
    };
    let draft = (false, Role::Taps);
    let mut rng = Noise(9);
    let w = grid(&mut rng, VOCAB * K, 127.0, 1.0 / 256.0);
    let x = grid(&mut rng, 40 * K, 8.0, 1.0 / 16.0);
    let (got, screens) = launch(&dev, &settings, (&w, &x), draft);
    let g = head_graph(VOCAB, (K, 1), draft);
    let t = |v: &[f32]| Tensor::f32(vec![v.len() / K, K], v.to_vec());
    let want = run(&g, &[t(&w)], 0, &[t(&x)]).unwrap().remove(0);
    assert!(!screens && got.floats().unwrap() == want.floats().unwrap());
    // The input norm overflows: INT4 logits stay zero.
    let x = [[3e38f32, 3e38].as_slice(), &[0.0; K - 2]].concat();
    let (got, screens) = launch(&dev, &settings, (&vec![0.0; VOCAB * K], &x), draft);
    assert!(screens && got.floats().unwrap().iter().all(|&v| v == 0.0));
}

/// Narrow plain heads sum across warps: the screen declines them.
#[test]
fn screened_head_narrow() {
    let Some((_, settings, dev)) = cuda() else {
        return;
    };
    let k = 1024;
    let plain = dev.clone().pinned(Pins::all(BF16_FORM));
    let mut w = vec![0.0; 2 * k];
    let mut x = vec![0.0; k];
    for (i, v) in [(0, 1.0), (8, -1.0), (256, 2f32.powi(-25))] {
        (w[k + i], x[i]) = (1.0, v);
    }
    let head = (true, Role::Logits);
    let (got, screens) = launch_in(&dev, &settings, (&w, &x), (k, 1), head);
    let want = launch_in(&plain, &settings, (&w, &x), (k, 1), head).0;
    assert!(!screens && got.indices().unwrap() == want.indices().unwrap());
}

/// Seeded screen matches BF16 on NaN, inf, ties.
#[test]
fn screened_head_seed_edges() {
    let Some((_, settings, dev)) = cuda() else {
        return;
    };
    let plain = dev.clone().pinned(Pins::all(BF16_FORM));
    let exact = (true, Role::Logits);
    let mut rng = Noise(123);
    let mut w = grid(&mut rng, VOCAB * K, 127.0, 1.0 / 256.0);
    // Exact three-way tie on rows 0, 7, 19.
    let base = w[..K].to_vec();
    for r in [7usize, 19] {
        w[r * K..(r + 1) * K].copy_from_slice(&base);
    }
    let check_eq = |x: &[f32]| {
        let want = launch(&plain, &settings, (&w, x), exact).0;
        let (got, screens) = launch(&dev, &settings, (&w, x), exact);
        assert!(screens);
        assert_eq!(got.indices().unwrap(), want.indices().unwrap());
    };
    for rows in [1usize, 3, 8, 16, 32] {
        let x = grid(&mut rng, rows * K, 8.0, 1.0 / 16.0);
        check_eq(&x);
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let mut x = grid(&mut rng, 3 * K, 4.0, 1.0 / 16.0);
        x[K + 5] = bad;
        check_eq(&x);
    }
}
