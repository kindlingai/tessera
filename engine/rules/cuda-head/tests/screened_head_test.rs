//! CUDA screened head: picks and logits equal the BF16 head's.

use tessera_cuda_head::SCREEN_KERNEL;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

const VOCAB: usize = 8192;
const K: usize = 256;

fn head_graph(vocab: usize, pick: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let ty = TensorType::new(vec![(vocab as u64).into(), (K as u64).into()], DType::F32);
    let w = Linear::of(m.weight(&[PathSeg::Field("head".into())], ty));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![Rows.into(), (K as u64).into()], DType::F32),
        }],
    );
    let logits = x.matmul(&w);
    let ids = logits.top_k(1u64).reshape([Rows]);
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
    let mut dev = Device::guess(&settings).pinned(Pins::all(form));
    dev.knobs.parse("dualhead:cand=0").unwrap();
    (picked() == Some(Backend::Cuda)).then_some((form, settings, dev))
}

/// Head output for weights `w` and rows `x`, and screening.
fn launch(
    dev: &Device,
    settings: &Settings,
    (w, x): (&[f32], &[f32]),
    pick: bool,
) -> (Tensor, bool) {
    let (vocab, rows) = (w.len() / K, x.len() / K);
    let plan = lower(&head_graph(vocab, pick), 0, &[(Rows, rows as u64)], dev).unwrap();
    let screens = plan.steps.iter().any(|s| s.kernel.name() == SCREEN_KERNEL);
    let mut run = open(plan, settings).unwrap();
    run.load(0, Tensor::f32(vec![vocab, K], w.to_vec()).view())
        .unwrap();
    let x = Tensor::f32(vec![rows, K], x.to_vec());
    (run.run(&[x.view()]).unwrap().remove(0), screens)
}

/// `launch` screens picks only and agrees with the interpreter.
fn check(dev: &Device, settings: &Settings, (w, x): (&[f32], &[f32]), pick: bool) {
    let (got, screens) = launch(dev, settings, (w, x), pick);
    assert_eq!(screens, pick);
    let g = head_graph(w.len() / K, pick);
    let w = Tensor::f32(vec![w.len() / K, K], w.to_vec());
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
        for rows in [1usize, 3, 24] {
            let mut x = grid(&mut rng, rows * K, 8.0, 1.0 / 16.0);
            x[K / 2] = 64.0;
            for pick in [true, false] {
                check(&dev, &settings, (&w, &x), pick);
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
    let dev = dev.favoring("cuda_screened_head");
    let row = |a: f32, b: f32| [[a, b].as_slice(), &[0.0; K - 2]].concat();
    // INT4 prefers row 1, the BF16 rows prefer row 0.
    let w = [row(1.0625, -8.0), row(1.0, -9.0)].concat();
    check(&dev, &settings, (&w, &row(1e-30, 0.0)), true);
    // The norm overflows: nothing certifies, no padding lane rescores.
    let w = [row(1.0, 0.0), row(0.5, 0.0)].concat();
    check(&dev, &settings, (&w, &row(3e38, 3e38)), true);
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
        true,
    );
    // Row 0's f32 dot overflows, as in plain BF16.
    let (w, x) = (
        [row(128.0, -112.0), row(16.0, 16.0)].concat(),
        row(2f32.powi(122), 2f32.powi(122)),
    );
    let plain = dev.clone().pinned(Pins::all(BF16_FORM));
    let like_plain = |w: &[f32], x: &[f32]| {
        // A whole vocabulary makes the plain plan decode by GEMV.
        let w = [w, &vec![0.0; VOCAB * K - w.len()]].concat();
        for rows in [1, 3] {
            let x = x.repeat(rows);
            let want = launch(&plain, &settings, (&w, &x), true).0;
            let (got, screens) = launch(&dev, &settings, (&w, &x), true);
            assert!(screens && got.indices().unwrap() == want.indices().unwrap());
        }
    };
    like_plain(&w, &x);
    // GEMV order rounds -1 + 2^-25 away: all tie.
    let x = [[1.0, -1.0, 2f32.powi(-25)].as_slice(), &[0.0; K - 3]].concat();
    let ones = [[1.0; 3].as_slice(), &[0.0; K - 3]].concat();
    like_plain(&[vec![0.0; K], ones].concat(), &x);
    // BF16 logits round 1 and 1 + 2^-9 alike.
    let w = [row(1.0, 0.0), row(1.0, 1.0)].concat();
    let bf16 = dev.clone().pinned(Pins::all(form).activations(BF16_FORM));
    let (got, _) = launch(&bf16, &settings, (&w, &row(1.0, 1.0 / 512.0)), true);
    assert_eq!(got.indices().unwrap(), [0]);
}
