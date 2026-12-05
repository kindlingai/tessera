//! CUDA screened head: picks and logits equal the BF16 head's.

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

const VOCAB: usize = 8192;
const K: usize = 512;

fn head_graph(pick: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let ty = TensorType::new(vec![(VOCAB as u64).into(), (K as u64).into()], DType::F32);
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

#[test]
fn screened_head_cuda() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .unwrap();
    let form = named("int4_g32_bf16").expect("screened form");
    let mut dev = Device::guess(&settings).pinned(Pins::all(form));
    dev.knobs.parse("dualhead:cand=0").unwrap();
    let mut rng = Noise(77);
    for case in 0..3 {
        let w = Tensor::f32(vec![VOCAB, K], weights(case, &mut rng));
        for rows in [1usize, 3, 32] {
            let mut xs = grid(&mut rng, rows * K, 8.0, 1.0 / 16.0);
            xs[K / 2] = 64.0;
            let x = Tensor::f32(vec![rows, K], xs);
            let sizes = [(Rows, rows as u64)];
            for pick in [true, false] {
                let g = head_graph(pick);
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                assert!(plan.steps.iter().all(|s| s.rule == "cuda_screened_head"));
                let ws = std::slice::from_ref(&w);
                let want = run(&g, ws, 0, std::slice::from_ref(&x)).unwrap().remove(0);
                let mut run = open(plan, &settings).unwrap();
                run.load(0, w.view()).unwrap();
                let got = run.run(&[x.view()]).unwrap().remove(0);
                match pick {
                    true => assert_eq!(got.indices().unwrap(), want.indices().unwrap()),
                    false => assert_eq!(got.floats().unwrap(), want.floats().unwrap()),
                }
            }
        }
    }
}
