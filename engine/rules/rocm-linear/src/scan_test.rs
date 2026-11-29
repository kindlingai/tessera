//! Selection and parity tests for the ROCm ragged recurrence kernels.

use crate::rocm_test::{rdna3_platform, rocm_gpu_setup};
use tessera_graph::DimName::Rows;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Device, PEEK, Settings, Source, lower};
use tessera_run::open;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, unit_keys};

fn draw_f32(shape: Vec<usize>, scale: f32, bias: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale + bias).collect())
}

fn delta_inputs(rows: usize, [heads, kv, dk, dv]: [usize; 4], rng: &mut Noise) -> Vec<Tensor> {
    vec![
        unit_keys(vec![rows, kv, dk], dk, rng),
        unit_keys(vec![rows, kv, dk], dk, rng),
        draw_f32(vec![rows, heads, dv], 0.3, 0.0, rng),
        draw_f32(vec![rows, heads], 0.2, -0.3, rng),
        draw_f32(vec![rows, heads], 0.2, 0.3, rng),
    ]
}

#[test]
fn rocm_delta_selection() {
    let dev = Device::guess(&Settings::default()).on(rdna3_platform());
    for (dk, rows, want) in [
        (128u64, 8u64, "rocm_delta_dec_128"),
        (128, 64, "rocm_delta_128"),
        (64, 1, "rocm_delta_64"),
    ] {
        let g = ragged_delta(8, [48, 16, dk, 128], 2048);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = &plan.steps[0];
        assert_eq!(step.kernel.name(), "rocm_delta_rows");
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("dk={dk} rows={rows}: not a fixed source");
        };
        assert_eq!(entry, want, "dk={dk} rows={rows}");
        let peek = lower(&g, 0, &[(Rows, rows), (PEEK, 1)], &dev).unwrap();
        assert!(
            peek.steps[0].kernel.commit().is_some(),
            "dk={dk} rows={rows}"
        );
    }
}

#[test]
fn rocm_delta_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings);
    let mut rng = Noise(0xDE17_A128);
    // Decode, verify with a filler row, then prefill.
    for (dk, rows_list) in [(64usize, [1usize, 8, 64]), (128, [1, 8, 256])] {
        let (seqs, heads, kv, dv) = (2usize, 8usize, 4usize, 128usize);
        let g = ragged_delta(seqs as u64, [heads, kv, dk, dv].map(|d| d as u64), 512);
        for rows in rows_list {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "rocm_delta_rows");
            let mut store = Store::default();
            let mut runner = open(plan, &settings).unwrap();
            for step in 0..3u32 {
                let per = (rows / seqs).max(1) as u32;
                let mut slots = Vec::with_capacity(rows);
                let mut pos = Vec::with_capacity(rows);
                for r in 0..rows {
                    let lead = (r / seqs) as u32;
                    pos.push(match (step, r < seqs, rows == 8 && r == 4) {
                        (0, true, _) => 0,
                        (_, _, true) => step * 4 + lead - 1,
                        _ => step * per + lead,
                    });
                    slots.push((r % seqs) as u32);
                }
                let mut inputs = delta_inputs(rows, [heads, kv, dk, dv], &mut rng);
                inputs.push(Tensor::u32(vec![rows], slots));
                inputs.push(Tensor::u32(vec![rows], pos));
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
                let cos = cosine_f32(got, want);
                let diff = max_abs_diff(got, want);
                assert!(
                    cos >= 0.99999 && diff < 2e-4,
                    "dk={dk} rows={rows} step={step}: cos={cos:.6} diff={diff:.3e}"
                );
            }
        }
    }
}
