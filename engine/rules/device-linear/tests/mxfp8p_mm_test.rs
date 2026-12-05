//! CUDA bit parity of planar MXFP8P matmuls against MXFP8.

mod common;

use common::{cuda_platform, multi_graph};
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Pins, Site, Source, lower};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{linear, with_bf16_x};

/// `(k, n, m, x_bf16, y_bf16, rule)`
type Case = (u64, u64, u64, bool, bool, &'static str);

#[test]
fn planar_mm_bits() {
    check_bits(&[
        (2048, 4096, 2, false, false, "fast_mm"),
        (2048, 4096, 8, true, true, "fast_mm"),
        (4096, 2048, 4, true, false, "fast_mm"),
    ]);
}

#[test]
fn planar_split_bits() {
    check_bits(&[
        (2048, 640, 4, false, false, "fast_mm"),
        (8192, 256, 2, true, true, "fast_mm"),
        (6144, 576, 4, true, true, "fast_mm"),
    ]);
}

#[test]
fn planar_wide_bits() {
    check_bits(&[
        (2048, 4096, 13, false, false, "fast_mm"),
        (2048, 576, 11, true, true, "fast_mm"),
        (2048, 3072, 24, false, false, "fast_mm"),
    ]);
}

#[test]
fn planar_widesk_bits() {
    check_bits(&[
        (4096, 2048, 8, true, false, "fast_mm_mxfp8_wide"),
        (4096, 2304, 16, true, false, "fast_mm_mxfp8_wide"),
    ]);
}

#[test]
fn planar_tall_bits() {
    check_bits(&[
        (2048, 2048, 48, true, true, "fast_mm"),
        (2048, 32, 1024, true, true, "fast_mm"),
        (8192, 256, 40, false, false, "fast_mm"),
    ]);
}

fn check_bits(cases: &[Case]) {
    let Some((settings, platform)) = cuda_platform() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let mut rng = Noise(0x0BAD_F8F8);
    for &(k, n, m, x_bf16, y_bf16, rule) in cases {
        if m > 32 && platform.mxfp8_tile().is_none() {
            continue;
        }
        let g = linear(&rows, k, n);
        let g = if x_bf16 { with_bf16_x(g) } else { g };
        let x_vals: Vec<f32> = (0..(m * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let x_shape = vec![m as usize, k as usize];
        let x = if x_bf16 {
            Tensor::from_bytes(
                x_shape,
                tessera_graph::DType::Bf16,
                &BF16_FORM.pack(&x_vals),
            )
        } else {
            Tensor::f32(x_shape, x_vals)
        };
        let raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], raw);
        let out = |name: &str| {
            let mut pins = Pins::all(named(name).unwrap());
            if y_bf16 {
                pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
            }
            let dev = Device::default()
                .on(platform.clone())
                .pinned(pins)
                .favoring(rule);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
                panic!("fixed source for {m}x{n}x{k}");
            };
            let entry = entry.to_string();
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, w.view()).unwrap();
            (entry, runner.run(&[x.view()]).unwrap().remove(0))
        };
        let (want_entry, want) = out("mxfp8");
        let (entry, got) = out("mxfp8p");
        let case = format!("{m}x{n}x{k} {rule}");
        assert_eq!(entry, want_entry.replace("mxfp8_", "mxfp8p_"), "{case}");
        assert!(entry.starts_with("tessera_mm_mxfp8p_r"), "{case}: {entry}");
        assert_same(&got, &want, &format!("{case}: {entry}"));
    }
}

#[test]
fn planar_multi_bits() {
    check_multi(&[(2, 2048, 2048), (8, 512, 4096)]);
}

#[test]
fn planar_multi_tall_bits() {
    check_multi(&[(16, 1024, 2048), (40, 512, 2048)]);
}

/// `(m, n, k)` for three sibling projections.
fn check_multi(cases: &[(u64, u64, u64)]) {
    let Some((settings, platform)) = cuda_platform() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 64)];
    let mut rng = Noise(0x0BAD_3333);
    for &(m, n, k) in cases {
        if m > 32 && platform.mxfp8_tile().is_none() {
            continue;
        }
        let g = multi_graph(&rows, k, &[n; 3], None, false);
        let weights: Vec<Tensor> = (0..3)
            .map(|_| {
                let raw = (0..(n * k) as usize).map(|_| rng.draw() * 0.5).collect();
                Tensor::f32(vec![n as usize, k as usize], raw)
            })
            .collect();
        let x = (0..(m * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let x = Tensor::f32(vec![m as usize, k as usize], x);
        let out = |name: &str| {
            let dev = Device::default()
                .on(platform.clone())
                .pinned(Pins::all(named(name).unwrap()));
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let step = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi");
            let Some(Source::Fixed { entry, .. }) = step.map(|s| s.kernel.source()) else {
                panic!("multi step for {m}x{n}x{k} {name}");
            };
            let entry = entry.to_string();
            let mut runner = open(plan, &settings).unwrap();
            for (i, w) in weights.iter().enumerate() {
                runner.load(i as u32, w.view()).unwrap();
            }
            (entry, runner.run(&[x.view()]).unwrap())
        };
        let (want_entry, want) = out("mxfp8");
        let (entry, got) = out("mxfp8p");
        assert_eq!(
            entry,
            want_entry.replace("mxfp8_", "mxfp8p_"),
            "{m}x{n}x{k}"
        );
        for (g, w) in got.iter().zip(&want) {
            assert_same(g, w, &format!("{m}x{n}x{k} {entry}"));
        }
    }
}

fn assert_same(got: &Tensor, want: &Tensor, case: &str) {
    let (g, w) = (got.bytes(), want.bytes());
    assert_eq!(g.len(), w.len(), "{case}");
    let diff = g.chunks(2).zip(w.chunks(2)).filter(|(a, b)| a != b).count();
    let first = g.chunks(2).zip(w.chunks(2)).position(|(a, b)| a != b);
    assert_eq!(diff, 0, "{case}: first differing pair {first:?}");
}
