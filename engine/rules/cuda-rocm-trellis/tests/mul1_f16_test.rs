//! CUDA selection and parity for dense `mul1-f16` trellis.

mod common;

use common::{cuda_runs, sm120};
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Op};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Compute, Device, Pick, Pins, Settings, Source, lower};
use tessera_mem::trellis::{INPUT_SIDE, form_for_half, packed, parse_form_half};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{linear, picked_trellis, turned};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const FORMS: [&str; 3] = [
    "trellis_k4_mul1_f16",
    "trellis_k5_mul1_f16",
    "trellis_k6_mul1_f16",
];

/// Fixed entries and CUDA text of the plan at `rows`.
fn entries(g: &tessera_graph::Graph, fname: &str, rows: u64) -> Vec<(String, String)> {
    let dev = Device::default()
        .on(sm120("cuda sm_120", 48, 273e9))
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().pin("w", named(fname).unwrap()));
    let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
    let mut out = Vec::new();
    for step in &plan.steps {
        if let Source::Fixed { text, entry } = step.kernel.source() {
            let cuda = text[tessera_gpukit::backend::Backend::Cuda].to_string();
            out.push((entry.to_string(), cuda));
        }
    }
    out
}

#[test]
fn mul1_f16_select() {
    let g = linear(&[Dim::bounded(Rows, 4096)], 2048, 2048);
    for fname in FORMS {
        let (k2, _) = parse_form_half(fname).unwrap();
        for (rows, want) in [(1, "dtr_m1f1"), (8, "dtr_m1f1"), (16, "dtr_m1f2")] {
            let got = entries(&g, fname, rows);
            assert!(
                got.iter().any(|(e, _)| e == want),
                "{fname} {rows}: {got:?}"
            );
        }
        // K5 and K6 stop at 64-row prefill tiles.
        let wide = if k2 > 8 {
            "dtr_pre_m1f_8"
        } else {
            "dtr_pre_m1f_16"
        };
        let got = entries(&g, fname, 2048);
        let (_, text) = got.iter().find(|(e, _)| e == wide).expect(wide);
        assert!(text.contains("#define DTR_FORCE_FP16 1"), "{fname}");
        assert!(
            text.contains(&format!("#define PRE_ONLY_K2 {k2}")),
            "{fname}"
        );
        // Expert sets have no mul1-f16 kernels.
        let picked = picked_trellis([8, 2, 256, 256], true, true, 0);
        let got = entries(&picked, fname, 4);
        assert!(got.iter().all(|(e, _)| !e.starts_with("ptr_")), "{got:?}");
    }
}

/// Output of `g` on `target` for `x`, weights `w`.
fn run_on(
    target: &Settings,
    g: &tessera_graph::Graph,
    fname: &str,
    (x, rows): (&Tensor, usize),
    w: &[Weight],
) -> Vec<f32> {
    let rows = rows as u64;
    let dev = Device::guess(target)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().pin("w", named(fname).unwrap()));
    let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
    let mut runner = open(plan, target).unwrap();
    for (i, weight) in (0u32..).zip(w) {
        runner.load_weight(i, weight).unwrap();
    }
    runner
        .run(&[x.view()])
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec()
}

/// GPU against the host, within f16 activation rounding.
fn assert_close(tag: &str, got: &[f32], want: &[f32]) {
    let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    let off = max_abs_diff(got, want) / top;
    let cos = cosine_f32(got, want);
    assert!(off < 4e-3 && cos > 0.99999, "{tag}: off={off:e} cos={cos}");
}

#[test]
fn mul1_f16_cuda_parity() {
    let Some(target) = cuda_runs() else {
        return;
    };
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    let mut rng = Noise(0x4D31_F160);
    let (inp, out) = (512, 256);
    let g = linear(&[Dim::bounded(Rows, 256)], inp as u64, out as u64);
    for fname in FORMS {
        let (k2, _) = parse_form_half(fname).unwrap();
        let form = form_for_half(k2, tessera_mem::trellis::Codebook::Mul1F16).unwrap();
        for side in [1, INPUT_SIDE] {
            let codes: Vec<u8> = (0..inp * out * k2 as usize / 16)
                .map(|_| rng.word() as u8)
                .collect();
            let bytes = packed(inp, out, side, &codes);
            let w = form.unpack_all(&bytes);
            let weight = [Weight::Packed(named(fname).unwrap(), bytes)];
            for m in [1usize, 4, 8, 13, 37, 130] {
                let xs: Vec<f32> = (0..m * inp).map(|_| rng.draw() * 0.5).collect();
                let mut want = vec![0f32; m * out];
                for (r, row) in want.chunks_mut(out).enumerate() {
                    for (c, y) in row.iter_mut().enumerate() {
                        let x = &xs[r * inp..(r + 1) * inp];
                        *y = x
                            .iter()
                            .zip(&w[c * inp..(c + 1) * inp])
                            .map(|(a, b)| a * b)
                            .sum();
                    }
                }
                let x = Tensor::f32(vec![m, inp], xs);
                let got = run_on(&target, &g, fname, (&x, m), &weight);
                assert_close(&format!("{fname} side {side} m={m}"), &got, &want);
            }
        }
        // Rotated: `suh`, codes, `svh`, against the host.
        let tg = turned(&[Dim::bounded(Rows, 256)]);
        let (inp, out) = (512, 128);
        let codes: Vec<u8> = (0..inp * out * k2 as usize / 16)
            .map(|_| rng.word() as u8)
            .collect();
        let sign = |n: usize, rng: &mut Noise| {
            let v: Vec<f32> = (0..n)
                .map(|_| rng.draw().signum() * (0.5 + rng.draw().abs()))
                .collect();
            Weight::Floats(Tensor::f32(vec![n], v))
        };
        let weights = [
            sign(inp, &mut rng),
            Weight::Packed(named(fname).unwrap(), packed(inp, out, INPUT_SIDE, &codes)),
            sign(out, &mut rng),
        ];
        for m in [4usize, 37] {
            let x = Tensor::f32(vec![m, inp], (0..m * inp).map(|_| rng.draw()).collect());
            let got = run_on(&target, &tg, fname, (&x, m), &weights);
            let want = run_on(&native, &tg, fname, (&x, m), &weights);
            assert_close(&format!("{fname} turned m={m}"), &got, &want);
        }
    }
}

/// Best microseconds of five 20-launch runs, and rules.
fn time(settings: &Settings, fname: &str, [k, n, rows]: [usize; 3]) -> String {
    let mut g = linear(&[Dim::bounded(Rows, 4096)], k as u64, n as u64);
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    let form = named(fname).unwrap();
    let pins = Pins::default()
        .pin("w", form)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let plan = lower(
        &g,
        0,
        &[(Rows, rows as u64)],
        &Device::guess(settings)
            .with_compute(Compute::Bf16)
            .pinned(pins),
    )
    .unwrap();
    let rules: Vec<&str> = plan.steps.iter().map(|s| s.rule).collect();
    let mut r = open(plan, settings).unwrap();
    let (k2, _) = parse_form_half(fname).unwrap();
    let mut rng = Noise(7);
    let codes: Vec<u8> = (0..n * k * k2 as usize / 16)
        .map(|_| rng.word() as u8)
        .collect();
    r.load_weight(0, &Weight::Packed(form, packed(k, n, 1, &codes)))
        .unwrap();
    let xs: Vec<f32> = (0..rows * k).map(|_| rng.draw()).collect();
    r.feed(&[Tensor::from_bytes(vec![rows, k], DType::Bf16, &BF16_FORM.pack(&xs)).view()])
        .unwrap();
    let steps = r.plan().steps.len();
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let total: f64 = (0..steps).map(|s| r.repeat(s, 20).unwrap()).sum();
        best = best.min(total);
    }
    format!("{:.1}\t{}", best * 1e6, rules.join("+"))
}

/// GLM-5.3 q_b and o_proj: K4 mul1, K4-K6 mul1-f16.
#[test]
#[ignore = "benchmark: needs a CUDA GPU"]
fn mul1_f16_timing() {
    let Some(settings) = cuda_runs() else {
        return;
    };
    println!("matrix\tform\trows\tus\trules");
    for (label, k, n) in [("q_b", 2048, 16384), ("o_proj", 16384, 6144)] {
        for fname in ["trellis_k4_mul1"].into_iter().chain(FORMS) {
            for rows in [1, 4, 2048] {
                println!(
                    "{label}\t{fname}\t{rows}\t{}",
                    time(&settings, fname, [k, n, rows])
                );
            }
        }
    }
}
