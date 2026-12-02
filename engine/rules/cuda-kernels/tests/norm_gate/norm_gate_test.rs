//! Lowering selection and CUDA GPU parity tests for fused `norm_gate_cuda`.

use tessera_cuda_kernels as _;
use tessera_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Op, PathSeg, Row, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored, named};
use tessera_lower::{Device, Limits, Pins, Plan, Platform, Settings, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Port, Role};

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

#[allow(clippy::too_many_arguments)]
fn norm_gate_graph(
    heads: u64,
    width: u64,
    act: Act,
    eps: f32,
    dt: DType,
    swap_mul: bool,
    reshape_z: bool,
    expose_norm: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let rows: DimExpr = Rows.into();
    let x_ty = TensorType::new(vec![rows.clone(), heads.into(), width.into()], dt);
    let z_ty = if reshape_z {
        TensorType::new(vec![rows.clone(), (heads * width).into()], dt)
    } else {
        x_ty.clone()
    };
    let w = Norm::of(m.weight(
        &[PathSeg::Field("norm".into())],
        TensorType::new(vec![width.into()], dt),
    ));
    let [x, z_in] = m.entry(EntryKind::Forward, [port(x_ty), port(z_ty)]);
    let normed = x.rms_norm(&w, eps);
    let z = if reshape_z {
        z_in.reshape(vec![rows, heads.into(), width.into()])
    } else {
        z_in
    };
    let gate = z.act(act);
    let out = if swap_mul {
        gate.mul(&normed)
    } else {
        normed.mul(&gate)
    };
    if expose_norm {
        m.finish([(Role::Logits, &out), (Role::Logits, &normed)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn to_bf16_rne(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        ((b >> 16) as u16) | 0x0040
    } else {
        ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
    }
}

fn make_tensor(shape: Vec<usize>, dt: DType, vals: Vec<f32>) -> Tensor {
    if dt == DType::Bf16 {
        let bytes: Vec<u8> = vals
            .into_iter()
            .flat_map(|v| to_bf16_rne(v).to_le_bytes())
            .collect();
        Tensor::from_bytes(shape, DType::Bf16, &bytes)
    } else {
        Tensor::f32(shape, vals)
    }
}

fn to_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::Bf16 {
        t.bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
            .collect()
    } else {
        t.floats().unwrap().to_vec()
    }
}

fn cuda_settings() -> Option<Settings> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
}

fn open_or_skip(plan: Plan, settings: &Settings) -> Option<Box<dyn Run>> {
    open(plan, settings).ok()
}

#[allow(clippy::too_many_arguments)]
fn check_case(
    settings: &Settings,
    rows: u64,
    heads: u64,
    width: u64,
    act: Act,
    dt: DType,
    w_bf16: bool,
    o_bf16: bool,
    swap: bool,
    reshape: bool,
    seed: u64,
) -> bool {
    let flags = u8::from(dt == DType::Bf16)
        | (u8::from(w_bf16) << 1)
        | (u8::from(dt == DType::Bf16) << 2)
        | (u8::from(o_bf16) << 3);
    let want_k = match flags {
        0b0000 => "norm_gate_cuda",
        0b0010 => "norm_gate_cuda_wbf16",
        0b1111 => "norm_gate_cuda_bf16",
        _ => "norm_gate_cuda_mixed",
    };
    let want_e = match (rows * heads > 256, flags) {
        (false, 0b0000) => "ng_w1_f32",
        (false, 0b0010) => "ng_w1_wbf16",
        (false, 0b1111) => "ng_w1_bf16",
        (false, _) => "ng_w1_mixed",
        (true, 0b0000) => "ng_w4_f32",
        (true, 0b0010) => "ng_w4_wbf16",
        (true, 0b1111) => "ng_w4_bf16",
        (true, _) => "ng_w4_mixed",
    };
    let w_form: &'static dyn Stored = if w_bf16 { BF16_FORM } else { F32_FORM };
    let out_form: &'static dyn Stored = if o_bf16 { BF16_FORM } else { F32_FORM };
    let act_form: &'static dyn Stored = if dt == DType::Bf16 || o_bf16 {
        BF16_FORM
    } else {
        F32_FORM
    };
    let g = norm_gate_graph(heads, width, act, 1e-6, dt, swap, reshape, false);
    let dev = Device::guess(settings).pinned(
        Pins::default()
            .activations(act_form)
            .outputs(out_form)
            .pin("norm", w_form),
    );
    let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lower norm_gate");
    assert_eq!(
        (plan.steps.len(), plan.steps[0].rule),
        (1, "norm_gate_cuda")
    );
    assert_eq!(plan.steps[0].kernel.name(), want_k);
    assert_eq!(plan.steps[0].kernel.entry().as_ref(), want_e);
    let Some(mut runner) = open_or_skip(plan, settings) else {
        return false;
    };

    let mut rng = Noise(seed);
    let len = (rows * heads * width) as usize;
    let x_vals: Vec<f32> = (0..len).map(|_| rng.draw() * 1.5).collect();
    let z_vals: Vec<f32> = (0..len).map(|_| rng.draw() * 2.5).collect();
    let w_raw: Vec<f32> = (0..width as usize).map(|_| rng.draw()).collect();
    let w_t = make_tensor(vec![width as usize], dt, w_form.roundtrip(&w_raw));
    let x_shape = vec![rows as usize, heads as usize, width as usize];
    let z_shape = if reshape {
        vec![rows as usize, (heads * width) as usize]
    } else {
        x_shape.clone()
    };
    let x_in = make_tensor(x_shape, dt, x_vals);
    let z_in = make_tensor(z_shape, dt, z_vals);

    let g_ref = norm_gate_graph(heads, width, act, 1e-6, DType::F32, swap, reshape, false);
    let wf = Tensor::f32(w_t.shape.to_vec(), to_f32(&w_t));
    let xf = Tensor::f32(x_in.shape.to_vec(), to_f32(&x_in));
    let zf = Tensor::f32(z_in.shape.to_vec(), to_f32(&z_in));
    let ref_out = run(&g_ref, std::slice::from_ref(&wf), 0, &[xf, zf])
        .expect("interp norm_gate")
        .remove(0);

    runner.load(0, w_t.view()).expect("load norm weight");
    let gpu_out = runner
        .run(&[x_in.view(), z_in.view()])
        .expect("run norm_gate")
        .remove(0);

    let (rv, gv) = (to_f32(&ref_out), to_f32(&gpu_out));
    let bf16_io = dt == DType::Bf16 || o_bf16;
    let (tol_abs, tol_cos) = if bf16_io {
        (2e-2, 0.9999)
    } else {
        (1e-5, 0.999999)
    };
    let (max_abs, cos) = (max_abs_diff(&rv, &gv), cosine_f32(&rv, &gv));
    assert!(
        max_abs <= tol_abs && cos >= tol_cos,
        "interp mismatch ({want_e}): max_abs={max_abs:e} cos={cos:.10}"
    );

    if bf16_io {
        let plan_off = lower(&g, 0, &[(Rows, rows)], &dev.without(want_k)).expect("lower unfused");
        assert!(plan_off.steps.iter().all(|s| s.rule != "norm_gate_cuda"));
        let mut r_off = open(plan_off, settings).expect("open unfused");
        r_off.load(0, w_t.view()).expect("load unfused weight");
        let ov = to_f32(&r_off.run(&[x_in.view(), z_in.view()]).unwrap().remove(0));
        assert!(
            max_abs_diff(&ov, &gv) <= 3e-2 && cosine_f32(&ov, &gv) >= 0.9999,
            "unfused mismatch ({want_e})"
        );
    }
    true
}

#[test]
fn norm_gate_cuda_parity() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let (f, b, g, s) = (DType::F32, DType::Bf16, Act::Sigmoid, Act::Silu);
    let cases = [
        // F32 and W-BF16 paths (1-warp & 4-warp, widths 128/256, Sigmoid & SiLU).
        (1, 48, 128, g, f, false, false, false, true, 101),
        (1, 48, 128, g, f, true, false, false, true, 102),
        (1, 48, 128, s, f, false, false, true, false, 103),
        (8, 48, 128, g, f, true, false, false, true, 105),
        (2, 6, 256, g, f, false, false, false, false, 106),
        // All-BF16 paths (1-warp & 4-warp, widths 64/128/256, Sigmoid & SiLU).
        (1, 48, 128, g, b, true, true, false, true, 201),
        (8, 48, 128, g, b, true, true, false, true, 202),
        (1, 48, 128, s, b, true, true, true, true, 203),
        (2, 6, 64, s, b, true, true, true, false, 204),
        (2, 6, 256, g, b, true, true, false, false, 205),
        // Mixed F32/BF16 paths (1-warp & 4-warp).
        (1, 24, 128, g, f, true, true, false, true, 301),
        (8, 48, 128, s, b, false, false, true, false, 302),
    ];
    for (r, h, w, act, dt, wb, ob, sw, rs, seed) in cases {
        if !check_case(&settings, r, h, w, act, dt, wb, ob, sw, rs, seed) {
            return;
        }
    }
}

#[test]
fn norm_gate_bf16_rne() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let g = norm_gate_graph(1, 128, Act::Sigmoid, 0.0, DType::F32, false, false, false);
    let dev = Device::guess(&settings).pinned(
        Pins::default()
            .activations(BF16_FORM)
            .outputs(BF16_FORM)
            .pin("norm", F32_FORM),
    );
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower rne");
    assert_eq!(plan.steps[0].kernel.entry().as_ref(), "ng_w1_mixed");
    let Some(mut runner) = open_or_skip(plan, &settings) else {
        return;
    };

    // x=1, eps=0, z=100 (sigmoid=1.0 exact) => out == bf16_rne(w).
    let probes = [
        f32::from_bits(0x3f80_8000), // +1.0 + 0.5 ULP -> tie to even 0x3f80
        f32::from_bits(0x3f81_8000), // +1.0 + 1.5 ULP -> tie to even 0x3f82
        f32::from_bits(0xbf80_8000), // -1.0 - 0.5 ULP -> tie to even 0xbf80
        f32::from_bits(0xbf81_8000), // -1.0 - 1.5 ULP -> tie to even 0xbf82
        f32::from_bits(0x7f7f_0000), // max finite bf16 -> 0x7f7f
        f32::from_bits(0x7f7f_c000), // above max finite -> +inf 0x7f80
        f32::from_bits(0xff7f_c000), // below -max finite -> -inf 0xff80
        0.0f32,
    ];
    let w_vals: Vec<f32> = (0..128).map(|i| probes[i % probes.len()]).collect();
    let w_t = Tensor::f32(vec![128], w_vals.clone());
    let x_in = Tensor::f32(vec![1, 1, 128], vec![1.0; 128]);
    let z_in = Tensor::f32(vec![1, 1, 128], vec![100.0; 128]);
    runner.load(0, w_t.view()).expect("load rne");
    let got = runner.run(&[x_in.view(), z_in.view()]).unwrap().remove(0);
    for (i, (&gv, &wv)) in to_f32(&got).iter().zip(w_vals.iter()).enumerate() {
        let want = u32::from(to_bf16_rne(wv)) << 16;
        assert_eq!(gv.to_bits(), want, "bf16 RNE lane {i} ({wv:e})");
    }
}

#[test]
fn norm_gate_extreme_inputs() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let dev = Device::guess(&settings).pinned(Pins::default().pin("norm", F32_FORM));

    // Test both width=128 fast path and width=256 general loop.
    for width in [128u64, 256u64] {
        let wlen = width as usize;
        let run_one = |eps: f32, x_vals: Vec<f32>, w_vals: Vec<f32>| -> Option<Vec<f32>> {
            let g = norm_gate_graph(1, width, Act::Sigmoid, eps, DType::F32, false, false, false);
            let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower extreme");
            assert_eq!(
                (plan.steps.len(), plan.steps[0].rule),
                (1, "norm_gate_cuda")
            );
            let mut r = open_or_skip(plan, &settings)?;
            let w_t = Tensor::f32(vec![wlen], w_vals);
            let x_in = Tensor::f32(vec![1, 1, wlen], x_vals);
            let z_in = Tensor::f32(vec![1, 1, wlen], vec![0.0; wlen]);
            r.load(0, w_t.view()).expect("load extreme");
            Some(
                r.run(&[x_in.view(), z_in.view()])
                    .unwrap()
                    .remove(0)
                    .floats()
                    .unwrap()
                    .to_vec(),
            )
        };

        // Overflowing (1e20, 3e38) & underflowing/subnormal (1e-22, 1e-20, eps=0) squares.
        for &(scale, eps) in &[
            (1e20f32, 1e-6),
            (3e38f32, 1e-6),
            (1e-22f32, 0.0),
            (1e-20f32, 0.0),
        ] {
            let Some(got) = run_one(eps, vec![scale; wlen], vec![1.0; wlen]) else {
                return;
            };
            assert!(got.iter().all(|v| v.is_finite() && (*v - 0.5).abs() < 1e-5));
        }

        // Large weight stays finite without inv * w overflow.
        let Some(got_lw) = run_one(1e-6, vec![0.5; wlen], vec![3e38; wlen]) else {
            return;
        };
        assert!(
            got_lw
                .iter()
                .all(|v| v.is_finite() && (*v - 1.5e38).abs() / 1.5e38 < 1e-5)
        );

        // Single NaN propagates across the entire row.
        let mut x_nan = vec![1.0f32; wlen];
        x_nan[wlen - 7] = f32::NAN;
        assert!(
            run_one(1e-6, x_nan, vec![1.0; wlen])
                .unwrap()
                .iter()
                .all(|v| v.is_nan())
        );

        // Single +inf zeroes finite lanes and NaNs +inf.
        let mut x_inf = vec![1.0f32; wlen];
        x_inf[17] = f32::INFINITY;
        let got_inf = run_one(1e-6, x_inf, vec![1.0; wlen]).unwrap();
        assert!(got_inf[17].is_nan());
        assert!(
            got_inf
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != 17)
                .all(|(_, &v)| v == 0.0)
        );
    }
}

#[test]
fn norm_gate_reject_guards() {
    let mut plat = Platform::assumed(Limits::assumed());
    plat.backend = "cuda".into();
    plat.arch = "sm_120".into();
    let dev_bf16 = Device::stored(plat.clone(), &Settings::default())
        .unwrap()
        .pinned(Pins::default().pin("norm", BF16_FORM));

    // Exposed RmsNorm output root must not fuse.
    let g_root = norm_gate_graph(48, 128, Act::Sigmoid, 1e-6, DType::F32, false, false, true);
    let p_root = lower(&g_root, 0, &[(Rows, 1)], &dev_bf16).expect("lower root");
    assert!(p_root.steps.iter().all(|s| s.rule != "norm_gate_cuda"));

    // Non-f32/bf16 pinned activations (fp8) or weight (f16) must not fuse.
    let g_ok = norm_gate_graph(48, 128, Act::Sigmoid, 1e-6, DType::F32, false, false, false);
    let dev_fp8 = Device::stored(plat.clone(), &Settings::default())
        .unwrap()
        .pinned(Pins::default().activations(FP8_FORM).pin("norm", BF16_FORM));
    assert!(
        lower(&g_ok, 0, &[(Rows, 1)], &dev_fp8)
            .unwrap()
            .steps
            .iter()
            .all(|s| s.rule != "norm_gate_cuda")
    );

    let dev_f16 = Device::stored(plat, &Settings::default())
        .unwrap()
        .pinned(Pins::default().pin("norm", named("f16").expect("f16 form")));
    assert!(
        lower(&g_ok, 0, &[(Rows, 1)], &dev_f16)
            .unwrap()
            .steps
            .iter()
            .all(|s| s.rule != "norm_gate_cuda")
    );

    // Negative or NaN eps must not fuse.
    for bad_eps in [-1e-6f32, f32::NAN] {
        let mut g_eps = g_ok.clone();
        for node in &mut g_eps.nodes {
            if matches!(node.op, Op::Row(Row(ref s)) if matches!(s.as_slice(), [Stage::RmsNorm { .. }]))
            {
                node.op = Op::Row(Row(vec![Stage::RmsNorm { eps: bad_eps }]));
            }
        }
        assert!(
            lower(&g_eps, 0, &[(Rows, 1)], &dev_bf16)
                .unwrap()
                .steps
                .iter()
                .all(|s| s.rule != "norm_gate_cuda")
        );
    }
}
