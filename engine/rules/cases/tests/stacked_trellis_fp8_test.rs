//! Stacked trellis MXFP8 prefill plan, compile, and CUDA parity tests.

use tessera_cuda_stacked_trellis as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, F16, Graph, Op, View};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Compute, Device, Limits, Source, Weight, lower};
use tessera_mem::trellis::{self, INPUT_SIDE, alloc_packed};
use tessera_rule_cases::testing::cuda::compile_zero_spill;
use tessera_rule_cases::testing::stacked::{add_w, d3, finish, perm, rsh, ty};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs::push_node};

const FORM: &str = "trellis_k4_mul1_f16_rot";

fn gb10(io: &'static dyn Load) -> Device {
    let p = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_121".into(),
        name: "GB10".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
    });
    Device::default()
        .on(p)
        .pinned(Pins::all(named(FORM).unwrap()).activations(io).outputs(io))
        .with_compute(Compute::Bf16)
}

fn graph(
    b: u64,
    br: u64,
    k: u64,
    slice: Option<(u64, u64)>,
    pm: bool,
    dt: DType,
    max: u64,
) -> Graph {
    let n = slice.map_or(br, |(_, l)| l);
    let mut g = Graph::new(vec![Dim::bounded(Rows, max)]);
    let in_ty = ty(dt, if pm { d3(Rows, b, k) } else { d3(b, Rows, k) });
    let mut x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        in_ty.clone(),
    );
    let wl = add_w(&mut g, ty(DType::F32, vec![(b * br).into(), k.into()]));
    let mut w = rsh(&mut g, wl, ty(DType::F32, d3(b, br, k)));
    if let Some((start, len)) = slice {
        let op = Op::View(View::Slice {
            axis: 1,
            start: start.into(),
            len: len.into(),
        });
        w = push_node(&mut g, op, vec![w], ty(DType::F32, d3(b, len, k)));
    }
    if pm {
        x = perm(&mut g, x, vec![1, 0, 2], dt, d3(b, Rows, k));
    }
    let mut out = push_node(&mut g, Op::Matmul, vec![x, w], ty(dt, d3(b, Rows, n)));
    if pm {
        out = perm(&mut g, out, vec![1, 0, 2], dt, d3(Rows, b, n));
    }
    finish(&mut g, vec![in_ty], out);
    g
}

fn pack_w(n: usize, k: usize, side: u32, rng: &mut Noise) -> Weight {
    let code = n * k / 2;
    let mut b = alloc_packed(k, n, side, code + 2 * k + 2 * n);
    let mut s = 0x9E37_79B9u32 ^ side;
    for byte in &mut b[trellis::HEAD..trellis::HEAD + code] {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *byte = (s >> 16) as u8;
    }
    for dst in b[trellis::HEAD + code..].as_chunks_mut::<2>().0 {
        let v = if rng.draw() >= 0.0 { 1.0f32 } else { -1.0 };
        *dst = F16::from(v).0.to_le_bytes();
    }
    Weight::Packed(named(FORM).unwrap(), b)
}

#[test]
fn fp8_plan_refusal() {
    let g = graph(4, 1024, 4096, Some((128, 512)), true, DType::Bf16, 16384);
    let d = gb10(BF16_FORM);
    let mut off = d.clone();
    off.knobs
        .parse("cuda_stacked_trellis:prefill_fp8=0")
        .unwrap();
    let mut on = d.clone();
    on.knobs
        .parse("cuda_stacked_trellis:prefill_fp8=1")
        .unwrap();
    let mut low = on.clone();
    low.knobs
        .parse("cuda_stacked_trellis:prefill_fp8_min_rows=2048")
        .unwrap();
    for rows in [1, 1024, 2048, 2049, 4095, 4096, 4097, 8192] {
        let a = lower(&g, 0, &[(Rows, rows)], &d).unwrap();
        let b = lower(&g, 0, &[(Rows, rows)], &off).unwrap();
        assert_eq!(
            (&a.steps, &a.buffers, a.scratch()),
            (&b.steps, &b.buffers, b.scratch())
        );
        let c = lower(&g, 0, &[(Rows, rows)], &on).unwrap();
        if rows >= 4096 && rows % 128 == 0 {
            assert_eq!(c.steps.len(), 2);
            assert_eq!(c.steps[0].kernel.source().entry(), "sttr_fp8_prep_v1");
            assert_eq!(c.steps[1].kernel.source().entry(), "sttr_fp8_mma_v1");
            assert_eq!(c.steps[0].write.bytes(), 4 * rows as usize * 4096 * 17 / 16);
        } else {
            assert_eq!((&a.steps, &a.buffers), (&c.steps, &c.buffers));
        }
        let e = lower(&g, 0, &[(Rows, rows)], &low).unwrap();
        assert_eq!(
            e.steps.len(),
            if rows >= 2048 && rows % 128 == 0 {
                2
            } else {
                1
            }
        );
    }
}

fn check_fp8_spills(arch: &str) {
    for (io, dt) in [(BF16_FORM, DType::Bf16), (F32_FORM, DType::F32)] {
        let mut d = gb10(io);
        d.knobs.parse("cuda_stacked_trellis:prefill_fp8=1").unwrap();
        let p = lower(
            &graph(4, 1024, 4096, Some((128, 512)), true, dt, 8192),
            0,
            &[(Rows, 8192)],
            &d,
        )
        .unwrap();
        let Source::Fixed { entry, text } = p.steps[0].kernel.source() else {
            panic!("cuda")
        };
        let err = compile_zero_spill(arch, &format!("{entry}_{}", io.name()), text[Backend::Cuda])
            .unwrap();
        assert!(err.contains("Function properties for sttr_fp8_prep_v1"));
        assert!(err.contains("Function properties for sttr_fp8_mma_v1"));
        eprintln!("ARCH={arch} IO={}\n{err}", io.name());
    }
}

#[test]
#[ignore = "offline CUDA compiler gate"]
fn fp8_sm121_spills() {
    check_fp8_spills("sm_121a");
}

#[test]
#[ignore = "offline CUDA compiler gate"]
fn fp8_sm120_spills() {
    check_fp8_spills("sm_120a");
}

#[test]
fn fp8_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let p = lower(
        &graph(1, 128, 128, None, false, DType::F32, 128),
        0,
        &[(Rows, 1)],
        &Device::guess(&s),
    )
    .unwrap();
    let plat = open(p, &s).unwrap().platform();
    if plat.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let form = named(FORM).unwrap();
    let mut rng = Noise(0xF810_2710);
    let cases = [
        (3, 512, 512, Some((128, 256)), 4096, 0, true, BF16_FORM),
        (
            3,
            512,
            512,
            Some((128, 256)),
            4096,
            INPUT_SIDE,
            true,
            BF16_FORM,
        ),
        (3, 512, 512, Some((128, 256)), 4096, 0, false, F32_FORM),
        (
            3,
            512,
            512,
            Some((128, 256)),
            4096,
            INPUT_SIDE,
            false,
            F32_FORM,
        ),
        (2, 1024, 1024, None, 2048, INPUT_SIDE, true, BF16_FORM),
    ];
    for (b, br, k, sl, rows, side, pm, io) in cases {
        let dt = if io.name() == "bf16" {
            DType::Bf16
        } else {
            DType::F32
        };
        let w = pack_w(b * br, k, side, &mut rng);
        let x = io.roundtrip(
            &(0..b * rows * k)
                .map(|_| rng.draw() * 0.5)
                .collect::<Vec<_>>(),
        );
        let sg = graph(b as u64, br as u64, k as u64, sl, pm, dt, rows as u64);
        let base = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(form).activations(io).outputs(io))
            .with_compute(Compute::Bf16);
        let mut fp8 = base.clone();
        fp8.knobs
            .parse("cuda_stacked_trellis:prefill_fp8=1")
            .unwrap();
        fp8.knobs
            .parse("cuda_stacked_trellis:prefill_fp8_min_rows=2048")
            .unwrap();
        let (pb, pf) = (
            lower(&sg, 0, &[(Rows, rows as u64)], &base).unwrap(),
            lower(&sg, 0, &[(Rows, rows as u64)], &fp8).unwrap(),
        );
        assert_eq!(
            (pf.steps.len(), pf.steps[1].kernel.source().entry()),
            (2, "sttr_fp8_mma_v1")
        );
        let sh = if pm {
            vec![rows, b, k]
        } else {
            vec![b, rows, k]
        };
        let xt = if dt == DType::Bf16 {
            Tensor::from_bytes(sh, dt, &BF16_FORM.pack(&x))
        } else {
            Tensor::f32(sh, x)
        };
        let (mut eb, mut ef) = (open(pb, &s).unwrap(), open(pf, &s).unwrap());
        eb.load_weight(0, &w).unwrap();
        ef.load_weight(0, &w).unwrap();
        let vals = |t: &Tensor| {
            if t.dtype() == DType::Bf16 {
                BF16_FORM.unpack_all(t.bytes())
            } else {
                t.floats().unwrap().to_vec()
            }
        };
        let (vb, vf) = (
            vals(&eb.run(&[xt.view()]).unwrap()[0]),
            vals(&ef.run(&[xt.view()]).unwrap()[0]),
        );
        let (mut dot, mut aa, mut bb, mut err, mut max_a) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &c) in vf.iter().zip(&vb) {
            let (a, c) = (f64::from(a), f64::from(c));
            dot += a * c;
            aa += a * a;
            bb += c * c;
            err += (a - c) * (a - c);
            max_a = max_a.max((a - c).abs());
        }
        let (cos, rel) = (dot / (aa * bb).sqrt(), (err / bb).sqrt());
        eprintln!(
            "FP8_PARITY rows={rows} side={side} pm={pm} io={} cos={cos:.7} rel={rel:.6} max_abs={max_a:.5}",
            io.name()
        );
        assert!(
            cos >= 0.998 && rel <= 0.06,
            "cos={cos} rel={rel} max_abs={max_a}"
        );
    }
}
