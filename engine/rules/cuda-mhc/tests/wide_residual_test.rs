//! Fused multi-stream wide-residual lowering and CUDA parity tests.

use tessera_cuda_mhc as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Backend, Device, Pins, Settings, Source, knob_faults, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_rule_cases::testing::{gpu_runs, tuned};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Model, Norm, Port, Tensor as TrTensor, Vector, Weights};

use DimName::{Hidden, Rows};
const STREAMS: DimName = DimName::named("Streams");
const K_READ: &str = "cuda_wide_read";
const K_READ_NORM: &str = "cuda_wide_read_norm";
const K_WRITE: &str = "cuda_wide_write";
const K_FUSED: &str = "cuda_wide_write_read_norm";
const R_READ: &str = "rocm_wide_read";
const R_READ_NORM: &str = "rocm_wide_read_norm";
const R_WRITE: &str = "rocm_wide_write";
const R_FUSED: &str = "rocm_wide_write_read_norm";

#[derive(Weights)]
struct WideW {
    #[shape(STREAMS)]
    read_logit: Vector,
    #[shape(STREAMS)]
    write_logit: Vector,
    #[shape(STREAMS)]
    retention_logit: Vector,
    #[shape(Hidden)]
    gain: Norm,
}

fn port(s: Shape) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(s, DType::F32),
    }
}

fn wide_read(streams: &TrTensor, logit: &Vector) -> TrTensor {
    let w = logit
        .stored()
        .act(Act::Sigmoid)
        .reshape(vec![1u64.into(), STREAMS.into()])
        .expand(0, Rows);
    streams.mix(1, &w)
}

fn wide_write(
    streams: &TrTensor,
    upd: &TrTensor,
    w_logit: &Vector,
    r_logit: &Vector,
    max_forget: f32,
) -> TrTensor {
    let w = w_logit
        .stored()
        .act(Act::Sigmoid)
        .scale(2.0)
        .reshape(vec![1u64.into(), STREAMS.into(), 1u64.into()])
        .expand(0, Rows)
        .expand(2, Hidden);
    let ret = r_logit
        .stored()
        .scale(-1.0)
        .act(Act::Sigmoid)
        .scale(-max_forget)
        .shift(1.0)
        .reshape(vec![1u64.into(), STREAMS.into(), 1u64.into()])
        .expand(0, Rows)
        .expand(2, Hidden);
    let u = upd
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, STREAMS);
    streams.mul(&ret).add(&u.mul(&w))
}

#[derive(Clone, Copy)]
enum Mode {
    Read,
    ReadNorm,
    Write,
    FusedSingle,
    FusedMulti,
    FusedFanOut,
}

fn wide_graph(rows: u64, streams: u64, dim: u64, mode: Mode) -> Graph {
    let dims = [(Rows, rows), (STREAMS, streams), (Hidden, dim)]
        .into_iter()
        .map(|(n, v)| Dim::fixed(n, v))
        .collect();
    let m = Model::new(dims);
    let w: WideW = tessera_trace::declare(&m);
    let p_s = port([Rows, STREAMS, Hidden].into());
    let p_u = port([Rows, Hidden].into());
    match mode {
        Mode::Read => {
            let [s] = m.entry(EntryKind::Forward, [p_s]);
            let y = wide_read(&s.scale(1.0), &w.read_logit);
            m.finish([(Role::Logits, &y)])
        }
        Mode::ReadNorm => {
            let [s] = m.entry(EntryKind::Forward, [p_s]);
            let y = wide_read(&s.scale(1.0), &w.read_logit).rms_norm(&w.gain, 1e-5);
            m.finish([(Role::Logits, &y)])
        }
        Mode::Write => {
            let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
            let next = wide_write(
                &s.scale(1.0),
                &u.scale(1.0),
                &w.write_logit,
                &w.retention_logit,
                0.1,
            );
            m.finish([(Role::Logits, &next)])
        }
        Mode::FusedSingle => {
            let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
            let next = wide_write(
                &s.scale(1.0),
                &u.scale(1.0),
                &w.write_logit,
                &w.retention_logit,
                0.1,
            );
            let y = wide_read(&next, &w.read_logit).rms_norm(&w.gain, 1e-5);
            m.finish([(Role::Logits, &y)])
        }
        Mode::FusedMulti => {
            let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
            let next = wide_write(
                &s.scale(1.0),
                &u.scale(1.0),
                &w.write_logit,
                &w.retention_logit,
                0.1,
            );
            let y = wide_read(&next, &w.read_logit).rms_norm(&w.gain, 1e-5);
            m.finish([(Role::Logits, &y), (Role::Logits, &next.scale(1.0))])
        }
        Mode::FusedFanOut => {
            let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
            let pre = s.scale(1.0);
            let short = wide_read(&pre, &w.retention_logit).rms_norm(&w.gain, 1e-5);
            let next = wide_write(&pre, &u.scale(1.0), &w.write_logit, &w.retention_logit, 0.1);
            let post = wide_read(&next, &w.read_logit).rms_norm(&w.gain, 1e-5);
            m.finish([
                (Role::Logits, &short),
                (Role::Logits, &post),
                (Role::Logits, &next.scale(1.0)),
            ])
        }
    }
}

fn draw(r: &mut Noise, sh: &[usize], sc: f32) -> Tensor {
    let n: usize = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| r.draw() * sc).collect())
}

fn wide_weights(r: &mut Noise, streams: usize, dim: usize) -> Vec<Tensor> {
    vec![
        draw(r, &[streams], 0.8),
        draw(r, &[streams], 0.8),
        draw(r, &[streams], 0.8),
        draw(r, &[dim], 0.5),
    ]
}

fn planned_kernels(g: &Graph, dev: &Device) -> Vec<&'static str> {
    let plan = lower(g, 0, &[], dev).expect("lower wide_residual");
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn check_plans(dev: &Device, ks: [&str; 4]) {
    for (mode, dim, want) in [
        (Mode::Read, 3072, ks[0]),
        (Mode::ReadNorm, 3072, ks[1]),
        (Mode::Write, 3072, ks[2]),
        (Mode::FusedSingle, 3072, ks[3]),
        (Mode::FusedMulti, 3072, ks[3]),
        (Mode::FusedMulti, 5632, ks[3]),
        (Mode::FusedMulti, 8192, ks[3]),
    ] {
        let got = planned_kernels(&wide_graph(4, 3, dim, mode), dev);
        assert!(got.contains(&want), "dim={dim} want={want} got={got:?}");
    }
}

#[test]
fn wide_residual_plans() {
    let dev = Device::guess(&Settings::default())
        .on(Platform::preset("cuda", "sm_121").expect("sm_121"))
        .pinned(Pins::all(BF16_FORM));
    check_plans(&dev, [K_READ, K_READ_NORM, K_WRITE, K_FUSED]);
}

fn check_gpu(
    g: &Graph,
    dev: &Device,
    s: &Settings,
    weights: &[Tensor],
    inputs: &[Tensor],
    (max_diff, min_cos): (f32, f32),
) -> Vec<&'static str> {
    let plan = lower(g, 0, &[], dev).expect("lower");
    let names = plan.steps.iter().map(|st| st.kernel.name()).collect();
    let mut sess = open(plan, s).expect("open");
    for (idx, wt) in weights.iter().enumerate() {
        sess.load(idx as u32, wt.view()).expect("load weight");
    }
    let refs: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let actual = sess.run(&refs).expect("run gpu");
    let expected = run(g, weights, 0, inputs).expect("run interp");
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        let gv = got.view().to_f32().expect("gpu f32");
        let wv = want.floats().expect("ref f32");
        let (diff, cos) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
        assert!(
            gv.iter().all(|v| v.is_finite()) && diff <= max_diff && cos >= min_cos,
            "diff={diff} cos={cos}"
        );
    }
    names
}

fn run_case(
    rng: &mut Noise,
    s: &Settings,
    dev: &Device,
    (mode, rows, dim, want): (Mode, usize, usize, &str),
    tol: (f32, f32),
) {
    let w = wide_weights(rng, 3, dim);
    let s_in = draw(rng, &[rows, 3, dim], 0.5);
    let xs = match mode {
        Mode::Read | Mode::ReadNorm => vec![s_in],
        _ => vec![s_in, draw(rng, &[rows, dim], 0.5)],
    };
    let g = wide_graph(rows as u64, 3, dim as u64, mode);
    let ks = check_gpu(&g, dev, s, &w, &xs, tol);
    assert!(ks.contains(&want), "dim={dim} want={want} got={ks:?}");
}

#[test]
fn wide_residual_parity() {
    let Some(s) = cuda_settings() else { return };
    let mut rng = Noise(0x51A0_0777);
    for (form, tol) in [(F32_FORM, (5e-5, 0.999999)), (BF16_FORM, (3e-2, 0.9998))] {
        let dev = Device::guess(&s).pinned(Pins::all(form));
        for case in [
            (Mode::Read, 1usize, 128usize, K_READ),
            (Mode::ReadNorm, 4, 3072, K_READ_NORM),
            (Mode::Write, 4, 3072, K_WRITE),
            (Mode::FusedSingle, 1, 3072, K_FUSED),
            (Mode::FusedMulti, 4, 3072, K_FUSED),
            (Mode::FusedMulti, 2, 5632, K_FUSED),
            (Mode::FusedMulti, 2, 8192, K_FUSED),
        ] {
            run_case(&mut rng, &s, &dev, case, tol);
        }
    }
}

#[test]
fn rocm_wide_residual_plans() {
    let cu = include_str!("../src/wide_residual.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let dev = Device::guess(&Settings::default())
        .on(Platform::preset("rocm", "gfx1151").expect("gfx1151"))
        .pinned(Pins::all(BF16_FORM));
    check_plans(&dev, [R_READ, R_READ_NORM, R_WRITE, R_FUSED]);
    let fan = planned_kernels(&wide_graph(2048, 3, 3072, Mode::FusedFanOut), &dev);
    assert!(
        fan.contains(&R_READ_NORM) && fan.contains(&R_FUSED) && !fan.contains(&R_WRITE),
        "fan={fan:?}"
    );
    let g = wide_graph(1, 3, 3072, Mode::FusedMulti);
    let d1 = tuned(
        &dev,
        &[
            "rocm_wide_residual:waves64=8",
            "rocm_wide_residual:cache_slots=2",
            "rocm_wide_residual:waves_per_eu=4",
        ],
    );
    let [p0, p1] = [&dev, &d1].map(|d| lower(&g, 0, &[], d).expect("lower"));
    let [s0, s1] = [&p0, &p1].map(|p| p.steps.iter().find(|s| s.kernel.name() == R_FUSED).unwrap());
    let Source::Fixed { text, .. } = s1.kernel.source() else {
        panic!("expected fixed source");
    };
    let src = text[Backend::Rocm];
    assert!(
        src.contains("#define WR_THREADS 512\n")
            && src.contains("#define WR_CACHE_SLOTS 2\n")
            && src.contains("#define ROCM_WR_WAVES 4\n")
            && s0.kernel.load_key() != s1.kernel.load_key()
    );
}

#[test]
fn rocm_wide_residual_parity() {
    let Some(s) = gpu_runs(Backend::Rocm) else {
        return;
    };
    let (mut rng, base) = (Noise(0x51A0_0777), Device::guess(&s));
    for (form, tol) in [(F32_FORM, (5e-5, 0.999999)), (BF16_FORM, (3e-2, 0.9998))] {
        let dev = base.clone().pinned(Pins::all(form));
        let d_alt = tuned(
            &dev,
            &[
                "rocm_wide_residual:waves64=8",
                "rocm_wide_residual:cache_slots=2",
            ],
        );
        for (mode, rows, dim, alt, want) in [
            (Mode::Read, 1usize, 128usize, false, R_READ),
            (Mode::ReadNorm, 4, 3072, false, R_READ_NORM),
            (Mode::ReadNorm, 2, 5632, false, R_READ_NORM),
            (Mode::Write, 4, 3072, false, R_WRITE),
            (Mode::FusedSingle, 1, 3072, false, R_FUSED),
            (Mode::FusedMulti, 132, 3072, false, R_FUSED),
            (Mode::FusedMulti, 2, 5632, false, R_FUSED),
            (Mode::FusedMulti, 2, 8192, false, R_FUSED),
            (Mode::FusedFanOut, 4, 3072, false, R_FUSED),
            (Mode::FusedMulti, 4, 3072, true, R_FUSED),
        ] {
            let d = if alt { &d_alt } else { &dev };
            run_case(&mut rng, &s, d, (mode, rows, dim, want), tol);
        }
    }
}
