//! Parity and lowering tests for fused coalesced GroupNorm.

use tessera_fused as _;
use tessera_graph::DimName::Seqs;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Port, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Cache, Device, Pins, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Role};

const EPS: f32 = 1e-6;

fn gn_graph(seqs: u64, pixels: u64, groups: u64, per: u64, silu: bool, dyn_seq: bool) -> Graph {
    let width = groups * per;
    let seq_dim = if dyn_seq {
        Dim::bounded(Seqs, seqs)
    } else {
        Dim::fixed(Seqs, seqs)
    };
    let m = Model::new(vec![seq_dim]);
    let [x, w, b] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new(
                    vec![DimExpr::from(Seqs), pixels.into(), width.into()],
                    DType::F32,
                ),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(vec![DimExpr::from(width)], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(vec![DimExpr::from(width)], DType::F32),
            },
        ],
    );
    // Scaling by one turns inputs into activations under form pins.
    let [x, w, b] = [x, w, b].map(|t| t.scale(1.0));
    let split = x
        .reshape(vec![Seqs.into(), pixels.into(), groups.into(), per.into()])
        .permute(&[0, 2, 1, 3]);
    let rows = split
        .reshape(vec![Seqs.into(), groups.into(), (pixels * per).into()])
        .center()
        .rms(EPS);
    let back = rows
        .reshape(vec![Seqs.into(), groups.into(), pixels.into(), per.into()])
        .permute(&[0, 2, 1, 3])
        .reshape(vec![Seqs.into(), pixels.into(), width.into()]);
    let out = back.mul(&w).add(&b);
    let out = if silu { out.act(Act::Silu) } else { out };
    m.finish([(Role::Logits, &out)])
}

fn fill(shape: Vec<usize>, bias: f32, form: &'static dyn Stored, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * 0.5 + bias).collect();
    if form.name() == "f32" {
        Tensor::f32(shape, raw)
    } else {
        Tensor::f32(shape, form.unpack_all(&form.pack(&raw)))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    seqs: usize,
    pixels: usize,
    groups: usize,
    per: usize,
    silu: bool,
    bias: f32,
    form: &'static dyn Stored,
    rng: &mut Noise,
) {
    let width = groups * per;
    let g = gn_graph(
        seqs as u64,
        pixels as u64,
        groups as u64,
        per as u64,
        silu,
        false,
    );
    let want_name = if silu {
        "group_norm_silu"
    } else {
        "group_norm"
    };
    let inputs = [
        fill(vec![seqs, pixels, width], bias, form, rng),
        fill(vec![width], 1.0, form, rng),
        fill(vec![width], 0.0, form, rng),
    ];
    let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let pins = Pins::all(F32_FORM).activations(form);
    for s in runs() {
        let dev = Device::guess(&s).pinned(pins.clone());
        let plan = lower(&g, 0, &[], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
        assert!(
            names.contains(&want_name) && !names.contains(&"strided"),
            "expected {want_name} without strided, got {names:?}"
        );
        let mut runner = open(plan, &s).unwrap();
        let got = runner.run(&views).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
        let tol = if form.name() == "f32" { 2e-4 } else { 3e-2 };
        assert!(
            diff < tol,
            "s={seqs} p={pixels} g={groups}x{per} silu={silu} {}: diff={diff}",
            form.name()
        );
    }
}

#[test]
fn group_norm_parity() {
    let mut rng = Noise(909);
    for form in [F32_FORM, BF16_FORM] {
        run_case(1, 256, 32, 4, true, 0.0, form, &mut rng);
        run_case(1, 1024, 32, 16, false, 0.0, form, &mut rng);
        run_case(2, 130, 8, 8, true, 0.0, form, &mut rng);
        run_case(1, 65, 4, 3, true, 0.0, form, &mut rng);
    }
    run_case(1, 512, 32, 8, false, 10.0, F32_FORM, &mut rng);
}

#[test]
fn group_norm_large_mean() {
    let (pixels, groups, per) = (512usize, 32usize, 8usize);
    let width = groups * per;
    let g = gn_graph(1, pixels as u64, groups as u64, per as u64, false, false);
    let mut rng = Noise(2026);
    let x = fill(vec![1, pixels, width], 1000.0, F32_FORM, &mut rng);
    let w = fill(vec![width], 1.0, F32_FORM, &mut rng);
    let b = fill(vec![width], 0.0, F32_FORM, &mut rng);
    let (xf, wf, bf) = (
        x.floats().unwrap(),
        w.floats().unwrap(),
        b.floats().unwrap(),
    );
    let mut want = vec![0.0f32; xf.len()];
    let n = (pixels * per) as f64;
    for grp in 0..groups {
        let mut mean = 0.0f64;
        for p in 0..pixels {
            for k in 0..per {
                mean += xf[p * width + grp * per + k] as f64;
            }
        }
        mean /= n;
        let mut var = 0.0f64;
        for p in 0..pixels {
            for k in 0..per {
                let d = xf[p * width + grp * per + k] as f64 - mean;
                var += d * d;
            }
        }
        let inv = 1.0 / (var / n + EPS as f64).sqrt();
        for p in 0..pixels {
            for k in 0..per {
                let c = grp * per + k;
                let idx = p * width + c;
                want[idx] = ((xf[idx] as f64 - mean) * inv * wf[c] as f64 + bf[c] as f64) as f32;
            }
        }
    }
    let views = [x.view(), w.view(), b.view()];
    for s in runs() {
        let plan = lower(&g, 0, &[], &Device::guess(&s)).unwrap();
        let mut r = open(plan, &s).unwrap();
        let got = r.run(&views).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), &want);
        assert!(diff < 2e-3, "large-mean f64 diff={diff}");
    }
}

#[test]
fn group_norm_dynamic_seqs() {
    let (max_s, live_s, pixels, groups, per) = (4usize, 2usize, 64usize, 8usize, 4usize);
    let width = groups * per;
    let g = gn_graph(
        max_s as u64,
        pixels as u64,
        groups as u64,
        per as u64,
        true,
        true,
    );
    let mut rng = Noise(1234);
    let full = fill(vec![live_s, pixels, width], 0.0, F32_FORM, &mut rng);
    let w = fill(vec![width], 1.0, F32_FORM, &mut rng);
    let b = fill(vec![width], 0.0, F32_FORM, &mut rng);
    let want = run(&g, &[], 0, &[full.clone(), w.clone(), b.clone()])
        .unwrap()
        .remove(0);
    for s in runs() {
        let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(BF16_FORM));
        let plan = Cache::default()
            .upto(&g, 0, &[(Seqs, max_s as u64)], &[Seqs], &dev)
            .unwrap()
            .0
            .clone();
        let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
        assert!(
            names.contains(&"group_norm_silu") && !names.contains(&"strided"),
            "missing group_norm_silu: {names:?}"
        );
        let cap_s = plan.inputs[0].len / (pixels * width);
        let mut x_pad = vec![0.0f32; cap_s * pixels * width];
        let src = full.floats().unwrap();
        x_pad[..src.len()].copy_from_slice(src);
        let pad_t = Tensor::f32(vec![cap_s, pixels, width], x_pad);
        let mut runner = open(plan, &s).unwrap();
        runner.bind(Seqs, live_s as u32);
        let got = runner
            .run(&[pad_t.view(), w.view(), b.view()])
            .unwrap()
            .remove(0);
        let got_live = &got.floats().unwrap()[..live_s * pixels * width];
        let diff = max_abs_diff(got_live, want.floats().unwrap());
        assert!(diff < 3e-2, "dynamic seqs diff={diff}");
    }
}
