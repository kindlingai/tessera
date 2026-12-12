//! Fused 4-stream mHC RMSNorm + 24-col projection lowering and parity tests.

use tessera_cuda_kernels as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{DType, Dim, DimName, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Pins, Settings, form::BF16_FORM, form::F32_FORM, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Port, Vector, Weights};

use DimName::{Hidden, Rows};

const HC: DimName = DimName::named("Hc");
const PROJ: DimName = DimName::named("Proj");
const SCALES: DimName = DimName::named("Scales");
const KP: &str = "cuda_mhc_rms_proj";
const KW: &str = "cuda_mhc_rms_wide";

#[derive(Weights)]
struct RmsProjW {
    #[shape(HC * Hidden, PROJ)]
    fn_w: Linear,
    #[shape(SCALES)]
    scale: Vector,
    #[shape(PROJ)]
    base: Vector,
}

fn rms_proj_graph(rows: u64, hidden: u64) -> Graph {
    let d = Dim::fixed;
    let dims = vec![
        d(Rows, rows),
        d(HC, 4),
        d(Hidden, hidden),
        d(PROJ, 24),
        d(SCALES, 3),
    ];
    let m = Model::new(dims);
    let w: RmsProjW = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, HC, Hidden], DType::F32);
    let p = Port {
        role: Role::Logits,
        ty,
    };
    let [hyper] = m.entry(EntryKind::Forward, [p]);
    let flat = hyper.scale(1.0).reshape(vec![Rows.into(), HC * Hidden]);
    let proj = flat.rms(1e-6).matmul(&w.fn_w);
    let sc = w.scale.stored().scale(1.0);
    let s = |i, n| sc.slice(0, i, 1u64).expand(0, n);
    let mult = s(0, 4).concat(&s(1, 4)).concat(&s(2, 16));
    m.finish([(Role::Logits, &proj.mul(&mult).add_vector(&w.base))])
}

#[test]
fn mhc_rms_proj_lowers() {
    let p = Platform::preset("cuda", "sm_121").unwrap();
    let df = Device::guess(&Settings::default()).on(p.clone());
    let db = Device::guess(&Settings::default())
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM))
        .on(p);
    let cases = [
        (1, 64, &db, KP, KW),
        (16, 64, &db, KP, KW),
        (512, 4096, &db, KW, KP),
        (2048, 4096, &db, KW, KP),
        (513, 64, &db, KW, KP),
        (2048, 4096, &df, KP, KW),
    ];
    for (r, h, dev, want, other) in cases {
        let plan = lower(&rms_proj_graph(r, h), 0, &[], dev).unwrap();
        let ks: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            ks.contains(&want) && !ks.contains(&other),
            "r={r} h={h}: {ks:?}"
        );
    }
}

#[test]
fn mhc_rms_proj_parity() {
    let Some(s) = cuda_settings() else { return };
    let mut rng = Noise(0x51A0_0042);
    let mut f = |sh: &[usize], sc: f32| {
        let n: usize = sh.iter().product();
        Tensor::f32(sh.to_vec(), (0..n).map(|_| rng.draw() * sc).collect())
    };
    for (form, mad, cos) in [(F32_FORM, 2e-4, 0.999999), (BF16_FORM, 3e-2, 0.9998)] {
        let dev = Device::guess(&s).pinned(Pins::all(form).activations(form));
        let (mut saw_p, mut saw_w) = (false, false);
        for rows in [1usize, 4, 33, 513, 4096] {
            let g = rms_proj_graph(rows as u64, 64);
            let ws = [f(&[24, 256], 0.25), f(&[3], 0.5), f(&[24], 0.5)];
            let xs = [f(&[rows, 4, 64], 0.5)];
            let plan = lower(&g, 0, &[], &dev).unwrap();
            let ks: Vec<&str> = plan.steps.iter().map(|st| st.kernel.name()).collect();
            let (hp, hw) = (ks.contains(&KP), ks.contains(&KW));
            assert!(hp ^ hw, "rows={rows} {}: {ks:?}", form.name());
            (saw_p, saw_w) = (saw_p || hp, saw_w || hw);
            let mut rt = open(plan, &s).unwrap();
            for (i, w) in ws.iter().enumerate() {
                rt.load(i as u32, w.view()).unwrap();
            }
            let got = rt.run(&[xs[0].view()]).unwrap();
            let want = run(&g, &ws, 0, &xs).unwrap();
            let (gv, wv) = (got[0].view().to_f32().unwrap(), want[0].floats().unwrap());
            let (mg, cg) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
            assert!(
                gv.iter().all(|v| v.is_finite()) && mg <= mad && cg >= cos,
                "{rows} {}: mad={mg} cos={cg}",
                form.name()
            );
        }
        assert!(saw_p && (form.name() != "bf16" || saw_w));
    }
}
