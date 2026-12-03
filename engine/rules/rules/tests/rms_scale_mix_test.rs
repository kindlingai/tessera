//! Lowering and parity for two-step small-batch RMS scale mix.

use tessera_rules as _;

use tessera_graph::DimName::{Experts, Hidden, Rows, TopK};
use tessera_graph::{DType, Dim, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

#[test]
fn rms_scale_mix_matches() {
    let (rows, topk, experts, width) = (2usize, 8usize, 16usize, 256usize);
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(TopK, topk as u64),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let port = |dims: &[tessera_graph::DimName], dt| Port {
        role: Role::Tokens,
        ty: TensorType::new(
            dims.iter()
                .copied()
                .map(tessera_graph::DimExpr::from)
                .collect::<Vec<_>>(),
            dt,
        ),
    };
    let [x, ids, w, tbl] = m.entry(
        EntryKind::Forward,
        [
            port(&[Rows, TopK, Hidden], DType::F32),
            port(&[Rows, TopK], DType::U32),
            port(&[Rows, TopK], DType::F32),
            port(&[Experts, Hidden], DType::F32),
        ],
    );
    let out = x.rms(1e-6).mul(&tbl.gather(&ids)).mix(1, &w);
    let g = m.finish([(Role::Logits, &out)]);

    let mut noise = Noise(97);
    let fill = |shape: Vec<usize>, n: &mut Noise| {
        let len = shape.iter().product();
        Tensor::f32(shape, (0..len).map(|_| n.draw()).collect())
    };
    let x_t = fill(vec![rows, topk, width], &mut noise);
    let id_t = Tensor::u32(
        vec![rows, topk],
        (0..rows * topk)
            .map(|i| ((i * 5 + 3) % experts) as u32)
            .collect(),
    );
    let w_t = fill(vec![rows, topk], &mut noise);
    let tbl_t = fill(vec![experts, width], &mut noise);
    let want = run(
        &g,
        &[],
        0,
        &[x_t.clone(), id_t.clone(), w_t.clone(), tbl_t.clone()],
    )
    .unwrap();

    for settings in runs() {
        for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
            let dev = Device::guess(&settings).pinned(Pins::all(form));
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            if dev.platform.limits.lanes >= 4 {
                assert!(
                    names.contains(&"rms_mix_scales") && names.contains(&"rms_scale_mix"),
                    "expected rms_scale_mix on {:?}, got {names:?}",
                    dev.platform.backend
                );
            }
            let mut exe = open(plan, &settings).unwrap();
            let got = exe
                .run(&[x_t.view(), id_t.view(), w_t.view(), tbl_t.view()])
                .unwrap();
            assert!(
                max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < tol,
                "form={} backend={:?}",
                form.name(),
                dev.platform.backend
            );
        }
    }
}

#[test]
fn rms_scale_mix_wide() {
    use tessera_lower::{Limits, Platform};

    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(TopK, 8),
        Dim::fixed(Experts, 256),
        Dim::fixed(Hidden, 8192),
    ]);
    let port = |dims: &[tessera_graph::DimName], dt| Port {
        role: Role::Tokens,
        ty: TensorType::new(
            dims.iter()
                .copied()
                .map(tessera_graph::DimExpr::from)
                .collect::<Vec<_>>(),
            dt,
        ),
    };
    let [x, ids, w, tbl] = m.entry(
        EntryKind::Forward,
        [
            port(&[Rows, TopK, Hidden], DType::F32),
            port(&[Rows, TopK], DType::U32),
            port(&[Rows, TopK], DType::F32),
            port(&[Experts, Hidden], DType::F32),
        ],
    );
    let out = x.rms(1e-6).mul(&tbl.gather(&ids)).mix(1, &w);
    let g = m.finish([(Role::Logits, &out)]);

    let mut plat = Platform::host(Limits::assumed());
    plat.backend = "cuda".into();
    plat.arch = "sm_120".into();
    plat.units = 188;
    plat.bandwidth = 1792e9;
    plat.limits.lanes = 32;
    let dev = Device::default().on(plat).pinned(Pins::all(BF16_FORM));
    for rows in [1u64, 2, 4] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"rms_mix_scales")
                && names.contains(&"rms_scale_mix")
                && !names.contains(&"rms_gather_mix"),
            "rows={rows}: {names:?}"
        );
    }
    let plan8 = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let names8: Vec<_> = plan8.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names8.contains(&"rms_gather_mix"), "rows=8: {names8:?}");
}
