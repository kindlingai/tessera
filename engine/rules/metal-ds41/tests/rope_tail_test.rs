//! Metal partial-RoPE tail lowering and parity tests.

use tessera_kernels as _;
use tessera_metal_ds41 as _;

use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, Device, Pins, Plan, Platform, Settings, lower};
use tessera_rule_cases::testing::rope_tail::rope_graph;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};

fn metal_settings() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

fn assert_tail_plan(plan: &Plan, shared: bool, tag: &str) {
    let want = if shared {
        "metal_rope_tail_copy"
    } else {
        "metal_rope_tail_inplace"
    };
    let steps: Vec<_> = plan
        .steps
        .iter()
        .map(|s| (s.rule, s.kernel.name(), s.site.clone()))
        .collect();
    let tail: Vec<_> = plan
        .steps
        .iter()
        .filter(|s| s.rule == "metal_rope_tail")
        .collect();
    assert_eq!(tail.len(), 1, "{tag}: {steps:?}");
    assert_eq!(tail[0].kernel.name(), want, "{tag}: {steps:?}");
    assert!(
        plan.steps
            .iter()
            .all(|s| s.rule == "metal_rope_tail"
                || (s.rule == "map" && s.site.as_deref() == Some("n3"))),
        "{tag}: {steps:?}"
    );
}

fn rope_tail_forms() -> [(Option<u64>, u64, u64, Option<u64>); 4] {
    [
        (Some(64), 448, 64, None),
        (Some(32), 64, 64, None),
        (Some(32), 64, 64, Some(3)),
        (None, 448, 64, None),
    ]
}

fn build_inputs(
    rng: &mut Noise,
    heads: Option<u64>,
    (nope, rope, sl): (u64, u64, Option<u64>),
    rows: usize,
    bf16: bool,
) -> [Tensor; 3] {
    let (dim, half) = ((nope + rope) as usize, (rope / 2) as usize);
    let total = rows * heads.unwrap_or(1) as usize * dim;
    let raw: Vec<f32> = (0..total).map(|_| rng.draw()).collect();
    let vals = if bf16 { BF16_FORM.roundtrip(&raw) } else { raw };
    let x_shape = match heads {
        Some(h) => vec![rows, h as usize, dim],
        None => vec![rows, dim],
    };
    let cs_rows = rows + sl.unwrap_or(0) as usize;
    let angles: Vec<f32> = (0..cs_rows * half).map(|_| rng.draw() * 3.0).collect();
    let (c_vals, s_vals): (Vec<f32>, Vec<f32>) =
        angles.into_iter().map(|a| (a.cos(), a.sin())).unzip();
    [
        Tensor::f32(x_shape, vals),
        Tensor::f32(vec![cs_rows, half], c_vals),
        Tensor::f32(vec![cs_rows, half], s_vals),
    ]
}

fn check_parity_case(
    settings: &Settings,
    rng: &mut Noise,
    (heads, nope, rope, sl): (Option<u64>, u64, u64, Option<u64>),
    (inv, shared, bf16): (bool, bool, bool),
    rows: usize,
) {
    let io = if bf16 { BF16_FORM } else { F32_FORM };
    let g = rope_graph(heads, nope, rope, inv, shared, sl);
    let dev = Device::guess(settings).pinned(Pins::default().activations(io).outputs(io));
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    let tag =
        format!("rows={rows} heads={heads:?} inv={inv} shared={shared} bf16={bf16} sl={sl:?}");
    assert_tail_plan(&plan, shared, &tag);
    let ins = build_inputs(rng, heads, (nope, rope, sl), rows, bf16);
    let expected = run(&g, &[], 0, &ins).unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let actual = open(plan, settings).unwrap().run(&views).unwrap();
    let limit = if bf16 { 2e-2 } else { 1e-5 };
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(&expected) {
        let diff = max_abs_diff(a.floats().unwrap(), e.floats().unwrap());
        assert!(diff < limit, "{tag} diff={diff}");
    }
}

#[test]
fn rope_tail_lowers() {
    let plat = Platform::preset("metal", "applegpu_g15s").unwrap();
    let f32_dev = Device::default().on(plat.clone());
    let bf16_dev = Device::default()
        .on(plat)
        .pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM));
    for (heads, nope, rope, sl) in rope_tail_forms() {
        for inv in [false, true] {
            for shared in [false, true] {
                let g = rope_graph(heads, nope, rope, inv, shared, sl);
                for rows in [1u64, 7, 64] {
                    for (tag, dev) in [("f32", &f32_dev), ("bf16", &bf16_dev)] {
                        let plan = lower(&g, 0, &[(Rows, rows)], dev).unwrap();
                        let label = format!(
                            "rows={rows} heads={heads:?} inv={inv} shared={shared} sl={sl:?} {tag}"
                        );
                        assert_tail_plan(&plan, shared, &label);
                    }
                }
            }
        }
    }
}

#[test]
fn rope_tail_parity() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut rng = Noise(0x524F_5045);
    for form in rope_tail_forms() {
        for inv in [false, true] {
            for shared in [false, true] {
                for rows in [1usize, 7, 64] {
                    for bf16 in [false, true] {
                        check_parity_case(&settings, &mut rng, form, (inv, shared, bf16), rows);
                    }
                }
            }
        }
    }
}
