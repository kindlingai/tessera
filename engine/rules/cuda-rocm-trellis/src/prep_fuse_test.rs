use super::prep_fuse::{prep_fuse_cuda, prep_fuse_rocm};
use tessera_graph::{Dim, DimName::Rows, Graph};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::trellis::sm120;
use tessera_rule_cases::testing::trellis_graphs::{check_prep_fuse, fuse_test_graph};
use tessera_testkit::graphs::linear;

#[test]
fn prep_fuse_entries() {
    assert!(prep_fuse_cuda().contains("dtr_prep_fused("));
    assert!(prep_fuse_rocm().contains("dtr_prep_fused("));
}

/// The kernels of the `g` plan at `m` rows.
fn plan_kernels(g: &Graph, m: u64, knobs: &[&str]) -> String {
    let mut pins = Pins::all(named("trellis_k4_rot").unwrap());
    for vec in ["nw", "nb", "b1", "b2", "rt"] {
        pins = pins.pin(vec, BF16_FORM);
    }
    let mut dev = Device::default()
        .on(sm120("NVIDIA sm_120", 48, 273e9))
        .pinned(pins);
    for knob in knobs {
        dev.knobs.parse(knob).unwrap();
    }
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let steps: Vec<_> = plan
        .steps
        .iter()
        .map(|s| (s.kernel.name(), &s.kernel))
        .collect();
    format!("{steps:?}")
}

#[test]
fn prep_knobs_reach_plan() {
    let norm = fuse_test_graph(1, 2048, 1024);
    let low_norm = ["trellis_turned:prep_norm_min_rows=1024"];
    assert!(plan_kernels(&norm, 768, &[]).contains("trellis_prep_ln"));
    assert!(!plan_kernels(&norm, 768, &low_norm).contains("trellis_prep_ln"));
    let narrow = linear(&[Dim::bounded(Rows, 256)], 512, 1024);
    let keep = [
        "trellis_turned:prefill_t128_down_groups=8",
        "trellis_mma:prefill_t128_down_groups=8",
    ];
    assert!(plan_kernels(&narrow, 256, &[]).contains("tile: 64"));
    assert!(plan_kernels(&narrow, 256, &keep).contains("tile: 128"));
}

#[test]
fn prep_a8_fuse() {
    let mut pins = Pins::all(named("trellis_k4_pmul1x_f16_rot").unwrap());
    for vec in ["nw", "nb", "b1", "b2", "rt"] {
        pins = pins.pin(vec, BF16_FORM);
    }
    let run = |g: &Graph, m: u64, arch: &str, knobs: &[&str]| {
        let mut plat = sm120("NVIDIA", 48, 273e9);
        plat.arch = arch.into();
        let mut dev = Device::default().on(plat).pinned(pins.clone());
        dev.pins.act_dtypes.dense = tessera_lower::form::ActDtype::Int8;
        dev.compute = tessera_lower::Compute::Bf16;
        for kv in knobs {
            dev.knobs.parse(kv).unwrap();
        }
        let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
        plan.steps
            .iter()
            .map(|s| s.kernel.name())
            .collect::<Vec<_>>()
    };
    let pair = fuse_test_graph(0, 512, 512);
    let ln = fuse_test_graph(1, 512, 512);
    let on = ["trellis_turned:a8_scale=1"];
    let off = ["trellis_turned:a8_scale=1", "trellis_turned:a8_fuse=0"];
    assert!(run(&pair, 128, "sm_121", &on).contains(&"trellis_prep_a8_pair"));
    assert!(run(&ln, 128, "sm_121", &on).contains(&"trellis_prep_a8_ln"));
    assert!(!run(&pair, 128, "sm_121", &off).contains(&"trellis_prep_a8_pair"));
    assert!(!run(&pair, 1024, "sm_121", &on).contains(&"trellis_prep_a8_pair"));
    assert!(run(&pair, 1024, "sm_120", &on).contains(&"trellis_prep_a8_pair"));
}

#[test]
fn cuda_fuse_parity() {
    check_prep_fuse(
        &[
            (0, 512, 1024, 47, "trellis_prep_pair", false, false, false),
            (0, 512, 1024, 65, "trellis_prep_pair", false, false, false),
            (0, 2048, 1024, 768, "trellis_prep_rms2", true, false, false),
            (1, 512, 1024, 65, "trellis_prep_f16", false, false, false),
            (1, 2048, 1024, 768, "trellis_prep_ln", true, false, false),
            (2, 512, 512, 65, "trellis_prep_multi", false, false, false),
            (2, 512, 512, 192, "trellis_prep_multi", false, false, false),
            (3, 2048, 1024, 768, "trellis_prep_ln", true, false, false),
            (4, 2048, 1024, 512, "trellis_prep_pair", false, false, false),
            (5, 512, 512, 65, "trellis_prep_multi", false, false, false),
            (5, 512, 512, 192, "trellis_prep_multi", false, false, false),
            (6, 1024, 512, 65, "trellis_prep_silu", false, false, false),
            (6, 1024, 512, 192, "trellis_prep_silu", false, false, false),
        ],
        0.99999,
    );
    check_prep_fuse(
        &[
            (0, 2048, 1024, 768, "trellis_prep_rms2", true, true, true),
            (1, 2048, 1024, 768, "trellis_prep_ln", true, true, false),
            (3, 2048, 1024, 768, "trellis_prep_ln", true, true, true),
            (4, 2048, 1024, 512, "trellis_prep_pair", false, true, true),
            (5, 512, 512, 192, "trellis_prep_multi", false, true, true),
            (6, 1024, 512, 192, "trellis_prep_silu", false, true, true),
        ],
        0.9999,
    );
}

fn rms_turned() -> Graph {
    use tessera_graph::{
        DType,
        DimName::{Ffn, Hidden},
        EntryKind, Port, Role, TensorType,
    };
    use tessera_trace::{Model, Rotated};

    let model = Model::new(vec![
        Dim::bounded(Rows, 2048),
        Dim::fixed(Hidden, 3072),
        Dim::fixed(Ffn, 4096),
    ]);
    let w = Rotated::declare_turned(&model, Hidden, Ffn);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = model.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let y = x.rms(1e-6).mul_vector(&w.suh).hadamard(128).matmul(&w.w);
    model.finish([(Role::Logits, &y.hadamard(128).mul_vector(&w.svh))])
}

#[test]
fn rms_launch_knobs() {
    use tessera_lower::{Compute, Knobs};
    use tessera_rule_cases::testing::trellis::{assert_entries, has_def, low, pinned};

    for spec in [
        "prep_rms=2",
        "prep_rms_min_blocks=0",
        "prep_rms_min_blocks=17",
        "prep_rms_unroll=0",
        "prep_rms_unroll=5",
        "m1f_db=2",
    ] {
        assert!(
            Knobs::default()
                .parse(&format!("trellis_turned:{spec}"))
                .is_err()
        );
    }
    Knobs::default()
        .parse("trellis_turned:prep_rms_min_blocks=16")
        .unwrap();
    let gpu = sm120("cuda sm_120", 170, 1502e9);
    let g = rms_turned();
    let mut dev = pinned(&gpu, Compute::Bf16, "trellis_k6_mul1_f16");
    for spec in [
        "prep_min_blocks=2",
        "prep_rms_min_blocks=3,chip=sm_120",
        "prep_rms_unroll=4,rows=2048..2048",
    ] {
        dev.knobs.parse(&format!("trellis_turned:{spec}")).unwrap();
    }
    assert!(has_def(
        &low(&g, 2048, &dev),
        "dtr_prep_fused_f16",
        "#define DTR_PREP_BLK 2\n"
    ));
    dev.knobs.parse("trellis_turned:prep_rms=1").unwrap();
    let entry = "dtr_prep_rms_f16";
    let plan = low(&g, 2048, &dev);
    for key in ["DTR_PREP_BLK 3", "DTR_RMS_COUNT 1", "DTR_RMS_UNROLL 4"] {
        assert!(has_def(&plan, entry, &format!("#define {key}\n")));
    }
    assert!(has_def(
        &low(&g, 2047, &dev),
        entry,
        "#define DTR_RMS_UNROLL 2\n"
    ));
    let pins = Pins::all(named("trellis_k4_rot").unwrap())
        .pin("nw", BF16_FORM)
        .pin("nb", BF16_FORM)
        .pin("b1", BF16_FORM)
        .pin("b2", BF16_FORM);
    let dev = dev.with_compute(Compute::Exact).pinned(pins);
    let plan = |kind| low(&fuse_test_graph(kind, 3072, 4096), 2048, &dev);
    assert!(has_def(
        &plan(0),
        "dtr_prep_rms2_f16",
        "#define DTR_RMS_COUNT 2\n"
    ));
    assert_entries("centered", &plan(1), &["dtr_prep_fused_f16"]);
}
