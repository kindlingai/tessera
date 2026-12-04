//! Tests for pipelined CUDA BF16 Tensor-Core 3x3 near convolution.

use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph, Op};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Platform, Source, Step, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::neighbours;
use tessera_testkit::{Noise, cosine_f32, x_pair};

fn bf16_near_graph(pixels: usize, cin: usize) -> (Graph, Graph) {
    let base = neighbours(&[Dim::bounded(Rows, 4)], [pixels as u64, 9, cin as u64]);
    let mut g = base.clone();
    g.entries[0].inputs[1].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 1, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    (base, g)
}

fn mock_cuda_dev(pins: Pins) -> Device {
    let mut plat = Platform::host(Limits {
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = "sm_121".into();
    plat.name = "GB10".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    Device::default().on(plat).pinned(pins)
}

fn near_step(plan: &tessera_lower::Plan) -> Option<&Step> {
    plan.steps
        .iter()
        .find(|s| s.kernel.source().entry() == "tessera_mm_bf128x128_near")
}

fn source_text(step: &Step) -> &'static str {
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("expected fixed source, got {}", step.kernel.name());
    };
    text.0
        .into_iter()
        .find(|s| !s.is_empty())
        .expect("cuda source")
}

#[test]
fn cuda_near_bf16_knobs() {
    let (pixels, cin, seqs) = (130usize, 64usize, 2usize);
    let k = 9 * cin;
    let (base, g) = bf16_near_graph(pixels, cin);
    let pins = Pins::default().pin("w", BF16_FORM).activations(BF16_FORM);
    let dev = mock_cuda_dev(pins.clone());

    let plan = lower(&g, 0, &[(Rows, seqs as u64)], &dev).unwrap();
    let base_step = near_step(&plan).expect("fast_mm_bf16_near selected");
    let base_src = source_text(base_step);
    assert!(base_src.contains("#define MM_NEAR_BLK 2"));
    assert!(base_src.contains("#define MM_NEAR_SWIZZLE 8"));
    assert!(base_src.contains("#define MM_NEAR_STORE_CS 1"));

    for (spec, expected) in [
        ("fast_mm_bf16_near:min_blocks=1", "#define MM_NEAR_BLK 1"),
        ("fast_mm_bf16_near:swizzle=4", "#define MM_NEAR_SWIZZLE 4"),
        ("fast_mm_bf16_near:store_cs=0", "#define MM_NEAR_STORE_CS 0"),
    ] {
        let mut tuned_dev = dev.clone();
        tuned_dev.knobs.parse(spec).unwrap();
        let tuned = lower(&g, 0, &[(Rows, seqs as u64)], &tuned_dev).unwrap();
        let step = near_step(&tuned).expect("fast_mm_bf16_near selected");
        assert_ne!(base_step.kernel.identity(), step.kernel.identity());
        assert!(source_text(step).contains(expected), "missing {expected}");
    }

    for gate in ["fast_mm_bf16_near:min_n=128", "fast_mm_bf16_near:min_m=512"] {
        let mut gated_dev = dev.clone();
        gated_dev.knobs.parse(gate).unwrap();
        let gated = lower(&g, 0, &[(Rows, seqs as u64)], &gated_dev).unwrap();
        assert!(
            near_step(&gated).is_none(),
            "{gate} should skip fast_mm_bf16_near"
        );
    }

    let mut scoped_dev = dev.clone();
    scoped_dev
        .knobs
        .parse("fast_mm_bf16_near:min_blocks=1,rows=200..400,chip=sm_121")
        .unwrap();
    let big = lower(&g, 0, &[(Rows, 2)], &scoped_dev).unwrap();
    let small = lower(&g, 0, &[(Rows, 1)], &scoped_dev).unwrap();
    let mut other_chip = scoped_dev;
    other_chip.platform.arch = "sm_120".into();
    let wrong_chip = lower(&g, 0, &[(Rows, 2)], &other_chip).unwrap();
    assert!(source_text(near_step(&big).unwrap()).contains("#define MM_NEAR_BLK 1"));
    assert!(source_text(near_step(&small).unwrap()).contains("#define MM_NEAR_BLK 2"));
    assert!(source_text(near_step(&wrong_chip).unwrap()).contains("#define MM_NEAR_BLK 2"));

    let Some(cuda) = runs().into_iter().find(|s| {
        let p = &Device::guess(s).platform;
        p.backend == "cuda" && p.bf16_tile().is_some()
    }) else {
        return;
    };
    let plan = lower(
        &g,
        0,
        &[(Rows, seqs as u64)],
        &Device::guess(&cuda).pinned(pins),
    )
    .unwrap();
    assert!(near_step(&plan).is_some());
    let mut draws = Noise(0xBEA7);
    let ids = (0..pixels * 9)
        .map(|i| ((i / 9 + i % 9) % (pixels + 1)) as f32)
        .collect();
    let ids_t = Tensor::f32(vec![pixels, 9], ids);
    let wv: Vec<f32> = (0..cin * k).map(|_| draws.draw() * 0.25).collect();
    let wr = BF16_FORM.pack(&wv);
    let (yr, yg) = x_pair(seqs * pixels, cin, true, &mut draws);
    let x_t = Tensor::f32(vec![seqs, pixels, cin], vec![0.0; seqs * pixels * cin]);
    let yr = Tensor::f32(vec![seqs, pixels, cin], yr.floats().unwrap().to_vec());
    let yg = Tensor::from_bytes(vec![seqs, pixels, cin], DType::Bf16, yg.bytes());
    let rw = [
        ids_t.clone(),
        Tensor::f32(vec![cin, k], BF16_FORM.unpack_all(&wr)),
    ];
    let want = run(&base, &rw, 0, &[x_t.clone(), yr]).unwrap().remove(1);
    let mut runner = open(plan, &cuda).unwrap();
    runner.load(0, ids_t.view()).unwrap();
    runner
        .load_weight(1, &Weight::Packed(BF16_FORM, wr))
        .unwrap();
    let got = runner.run(&[x_t.view(), yg.view()]).unwrap().remove(1);
    assert!(cosine_f32(got.floats().unwrap(), want.floats().unwrap()) > 0.9999);
}
