//! Selection and parity tests for Metal grouped picked decode.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_codegen::trellis::{INPUT_SIDE, alloc_mixed, packed};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::Act;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Plan, Shape, Source, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{
    DType, Dim, DimExpr, Embed, EntryKind, Graph, Linears, Model, Port, Role, TensorType, Vector,
    Weights,
};

const RULE: &str = "picked_trellis_metal";
const INP: usize = 256;
const OUT: usize = 128;

#[derive(Weights)]
struct ExpertSet {
    #[shape(Experts, Hidden, Ffn)]
    codes: Linears,
    #[shape(Experts, Hidden)]
    su: Embed,
    #[shape(Experts, Ffn)]
    sv: Embed,
    #[shape(Ffn)]
    signs: Vector,
}

#[derive(Clone, Copy)]
struct Case {
    count: usize,
    rotated: bool,
    post: u32,
    repeat: usize,
}

fn build_graph(c: Case) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Hidden, INP as u64),
        Dim::fixed(Ffn, OUT as u64),
        Dim::fixed(Experts, c.count as u64),
    ];
    let has_k = c.repeat > 1;
    if has_k {
        dims.push(Dim::fixed(TopK, c.repeat as u64));
    }
    let m = Model::new(dims);
    let w: ExpertSet = tessera_trace::declare(&m);
    let p = |ty| Port {
        role: Role::Logits,
        ty,
    };
    let x_p = p(TensorType::new([Rows, Hidden], DType::F32));
    let id_p = p(if has_k {
        TensorType::new([Rows, TopK], DType::U32)
    } else {
        TensorType::new([Rows], DType::U32)
    });
    let (x, ids, gate) = if c.post == 2 {
        let g_p = p(if has_k {
            TensorType::new([Rows, TopK, Ffn], DType::F32)
        } else {
            TensorType::new([Rows, Ffn], DType::F32)
        });
        let [x, ids, g] = m.entry(EntryKind::Forward, [x_p, id_p, g_p]);
        (x, ids, Some(g))
    } else {
        let [x, ids] = m.entry(EntryKind::Forward, [x_p, id_p]);
        (x, ids, None)
    };
    let xin = if has_k {
        x.reshape(vec![Rows.into(), DimExpr::Const(1), Hidden.into()])
            .expand(1, TopK)
    } else {
        x
    };
    let picked = m.pick(&w.codes, &ids);
    let raw = if c.rotated {
        let h = xin.mul(&m.embed(&ids, &w.su)).hadamard(128);
        h.matmul_rows(&picked)
            .hadamard(128)
            .mul(&m.embed(&ids, &w.sv))
    } else {
        xin.matmul_rows(&picked)
    };
    let out = match c.post {
        1 => raw.mul_vector(&w.signs),
        2 => raw.act(Act::Silu).mul(gate.as_ref().unwrap()),
        _ => raw,
    };
    m.finish([(Role::Logits, &out)])
}

fn metal_platform() -> Platform {
    Platform::new(Asked {
        backend: "metal",
        arch: "apple9".into(),
        name: "apple9".into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits::assumed(),
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    })
}

fn lower_metal(g: &Graph, form: &str, rows: u64) -> Plan {
    let pins = Pins::default().pin("codes", named(form).unwrap());
    let dev = Device::guess(&host()).on(metal_platform()).pinned(pins);
    lower(g, 0, &[(Rows, rows)], &dev).unwrap()
}

fn metal_entries(plan: &Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter(|s| s.rule == RULE)
        .map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => entry,
            Source::Made(_) => panic!("expected fixed Metal kernel"),
        })
        .collect()
}

#[test]
fn grouped_decode_select() {
    let mix = build_graph(Case {
        count: 128,
        rotated: true,
        post: 0,
        repeat: 8,
    });
    // m=1 (8 rows): single-row decode.
    assert_eq!(
        metal_entries(&lower_metal(&mix, "trellis_mix_pmcgx", 1)),
        ["tm_pickmix_pmcgx_t"]
    );
    // m=2, 4, 8, 16: grouped multi-row decode.
    for m in [2u64, 4, 8, 16] {
        let p = lower_metal(&mix, "trellis_mix_pmcgx", m);
        assert_eq!(
            metal_entries(&p),
            ["tm_pick_group", "tm_pickgrp_pmcgx_t"],
            "m={m}"
        );
        let grouped = p.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
        let launch = grouped.kernel.launches(grouped).remove(0);
        assert_eq!(
            launch.shape,
            Shape::Grid {
                across: (m * 8) as usize,
                down: OUT / 128,
                threads: 256,
            },
            "tight max_pick_tiles for m={m}"
        );
    }
    // m=32 (256 rows): MMA prefill.
    assert_eq!(
        metal_entries(&lower_metal(&mix, "trellis_mix_pmcgx", 32)),
        ["tm_pick_group", "tm_pickmix_pf16_pmcgx_t"]
    );
    // General uniform and unrotated paths.
    assert_eq!(
        metal_entries(&lower_metal(&mix, "trellis_k3_pmcgx", 8)),
        ["tm_pick_group", "tm_pickgrp_gen"]
    );
    let plain = build_graph(Case {
        count: 128,
        rotated: false,
        post: 0,
        repeat: 8,
    });
    assert_eq!(
        metal_entries(&lower_metal(&plain, "trellis_mix_pmcgx", 4)),
        ["tm_pick_group", "tm_pickgrp_gen"]
    );
}

fn rand_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| rng.draw()).collect();
    Tensor::f32(shape, data)
}

fn make_codes(count: usize, side: u32, mixed: bool, rng: &mut Noise) -> (&'static str, Vec<u8>) {
    if mixed {
        let widths: Vec<u32> = (0..count).map(|i| [2u32, 3, 4][i % 3]).collect();
        let (mut bytes, at) = alloc_mixed(INP, OUT, side, &widths);
        for (k, pos) in widths.into_iter().zip(at) {
            let len = INP * OUT * k as usize / 8;
            for b in &mut bytes[pos..pos + len] {
                *b = (rng.draw() * 256.0) as u8;
            }
        }
        return ("trellis_mix_pmcgx", bytes);
    }
    let len = count * OUT * INP * 3 / 8;
    let codes: Vec<u8> = (0..len).map(|_| (rng.draw() * 256.0) as u8).collect();
    ("trellis_k3_pmcgx", packed(INP, OUT, side, &codes))
}

#[test]
fn metal_pickgrp_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    const COUNT: usize = 24;
    let mut rng = Noise(97);
    let su = rand_f32(vec![COUNT, INP], &mut rng);
    let sv = rand_f32(vec![COUNT, OUT], &mut rng);
    let signs = rand_f32(vec![OUT], &mut rng);
    // Hits nr = 1, 2, 3, 4, 5, 7, and 10.
    let skewed_32: Vec<u32> = vec![
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5,
        5, 6,
    ];

    for side in [1u32, INPUT_SIDE] {
        for (mixed, rotated, post, repeat, rows, want_entry) in [
            (true, true, 0, 1, 32usize, "tm_pickgrp_pmcgx_t"),
            (true, true, 1, 1, 32, "tm_pickgrp_pmcgx_t"),
            (true, true, 2, 4, 8, "tm_pickgrp_pmcgx_t"),
            (true, false, 0, 1, 32, "tm_pickgrp_gen"),
            (false, true, 1, 4, 8, "tm_pickgrp_gen"),
            (false, false, 0, 1, 32, "tm_pickgrp_gen"),
        ] {
            let (form_name, bytes) = make_codes(COUNT, side, mixed, &mut rng);
            let form = named(form_name).unwrap();
            let g = build_graph(Case {
                count: COUNT,
                rotated,
                post,
                repeat,
            });
            let x = rand_f32(vec![rows, INP], &mut rng);
            let id_shape = if repeat > 1 {
                vec![rows, repeat]
            } else {
                vec![rows]
            };
            let ids = Tensor::u32(id_shape, skewed_32.clone());
            let extra = rand_f32(
                if repeat > 1 {
                    vec![rows, repeat, OUT]
                } else {
                    vec![rows, OUT]
                },
                &mut rng,
            );
            let mut ins = vec![x.clone(), ids.clone()];
            if post == 2 {
                ins.push(extra.clone());
            }
            let unpacked = Tensor::f32(vec![COUNT, OUT, INP], form.unpack_all(&bytes));
            let weights = [unpacked, su.clone(), sv.clone(), signs.clone()];
            let want = run(&g, &weights, 0, &ins).unwrap();
            let pins = Pins::default().pin("codes", form);
            let device = Device::guess(&settings).pinned(pins);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            if device.platform.backend == "metal" {
                assert_eq!(
                    metal_entries(&plan),
                    ["tm_pick_group", want_entry],
                    "side={side} mixed={mixed} rot={rotated} post={post} rep={repeat}"
                );
            }
            let mut runner = open(plan, &settings).unwrap();
            runner
                .load_weight(0, &Weight::Packed(form, bytes.clone()))
                .unwrap();
            runner.load_weight(1, &Weight::Floats(su.clone())).unwrap();
            runner.load_weight(2, &Weight::Floats(sv.clone())).unwrap();
            runner
                .load_weight(3, &Weight::Floats(signs.clone()))
                .unwrap();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos > 0.99999,
                "side={side} mixed={mixed} rot={rotated} post={post} rep={repeat}: cos {cos}"
            );
        }
    }
}
