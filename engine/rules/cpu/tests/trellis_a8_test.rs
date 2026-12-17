//! Parity tests for fused CPU `pmul1x-f16` trellis A8 GEMM.

extern crate tessera_cpu as _;

use tessera_codegen::form::named;
use tessera_graph::{Dim, DimName::Rows, F16};
use tessera_interp::Tensor;
use tessera_lower::form::Weight;
use tessera_lower::{Device, Pick, Pins, Settings};
use tessera_testkit::{Noise, cosine_f32};

/// Builds synthetic packed `pmul1x-f16` trellis bytes.
fn make_trellis(inp: usize, out: usize, k4: usize, side: u32, rot: bool, seed: u64) -> Vec<u8> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let code_bytes = inp * out * k4 / 32;
    let mut buf = Vec::with_capacity(16 + code_bytes + if rot { 2 * (inp + out) } else { 0 });
    for w in [inp as u32, out as u32, side, (1.0 / inp as f32).to_bits()] {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    for _ in 0..code_bytes {
        buf.push((next_u64() & 0xFF) as u8);
    }
    if rot {
        for _ in 0..(inp + out) {
            let v = 0.5 + ((next_u64() & 0xFFFF) as f32 / 65535.0);
            buf.extend_from_slice(&F16::from(v).0.to_le_bytes());
        }
    }
    buf
}

#[test]
fn cpu_trellis_a8_parity() {
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    };
    let cases = [
        ("trellis_k4_pmul1x_f16_rot", 16usize, 0u32, true, 1u64),
        ("trellis_k4_pmul1x_f16_rot", 16, 2, true, 3),
        ("trellis_k4_pmul1x_f16_rot", 16, 0, true, 19),
        ("trellis_k4_pmul1x_f16", 16, 0, false, 7),
        ("trellis_k3_pmul1x_f16_rot", 12, 2, true, 5),
        ("trellis_k2_pmul1x_f16_rot", 8, 0, true, 9),
    ];
    let (n, k) = (256usize, 256usize);
    for (idx, (form_name, k4, side, rot, m)) in cases.into_iter().enumerate() {
        let form = named(form_name).expect("form");
        let g = tessera_testkit::graphs::linear(&[Dim::bounded(Rows, 32)], k as u64, n as u64);
        let packed = make_trellis(k, n, k4, side, rot, 100 + idx as u64);
        let w_f32 = form.unpack_all(&packed);
        let sizes = [(Rows, m)];
        let mut noise = Noise(41 + idx as u64);
        let x = tessera_testkit::fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap();
        let want = tessera_interp::run(
            &g,
            &[Tensor::f32(vec![n, k], w_f32)],
            0,
            std::slice::from_ref(&x),
        )
        .unwrap();
        let device = Device::guess(&settings).pinned(Pins::all(form));
        assert_eq!(
            device
                .stored_pins(&g, &sizes)
                .form(&g.weights[0].path)
                .name(),
            form_name
        );
        let plan = tessera_lower::lower(&g, 0, &sizes, &device).unwrap();
        let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        assert!(
            rules.contains(&"cpu_trellis_a8"),
            "{form_name} m={m}: got rules {rules:?}"
        );
        let feeds = [x.view()];
        let runners = [
            tessera_run::open(plan.clone(), &settings).unwrap(),
            tessera_run_device::testing::lockstep(plan, &settings).unwrap(),
        ];
        for mut runner in runners {
            let w = Weight::Packed(form, packed.clone());
            runner.load_weight(0, &w).unwrap();
            let got = runner.run(&feeds).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos > 0.999, "{form_name} side={side} m={m}: cos={cos}");
        }
    }
}
