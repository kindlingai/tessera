//! Cold-DRAM kbench and CPU parity check for `tm_picktx` `tx_db32` variants.

mod common;

use common::{
    RULE, entries, fast_codes, fast_tensor, graph_for, parity_case, routing_ids, run_arm,
    unique_experts,
};
use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Plan, Settings, Weight, lower};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::{assert_cos, gpu_runs, run_on, tuned};
use tessera_testkit::Noise;
use tessera_testkit::graphs::PickPost;

const FORM: &str = "trellis_k3_pmul1x_f16";
const DB32_SMEM: usize = 16_384;

/// Parity matrix: `(tx_db32, bm64_entry, bm32_entry)`.
const PARITY: &[(u32, &str, &str)] = &[
    (
        1,
        "tm_picktx_db32_s32_pmul1xf16_k3_t",
        "tm_picktx32_db32_s32_pmul1xf16_k3_t",
    ),
    (
        2,
        "tm_picktx_db32_opfirst_pmul1xf16_k3_t",
        "tm_picktx32_db32_opfirst_pmul1xf16_k3_t",
    ),
    (
        3,
        "tm_picktx_db32_fast_pmul1xf16_k3_t",
        "tm_picktx32_db32_fast_pmul1xf16_k3_t",
    ),
    (
        4,
        "tm_picktx_db32_split_pmul1xf16_k3_t",
        "tm_picktx32_db32_fast_pmul1xf16_k3_t",
    ),
];

/// Benchmarked configurations: `(tag, tx_db32, force_bm32, entry)`.
const ARMS: &[(&str, u32, bool, &str)] = &[
    (
        "db32=2 bm64",
        2,
        false,
        "tm_picktx_db32_opfirst_pmul1xf16_k3_t",
    ),
    (
        "db32=2 bm32",
        2,
        true,
        "tm_picktx32_db32_opfirst_pmul1xf16_k3_t",
    ),
    (
        "db32=3 bm64_fast",
        3,
        false,
        "tm_picktx_db32_fast_pmul1xf16_k3_t",
    ),
    (
        "db32=3 bm32_fast",
        3,
        true,
        "tm_picktx32_db32_fast_pmul1xf16_k3_t",
    ),
    (
        "db32=4 bm64_split",
        4,
        false,
        "tm_picktx_db32_split_pmul1xf16_k3_t",
    ),
];

fn tx_plan(
    g: &tessera_trace::Graph,
    rows: usize,
    base: &Device,
    mode: u32,
    extra: &[&str],
    want_entry: &str,
) -> (Plan, usize, usize) {
    let mut specs = vec![format!("{RULE}:tx_db32={mode}")];
    for part in extra {
        specs.push(format!("{RULE}:{part}"));
    }
    let dev = tuned(base, &specs);
    let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    assert_eq!(entries(&plan).last().copied(), Some(want_entry));
    let (step_idx, step) = plan
        .steps
        .iter()
        .enumerate()
        .rfind(|(_, s)| s.rule == RULE)
        .unwrap();
    let smem = step.kernel.needs().group_bytes;
    assert_eq!(smem, DB32_SMEM, "{want_entry} smem mismatch");
    (plan, step_idx, smem)
}

fn check_cpu_parity(settings: &Settings, base: &Device) {
    let form = named(FORM).unwrap();
    let mut draws = Noise(0x517c_0003);
    // Skewed counts hitting every H boundary across 8 experts.
    let counts = [1usize, 16, 17, 32, 33, 48, 49, 64];
    let rows: usize = counts.iter().sum();
    let id_vals: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c))
        .collect();
    let count = counts.len();

    for &(k, n, post) in &[
        (128usize, 256usize, PickPost::Plain),
        (256, 256, PickPost::Plain),
        (512, 256, PickPost::Gated),
    ] {
        let (g, ins, gpu_weights, want) =
            parity_case(form, 6, [k, n, count], &id_vals, post, &mut draws);
        let want_f = want.floats().unwrap();

        for &(mode, want_hi, want32) in PARITY {
            for (bm_spec, want_entry) in [
                (&["tx_bm64_per_expert=1"][..], want_hi),
                (&["tx_bm32_per_expert=1", "tx_bm64_per_expert=1024"], want32),
            ] {
                let (plan, _, _) = tx_plan(&g, rows, base, mode, bm_spec, want_entry);
                let got = run_on(plan, settings, &gpu_weights, &ins);
                let tag = format!("k={k} n={n} post={post:?} mode={mode} entry={want_entry}");
                assert_cos(got.floats().unwrap(), want_f, 0.9999, &tag);
            }
        }
    }
    println!(
        "CPU parity: PASS ({} modes x BM=32,64 x nr=1,16,17,32,33,48,49,64 x K=128,256,512 x Plain,Gated)",
        PARITY.len()
    );
}

fn bench_cold_dram(settings: &Settings, base: &Device) {
    let form = named(FORM).unwrap();
    let shapes = [
        (
            "gate_up_12288x2304x5120",
            2048usize,
            6usize,
            5120usize,
            2304usize,
        ),
        (
            "down_12288x5120x2304",
            12288usize,
            1usize,
            2304usize,
            5120usize,
        ),
    ];
    let count = 384usize;
    let warmup = 3usize;
    let iters = 10usize;

    for (label, rows, repeat, k, n) in shapes {
        let total_rows = rows * repeat;
        let expert_bytes = n * k * 6 / 16;
        let w_bytes_len = count * expert_bytes;
        let g = graph_for(k, n, count, repeat, rows, PickPost::Plain);
        let packed_w = packed(
            k,
            n,
            INPUT_SIDE,
            &fast_codes(w_bytes_len, 0x5eed_0001 ^ (k as u64)),
        );
        let su = fast_tensor(vec![count, k], 0x5eed_0002);
        let sv = fast_tensor(vec![count, n], 0x5eed_0003);
        let signs = fast_tensor(vec![n], 0x5eed_0004);
        let x = fast_tensor(vec![rows, k], 0x5eed_0005);
        let gpu_weights = [
            Weight::Packed(form, packed_w),
            Weight::Floats(su),
            Weight::Floats(sv),
            Weight::Floats(signs),
        ];

        for (r_name, zipf_s) in [("uniform", None), ("zipf_s1.0", Some(1.0))] {
            let id_vals = routing_ids(total_rows, count, zipf_s);
            let uniq = unique_experts(&id_vals, count);
            let active_bytes = uniq * expert_bytes;
            let id_shape = if repeat == 1 {
                vec![rows]
            } else {
                vec![rows, repeat]
            };
            let ins = [x.clone(), Tensor::u32(id_shape, id_vals)];

            println!(
                "\n=== {label} [{r_name}] (experts={uniq}/{count}, rows={total_rows}, active_w={:.2} GB) ===",
                active_bytes as f64 / 1e9
            );
            let mut base_ref = None;

            for &(tag, mode, force_bm32, want_entry) in ARMS {
                let extra: &[&str] = if force_bm32 {
                    &["tx_bm64_per_expert=1024"]
                } else {
                    &["tx_bm64_per_expert=24"]
                };
                let (plan, step_idx, smem) = tx_plan(&g, rows, base, mode, extra, want_entry);
                let case = format!("{label} [{r_name}] {tag} ({want_entry})");
                let (med, min, gbps, ratio, occ, parity_str) = run_arm(
                    plan,
                    settings,
                    (&gpu_weights, &ins),
                    (warmup, iters, step_idx, active_bytes),
                    (&mut base_ref, (0.99999, Some(1e-3)), &case),
                );
                println!(
                    "  {tag:<17} {want_entry:<40} smem={smem:5}B{occ} med={med:6.3} ms  min={min:6.3} ms  w_bw={gbps:6.1} GB/s  vs_base={ratio:.3}x  {parity_str}"
                );
            }
        }
    }
}

fn main() {
    let settings = gpu_runs(Backend::Metal).expect("Metal GPU required for picktx_kbench");
    let form = named(FORM).unwrap();
    let pins = Pins::default().pin("codes", form);
    let base = Device::guess(&settings)
        .pinned(pins)
        .without(form.suffixed("picked_metal_pf_t"));
    assert!(
        base.platform.limits.tensor_ops,
        "Metal 4 tensor ops required on {}",
        base.platform.arch
    );
    check_cpu_parity(&settings, &base);
    bench_cold_dram(&settings, &base);
}
