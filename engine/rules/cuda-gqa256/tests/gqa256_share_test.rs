//! Shared-KV FP8 listed GQA-256 tests.

mod common;

use common::{
    HOST_BIT, SKIP, assert_close, assert_out, find_entry, pack_feeds, ragged_gqa256_graph, snap_fp8,
};
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, Settings, kept, lower};
use tessera_rule_cases::testing::cuda::{cuda_dev, cuda_runs, find_step, step_text};
use tessera_rule_cases::testing::reverse_pages;
use tessera_run::{Backed, HostPool, open};
use tessera_testkit::{Noise, fill, x_pair_of};

fn share_dev(settings: &Settings, pins: Pins, share_rows: usize) -> Device {
    let mut dev = Device::guess(settings)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    dev.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
    dev.knobs
        .parse(&format!("fast_gqa256_attend:share_rows={share_rows}"))
        .unwrap();
    dev
}

fn has_fp8_mma(settings: &Settings) -> bool {
    let dev = Device::guess(settings);
    dev.platform
        .row
        .as_ref()
        .is_some_and(|r| r.mxfp8_tile.is_some())
}

fn qkv_fp8(g: &Graph, sizes: &[(tessera_graph::DimName, u64)], seed: u64) -> [Tensor; 3] {
    let mut noise = Noise(seed);
    let mut draw = |i: usize| fill(g, &g.entries[0].inputs[i].ty, sizes, &mut noise).unwrap();
    [draw(0), snap_fp8(draw(1)), snap_fp8(draw(2))]
}

#[test]
fn gqa256_share_lowering_gates() {
    let mut g = ragged_gqa256_graph(1, 128, 16, 16, 2, 64, false);
    (g.entries[0].inputs[0].ty.dtype, g.nodes[0].ty.dtype) = (DType::Bf16, DType::Bf16);
    let sizes = [(Seqs, 1), (Context, 128), (Rows, 16)];
    let pins = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);

    // Default share_rows=1 stays on today's path (no prep step).
    let mut dev_def = cuda_dev("sm_121", Compute::Bf16).pinned(pins.clone());
    dev_def.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
    let p_def = lower(&g, 0, &sizes, &dev_def).unwrap();
    assert_eq!(
        find_entry(&p_def, "fast_gqa256_attend").0,
        "bf16xy_tessera_gqa256_attend_fp8"
    );
    assert!(
        !p_def
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_share_prep")
    );

    // share_rows=2 and share_rows=4 activate prep + attend.
    for r in [2usize, 4] {
        let mut dev_sr = cuda_dev("sm_121", Compute::Bf16).pinned(pins.clone());
        dev_sr.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
        dev_sr
            .knobs
            .parse(&format!("fast_gqa256_attend:share_rows={r}"))
            .unwrap();
        let p_sr = lower(&g, 0, &sizes, &dev_sr).unwrap();
        assert_eq!(
            find_entry(&p_sr, "fast_gqa256_share_prep").0,
            format!("tessera_gqa256_share{r}_prep")
        );
        assert_eq!(
            find_entry(&p_sr, "fast_gqa256_attend").0,
            format!("bf16xy_tessera_gqa256_attend_fp8_share{r}")
        );
        assert!(
            find_step(&p_sr, "fast_gqa256_attend")
                .kernel
                .needs()
                .mxfp8_tile
        );

        // 1M and u32::MAX contexts lower on the shared path.
        for ctx in [1_048_576u64, u32::MAX as u64] {
            let mut g_big = ragged_gqa256_graph(1, ctx, 16, 16, 2, 64, false);
            (g_big.entries[0].inputs[0].ty.dtype, g_big.nodes[0].ty.dtype) =
                (DType::Bf16, DType::Bf16);
            let p_big =
                lower(&g_big, 0, &[(Seqs, 1), (Context, ctx), (Rows, 16)], &dev_sr).unwrap();
            assert_eq!(
                find_entry(&p_big, "fast_gqa256_share_prep").0,
                format!("tessera_gqa256_share{r}_prep")
            );
            assert_eq!(
                find_entry(&p_big, "fast_gqa256_attend").0,
                format!("bf16xy_tessera_gqa256_attend_fp8_share{r}")
            );
        }

        // Context past u32::MAX hits the u32 launch bound.
        let over = u32::MAX as u64 + 1;
        let mut g_over = ragged_gqa256_graph(1, over, 16, 16, 2, 64, false);
        (
            g_over.entries[0].inputs[0].ty.dtype,
            g_over.nodes[0].ty.dtype,
        ) = (DType::Bf16, DType::Bf16);
        let p_over = lower(
            &g_over,
            0,
            &[(Seqs, 1), (Context, over), (Rows, 16)],
            &dev_sr,
        )
        .unwrap();
        assert!(!p_over.steps.iter().any(|s| matches!(
            s.kernel.name(),
            "fast_gqa256_attend" | "fast_gqa256_share_prep"
        )));

        // splits > 1 stays on today's path.
        let mut dev_sp = dev_sr.clone();
        dev_sp.knobs.parse("fast_gqa256_attend:splits=2").unwrap();
        let p_sp = lower(&g, 0, &sizes, &dev_sp).unwrap();
        assert_eq!(
            find_entry(&p_sp, "fast_gqa256_attend").0,
            "bf16x_tessera_gqa256_attend_fp8"
        );

        // Sinks stays on today's path.
        let mut g_sink = ragged_gqa256_graph(1, 128, 16, 16, 2, 64, true);
        (
            g_sink.entries[0].inputs[0].ty.dtype,
            g_sink.nodes[0].ty.dtype,
        ) = (DType::Bf16, DType::Bf16);
        let p_sink = lower(&g_sink, 0, &sizes, &dev_sr).unwrap();
        assert_eq!(
            find_entry(&p_sink, "fast_gqa256_attend").0,
            "bf16xy_tessera_gqa256_attend_fp8"
        );

        // All 4 I/O variants get distinct entries and keys.
        let mut entries = Vec::new();
        let mut keys = Vec::new();
        for (q_dt, y_form, prefix) in [
            (DType::F32, F32_FORM, ""),
            (DType::Bf16, F32_FORM, "bf16x_"),
            (DType::F32, BF16_FORM, "bf16y_"),
            (DType::Bf16, BF16_FORM, "bf16xy_"),
        ] {
            let mut g_io = g.clone();
            (g_io.entries[0].inputs[0].ty.dtype, g_io.nodes[0].ty.dtype) = (q_dt, q_dt);
            let mut d = cuda_dev("sm_121", Compute::Bf16)
                .pinned(Pins::default().kept(FP8_FORM).outputs(y_form));
            d.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
            d.knobs
                .parse(&format!("fast_gqa256_attend:share_rows={r}"))
                .unwrap();
            let p = lower(&g_io, 0, &sizes, &d).unwrap();
            let (e, k) = find_entry(&p, "fast_gqa256_attend");
            assert_eq!(e, format!("{prefix}tessera_gqa256_attend_fp8_share{r}"));
            entries.push(e);
            keys.push(k.unwrap());
        }
        entries.sort_unstable();
        entries.dedup();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!((entries.len(), keys.len()), (4, 4));
    }
}

#[test]
fn gqa256_share_cases() {
    // Disjoint, identical, causal tail, empty, remainder, and mixed-slot cases.
    let (seqs, ctx, rows, picks) = (2usize, 130usize, 129usize, 71usize);
    let sizes = [
        (Seqs, seqs as u64),
        (Context, ctx as u64),
        (Rows, rows as u64),
    ];
    let g = ragged_gqa256_graph(
        seqs as u64,
        ctx as u64,
        rows as u64,
        16,
        2,
        picks as u64,
        false,
    );
    let qkv_t = qkv_fp8(&g, &sizes, 1201);

    // Split slots at row 107. Row 128 is remainder.
    let split = 107usize;
    let mut slots = vec![0u32; rows];
    let mut positions = vec![0u32; rows];
    for r in 0..rows {
        if r < split {
            slots[r] = 0;
            positions[r] = r as u32;
        } else {
            slots[r] = 1;
            positions[r] = (r - split) as u32;
        }
    }

    let mut ids = vec![SKIP; rows * picks];
    // Default QSA-like unique 4-key blocks + causal tail for all rows.
    for r in 0..rows {
        let pos = positions[r] as usize;
        let row = &mut ids[r * picks..(r + 1) * picks];
        let full_blks = (pos + 1) / 4;
        let take_blks = full_blks.min(16);
        let mut k = 0usize;
        for b in 0..take_blks {
            let blk = (b * 3 + (r / 2)) % full_blks;
            if (0..b).any(|p| ((p * 3 + (r / 2)) % full_blks) == blk) {
                continue;
            }
            for sub in 0..4 {
                row[k] = (blk * 4 + sub) as u32;
                k += 1;
            }
        }
        for t in (full_blks * 4)..=pos {
            row[k] = t as u32;
            k += 1;
        }
    }

    // Group [64..68]: 4 rows sharing identical picks plus tail.
    for r in 64..68 {
        let row = &mut ids[r * picks..(r + 1) * picks];
        row.fill(SKIP);
        for b in 0..16 {
            for sub in 0..4 {
                row[b * 4 + sub] = (b * 4 + sub) as u32;
            }
        }
        row[64] = 65; // Filtered for row 64, kept for rows 65..67.
        row[65] = 67; // Kept only for row 67.
        row[66] = 68; // Future for all four.
    }

    // Group [76..80]: 4 completely disjoint unsorted rows plus tails.
    for off in 0..4 {
        let r = 76 + off;
        let row = &mut ids[r * picks..(r + 1) * picks];
        row.fill(SKIP);
        for i in 0..4 {
            let blk = (3 - i) * 4 + off;
            for sub in 0..4 {
                row[i * 4 + sub] = (blk * 4 + sub) as u32;
            }
        }
        row[16] = r as u32;
    }

    // Group [80, 81]: disjoint unsorted blocks plus unaligned tails.
    {
        let (left, right) = ids.split_at_mut(81 * picks);
        let row0 = &mut left[80 * picks..81 * picks];
        let row1 = &mut right[0..picks];
        row0.fill(SKIP);
        row1.fill(SKIP);
        for i in 0..10 {
            let b_even = (9 - i) * 2;
            let b_odd = i * 2 + 1;
            for sub in 0..4 {
                row0[i * 4 + sub] = (b_even * 4 + sub) as u32;
                row1[i * 4 + sub] = (b_odd * 4 + sub) as u32;
            }
        }
        row0[40] = 80;
        row1[40] = 81;
    }

    // Group [82, 83]: empty row 82, scattered row 83.
    ids[82 * picks..83 * picks].fill(SKIP);
    {
        let row = &mut ids[83 * picks..84 * picks];
        row.fill(SKIP);
        for (i, dst) in row.iter_mut().enumerate().take(16) {
            *dst = (i * 5) as u32;
        }
        row[70] = 83;
    }

    // Group [84..88]: all four rows empty.
    ids[84 * picks..88 * picks].fill(SKIP);

    // Group [100, 101]: partial overlap plus causal tail keys.
    for r in 100..=101 {
        let row = &mut ids[r * picks..(r + 1) * picks];
        row.fill(SKIP);
        let mut k = 0usize;
        for b in 0..8 {
            let blk = if b < 4 { b * 3 } else { b * 3 + (r - 100) };
            for sub in 0..4 {
                row[k] = (blk * 4 + sub) as u32;
                k += 1;
            }
        }
        row[k] = 100;
        row[k + 1] = 101;
        row[k + 2] = 102;
        row[k + 3] = 103;
    }

    let feeds = pack_feeds(qkv_t, ids, slots, positions, picks);
    let want = run_kept(&g, &[], &mut Store::default(), 0, &feeds).unwrap();
    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();

    for settings in cuda_runs() {
        if !has_fp8_mma(&settings) {
            continue;
        }
        for sr in [2usize, 4] {
            for (label, layout) in [("dense", kept::DENSE), ("paged16", &kept::PAGED16)] {
                let pins = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);
                let mut dev = share_dev(&settings, pins, sr);
                dev.kept = layout;
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                assert_eq!(
                    find_entry(&plan, "fast_gqa256_attend").0,
                    format!("bf16y_tessera_gqa256_attend_fp8_share{sr}")
                );
                let mut runner = open(plan, &settings).unwrap();
                if label == "paged16" {
                    reverse_pages(runner.as_mut()).unwrap();
                }
                let got = runner.run(&views).unwrap();
                assert_out(&format!("share{sr} {label}"), &got, &want, 3.0e-2);
            }
        }
    }
}

#[test]
fn gqa256_share_variants() {
    // gqa=12 (per_kv=2) + all 4 I/O variants + RING layout + mixed TIER_HOST.
    let (ctx, rows, heads, kv, picks) = (128usize, 64usize, 24usize, 2usize, 67usize);
    let g_ref = ragged_gqa256_graph(
        1,
        ctx as u64,
        rows as u64,
        heads as u64,
        kv as u64,
        picks as u64,
        false,
    );
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let qkv_t = qkv_fp8(&g_ref, &sizes, 1303);
    let mut ids = vec![SKIP; rows * picks];
    for r in 0..rows {
        let row = &mut ids[r * picks..(r + 1) * picks];
        let full_blks = (r + 1) / 4;
        let take_blks = full_blks.min(16);
        for b in 0..take_blks {
            let blk = (b * 3 + (r / 2)) % full_blks;
            if (0..b).any(|p| ((p * 3 + (r / 2)) % full_blks) == blk) {
                continue;
            }
            for sub in 0..4 {
                row[b * 4 + sub] = (blk * 4 + sub) as u32;
            }
        }
        for t in (full_blks * 4)..=r {
            row[64 + (t - full_blks * 4)] = t as u32;
        }
    }
    let q_vals = qkv_t[0].floats().unwrap().to_vec();
    let (_, q_bf16) = x_pair_of(vec![rows, heads, 256], q_vals, true);
    let feeds = pack_feeds(
        qkv_t,
        ids,
        vec![0u32; rows],
        (0..rows as u32).collect(),
        picks,
    );
    let want = run_kept(&g_ref, &[], &mut Store::default(), 0, &feeds).unwrap();
    let expected = want[0].floats().unwrap();
    let views_f32: Vec<_> = feeds.iter().map(Tensor::view).collect();
    let mut views_bf16 = views_f32.clone();
    views_bf16[0] = q_bf16.view();

    for settings in cuda_runs() {
        if !has_fp8_mma(&settings) {
            continue;
        }
        for sr in [2usize, 4] {
            for (q_dt, y_form, prefix) in [
                (DType::F32, F32_FORM, ""),
                (DType::Bf16, F32_FORM, "bf16x_"),
                (DType::F32, BF16_FORM, "bf16y_"),
                (DType::Bf16, BF16_FORM, "bf16xy_"),
            ] {
                let mut g = g_ref.clone();
                (g.entries[0].inputs[0].ty.dtype, g.nodes[0].ty.dtype) = (q_dt, q_dt);
                let pins = Pins::default().kept(FP8_FORM).outputs(y_form);
                let mut dev = share_dev(&settings, pins, sr);
                if prefix == "bf16xy_" {
                    dev.kept = kept::RING;
                }
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                assert_eq!(
                    find_entry(&plan, "fast_gqa256_attend").0,
                    format!("{prefix}tessera_gqa256_attend_fp8_share{sr}")
                );
                let views = if q_dt == DType::Bf16 {
                    &views_bf16
                } else {
                    &views_f32
                };
                let got = open(plan, &settings).unwrap().run(views).unwrap()[0]
                    .view()
                    .to_f32()
                    .unwrap();
                assert_close(&format!("share{sr} io {prefix}"), &got, expected, 4.0e-2);
            }

            // Mixed TIER_HOST page 0 and VRAM page 1.
            let g_host = ragged_gqa256_graph(1, 32, 4, 16, 2, 32, false);
            let h_sizes = [(Seqs, 1), (Context, 32), (Rows, 4)];
            let mut dev = share_dev(&settings, Pins::all(F32_FORM).kept(FP8_FORM), sr);
            dev.kept = &kept::PAGED16;
            let plan = lower(&g_host, 0, &h_sizes, &dev).unwrap();
            let mut runner = open(plan.clone(), &settings).unwrap();
            if runner.open_host_kv(2, 16, Backed::Lead).unwrap() == HostPool::None {
                continue;
            }
            let upload_pages = |r: &mut dyn tessera_run::Run, pages: &[u32]| {
                let bytes: Vec<u8> = pages.iter().copied().flat_map(u32::to_le_bytes).collect();
                for slot in [plan.table, plan.index_table].into_iter().flatten() {
                    r.held_mut().upload(slot, &bytes).unwrap();
                }
            };
            let z4 = |h, val| Tensor::f32(vec![4, h, 256], vec![val; 4 * h * 256]);
            upload_pages(runner.as_mut(), &[0, 1]);
            let mut ids_p = vec![SKIP; 4 * 32];
            for r in 0..4 {
                ids_p[r * 32] = r as u32;
            }
            let f_p = pack_feeds(
                [z4(16, 1.0), z4(2, 4.0), z4(2, 8.0)],
                ids_p,
                vec![0; 4],
                vec![0, 1, 2, 3],
                32,
            );
            let v_p: Vec<_> = f_p.iter().map(Tensor::view).collect();
            runner.run(&v_p).unwrap();

            upload_pages(runner.as_mut(), &[HOST_BIT, 1]);
            let mut ids_m = vec![SKIP; 4 * 32];
            for r in 0..4 {
                ids_m[r * 32] = r as u32;
                ids_m[r * 32 + 1] = (16 + r) as u32;
            }
            let f_m = pack_feeds(
                [z4(16, 1.0), z4(2, 0.0), z4(2, 2.0)],
                ids_m,
                vec![0; 4],
                vec![16, 17, 18, 19],
                32,
            );
            let v_m: Vec<_> = f_m.iter().map(Tensor::view).collect();
            let got = runner.run(&v_m).unwrap();
            let out = got[0].floats().unwrap();
            assert_close(
                &format!("share{sr} tier_host"),
                out,
                &vec![1.0f32; out.len()],
                1.0e-2,
            );
        }
    }
}

#[test]
#[ignore = "requires nvcc (CUDA toolkit)"]
fn gqa256_share_ptxas_sm121() {
    use std::process::Command;
    use tessera_lower::Source;

    let mut g = ragged_gqa256_graph(1, 32768, 4096, 16, 2, 2051, false);
    let sizes = [(Seqs, 1), (Context, 32768), (Rows, 4096)];
    let tmp = std::path::Path::new("/tmp/tessera_gqa256_share_ptx");
    std::fs::create_dir_all(tmp).unwrap();

    for sr in [2usize, 4] {
        for (tag, q_dt, y_form) in [
            ("f32", DType::F32, F32_FORM),
            ("bf16x", DType::Bf16, F32_FORM),
            ("bf16y", DType::F32, BF16_FORM),
            ("bf16xy", DType::Bf16, BF16_FORM),
        ] {
            (g.entries[0].inputs[0].ty.dtype, g.nodes[0].ty.dtype) = (q_dt, q_dt);
            let pins = Pins::default().kept(FP8_FORM).outputs(y_form);
            let mut dev = cuda_dev("sm_121", Compute::Bf16).pinned(pins);
            dev.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
            dev.knobs
                .parse(&format!("fast_gqa256_attend:share_rows={sr}"))
                .unwrap();
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            for kname in ["fast_gqa256_share_prep", "fast_gqa256_attend"] {
                if kname == "fast_gqa256_share_prep" && tag != "bf16xy" {
                    continue;
                }
                let step = find_step(&plan, kname);
                let Source::Fixed { text: _, entry } = step.kernel.source() else {
                    panic!("expected fixed source for {kname}");
                };
                let cu_path = tmp.join(format!("r{sr}_{tag}_{kname}.cu"));
                let cubin_path = tmp.join(format!("r{sr}_{tag}_{kname}.cubin"));
                std::fs::write(&cu_path, step_text(step)).unwrap();
                let out = Command::new("nvcc")
                    .args([
                        "-arch=sm_121a",
                        "--std=c++17",
                        "-cubin",
                        "--ptxas-options=-v",
                        "-o",
                    ])
                    .arg(&cubin_path)
                    .arg(&cu_path)
                    .output()
                    .expect("run nvcc");
                let log = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                assert!(
                    out.status.success(),
                    "nvcc failed for r{sr}/{tag}/{entry}:\n{log}"
                );
                println!("=== sm_121a ptxas [r{sr} {tag}] {entry} ===\n{log}");
                for line in log.lines() {
                    if line.contains("bytes stack frame") {
                        assert!(
                            line.contains(
                                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
                            ),
                            "spills in r{sr}/{tag}/{entry}: {line}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "GPU benchmark"]
fn gqa256_share_bench() {
    let cases = [
        ("2K", 2048usize, 2048usize, 2051usize),
        ("8K", 8192usize, 2048usize, 2051usize),
        ("32K", 32768usize, 4096usize, 2051usize),
    ];
    let configs: [(&str, &[&str]); 4] = [
        (
            "base_fp8_mma0",
            &[
                "fast_gqa256_attend:splits=1",
                "fast_gqa256_attend:fp8_mma=0",
            ],
        ),
        (
            "base_fp8_mma1",
            &[
                "fast_gqa256_attend:splits=1",
                "fast_gqa256_attend:fp8_mma=1",
            ],
        ),
        (
            "share2",
            &[
                "fast_gqa256_attend:splits=1",
                "fast_gqa256_attend:share_rows=2",
            ],
        ),
        (
            "share4",
            &[
                "fast_gqa256_attend:splits=1",
                "fast_gqa256_attend:share_rows=4",
            ],
        ),
    ];

    for settings in cuda_runs() {
        if !has_fp8_mma(&settings) {
            continue;
        }
        let pins = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);
        for (tag, ctx, rows, picks) in cases {
            let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
            let mut g = ragged_gqa256_graph(1, ctx as u64, rows as u64, 16, 2, picks as u64, false);
            (g.entries[0].inputs[0].ty.dtype, g.nodes[0].ty.dtype) = (DType::Bf16, DType::Bf16);

            let mut ids = vec![SKIP; rows * picks];
            let past = ctx - rows;
            if past == 0 {
                for r in 0..rows {
                    let row = &mut ids[r * picks..(r + 1) * picks];
                    for (k, dst) in row.iter_mut().enumerate().take((r + 1).min(picks)) {
                        *dst = k as u32;
                    }
                }
            } else {
                let n_blks_total = past / 4;
                for r in 0..rows {
                    let row = &mut ids[r * picks..(r + 1) * picks];
                    let (grp4, sub4) = (r / 4, r % 4);
                    let mut k = 0usize;
                    for b in 0..128 {
                        let blk = (grp4 * 17 + b * 13) % n_blks_total;
                        for s in 0..4 {
                            row[k] = (blk * 4 + s) as u32;
                            k += 1;
                        }
                    }
                    for b in 0..320 {
                        if b % 4 == sub4 {
                            continue;
                        }
                        let blk = (grp4 * 31 + 2000 + b * 11) % n_blks_total;
                        for s in 0..4 {
                            row[k] = (blk * 4 + s) as u32;
                            k += 1;
                        }
                    }
                    for b in 0..144 {
                        let blk = (r * 97 + 4000 + b * 7) % n_blks_total;
                        for s in 0..4 {
                            row[k] = (blk * 4 + s) as u32;
                            k += 1;
                        }
                    }
                    let pos = (past + r) as u32;
                    row[2048] = pos.saturating_sub(2);
                    row[2049] = pos.saturating_sub(1);
                    row[2050] = pos;
                }
            }

            let q_bf16 = x_pair_of(vec![rows, 16, 256], vec![0.125f32; rows * 16 * 256], true).1;
            let k_t = Tensor::f32(vec![rows, 2, 256], vec![0.25f32; rows * 2 * 256]);
            let v_t = Tensor::f32(vec![rows, 2, 256], vec![0.5f32; rows * 2 * 256]);
            let slots = vec![0u32; rows];
            let positions: Vec<u32> = (past as u32..ctx as u32).collect();
            let feeds = pack_feeds([q_bf16, k_t, v_t], ids, slots, positions, picks);
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();

            // Build all four runners once, then time in ABBA order.
            let mut runners: Vec<(&str, Box<dyn tessera_run::Run>, usize)> = Vec::new();
            for (label, knobs) in configs {
                let mut dev = Device::guess(&settings)
                    .pinned(pins.clone())
                    .with_compute(Compute::Bf16);
                dev.kept = &kept::PAGED16;
                for k in knobs {
                    dev.knobs.parse(k).unwrap();
                }
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                let fallbacks = plan
                    .steps
                    .iter()
                    .filter(|s| s.kernel.name().contains("fallback"))
                    .count();
                runners.push((label, open(plan, &settings).unwrap(), fallbacks));
            }
            for (_, r, _) in &mut runners {
                for _ in 0..3 {
                    r.run(&views).unwrap();
                }
            }
            let order = [0usize, 1, 2, 3, 3, 2, 1, 0];
            let mut totals = [0.0f64; 4];
            let mut prep_ms = [0.0f64; 4];
            let mut attn_ms = [0.0f64; 4];
            let iters = 10usize;
            for &idx in &order {
                let (_, r, _) = &mut runners[idx];
                r.profiling(true);
                for _ in 0..iters {
                    r.run(&views).unwrap();
                }
                let prof = r.take_profile().unwrap();
                for (name, sp) in &prof.spent {
                    let ms = sp.seconds * 1000.0 / (sp.count.max(1) as f64);
                    if name.contains("share_prep") {
                        prep_ms[idx] += ms;
                        totals[idx] += ms;
                    } else if name.contains("gqa256") {
                        attn_ms[idx] += ms;
                        totals[idx] += ms;
                    }
                }
            }
            println!(
                "=== ABBA BENCH {tag} (rows={rows}, ctx={ctx}, picks={picks}, 2x{iters} iters) ==="
            );
            for (idx, (label, _, fallbacks)) in runners.iter().enumerate() {
                let tot = totals[idx] / 2.0;
                let pr = prep_ms[idx] / 2.0;
                let at = attn_ms[idx] / 2.0;
                println!(
                    "  {label:14}: total={tot:.3} ms (prep={pr:.3}, attend={at:.3}, fallbacks={fallbacks})"
                );
            }
        }
    }
}
