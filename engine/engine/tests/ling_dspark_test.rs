//! Ling DSpark, speculative verification and offline GB10 lowering.

use tessera_engine::ds41::dspark::ling;
use tessera_engine::testing::{host_settings, ling_draft, open_target, row};
use tessera_engine::{Place, bailing, dflash_shard, mla};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, Graph, Parts, PathSeg, Placement, Role};
use tessera_graph_passes::{DEFAULT_MIN_GATHER_ELEMS, MoeShard, shard_with};
use tessera_lower::form::{BF16_FORM as BF, named};
use tessera_lower::{Backend, Cache, Compute, Device, PEEK, Pick, Pins, Platform, Settings, Wants};
use tessera_rules as _;
use tessera_testkit::Noise;

// Target vocabulary and KDA decay guards.
fn guarded(report: &tessera_lower::Report, ranks: usize) -> bool {
    if report.weight_widens != 0 || !report.declined.is_empty() || report.unused_favor.is_some() {
        return false;
    }
    let [site] = &report.findings[..] else {
        return false;
    };
    let [reject] = &site.rejections[..] else {
        return false;
    };
    match (ranks, site.rule, site.kernel.as_str(), reject.rule) {
        (1, "argmax", "peaks_chunk+argmax", "cuda_route") => {
            site.count == 1 && reject.reason == "width 157184 or k 1 outside wave top_k"
        }
        (2 | 4, "map", "map", "cuda_kda_decay") => {
            site.count == 63
                && site.site.starts_with("Scale(-5.0)")
                && reject.reason.starts_with("estimated slower than map")
        }
        _ => false,
    }
}

fn expert_pins(g: &Graph, draft: bool, ranks: usize) -> Pins {
    let tier = match (draft, ranks) {
        (true, _) => "trellis_k3_pmul1x_f16",
        (false, 4) => "trellis_k4p5_pmul1x_f16",
        _ => "trellis_k2p5_pmul1x_f16",
    };
    let mut pins = Pins::all(BF).activations(BF).kept(BF);
    for (form, names) in [
        (
            "f32",
            &["dt_bias", "a_log", "router_bias", "signs_in", "signs_out"][..],
        ),
        ("f16", &["gate_sv", "up_sv", "down_su"]),
        ("b128_f16", &["gate_su", "up_su", "down_sv"]),
    ] {
        for name in names {
            pins = pins.pin(&format!("*.{name}"), named(form).unwrap());
        }
    }
    for w in &g.weights {
        if w.ty.rank() == 3 {
            pins = pins.pin(&PathSeg::dotted(&w.path), named(tier).unwrap());
        }
    }
    pins
}

fn lower(g: &Graph, draft: bool, ranks: usize) {
    let pins = expert_pins(g, draft, ranks);
    let mut spark = Platform::preset("cuda", "sm_121").unwrap();
    spark.arch = "sm_121a".into();
    let mut dev = Device::default().on(spark).with_compute(Compute::Bf16);
    let sh;
    let g = if ranks == 1 {
        g
    } else {
        let parts = Parts::even(ranks);
        let shares = pins.shares(g);
        let mode = MoeShard::Tp;
        let min = DEFAULT_MIN_GATHER_ELEMS;
        let split = if draft {
            dflash_shard::shard_with(g, &parts, &shares, mode, min)
        } else {
            shard_with(g, &parts, &shares, mode, min)
        }
        .unwrap();
        sh = split.graph.wired(DType::Fp8);
        for w in sh.weights.iter().filter(|w| w.ty.rank() == 3) {
            assert_ne!(w.ty.placement, Placement::Replicated, "{:?}", w.path);
        }
        dev = Place::mesh(ranks, vec![], true).device(dev);
        &sh
    };
    let dev = dev.pinned(pins);
    let mut cache = Cache::default();
    let mut sizes = vec![(Seqs, 1), (Rows, 5), (Context, 4096), (Segments, 1)];
    sizes.push(if draft { (Picks, 1) } else { (PEEK, 1) });
    for entry in 0..if draft { g.entries.len() } else { 1 } {
        let wants = Wants::roles(g, entry, &[Role::Tokens, Role::Taps]);
        let vary = &[Context, Segments];
        let report = cache.explain(g, entry, wants, &sizes, vary, &dev).unwrap();
        if !draft {
            let (plan, _) = cache.wanting(g, entry, wants, &sizes, vary, &dev).unwrap();
            let mut commits = std::collections::BTreeMap::new();
            for step in &plan.steps[plan.commit()] {
                *commits.entry(step.kernel.name()).or_insert(0) += 1;
            }
            assert_eq!(commits.get("fast_group_pool"), Some(&9));
            assert_eq!(commits.get("cuda_delta_dec_fast"), Some(&63));
            assert_eq!(commits.get("conv_silu_tri_cuda_bf16"), Some(&63));
        }
        assert!(
            !report.has_fallbacks() || (!draft && guarded(&report, ranks)),
            "tp={ranks}, entry={entry}: {}",
            report.format(10)
        );
    }
}

#[test]
fn ling_lower() {
    let mut c = bailing::Config::ling33_flash(1, 4096);
    c.base.stack.taps = vec![56, 64, 72];
    let mut cfg = ling_draft(&c, 156894, 256, 2048);
    cfg.wide = Some(7);
    let g = ling::stepper::<mla::RotatedMoe>(&cfg, true);
    let target = bailing::stepper::<bailing::RotatedMoe>(&c);
    for tp in [1, 2, 4] {
        lower(&g, true, tp);
        lower(&target, false, tp);
    }
}

#[test]
fn ling_verify_across_groups() {
    // Preserve the mixer schedule and taps at reduced width.
    let mut c = bailing::Config::ling33_flash(1, 40);
    let small = bailing::Config::small_csa();
    c.index = small.index;
    c.base = small.base;
    let s = &mut c.base.stack;
    (s.layers, s.hidden, s.ffn, s.max_seqs, s.max_context) = (72, 16, 16, 1, 40);
    s.taps = vec![56, 64, 72];
    verify_groups(c, host_settings());
}

#[test]
fn ling_cuda_group_pool() {
    if !tessera_gpukit::testing::gpu_required(Backend::Cuda) {
        return;
    }
    tessera_gpukit::testing::require_gpu();
    let mut c = bailing::Config::small_csa();
    let s = &mut c.base.stack;
    (s.max_seqs, s.max_context, s.taps) = (1, 40, vec![1, 2, 4]);
    let mut settings = host_settings();
    settings.backend = Pick::Gpu(Backend::Cuda);
    verify_groups(c, settings);
}

fn verify_groups(c: bailing::Config, settings: Settings) {
    let width = (c.base.stack.hidden as usize) * c.base.stack.taps.len();
    let cuda = settings.gpu() == Some(Backend::Cuda);
    let same = |a: &[f32], b: &[f32]| {
        let diff = tessera_testkit::max_abs_diff(a, b);
        assert!(diff <= if cuda { 1e-5 } else { 0.0 }, "diff {diff}");
    };
    let g = bailing::stepper::<bailing::Moe>(&c);
    let w = tessera_testkit::weights_with(&g, &mut Noise(37), |_| {
        (0.0, if cuda { 0.125 } else { 1.0 })
    });
    let open = || open_target(&g, &w, 40, &settings);
    let (mut ar, mut spec) = (open(), open());
    let input = |i| row(0, i + 1, i);
    let prefix: Vec<_> = (0..10).map(input).collect();
    spec.step_taps(&prefix).unwrap();
    for r in prefix {
        ar.step_taps(&[r]).unwrap();
    }
    let mut pos = 10;
    for keep in [0, 1, 3, 5] {
        let before = spec.recurrent_state().unwrap();
        assert!(!before.is_empty());
        same(&ar.recurrent_state().unwrap(), &before);
        let rows: Vec<_> = (pos..pos + 5).map(input).collect();
        let (ids, taps) = spec.verify(&rows).unwrap();
        assert_eq!(spec.recurrent_state().unwrap(), before);
        if cuda {
            assert!(spec.kernels().contains_key("fast_group_pool"));
        }
        assert_eq!(taps.len(), rows.len() * width);
        if keep == 1 {
            spec.commit_rows(&[true, false, false, false, false])
                .unwrap();
        } else {
            spec.commit(keep).unwrap();
        }
        for (i, r) in rows.into_iter().take(keep).enumerate() {
            let (token, hidden) = ar.step_taps(&[r]).unwrap();
            assert_eq!(token, [ids[i]]);
            same(&hidden, &taps[i * width..(i + 1) * width]);
            pos += 1;
        }
        same(
            &spec.recurrent_state().unwrap(),
            &ar.recurrent_state().unwrap(),
        );
        // Overwrite rejected rows, then query across the next complete group.
        for _ in 0..4 {
            let r = [row(0, 61 - pos, pos)];
            let (got, a) = spec.step_taps(&r).unwrap();
            let (want, b) = ar.step_taps(&r).unwrap();
            assert_eq!(got, want);
            same(&a, &b);
            pos += 1;
        }
    }
}
