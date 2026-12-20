//! Qwen4 MoE engine parity with forward, and TP4 plan audits.

use std::collections::{BTreeMap, BTreeSet};

use tessera_engine::p2p::sum_plan;
use tessera_engine::testing::{check_chunked, host_settings, open_target, ple_table, push_rows};
use tessera_engine::{PleConfig, PleStore, Tensor};
use tessera_gpukit::backend::Backend as Gpu;
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, DimName, Graph, MoeShard, Parts, shard_mode};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::kernels::AllReduce;
use tessera_lower::{Cluster, Compute, Device, Pins, Platform, Recipe, ZoneKind, lower};
use tessera_models::Stack;
use tessera_models::qwen4_exp::{self, Config, Moe, Ple, RotatedMoe, program, stepper};
use tessera_testkit::{Noise, weights};

fn check_moe_parity(c: &Config, ple_cfg: PleConfig) -> Vec<f32> {
    let fwd = program::<Moe>(c);
    let step = stepper::<Moe>(c);
    let w = weights(&fwd, &mut Noise(7));
    let seq0 = [1u32, 3, 5, 2, 7, 4, 9, 6, 15, 2, 8];
    let seq1 = [4u32, 0, 11, 13, 2, 1, 6, 3, 5, 7, 10];
    let ctx = seq0.len();
    let ple_width = ple_cfg.embed_dim();
    let mut ref_ple = PleStore::open(ple_cfg.clone()).unwrap();
    let mut all_rows = Vec::new();
    for (s, seq) in [seq0, seq1].iter().enumerate() {
        push_rows(&mut all_rows, s as u32, seq, 0..ctx);
    }
    let ple_flat = ref_ple.fill(&all_rows, all_rows.len()).unwrap();
    let ple_fwd = Tensor::f32(vec![2, ctx, ple_width], ple_flat.floats().unwrap().to_vec());
    let toks = [seq0, seq1].concat();
    let pos: Vec<u32> = (0..2).flat_map(|_| 0..ctx as u32).collect();
    let fwd_out = tessera_interp::run(
        &fwd,
        &w,
        0,
        &[
            Tensor::u32(vec![2, ctx], toks),
            Tensor::u32(vec![2, ctx], pos),
            ple_fwd,
        ],
    )
    .unwrap();
    let ref_logits = fwd_out[0].floats().unwrap().to_vec();
    let mut engine = open_target(&step, &w, 16, &host_settings());
    engine.set_ple(PleStore::open(ple_cfg).unwrap());
    check_chunked(
        &mut engine,
        [&seq0, &seq1],
        &ref_logits,
        c.stack.vocab as usize,
    );
    ref_logits
}

#[test]
fn step_matches_forward() {
    let c = Config::tiny();
    let (ple_path, ple_cfg) = ple_table();
    let norm_logits = check_moe_parity(&c, ple_cfg.clone());
    let mut unnorm = c.clone();
    unnorm.norm_topk_prob = false;
    let raw_logits = check_moe_parity(&unnorm, ple_cfg.clone());
    assert_ne!(norm_logits, raw_logits, "norm_topk_prob=false must differ");
    let (ple_path2, mut ple_cfg2) = ple_table();
    ple_cfg2.tables[0].multipliers = vec![400_009, 500_009, 600_011];
    let multi_ple = PleConfig {
        tables: vec![ple_cfg.tables[0].clone(), ple_cfg2.tables[0].clone()],
        ..ple_cfg
    };
    let mut multi = unnorm;
    multi.ple.as_mut().unwrap().layers = vec![0, 1];
    check_moe_parity(&multi, multi_ple);
    let _ = std::fs::remove_file(ple_path);
    let _ = std::fs::remove_file(ple_path2);
}

fn fn_tp4_graph() -> (Graph, Parts) {
    let mut cfg = qwen4_exp::Config::qwen4_27b(1, 2048);
    cfg.stack = Stack::sized([248_320, 2560, 48, 16, 256, 512], 1, 2048);
    cfg.kv_heads = 2;
    cfg.hc_rank = 320;
    cfg.experts = 512;
    cfg.top_k = 10;
    cfg.shared_ffn = 512;
    cfg.linear.value_heads = 32;
    cfg.layers = cfg.layers[..48].to_vec();
    cfg.ple = Some(Ple {
        layers: vec![1],
        dim: 256,
        window: 4,
        dilation: 3,
        heads: 16,
        ngram_vocab_size_base: 20_000_000,
        seed: 1234,
    });
    cfg.eos_token = 151_645;
    let g = qwen4_exp::stepper::<RotatedMoe>(&cfg);
    let parts = Parts::even(4);
    let sharded = shard_mode(&g, &parts, &|_, _, _, _| true, MoeShard::Tp).unwrap();
    (sharded.graph.wired(DType::Bf16), parts)
}

fn fn_tp4_device(parts: &Parts) -> Device {
    let k3 = named("trellis_k3_pmcgx").expect("k3 pmcgx form");
    let k4 = named("trellis_k4_pmcgx_rot").expect("k4 pmcgx rot form");
    let mut pins = Pins::all(BF16_FORM);
    for k in ["*.moe.gate", "*.moe.up", "*.moe.down"] {
        pins = pins.pin(k, k3);
    }
    for k in ["*.moe.shared.gate", "*.moe.shared.up", "*.moe.shared.down"] {
        pins = pins.pin(k, k4);
    }
    for k in ["*_su", "*_sv", "*signs*"] {
        pins = pins.pin(k, F32_FORM);
    }
    let mut r = Recipe {
        pins: pins.activations(BF16_FORM).kept(BF16_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    r.settle();
    let b70 = Platform::preset("intel", "0xe223").expect("B70 preset");
    Device::default()
        .on(b70)
        .with(&r)
        .zoned(Cluster::mesh(4, ZoneKind::Gpu))
        .ranked(vec![0, 1, 2, 3])
        .uneven(parts.0.clone())
        .as_rank(0)
}

type Entries = BTreeMap<String, BTreeSet<String>>;

fn fn_tp4_audit(g: &Graph, dev: &Device, rows: u64) -> (Entries, Entries) {
    let all = [
        (Seqs, 1u64),
        (Rows, rows),
        (Context, 2048),
        (Segments, 1),
        (Picks, rows),
    ];
    let dims: Vec<(DimName, u64)> = all
        .into_iter()
        .filter(|(d, _)| g.dims.iter().any(|x| x.name == *d))
        .collect();
    let plan = lower(g, 0, &dims, dev).unwrap_or_else(|e| panic!("lower {rows}: {e}"));
    let (mut entries, mut sums) = (Entries::new(), Entries::new());
    let arch = dev.platform.arch.as_str();
    for s in &plan.steps {
        let site = s.site.clone().unwrap_or_default();
        entries
            .entry(site.clone())
            .or_default()
            .insert(s.kernel.entry().to_string());
        if s.kernel.name() == AllReduce::NAME {
            let wire = s.kernel.wire().expect("all_reduce wire");
            let bf16 = s.reads[0].form.name() == "bf16" && s.write.form.name() == "bf16";
            let (sched, grid) = sum_plan(&dev.knobs, arch, Gpu::Intel, 4, s.write.len, wire, bf16);
            sums.entry(site)
                .or_default()
                .insert(format!("sched={sched} grid={grid}"));
        }
    }
    (entries, sums)
}

/// Row-dependent families the plan may switch on.
fn allowed(site: &str, a: &BTreeSet<String>, b: &BTreeSet<String>) -> bool {
    let all: BTreeSet<&str> = a.iter().chain(b.iter()).map(String::as_str).collect();
    let every = |p: &str| all.iter().all(|e| e.starts_with(p));
    let moe = site.contains(".moe@") && !site.contains(".shared.");
    let dense = site.contains(".shared.") && every("intel_trellis_k8_b2_r");
    let picked = moe && every("intel_trellis_picked_");
    let view = moe
        && all
            .iter()
            .all(|e| e.starts_with("plan_strided") || e.starts_with("map_x4_"));
    let maps =
        (site.contains(".attention@") || site.contains(".moe.signs_in@")) && every("map_x4_");
    let tail = site.starts_with("tail@")
        && all
            .iter()
            .all(|e| e.starts_with("plan_cast") || e.starts_with("map_"));
    dense || picked || view || maps || tail
}

fn diff(base: &Entries, cur: &Entries) -> Vec<String> {
    let keys: BTreeSet<&String> = base.keys().chain(cur.keys()).collect();
    let mut out = Vec::new();
    for site in keys {
        let a = base.get(site).cloned().unwrap_or_default();
        let b = cur.get(site).cloned().unwrap_or_default();
        if a != b && !allowed(site, &a, &b) {
            out.push(format!("{site}: {a:?} / {b:?}"));
        }
    }
    out
}

#[test]
fn fn_tp4_row_parity() {
    let (g, parts) = fn_tp4_graph();
    let dev = fn_tp4_device(&parts);
    let (eb, sb) = fn_tp4_audit(&g, &dev, 1);
    assert_eq!(sb.len(), 84, "all_reduce sites");
    assert!(
        sb.values().flatten().all(|x| x == "sched=4 grid=1"),
        "{sb:?}"
    );
    for r in [2u64, 4, 8, 16] {
        let (ec, sc) = fn_tp4_audit(&g, &dev, r);
        let bad = diff(&eb, &ec);
        assert!(bad.is_empty(), "rows={r} sites:\n{}", bad.join("\n"));
        assert_eq!(sb, sc, "rows={r}");
    }
}

#[test]
fn fn_tp4_gates_off() {
    let (g, parts) = fn_tp4_graph();
    let mut dev = fn_tp4_device(&parts);
    dev.knobs.parse("intel_mm_bf16_narrow:min_m=1").unwrap();
    dev.knobs.parse("p2p_sum:one_shot_max_bytes=16384").unwrap();
    let (eb, sb) = fn_tp4_audit(&g, &dev, 1);
    for r in [2u64, 4, 8, 16] {
        let (ec, sc) = fn_tp4_audit(&g, &dev, r);
        assert_eq!(diff(&eb, &ec).len(), 192, "rows={r} entries");
        let switched = sb.iter().filter(|(k, a)| sc.get(*k) != Some(*a)).count();
        assert_eq!(switched, if r == 2 { 0 } else { 84 }, "rows={r} sums");
    }
}
