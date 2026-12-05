//! Preset, live config match, PLE, and rotated graph tests.

use tessera_models::keys::{Keys, Offered};
use tessera_models::preset;
use tessera_models::qwen4_exp::{Config, Moe, Ple, RotatedMoe, program, stepper};

const LIVE_CONFIG: &str = concat!(
    r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","#,
    r#""text_config":{"attention_bias":false,"eos_token_id":248044,"full_attention_interval":4,"#,
    r#""hc_count":4,"hc_lowrank":256,"head_dim":256,"heads_per_ngram":8,"hidden_act":"silu","#,
    r#""hidden_size":2048,"indexer_budget":2048,"indexer_compress_ratio":4,"indexer_head_dim":128,"#,
    r#""indexer_kv_heads":1,"indexer_n_heads":4,"linear_conv_kernel_dim":4,"#,
    r#""linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"#,
    r#""linear_value_head_dim":128,"max_position_embeddings":1048576,"model_type":"qwen4_moe_text","#,
    r#""moe_intermediate_size":512,"ngram_size":3,"ngram_vocab_size_base":10000000,"#,
    r#""num_attention_heads":16,"num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":40,"#,
    r#""num_key_value_heads":2,"output_gate_type":"sigmoid","partial_rotary_factor":0.25,"#,
    r#""ple_conv_kernel_size":4,"ple_embed_dim":2048,"ple_layer_ids":[2],"rms_norm_eps":1e-6,"#,
    r#""rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"#,
    r#""partial_rotary_factor":0.25,"rope_theta":10000000},"shared_expert_intermediate_size":512,"#,
    r#""tie_word_embeddings":false,"vocab_size":248320}}"#,
);

fn shape_tuple(c: &Config) -> impl PartialEq + std::fmt::Debug {
    let q = c.qsa.map(|q| (q.heads, q.head_dim, q.budget, q.compress));
    let p = c.ple.as_ref().map(|p| {
        (
            p.layers.clone(),
            p.dim,
            p.window,
            p.dilation,
            p.heads,
            p.ngram_vocab_size_base,
            p.seed,
        )
    });
    let s = &c.stack;
    let l = &c.linear;
    (
        (s.vocab, s.hidden, s.layers, s.heads, s.head_dim, s.ffn),
        (c.kv_heads, c.rotary, c.rope_theta, c.eps),
        (c.hc_count, c.hc_rank, c.experts, c.top_k, c.norm_topk_prob),
        (c.shared_ffn, c.gate_act, c.eos_token, c.tied),
        (c.mrope_section, c.mrope_interleaved, c.layers.clone()),
        (l.key_heads, l.value_heads, l.key_dim, l.value_dim, l.window),
        (q, p),
    )
}

#[test]
fn preset_and_ple() {
    let p = preset::named("qwen4_moe").unwrap();
    assert!(p.small.is_some() && p.step.is_some() && p.forward.is_some());

    let offered = [Offered::parse("config.json", LIVE_CONFIG).unwrap()];
    let mut keys = Keys::new(&offered);
    let parsed = Config::read(&mut keys, 1, 1024);
    keys.finish().unwrap();
    let full = Config::qwen4_35b_a3b(1, 1024);
    assert_eq!(shape_tuple(&parsed), shape_tuple(&full));

    let mut cfg = Config::moe_tiny();
    cfg.ple = Some(Ple {
        layers: vec![1],
        dim: 32,
        window: 4,
        dilation: 3,
        heads: 16,
        ngram_vocab_size_base: 10_000_000,
        seed: 1234,
    });
    cfg.eos_token = 15;
    assert_eq!(program::<Moe>(&cfg).weights, stepper::<Moe>(&cfg).weights);

    let rfwd = program::<RotatedMoe>(&full);
    let rstp = stepper::<RotatedMoe>(&full);
    assert_eq!(rfwd.weights, rstp.weights);
    tessera_graph::verify(&rfwd).unwrap();
    tessera_graph::verify(&rstp).unwrap();
}

#[test]
fn qwen4_l2_strip() {
    use tessera_graph::DimName::{Context, Rows, Seqs};
    use tessera_lower::{Compute, Device, Pins, Plan, Platform, Step, form::*, lower};
    use tessera_rules as _;
    use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights};
    let cnt = |p: &Plan, k: &str| p.steps.iter().filter(|s| s.kernel.name() == k).count();
    let k = |s: &Step| (s.kernel.name() == "cuda_mm_mxfp8_reduce").then(|| s.kernel.sizes()[2]);
    let ks = |p: &Plan| p.steps.iter().filter_map(k).max();
    let mut c = Config::tiny();
    (c.stack.hidden, c.stack.layers, c.stack.max_context) = (2048, 1, 2048);
    (c.hc_count, c.hc_rank, c.ple) = (4, 256, None);
    (c.linear.value_heads, c.linear.value_dim) = (32, 128);
    c.layers = vec![tessera_models::qwen35::Mixing::Linear];
    let g = stepper::<Moe>(&c);
    let m = named("mxfp8").unwrap();
    let pins = Pins::all(BF16_FORM).activations(F32_FORM);
    let pins = pins.pin("*a_log*", F32_FORM).pin("*hc.down", m);
    let pins = pins.pin("*hc.up", m).pin("*.out", m);
    let mut p0 = Platform::preset("cuda", "sm_121").unwrap();
    p0.name = "NVIDIA GB10".into();
    let mut dev = Device::guess(&Default::default()).on(p0);
    dev = dev.pinned(pins.clone()).with_compute(Compute::Bf16);
    let s2 = [(Seqs, 1), (Rows, 2048), (Context, 2048)];
    let p2 = lower(&g, 0, &s2, &dev).unwrap();
    let p1 = lower(&g, 0, &[(Seqs, 1), (Rows, 1024), (Context, 1024)], &dev).unwrap();
    dev.knobs.parse("l2_strip:budget_mib=0").unwrap();
    let pb = lower(&g, 0, &s2, &dev).unwrap();
    let (hc, ng) = ("cuda_hc_post_norm", "norm_gate_cuda_wbf16");
    assert_eq!([cnt(&pb, hc), cnt(&p2, hc), cnt(&p1, hc)], [1, 8, 4]);
    assert!(ks(&p2) > ks(&pb) && [cnt(&pb, ng), cnt(&p2, ng), cnt(&p1, ng)] == [1, 2, 1]);
    for set in tessera_run_device::testing::runs() {
        let mut d = Device::guess(&set).pinned(pins.clone());
        if d.platform.backend == "cuda" && d.platform.arch.starts_with("sm_12") {
            let (ws, t) = (weights(&g, &mut Noise(2048)), tessera_interp::Tensor::u32);
            let u = |f: fn(u32) -> u32| t(vec![2048], (0..2048).map(f).collect());
            let ins = [u(|i| i % 16), u(|i| i), u(|_| 0)];
            let vs: Vec<_> = ins.iter().map(tessera_interp::Tensor::view).collect();
            d = d.with_compute(Compute::Bf16);
            d.knobs.parse("l2_strip:budget_mib=22").unwrap();
            let ps = lower(&g, 0, &s2, &d).unwrap();
            d.knobs.parse("l2_strip:budget_mib=0").unwrap();
            let pb = lower(&g, 0, &s2, &d).unwrap();
            assert!(cnt(&ps, hc) > 1 && ks(&ps) > ks(&pb));
            let run = |p: Plan| {
                let mut rt = tessera_run::open(p, &set).unwrap();
                for (i, w) in ws.iter().enumerate() {
                    rt.load(i as u32, w.view()).unwrap();
                }
                rt.run(&vs).unwrap()[1].view().to_f32().unwrap()
            };
            let (os, ob) = (run(ps), run(pb));
            assert!(cosine_f32(&os, &ob) > 0.999999 && max_abs_diff(&os, &ob) < 1e-4);
        }
    }
}
