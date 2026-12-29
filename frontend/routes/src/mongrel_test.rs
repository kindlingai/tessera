use crate::mocks::{MockGenerator, json, loaded_as};
use crate::mongrel::escape_cache;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, sync::Arc};
use tessera_engine::mongrelkv::{
    BOLT_GLOBAL_HEAD_DIM, BOLT_KV_HEADS, KvQuantKind, MemoryPageManifest, MkkvLayer, MkkvPage,
    MongrelKvScope, compute_combined_page_checksum, encode_mkkv_v1, quantize_mkkv_tensor,
    sha256_hex,
};
use tessera_engine::{MongrelConfig, MongrelPlan};

#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
fn make_fixture(sys: Option<&str>) -> PathBuf {
    let tag = format!("tessera-route-mk-{}-{}", std::process::id(), sys.is_some());
    let dir = std::env::temp_dir().join(tag);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let n = 2 * usize::from(BOLT_KV_HEADS) * usize::from(BOLT_GLOBAL_HEAD_DIM);
    let q = KvQuantKind::Int8Group32;
    let (kd, ks) = quantize_mkkv_tensor(&vec![0.1f32; n], q).unwrap();
    let (vd, vs) = quantize_mkkv_tensor(&vec![-0.1f32; n], q).unwrap();
    let page = MkkvPage {
        scope: MongrelKvScope::Donor23Only,
        quant: q,
        group_size: 32,
        n_tokens: 2,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2: false,
        layers: vec![MkkvLayer {
            layer_id: 23,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            is_global: true,
            quant: Some(q),
            k_data: kd,
            v_data: vd,
            k_scales_f16: ks,
            v_scales_f16: vs,
        }],
    };
    let blob = encode_mkkv_v1(&page).unwrap();
    fs::write(dir.join("p.mkkv"), &blob).unwrap();
    if let Some(sys_text) = sys {
        let raw = b"doc";
        let man = MemoryPageManifest {
            memory_id: 1,
            content_hash: sha256_hex(raw),
            checksum: compute_combined_page_checksum(raw, Some(&blob)),
            system_prompt_sha256: Some(sha256_hex(sys_text.as_bytes())),
            ..MemoryPageManifest::default()
        };
        fs::write(dir.join("p.raw"), raw).unwrap();
        fs::write(
            dir.join("p.manifest.json"),
            serde_json::to_vec(&man).unwrap(),
        )
        .unwrap();
    }
    dir
}

fn merge(mut base: Value, extra: Value) -> Value {
    if let (Some(dst), Some(src)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    base
}

fn chat_body(extra: Value) -> Value {
    merge(
        json!({"messages": [{"role": "system", "content": "sys-a"}, {"role": "user", "content": "hi"}], "mongrel_kv": {"page_path": "p.mkkv"}}),
        extra,
    )
}

#[test]
fn routes_mongrel_security() {
    let dir = make_fixture(Some("sys-a"));
    let mock = Arc::new(MockGenerator::default());
    let post = |s, p, v| json(s, p, Some(v)).0;
    let chat = "/v1/chat/completions";
    // Disabled by default rejects with HTTP 400.
    let disabled = loaded_as(&mock, |m| m.strict = false);
    assert_eq!(post(&disabled, chat, chat_body(json!({}))), 400);
    // Enabled server suppresses server default thinking controls on MongrelKV.
    let mut cfg = MongrelConfig::default();
    cfg.allowed_dirs.push(dir.clone());
    cfg.policy.require_system_prompt_sha256 = true;
    let enabled = loaded_as(&mock, |m| {
        m.info.context = 256;
        m.strict = false;
        m.mongrel = Some(Arc::new(cfg.clone()));
        m.default_effort = Some("high".into());
        m.default_thinking_budget = Some(128);
    });
    let (st, resp_body) = json(&enabled, chat, Some(chat_body(json!({}))));
    assert_eq!(st, 200, "unexpected chat error: {resp_body}");
    let took = mock.took();
    assert!(took.mongrel.is_some() && took.thinking_budget.is_none());
    // System mismatch, thinking bypasses, non-zero offset, unknown fields fail 400.
    for extra in [
        json!({"messages": [{"role": "system", "content": "bad"}, {"role": "user", "content": "hi"}]}),
        json!({"reasoning_effort": "high"}),
        json!({"effort": "high"}),
        json!({"effort_name": "high"}),
        json!({"steering_profile": "demo"}),
        json!({"steering_scale": 1.5}),
        json!({"reasoning": {}}),
        json!({"chat_template_kwargs": {"enable_thinking": true}}),
        json!({"chat_template_kwargs": {"thinking_budget": 1024}}),
        json!({"thinking": {"type": "disabled", "budget_tokens": 2048}}),
        json!({"output_config": {"effort": "high"}}),
        json!({"thinking_budget": 16}),
        json!({"thinking_budget_tokens": 16}),
        json!({"max_thinking_tokens": 16}),
        json!({"stream": true, "mongrel_kv": {"page_path": "p.mkkv", "pos_offset": 4}}),
        json!({"mongrel_kv": {"page_path": "p.mkkv", "extra_field": 1}}),
    ] {
        assert_eq!(post(&enabled, chat, chat_body(extra)), 400);
    }
    // Raw /v1/completions, /v1/responses, and /v1/messages checks.
    let bad = |ep, b: &Value, ex| assert_eq!(post(&enabled, ep, merge(b.clone(), ex)), 400);
    let cmp_b = json!({"prompt": "hi", "mongrel_kv": {"page_path": "p.mkkv"}});
    for ex in [json!({}), json!({"enable_thinking": true})] {
        bad("/v1/completions", &cmp_b, ex);
    }
    let rsp_b =
        json!({"instructions": "sys-a", "input": "hi", "mongrel_kv": {"page_path": "p.mkkv"}});
    assert_eq!(post(&enabled, "/v1/responses", rsp_b.clone()), 200);
    for ex in [
        json!({"previous_response_id": "r1"}),
        json!({"reasoning": {"effort": "medium"}}),
        json!({"reasoning": {"effort": "none", "budget_tokens": 8}}),
    ] {
        bad("/v1/responses", &rsp_b, ex);
    }
    let msg_b = json!({"max_tokens": 4, "system": "sys-a", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": {"page_path": "p.mkkv"}});
    assert_eq!(post(&enabled, "/v1/messages", msg_b.clone()), 200);
    for ex in [
        json!({"thinking": {"type": "enabled", "budget_tokens": 8}}),
        json!({"thinking": {"type": "disabled", "budget_tokens": 2048}}),
        json!({"output_config": {"effort": "high"}}),
    ] {
        bad("/v1/messages", &msg_b, ex);
    }
    // Pre-HTTP-200 geometry check rejects incompatible plans before enqueue.
    let bad_plan = loaded_as(&mock, |m| {
        m.mongrel = Some(Arc::new(cfg.clone()));
        m.mongrel_plan = Some(Arc::new(MongrelPlan {
            mixers: vec![],
            attn: vec![],
            delta: vec![],
            ssm: vec![],
            swa_rewritten: false,
            has_qsa: false,
            has_other_state: false,
            context: 16,
        }));
    });
    let st_bad = post(&bad_plan, chat, chat_body(json!({"stream": true})));
    assert_eq!(st_bad, 400);
    assert_eq!(escape_cache("mongrelkv:x"), "standard:mongrelkv:x");
    // Manifest-less pages reject explicit base_fingerprint or system_prompt_sha256 pins.
    let raw_dir = make_fixture(None);
    let mut raw_cfg = MongrelConfig::default();
    raw_cfg.allowed_dirs.push(raw_dir.clone());
    let raw_srv = loaded_as(&mock, |m| {
        m.info.context = 256;
        m.strict = false;
        m.mongrel = Some(Arc::new(raw_cfg.clone()));
    });
    let (sys_sha, bad_fp) = (sha256_hex(b"sys-a"), "a".repeat(64));
    assert_eq!(post(&raw_srv, chat, chat_body(json!({}))), 200);
    for mk in [
        json!({"page_path": "p.mkkv", "base_fingerprint": bad_fp}),
        json!({"page_path": "p.mkkv", "system_prompt_sha256": sys_sha}),
    ] {
        let req = chat_body(json!({"mongrel_kv": mk}));
        assert_eq!(post(&raw_srv, chat, req), 400);
    }
    let _ = fs::remove_dir_all(&raw_dir);
    let _ = fs::remove_dir_all(&dir);
}
