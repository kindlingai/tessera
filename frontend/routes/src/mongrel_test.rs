use crate::mocks::{MockGenerator, json, loaded_as};
use crate::mongrel::escape_cache;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use tessera_engine::mongrelkv::{
    BOLT_GLOBAL_HEAD_DIM, BOLT_KV_HEADS, KvQuantKind, MemoryPageManifest, MkkvLayer, MkkvPage,
    MongrelKvScope, compute_combined_page_checksum, encode_mkkv_v1, quantize_mkkv_tensor,
    sha256_hex,
};
use tessera_engine::{MongrelConfig, MongrelPlan};

#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
fn make_fixture(sys: Option<&str>) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tessera-route-mk-{}-{}",
        std::process::id(),
        sys.is_some()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let elems = 2 * usize::from(BOLT_KV_HEADS) * usize::from(BOLT_GLOBAL_HEAD_DIM);
    let (kd, ks) = quantize_mkkv_tensor(&vec![0.1f32; elems], KvQuantKind::Int8Group32).unwrap();
    let (vd, vs) = quantize_mkkv_tensor(&vec![-0.1f32; elems], KvQuantKind::Int8Group32).unwrap();
    let page = MkkvPage {
        scope: MongrelKvScope::Donor23Only,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 2,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2: false,
        layers: vec![MkkvLayer {
            layer_id: 23,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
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

#[test]
fn routes_mongrel_security() {
    let dir = make_fixture(Some("sys-a"));
    let mock = Arc::new(MockGenerator::default());

    // Disabled by default rejects with HTTP 400.
    let disabled = loaded_as(&mock, |m| m.strict = false);
    let body = json!({
        "messages": [{"role": "system", "content": "sys-a"}, {"role": "user", "content": "hi"}],
        "mongrel_kv": {"page_path": "p.mkkv"}
    });
    assert_eq!(
        json(&disabled, "/v1/chat/completions", Some(body.clone())).0,
        400
    );

    // Enabled server suppresses server default thinking controls on MongrelKV.
    let mut cfg = MongrelConfig {
        allowed_dirs: vec![dir.clone()],
        ..MongrelConfig::default()
    };
    cfg.policy.require_system_prompt_sha256 = true;
    let enabled = loaded_as(&mock, |m| {
        m.info.context = 256;
        m.strict = false;
        m.mongrel = Some(Arc::new(cfg.clone()));
        m.default_effort = Some("high".into());
        m.default_thinking_budget = Some(128);
    });
    let (st, resp_body) = json(&enabled, "/v1/chat/completions", Some(body));
    assert_eq!(st, 200, "unexpected chat error: {resp_body}");
    let took = mock.took();
    assert!(took.mongrel.is_some() && took.thinking_budget.is_none());

    // System mismatch, thinking bypasses, non-zero offset, unknown fields fail 400.
    let msg = json!([{"role": "system", "content": "sys-a"}, {"role": "user", "content": "hi"}]);
    for bad in [
        json!({"messages": [{"role": "system", "content": "bad"}, {"role": "user", "content": "hi"}], "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"messages": msg, "reasoning_effort": "high", "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"messages": msg, "chat_template_kwargs": {"enable_thinking": true}, "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"messages": msg, "chat_template_kwargs": {"thinking_budget": 1024}, "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"messages": msg, "thinking": {"type": "disabled", "budget_tokens": 2048}, "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"messages": msg, "output_config": {"effort": "high"}, "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"messages": msg, "thinking_budget": 16, "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"messages": msg, "thinking_budget_tokens": 16, "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"messages": msg, "stream": true, "mongrel_kv": {"page_path": "p.mkkv", "pos_offset": 4}}),
        json!({"messages": msg, "mongrel_kv": {"page_path": "p.mkkv", "extra_field": 1}}),
    ] {
        assert_eq!(json(&enabled, "/v1/chat/completions", Some(bad)).0, 400);
    }

    // Raw /v1/completions rejects system_prompt_sha256-bound pages and thinking.
    assert_eq!(
        json(
            &enabled,
            "/v1/completions",
            Some(json!({"prompt": "hi", "mongrel_kv": {"page_path": "p.mkkv"}}))
        )
        .0,
        400
    );
    assert_eq!(json(&enabled, "/v1/completions", Some(json!({"prompt": "hi", "enable_thinking": true, "mongrel_kv": {"page_path": "p.mkkv"}}))).0, 400);

    // /v1/responses binds instructions and rejects session or reasoning bypasses.
    assert_eq!(json(&enabled, "/v1/responses", Some(json!({"instructions": "sys-a", "input": "hi", "mongrel_kv": {"page_path": "p.mkkv"}}))).0, 200);
    for bad in [
        json!({"instructions": "sys-a", "input": "hi", "previous_response_id": "r1", "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"instructions": "sys-a", "input": "hi", "reasoning": {"effort": "medium"}, "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"instructions": "sys-a", "input": "hi", "reasoning": {"effort": "none", "budget_tokens": 8}, "mongrel_kv": {"page_path": "p.mkkv"}}),
    ] {
        assert_eq!(json(&enabled, "/v1/responses", Some(bad)).0, 400);
    }

    // /v1/messages binds system and rejects thinking and disabled-budget bypasses.
    assert_eq!(json(&enabled, "/v1/messages", Some(json!({"max_tokens": 4, "system": "sys-a", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": {"page_path": "p.mkkv"}}))).0, 200);
    for bad in [
        json!({"max_tokens": 4, "system": "sys-a", "thinking": {"type": "enabled", "budget_tokens": 8}, "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"max_tokens": 4, "system": "sys-a", "thinking": {"type": "disabled", "budget_tokens": 2048}, "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": {"page_path": "p.mkkv"}}),
        json!({"max_tokens": 4, "system": "sys-a", "output_config": {"effort": "high"}, "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": {"page_path": "p.mkkv"}}),
    ] {
        assert_eq!(json(&enabled, "/v1/messages", Some(bad)).0, 400);
    }

    // Pre-HTTP-200 geometry check rejects incompatible plans before enqueue.
    let bad_plan = loaded_as(&mock, |m| {
        m.mongrel = Some(Arc::new(cfg.clone()));
        m.mongrel_plan = Some(Arc::new(MongrelPlan {
            mixers: Vec::new(),
            attn: Vec::new(),
            delta: Vec::new(),
            ssm: Vec::new(),
            swa_rewritten: false,
            has_qsa: false,
            has_other_state: false,
            context: 16,
        }));
    });
    assert_eq!(
        json(
            &bad_plan,
            "/v1/chat/completions",
            Some(json!({"messages": msg, "stream": true, "mongrel_kv": {"page_path": "p.mkkv"}}))
        )
        .0,
        400
    );
    assert_eq!(escape_cache("mongrelkv:x"), "standard:mongrelkv:x");
    let _ = fs::remove_dir_all(&dir);
}
