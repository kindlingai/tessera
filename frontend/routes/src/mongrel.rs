//! Fail-closed HTTP validation for MongrelKV memory pages.

use crate::Model;
use crate::wire::{Common, Kwargs, Refusal, Switch, bad};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::path::PathBuf;
use std::sync::Arc;
use tessera_chat::{Message, MessagePart};
use tessera_engine::mongrelkv::{constant_time_eq, sha256_hex};
use tessera_engine::{MongrelPage, MongrelRequest, check_page, escape_salt, load_page, parse_rope};

/// Untrusted per-request `mongrel_kv` JSON payload.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MongrelAsk {
    pub(crate) page_path: String,
    #[serde(default)]
    pub(crate) pos_offset: u32,
    pub(crate) captured_token_origin: Option<u32>,
    pub(crate) expected_crc32: Option<u32>,
    pub(crate) expected_sha256: Option<String>,
    pub(crate) system_prompt_sha256: Option<String>,
    pub(crate) base_fingerprint: Option<String>,
    pub(crate) tenant_id: Option<String>,
    pub(crate) rope_base: Option<f64>,
    pub(crate) rope_dim: Option<u32>,
    pub(crate) rope_style: Option<String>,
}

/// Escapes standard caller cache keys starting with `mongrelkv:`.
pub fn escape_cache(key: &str) -> String {
    escape_salt(key)
}

/// Returns true when `effort` explicitly disables reasoning.
pub(crate) fn effort_off(effort: &str) -> bool {
    matches!(
        effort.trim().to_ascii_lowercase().as_str(),
        "none" | "off" | "disabled" | "false" | "0"
    )
}

/// Rejects explicit chat thinking controls when MongrelKV is active.
pub(crate) fn check_chat_think(
    effort: Option<&str>,
    kwargs: &Kwargs,
    budget: Option<u32>,
) -> Result<(), Refusal> {
    if let Some(e) = effort
        && !effort_off(e)
    {
        return Err(bad(
            "mongrel_kv requires thinking and reasoning disabled",
            "reasoning_effort",
        ));
    }
    if let Some(e) = kwargs.reasoning_effort.as_deref()
        && !effort_off(e)
    {
        return Err(bad(
            "mongrel_kv requires thinking and reasoning disabled",
            "chat_template_kwargs",
        ));
    }
    if kwargs.enable_thinking == Some(true)
        || kwargs.thinking == Some(true)
        || kwargs.preserve_thinking == Some(true)
        || kwargs.clear_thinking == Some(false)
    {
        return Err(bad(
            "mongrel_kv requires enable_thinking to be false",
            "chat_template_kwargs",
        ));
    }
    if budget.is_some_and(|b| b > 0) {
        return Err(bad(
            "mongrel_kv requires thinking_budget to be 0 or omitted",
            "thinking_budget",
        ));
    }
    Ok(())
}

/// Rejects common thinking penalties or boosts when MongrelKV is active.
pub(crate) fn check_common_think(
    boost: Option<&Switch>,
    tp: Option<f32>,
    tf: Option<f32>,
) -> Result<(), Refusal> {
    let boost_on = match boost {
        None | Some(Switch::Flag(false)) => false,
        Some(Switch::Spec(s)) if s.trim() == "off" => false,
        _ => true,
    };
    if boost_on {
        return Err(bad(
            "mongrel_kv does not allow think_end_boost",
            "think_end_boost",
        ));
    }
    if tp.is_some_and(|v| v != 0.0) || tf.is_some_and(|v| v != 0.0) {
        return Err(bad(
            "mongrel_kv does not allow thinking penalties",
            "mongrel_kv",
        ));
    }
    Ok(())
}

/// Extracts canonical leading system/developer text from chat messages.
pub(crate) fn extract_sys(messages: &[Message]) -> Result<String, Refusal> {
    let mut parts = Vec::new();
    let mut saw_non_sys = false;
    for msg in messages {
        let is_sys = matches!(msg.role.as_str(), "system" | "developer");
        if !is_sys {
            saw_non_sys = true;
            continue;
        }
        if saw_non_sys {
            return Err(bad(
                "mongrel_kv requires system messages only at conversation start",
                "messages",
            ));
        }
        if let Some(ref text) = msg.content {
            parts.push(text.as_str());
        } else if let Some(ref blocks) = msg.parts {
            for b in blocks {
                match b {
                    MessagePart::Text { text } => parts.push(text.as_str()),
                    _ => {
                        return Err(bad(
                            "mongrel_kv system messages must contain only text",
                            "messages",
                        ));
                    }
                }
            }
        }
    }
    Ok(parts.join("\n"))
}

fn eq_hex_ci(a: &str, b: &str) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    constant_time_eq(a.as_bytes(), b.as_bytes())
}

/// Loads, cryptographically verifies, and pre-flight validates `ask`.
pub(crate) fn verify_ask(
    model: &Model,
    ask: &MongrelAsk,
    sys_prompt: Option<&str>,
    has_images: bool,
    has_prompt_lp: bool,
) -> Result<Arc<MongrelPage>, Refusal> {
    let Some(cfg) = model.mongrel.as_deref() else {
        return Err(bad(
            "mongrel_kv is disabled (configure --enable-mongrel-kv-dir)",
            "mongrel_kv",
        ));
    };
    if !cfg.enabled() {
        return Err(bad(
            "mongrel_kv is disabled (configure --enable-mongrel-kv-dir)",
            "mongrel_kv",
        ));
    }
    if has_images {
        return Err(bad(
            "mongrel_kv does not support multimodal image inputs",
            "mongrel_kv",
        ));
    }
    if has_prompt_lp {
        return Err(bad(
            "mongrel_kv does not support prompt_logprobs",
            "mongrel_kv",
        ));
    }
    if ask.pos_offset != 0 {
        return Err(bad(
            "HTTP mongrel_kv requires pos_offset == 0",
            "mongrel_kv",
        ));
    }
    let rope_style = ask
        .rope_style
        .as_deref()
        .map(parse_rope)
        .transpose()
        .map_err(|e| bad(e.to_string(), "mongrel_kv"))?;
    let bound_sys = match sys_prompt {
        Some(text) => {
            let actual = sha256_hex(text.as_bytes());
            if let Some(ref asked) = ask.system_prompt_sha256
                && !eq_hex_ci(asked, &actual)
            {
                return Err(bad(
                    "mongrel_kv system_prompt_sha256 disagrees with request system prompt",
                    "mongrel_kv",
                ));
            }
            Some(actual)
        }
        None => {
            if ask.system_prompt_sha256.is_some()
                || cfg.policy.require_system_prompt_sha256
                || cfg.policy.expected_system_prompt_sha256.is_some()
            {
                return Err(bad(
                    "raw /v1/completions cannot authenticate system_prompt_sha256",
                    "mongrel_kv",
                ));
            }
            None
        }
    };
    let req = MongrelRequest {
        page_path: PathBuf::from(&ask.page_path),
        pos_offset: 0,
        captured_origin: ask.captured_token_origin,
        expected_crc32: ask.expected_crc32,
        expected_sha256: ask.expected_sha256.clone(),
        system_sha256: bound_sys,
        pin_system: ask.system_prompt_sha256.is_some(),
        base_fp: ask.base_fingerprint.clone(),
        tenant_id: ask.tenant_id.clone(),
        rope_base: ask.rope_base,
        rope_dim: ask.rope_dim,
        rope_style,
    };
    let page = load_page(&req, cfg).map_err(|e| bad(e.to_string(), "mongrel_kv"))?;
    if sys_prompt.is_none()
        && page
            .manifest
            .as_ref()
            .and_then(|m| m.system_prompt_sha256.as_ref())
            .is_some()
    {
        return Err(bad(
            "raw /v1/completions cannot load a system_prompt_sha256-bound page",
            "mongrel_kv",
        ));
    }
    if let Some(plan) = model.mongrel_plan.as_deref() {
        check_page(plan, &page, model.info.context)
            .map_err(|e| bad(e.to_string(), "mongrel_kv"))?;
    }
    Ok(Arc::new(page))
}

/// Validates Anthropic `/v1/messages` thinking controls for MongrelKV.
pub(crate) fn check_msg_think(
    thinking_on: bool,
    effort: Option<&str>,
    budget: Option<u32>,
) -> Result<(), String> {
    if thinking_on {
        return Err("mongrel_kv requires thinking to be disabled".into());
    }
    if let Some(e) = effort
        && !effort_off(e)
    {
        return Err("mongrel_kv requires output_config.effort to be disabled".into());
    }
    if budget.is_some_and(|b| b > 0) {
        return Err("mongrel_kv requires thinking_budget to be 0 or omitted".into());
    }
    Ok(())
}

/// Validates Responses API thinking and session controls for MongrelKV.
pub(crate) fn check_resp_think(
    prev_id: Option<&str>,
    effort: Option<&str>,
    summary: Option<&str>,
    budget: Option<u32>,
) -> Result<(), Refusal> {
    if prev_id.is_some() {
        return Err(bad(
            "mongrel_kv cannot combine with previous_response_id",
            "previous_response_id",
        ));
    }
    if let Some(e) = effort
        && !effort_off(e)
    {
        return Err(bad(
            "mongrel_kv requires reasoning.effort to be disabled",
            "reasoning",
        ));
    }
    if summary.is_some() {
        return Err(bad(
            "mongrel_kv does not allow reasoning.summary",
            "reasoning",
        ));
    }
    if budget.is_some_and(|b| b > 0) {
        return Err(bad(
            "mongrel_kv requires thinking_budget to be 0 or omitted",
            "thinking_budget",
        ));
    }
    Ok(())
}

/// Prefix tokens hydrated by `page` (`pos_offset + n_tokens`).
pub(crate) fn prefix_len(page: Option<&MongrelPage>) -> usize {
    page.map_or(0, |p| (p.pos_offset as usize) + (p.n_tokens as usize))
}

const BUDGET_KEYS: &[&str] = &[
    "thinking_budget",
    "thinking_budget_tokens",
    "thinking_token_budget",
    "max_thinking_tokens",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "reasoning_max_tokens",
];

fn effort_val_off(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::String(s) => effort_off(s),
        Value::Number(n) => n.as_u64() == Some(0),
        _ => false,
    }
}

fn budget_val_off(val: &Value) -> bool {
    matches!(val, Value::Null) || val.as_u64() == Some(0)
}

fn thinking_val_off(val: &Value) -> bool {
    match val {
        Value::Null | Value::Bool(false) => true,
        Value::Object(m) => {
            m.len() == 1
                && m.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.eq_ignore_ascii_case("disabled"))
        }
        _ => false,
    }
}

fn reasoning_val_off(val: &Value) -> bool {
    match val {
        Value::Null | Value::Bool(false) => true,
        Value::Object(m) => {
            !m.is_empty()
                && m.iter().all(|(k, v)| match k.as_str() {
                    "effort" => effort_val_off(v),
                    "summary" => v.is_null(),
                    _ => false,
                })
        }
        _ => false,
    }
}

fn output_cfg_off(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::Object(m) => m.get("effort").is_none_or(effort_val_off),
        _ => false,
    }
}

fn check_think_obj(obj: &Map<String, Value>, param: &str) -> Result<(), Refusal> {
    if obj
        .get("enable_thinking")
        .is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)))
    {
        return Err(bad(
            "mongrel_kv requires enable_thinking to be false",
            param,
        ));
    }
    if obj.get("thinking").is_some_and(|v| !thinking_val_off(v)) {
        return Err(bad("mongrel_kv requires thinking to be disabled", param));
    }
    if obj.get("reasoning").is_some_and(|v| !reasoning_val_off(v)) {
        return Err(bad("mongrel_kv requires reasoning to be disabled", param));
    }
    if obj
        .get("reasoning_effort")
        .is_some_and(|v| !effort_val_off(v))
    {
        return Err(bad("mongrel_kv requires reasoning_effort disabled", param));
    }
    if obj.get("effort").is_some_and(|v| !effort_val_off(v)) {
        return Err(bad("mongrel_kv requires effort disabled", param));
    }
    if obj.get("effort_name").is_some_and(|v| !effort_val_off(v)) {
        return Err(bad("mongrel_kv requires effort_name disabled", param));
    }
    if obj.get("output_config").is_some_and(|v| !output_cfg_off(v)) {
        return Err(bad(
            "mongrel_kv requires output_config.effort disabled",
            param,
        ));
    }
    if obj
        .get("preserve_thinking")
        .is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)))
    {
        return Err(bad("mongrel_kv forbids preserve_thinking", param));
    }
    if obj
        .get("clear_thinking")
        .is_some_and(|v| !matches!(v, Value::Null | Value::Bool(true)))
    {
        return Err(bad("mongrel_kv forbids clear_thinking=false", param));
    }
    if obj.get("thinking_mode").is_some_and(|v| !effort_val_off(v)) {
        return Err(bad("mongrel_kv forbids thinking_mode", param));
    }
    for &key in BUDGET_KEYS {
        if obj.get(key).is_some_and(|v| !budget_val_off(v)) {
            return Err(bad(format!("mongrel_kv requires {key} to be 0"), key));
        }
    }
    Ok(())
}

/// Rejects raw JSON thinking or reasoning bypasses for MongrelKV.
pub(crate) fn check_raw_think(body: &[u8]) -> Result<(), Refusal> {
    let val: Value = serde_json::from_slice(body).map_err(|e| bad(e.to_string(), "mongrel_kv"))?;
    let Some(obj) = val.as_object() else {
        return Ok(());
    };
    check_think_obj(obj, "mongrel_kv")?;
    if let Some(kw) = obj.get("chat_template_kwargs")
        && !kw.is_null()
    {
        let Some(map) = kw.as_object() else {
            return Err(bad(
                "chat_template_kwargs must be a JSON object",
                "chat_template_kwargs",
            ));
        };
        check_think_obj(map, "chat_template_kwargs")?;
    }
    Ok(())
}

/// Validates and loads `mongrel_kv` for chat and text completions.
pub(crate) fn prep_common(
    model: &Model,
    ask: Option<&MongrelAsk>,
    body: &[u8],
    sys: Option<&str>,
    common: &Common,
    flags: (bool, bool, bool),
) -> Result<Option<Arc<MongrelPage>>, Refusal> {
    let Some(ask) = ask else {
        return Ok(None);
    };
    let (has_images, has_prompt_lp, starts_thinking) = flags;
    check_raw_think(body)?;
    check_common_think(
        common.think_end_boost.as_ref(),
        common.thinking_presence_penalty,
        common.thinking_frequency_penalty,
    )?;
    if common.steering_profile.is_some() {
        return Err(bad("mongrel_kv forbids steering", "steering_profile"));
    }
    if common.steering_scale.is_some() {
        return Err(bad("mongrel_kv forbids steering", "steering_scale"));
    }
    if starts_thinking {
        return Err(bad("mongrel_kv requires thinking disabled", "mongrel_kv"));
    }
    verify_ask(model, ask, sys, has_images, has_prompt_lp).map(Some)
}

/// Validates and loads `mongrel_kv` for `/v1/responses`.
pub(crate) fn prep_resp(
    model: &Model,
    ask: Option<&MongrelAsk>,
    body: &[u8],
    msgs: &[Message],
    has_images: bool,
    starts_thinking: bool,
) -> Result<Option<Arc<MongrelPage>>, Refusal> {
    let Some(ask) = ask else {
        return Ok(None);
    };
    check_raw_think(body)?;
    if starts_thinking {
        return Err(bad("mongrel_kv requires thinking disabled", "mongrel_kv"));
    }
    let sys = extract_sys(msgs)?;
    verify_ask(model, ask, Some(&sys), has_images, false).map(Some)
}

/// Validates and resolves Anthropic `/v1/messages` thinking effort.
pub(crate) fn msg_effort<'a>(
    model: &'a Model,
    mk_on: bool,
    think: Option<bool>,
    asked_effort: Option<&'a str>,
    asked_budget: Option<u32>,
) -> Result<(Option<bool>, Option<&'a str>), String> {
    if mk_on {
        check_msg_think(think == Some(true), asked_effort, asked_budget)?;
        return Ok((Some(false), None));
    }
    let (mut think, mut effort) =
        tessera_chat::choose_effort(think, asked_effort, model.default_effort.as_deref());
    crate::starve_think(model, asked_budget, &mut think, &mut effort);
    Ok((think, effort))
}

/// Validates and resolves Responses API thinking effort.
pub(crate) fn resp_effort<'a>(
    model: &'a Model,
    mk_on: bool,
    ask: (Option<&str>, Option<&'a str>, Option<&str>),
    budget: Option<u32>,
    guided: bool,
    parser: &mut Option<tessera_chat::ResponseParser>,
) -> Result<(Option<bool>, Option<&'a str>), Refusal> {
    let (prev_id, asked, summary) = ask;
    if mk_on {
        check_resp_think(prev_id, asked, summary, budget)?;
        let (mut think, mut effort) = (Some(false), None);
        crate::unframe_guided(guided, parser, &mut think, &mut effort);
        return Ok((think, effort));
    }
    let (mut think, mut effort) =
        tessera_chat::choose_effort(None, asked, model.default_effort.as_deref());
    crate::unframe_guided(guided, parser, &mut think, &mut effort);
    crate::starve_think(model, budget, &mut think, &mut effort);
    Ok((think, effort))
}

/// Validates and loads `mongrel_kv` for `/v1/messages`.
pub(crate) fn prep_msg(
    model: &Model,
    ask: Option<&MongrelAsk>,
    body: &[u8],
    msgs: &[Message],
    has_images: bool,
    starts_thinking: bool,
) -> Result<Option<Arc<MongrelPage>>, String> {
    let Some(ask) = ask else {
        return Ok(None);
    };
    check_raw_think(body).map_err(|e| e.message)?;
    if starts_thinking {
        return Err("mongrel_kv requires thinking disabled".into());
    }
    let sys = extract_sys(msgs).map_err(|e| e.message)?;
    verify_ask(model, ask, Some(&sys), has_images, false)
        .map(Some)
        .map_err(|e| e.message)
}
