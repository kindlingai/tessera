use crate::fixtures::{TemplateChat, glm53v};
use crate::mocks::{MockGenerator, MockTokens, json, on_chat, stream};
use serde_json::json;
use std::sync::{Arc, OnceLock};
use tessera_tasks::api::{Finish, Tokens};
#[test]
fn glm53_vision_chat() {
    let slot = glm53v(&["Red square, ", "blue circle."], None);
    let img_url = "data:image/png;base64,AQID";
    let msg = |extras: serde_json::Value| {
        json!({"model": "m", "chat_template_kwargs": extras, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_url}},
            {"type": "text", "text": "List the shapes."}
        ]}]})
    };
    let check_direct = |req: serde_json::Value| {
        let (st, got) = json(&slot, "/v1/chat/completions", Some(req));
        let m = &got["choices"][0]["message"];
        assert!(st == 200 && m["content"] == "Red square, blue circle.");
        assert!(m.get("reasoning_content").is_none());
        assert!(got["usage"].get("completion_tokens_details").is_none());
    };
    // Multimodal reasoning_effort=low closes <think> for whole and SSE content.
    let low_req = msg(json!({"reasoning_effort": "low"}));
    check_direct(low_req.clone());
    let (s_status, sse) = stream(&slot, "/v1/chat/completions", low_req);
    assert!(s_status == 200 && sse.contains("\"content\":\"Red square, \""));
    assert!(sse.contains("\"content\":\"blue circle.\"") && !sse.contains("reasoning_content"));
    // Explicit enable_thinking=true without </think> recovers content on clean stop.
    let forced = msg(json!({"enable_thinking": true, "reasoning_effort": "low"}));
    check_direct(forced.clone());
    // Length truncation mid-thought keeps reasoning_content instead of promoting.
    let cut = glm53v(&["Checking shapes..."], Some(Finish::Length));
    let (c_st, cut_got) = json(&cut, "/v1/chat/completions", Some(forced));
    let c0 = &cut_got["choices"][0];
    assert!(c_st == 200 && c0["finish_reason"] == "length");
    assert!(c0["message"]["content"] == "");
    assert_eq!(c0["message"]["reasoning_content"], "Checking shapes...");
    // Text-only GLM-5.3 still starts in thinking and splits </think> normally.
    let tslot = glm53v(&["2+2=4", "</think>4"], None);
    let treq = json!({"model": "m", "chat_template_kwargs": {"reasoning_effort": "low"}, "messages": [{"role": "user", "content": "2+2?"}]});
    let (t_st, t_got) = json(&tslot, "/v1/chat/completions", Some(treq));
    let tm = &t_got["choices"][0]["message"];
    assert!(t_st == 200 && tm["reasoning_content"] == "2+2=4" && tm["content"] == "4");
    // Mistral 5 vision card, [IMG] render, and [THINK] split.
    let m5_tpl = "{%- for m in messages -%}<s>[INST]{%- for p in m.content -%}{%- if p.type == 'text' -%}{{ p.text }}{%- else -%}[IMG]{%- endif -%}{%- endfor -%}[/INST]{%- endfor -%}";
    let m5_cfg = format!(
        r#"{{"response_template":{}}}"#,
        include_str!("../../chat/formats/mistral5.json")
    );
    let m5_mock = Arc::new(MockGenerator {
        vision_model: Some("mistral5"),
        ..MockGenerator::saying(&["[THINK]Ok.[/THINK]", "Square."])
    });
    let m5_chat = TemplateChat::new(
        m5_tpl,
        tessera_chat::ResponseParser::from_config(&m5_cfg).unwrap(),
    )
    .with_marks(("[IMG]", "[IMG]"));
    let mut m5_model = on_chat(Arc::new(m5_chat), m5_mock.clone());
    m5_model.info.context = 512;
    let m5_slot = Arc::new(OnceLock::from(m5_model));
    let (mst, ms) = json(&m5_slot, "/v1/models", None);
    assert!(
        mst == 200
            && ms["data"][0]["vision"] == true
            && ms["data"][0]["vision_model"] == "mistral5"
    );
    let m5_req = json!({"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":img_url}},{"type":"text","text":"Describe."}]}]});
    let (m5_st, m5_got) = json(&m5_slot, "/v1/chat/completions", Some(m5_req));
    let m5_msg = &m5_got["choices"][0]["message"];
    assert_eq!(
        (m5_st, MockTokens.decode(&m5_mock.prompt.lock().unwrap())),
        (200, "<s>[INST][IMG]Describe.[/INST]".into())
    );
    assert_eq!(
        (
            m5_mock.images.lock().unwrap().as_slice(),
            m5_msg["reasoning_content"].as_str(),
            m5_msg["content"].as_str()
        ),
        (&[vec![1u8, 2, 3]][..], Some("Ok."), Some("Square."))
    );
}
#[test]
fn multipart_text_routes() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/hf/inkling2");
    let src = std::fs::read_to_string(dir.join("chat_template.jinja")).unwrap();
    let cfg = std::fs::read_to_string(dir.join("tokenizer_config.json")).unwrap();
    let mock = Arc::new(MockGenerator::saying(&["ok<|end_message|>"]));
    let parser = tessera_chat::ResponseParser::from_config(&cfg).unwrap();
    let chat = TemplateChat::new(&src, parser);
    let mut m = on_chat(Arc::new(chat), mock.clone());
    m.info.context = 512;
    let slot = Arc::new(OnceLock::from(m));
    let (a, b) = ("<reminder>be careful</reminder>", "Fix the bug.");
    let u = |s: &str| format!("<|message_user|><|content_text|>{s}<|end_message|>");
    let (ua, ub) = (u(a), u(b));
    let want = format!(
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>{ua}{ub}"
    );
    let ps = json!([{"type": "text", "text": a}, {"type": "text", "text": b}]);
    let one = json!({"messages": [{"role": "user", "content": ps}]});
    let (ts, tok) = json(&slot, "/tokenize", Some(one));
    let ids: Vec<u32> = serde_json::from_value(tok["tokens"].clone()).unwrap();
    assert_eq!((ts, MockTokens.decode(&ids)), (200, want.clone()));
    let sys = format!(
        "<|message_system|><|content_text|>s1<|end_message|><|message_system|><|content_text|>s2<|end_message|>{want}"
    );
    let c = json!({"model": "m", "messages": [{"role": "user", "content": ps}]});
    let ms = json!({"model": "m", "max_tokens": 8, "system": [{"type": "text", "text": "s1"}, {"type": "text", "text": "s2"}], "messages": [{"role": "user", "content": ps}]});
    let r = json!({"model": "m", "input": [{"role": "user", "content": [{"type": "input_text", "text": a}, {"type": "input_text", "text": b}]}]});
    for (p, body, exp) in [
        ("/v1/chat/completions", c, &want),
        ("/v1/messages", ms, &sys),
        ("/v1/responses", r, &want),
    ] {
        assert_eq!(json(&slot, p, Some(body)).0, 200, "{p}");
        assert_eq!(MockTokens.decode(&mock.prompt.lock().unwrap()), *exp, "{p}");
    }
}
