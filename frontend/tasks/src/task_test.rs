use crate::api::watch::{End, Run, Running};
use crate::api::{Finish, Step};
use crate::task::{Image, Task, path};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// The `--clip <dir>` pipeline flag.
fn clip(flag: &str) -> Option<bool> {
    (flag == "--clip").then_some(true)
}

#[test]
fn flags_and_words() {
    let given = [
        "--n", "2", "--seed", "7", "--clip", "c", "-o", "a.png", "big", "pizza",
    ];
    let got = Image::parse(&args(&given), &clip).ok().unwrap();
    assert_eq!(
        (got.n, got.seed, got.prompt.as_str()),
        (Some(2), Some(7), "big pizza")
    );
    assert_eq!(got.load_flags(), ["--clip", "c"]);
    assert!(Image::parse(&args(&["--n", "x", "a"]), &clip).is_err());
    assert!(Image::parse(&args(&["--bad", "1", "a"]), &clip).is_err());
    let usage =
        "image [--n <k>] [--seed <s>] [--image-size <px>] [--clip <dir>] [-o <path>] [prompt...]";
    assert_eq!(Image::usage("[--clip <dir>]"), usage);
    assert!(
        Image::parse(&args(&["--help"]), &clip)
            .err()
            .is_some_and(|e| e.is_help())
    );
    assert!(
        Image::parse(&args(&["-h"]), &clip)
            .err()
            .is_some_and(|e| e.is_help())
    );
    assert!(
        Image::parse(&args(&["--help"]), &|_| Some(true))
            .err()
            .is_some_and(|e| e.is_help())
    );
    assert_eq!(
        Image::parse(&args(&["--", "--help"]), &clip)
            .ok()
            .unwrap()
            .prompt,
        "--help"
    );
    let help = Image::help("[--clip <dir>]");
    assert!(help.contains(usage) && help.contains("--n <k>"));
}

#[test]
fn tool_calls() {
    let schema = Image::schema();
    assert_eq!(schema["required"], json!(["prompt"]));
    assert_eq!(schema["properties"]["n"]["maximum"], json!(8));
    assert_eq!(Image::function()["function"]["name"], json!("image"));
    let words = Image::tool_args(&Image::example()).ok();
    assert_eq!(words, Some(args(&["--n", "2", "a red bicycle"])));
    assert!(Image::from_json(&json!({"prompt": "a", "n": 9})).is_err());
    assert!(Image::from_json(&json!({"prompt": "a", "seed": 1})).is_err());
}

#[test]
fn output_paths() {
    let out = Some(PathBuf::from("d/out.png"));
    assert_eq!(path(&out, 1, 0, 1), PathBuf::from("d/out.png"));
    assert_eq!(path(&out, 1, 1, 3), PathBuf::from("d/out-2.png"));
    assert_eq!(path(&None, 9, 0, 1), PathBuf::from("image-9.png"));
}

#[test]
fn tokens_end_drop() {
    let run = Arc::new(Run::new("chatcmpl-1", "/v1/chat/completions", "m", 3));
    let running = Running(run.clone());
    assert!(running.step(&Step::Token {
        id: 1,
        text: "a".into()
    }));
    assert!(running.step(&Step::Token {
        id: 2,
        text: "b".into()
    }));
    assert!(run.tokens() == 2 && run.first().is_some());
    let done = Step::Done {
        text: "ab".into(),
        finish: Finish::Length,
        tokens: 2,
        cached: 1,
    };
    assert!(running.step(&done));
    assert_eq!(
        (run.end().map(|(_, e)| e), run.cached()),
        (Some(End::Length), 1)
    );
    drop(running);
    assert_eq!(run.end().map(|(_, e)| e), Some(End::Length));

    let early = Arc::new(Run::new("chatcmpl-2", "/v1/chat/completions", "m", 3));
    let r = Running(early.clone());
    r.step(&Step::Token {
        id: 1,
        text: "a".into(),
    });
    drop(r);
    assert_eq!(early.end().map(|(_, e)| e), Some(End::Early));

    let stopped = Arc::new(Run::new("chatcmpl-3", "/v1/chat/completions", "m", 3));
    let r = Running(stopped.clone());
    stopped.stop();
    assert!(!r.step(&Step::Text {
        token: 0,
        text: "a".into()
    }));
}

#[test]
fn kv_filter_scripts() {
    use crate::kv_filter::{ScriptedKvFilter, open_kv_filter, token_spans};
    use tessera_engine::kv::{FilterContext, KvFilter, PageAction, PageInfo, SpanKind};
    assert_eq!(
        open_kv_filter("thinking-cold").unwrap().name(),
        "thinking-cold"
    );
    assert!(open_kv_filter("no-such-filter").is_err());
    assert!(!token_spans("<|im_start|>system\nhi<|im_end|>", 16).is_empty());
    let src = r#"export function filter(ctx) {
        return { actions: ctx.pages.map(p => ({
            page: p.idx,
            op: p.spans.includes("system") ? "pin" : p.spans.includes("thinking") ? "cold" : "middle"
        })) };
    }"#;
    let mut f = ScriptedKvFilter::from_source("test.js", src).unwrap();
    let page = |idx, spans| PageInfo {
        idx,
        start_pos: idx * 16,
        end_pos: (idx + 1) * 16,
        age_pages: 1 - idx,
        tier: "vram",
        holders: 1,
        shared: false,
        spans,
    };
    let ctx = FilterContext {
        slot: 0,
        seq_len: 32,
        page_rows: 16,
        vram_pages: 4,
        vram_free: 1,
        host_pages: 4,
        host_free: 4,
        pages: vec![page(0, SpanKind::SYSTEM), page(1, SpanKind::THINKING)],
    };
    assert_eq!(
        f.filter(&ctx),
        vec![(0, PageAction::Pin), (1, PageAction::Cold)]
    );
}
