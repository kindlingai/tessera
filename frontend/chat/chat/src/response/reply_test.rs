use super::json::ObjScan;
use super::opener_test::{chars_of, fmt_json, make_parser as mk, push_all, vf};
use super::reply::{Blocks, Hit, Mode, Turns};
use super::{ResponseEvent as E, ResponseParser, collect_events as ce};
use serde_json::json;
#[test]
fn blocks_turns() {
    use Hit::{Calls as C, Close as Cl, Content as Co, End as E, Thinking as T, ToolCall as Tc};
    use Mode::{Calls as InC, Closed, Text, Thinking as Th, ToolCall as Call};
    let walk = |hs: &[Hit]| {
        let (mut t, mut m) = (Blocks::default(), Text);
        hs.iter()
            .map(|&h| {
                m = t.next(m, h);
                m
            })
            .collect::<Vec<_>>()
    };
    let h = [T, E, Tc, E, C, Tc, E, Tc, E, E];
    let w = [Th, Text, Call, Text, InC, Call, InC, Call, InC, Text];
    assert!(walk(&h) == w && walk(&[C, Tc, Cl, E]) == [InC, Call, Closed, Closed]);
    assert_eq!(walk(&[Co, E, T]), [Mode::Content, Text, Th]);
}
#[test]
fn split_stop_precedence() {
    let run = |p: &ResponseParser, c: &[&str]| ce(push_all(p, c, true)).content;
    let p = mk(&json!({"stop": ["ABCD"], "fields": {"content": {"close": "BC"}, "tool_calls": {"outer": ["<T>", "AB"], "open": "<C>", "close": "</C>", "content": "json"}}}).to_string());
    assert!(run(&p, &["answerABC", "D"]) == "answer" && run(&p, &["<T>AB", "CDleak"]).is_empty());
    let rev = mk(&json!({"stop": ["BC"], "fields": {"content": {"open": "<R>", "close": "ABCD"}, "tool_calls": {"outer": ["<T>", "ABCD"], "open": "<C>", "close": "ABCD", "content": "json"}}}).to_string());
    assert!(run(&rev, &["<T>ABC", "Dtail"]) == "tail");
    assert!(run(&rev, &["<R>hiABC", "Dtail"]) == "hitail");
    let raw = r#"<C>{"name":"f","arguments":{"a":1}}ABCDtail"#;
    let lo = push_all(&rev, &[raw], false);
    let end = lo.iter().any(|e| matches!(e, E::ToolCallEnd));
    assert!(end && lo.iter().any(|e| matches!(e, E::Content(t) if t == "tail")));
    let pp = mk(&json!({"stop": ["STOP"], "fields": {"content": {"open_pattern": "<R name=[a-zA-Z]+>", "close": "</R>"}}}).to_string());
    let c = |s| pp.parse(s, false, false).content;
    assert!(c("<R name=123>beforeSTOPafter</R>tail") == "<R name=123>before");
    assert!(c("<R name=aSTOPb>after</R>tail") == "<R name=a");
    let objs = "{\"a\":[1,{\"b\":\"}]\"}]}\t1\n[{\"a\":1}]\t1\n\"hello[EOS]world\"\t1\n{\"outer\":[}\t0\n{}x}\t0";
    for (raw, w) in objs.lines().map(|l| l.split_once('\t').unwrap()) {
        let mut scan = ObjScan::default();
        scan.feed(raw);
        assert_eq!(scan.done(), w == "1", "{raw}");
    }
    let tc = r#"{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"<\\|end_[0-9]+\\|>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>","xtml_attrs":true,"json_tag":["<json>","</json>"]}}}}@@<tool><json>{"name":"go","arguments":{}}</json><|end_1@@1	{"fields":{"tool_calls":{"open_pattern":"<t>(?P<name>\\w+)(?=</t>)","close":"</t>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>"},"transform":{"name":"{name}","arguments":{"p":"{content}"}}}}}@@<t>go</t>@@0"#;
    for r in tc.split('\t').map(|s| s.split("@@").collect::<Vec<_>>()) {
        let (p, want) = (mk(r[0]), r[2].parse::<usize>().unwrap());
        let evs = push_all(&p, &chars_of(r[1]), true);
        let n = evs.iter().filter(|e| matches!(e, E::ToolCall(_))).count();
        assert!(p.parse(r[1], true, false).tool_calls.len() == want && n == want);
    }
    let fj = r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","transform":{"function":{"name":"{content.function.name}","arguments":"{content.function.arguments}"}}}}}"#;
    let fn_t = mk(fj);
    let bad = r#"<t>{"name":"other","arguments":{},"function":{"name":"go","arguments":{}}}</t>"#;
    let ok = r#"<t>{"function":{"name":"go","arguments":{"function":"ok","name":"ok"}}}</t>"#;
    let _ = ["<t>", ""].map(|p| assert!(!vf(&fn_t, p, bad) && vf(&fn_t, p, ok)));
    let th = std::thread::Builder::new().stack_size(2 << 20);
    th.spawn(move || {
        let rj = mk(r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","content_args":{"unquoted_keys":true}}}}"#);
        let d = format!("<t>{{name:\"go\",arguments:{{v:{}0{}}}}}</t>", "[".repeat(1536), "]".repeat(1536));
        assert!(rj.parse(&d, true, false).tool_calls.len() == 1 && push_all(&rj, &chars_of(&d), true).iter().any(|e| matches!(e, E::ToolCall(_))));
        let gm = mk(fmt_json("gemma4"));
        let (pref, l, r) = (gm.call_prefix(Some("go")).unwrap(), "[".repeat(2048), "]".repeat(2048));
        let full = format!("{pref}{{v:{l}{r}}}<tool_call|>");
        assert!(gm.parse_in(&full, true, false, false, true).tool_calls.len() == 1 && !vf(&gm, &pref, &full));
        let dl = mk(r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","content_args":{"string_delims":[["[[","]]"]]}}}}"#);
        assert!(!vf(&dl, "<t>", &format!("<t>{l}</t>]]</t>")) && dl.parse_forced("<t>", &format!("<t>{l}"), false, false, true).is_none());
        let ed = mk(r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","content_args":{"string_delims":[["",""]]}}}}"#);
        let call = r#"<t>{"name":"go","arguments":{}}</t>"#;
        assert!(ed.parse(call, true, false).tool_calls.is_empty() && !vf(&ed, "<t>", call));
        let ink = mk(fmt_json("inkling2"));
        let h = r#"<|content_invoke_tool_json|>{"name":"go","args":{}}<|end_message|><|content_text|><|content_invoke_tool_json|>"#;
        for tail in [r#"{"name":"other","args":oops}"#, &format!("{{\"a\":{l}!")] {
            assert!(ink.parse_forced("", &format!("{h}{tail}"), false, false, true).is_none());
        }
        let tr = mk(r#"{"fields":{"tool_calls":{"open":"<t>","close":"</t>","content":"json","transform":{"name":"go","arguments":{"query":{"params":{"data":"{content}"}}}}}}}"#);
        let nest = |n, s| format!("{}{s}{}", "[".repeat(n), "]".repeat(n));
        for leaf in ["0", ""] {
            assert!(vf(&tr, "<t>", &format!("<t>{}</t>", nest(124, leaf))) && !vf(&tr, "<t>", &format!("<t>{}</t>", nest(125, leaf))));
        }
        let kt = mk(r#"{"fields":{"tool_calls":{"open_pattern":"<c=(?P<name>[^>]+)>","close":"</c>","content":"tags","content_args":{"pattern":"(?s)<a k=\"(?P<key>[^\"]+)\" t=\"(?P<type>[^\"]+)\">(?P<value>.*?)</a>","xtml_attrs":true},"transform":{"name":"{name}","arguments":"{content}"}}}}"#);
        let kc = |n| format!("<c=go><a k=\"x\" t=\"array\">{}</a></c>", nest(n, "0"));
        assert!(kt.parse_forced("<c=go>", &kc(126), false, false, true).unwrap().tool_calls[0].function.arguments["x"].is_array());
        assert!([127, 128, 2048].iter().all(|&n| !vf(&kt, "<c=go>", &kc(n))));
    }).unwrap().join().unwrap();
}
