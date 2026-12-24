use super::closer::{Closers, ConsumingPat, consuming_pattern};
use super::{ParsedResponse, ResponseEvent as E, ResponseParser, collect_events as ce};
use serde_json::{Value, from_str, json};
pub(super) fn make_parser(j: &str) -> ResponseParser {
    let cfg = format!(r#"{{"response_template":{j}}}"#);
    ResponseParser::from_config(&cfg).unwrap().unwrap()
}
pub(super) fn push_all(p: &ResponseParser, chunks: &[&str], fin: bool) -> Vec<E> {
    let (mut s, mut out) = (p.stream(true, false), Vec::new());
    chunks.iter().for_each(|c| s.push(c, &mut out));
    let _ = fin.then(|| s.finish(&mut out));
    out
}
pub(super) fn chars_of(s: &str) -> Vec<&str> {
    let f = |(i, c): (usize, char)| &s[i..i + c.len_utf8()];
    s.char_indices().map(f).collect()
}
pub(super) fn check_splits(p: &ResponseParser, raw: &str) -> ParsedResponse {
    let want = p.parse(raw, true, false);
    assert!(ce(push_all(p, &[raw], true)) == want && ce(push_all(p, &chars_of(raw), true)) == want);
    for (i, _) in raw.char_indices().skip(1) {
        assert_eq!(ce(push_all(p, &[&raw[..i], &raw[i..]], true)), want);
    }
    want
}
pub(super) fn is_live(ev: &[E]) -> bool {
    let has = |p: fn(&E) -> bool| ev.iter().any(p);
    let st = has(|e| matches!(e, E::ToolCallStart { .. }));
    st && has(|e| matches!(e, E::ToolCallArgs(_))) && !has(|e| matches!(e, E::ToolCall(_)))
}
pub(super) fn fmt_json(name: &str) -> &'static str {
    crate::FORMATS.iter().find(|f| f.name == name).unwrap().json
}
pub(super) fn live_three(p: &ResponseParser, c1: &str, c2: &str, c3: &[&str], want: &str) {
    let (mut st, mut e1, mut e2, mut e3) = (p.stream(true, false), vec![], vec![], vec![]);
    st.push(c1, &mut e1);
    st.push(c2, &mut e2);
    c3.iter().for_each(|c| st.push(c, &mut e3));
    st.finish(&mut e3);
    let ok = |e: &E| matches!(e, E::ToolCallStart { name, .. } if name == want);
    let ar = |e: &E| matches!(e, E::ToolCallArgs(_));
    assert!(is_live(&e1) && e1.iter().any(ok) && e2.iter().any(ar));
    assert!(e3.iter().any(|e| matches!(e, E::ToolCallEnd)));
    e1.extend(e2.into_iter().chain(e3));
    assert!(is_live(&e1) && ce(e1).tool_calls[0].function.name == want);
}
pub(super) fn m5_with(field: &str, pat: &str) -> ResponseParser {
    let mut v: Value = from_str(fmt_json("mistral5")).unwrap();
    v["fields"][field] = json!({"open_pattern": pat, "close_pattern": "</R>|$", "content": "text"});
    make_parser(&v.to_string())
}
pub(super) fn tc_only(tc: Value) -> ResponseParser {
    make_parser(&json!({"fields": {"tool_calls": tc}, "stop": ["STOP"]}).to_string())
}
fn tc_pat(open: &str) -> ResponseParser {
    tc_only(json!({"open_pattern": open, "close_pattern": "END|$", "content": "json"}))
}
fn tc_tf(o: &str, t: Value) -> ResponseParser {
    let c = "END|$";
    tc_only(json!({"open_pattern": o, "close_pattern": c, "content": "json", "transform": t}))
}
fn go_forced(p: &ResponseParser, fp: &str, raw: &str) {
    let ok = |t: &ParsedResponse| {
        let (c, j) = (&t.tool_calls, json!({"x": 1}));
        let ok_c = c.len() == 1 && c[0].function.name == "go" && c[0].function.arguments == j;
        t.content.is_empty() && ok_c
    };
    assert!(ok(&check_splits(p, raw)));
    for f in ["", fp] {
        let r = p.parse_forced(f, raw, false, false, true).unwrap();
        assert!(ok(&r) && p.valid_forced_reply(f, raw, false, false, true));
    }
}
pub(super) fn combo(tc: Option<&str>, th: &str, cc: Option<&str>) -> ResponseParser {
    let mut f =
        json!({"thinking": {"open_pattern": th, "close_pattern": "</R>|$", "content": "text"}});
    let tf = json!({"type": "function", "function": {"name": "{name}", "arguments": "{content}"}});
    let _ = tc.map(|t| f["tool_calls"] = json!({"open_pattern": t, "close_pattern": "END|$", "content": "json", "transform": tf}));
    let _ = cc.map(|c| f["content"] = json!({"close": c, "content": "text"}));
    make_parser(&json!({"fields": f, "stop": ["STOP"]}).to_string())
}
fn has_tc(e: &E) -> bool {
    matches!(e, E::ToolCallStart { .. } | E::ToolCall(_))
}
pub(super) fn vf(p: &ResponseParser, f: &str, s: &str) -> bool {
    p.valid_forced_reply(f, s, false, false, true)
}
#[test]
fn cross_field_deferral() {
    let want = r#"<c>{"name":"go","arguments":{}}END"#;
    let s = format!("<r>{want}</r>STOP");
    for row in "content@@(?=END)|<r><c>X|<r>\nthinking@@(?=END)|<r><c>X|<r>\nthinking@@(?i)<r>\nthinking@@[<]r>\nthinking@@(?x)<r>".lines() {
        let (f, o) = row.split_once("@@").unwrap();
        let j = format!(r#"{{"fields":{{{f:?}:{{"open_pattern":{o:?},"close_pattern":"</r>|$","content":"text"}},"tool_calls":{{"open_pattern":"<c>","close_pattern":"END|$","content":"json"}}}},"stop":["STOP"]}}"#);
        let (p, r) = (make_parser(&j), check_splits(&make_parser(&j), &s));
        assert!(p.parse_forced("", &s, false, false, true).is_none() && r.tool_calls.is_empty());
        assert_eq!(if f == "thinking" { &r.reasoning } else { &r.content }, want);
    }
    let c = r#"<|message_model|>report_word<|content_invoke_tool_json|>{"name":"report_word","args":{"w":"ok"#;
    let ev = push_all(&make_parser(fmt_json("inkling2")), &[c], false);
    let rw = |e: &E| matches!(e, E::ToolCallStart { name, .. } if name == "report_word");
    assert!(is_live(&ev) && ev.iter().any(rw));
    for row in "(?i)<c>@@END|$\n(?i)<c>@@END\n[<]c>@@END|$\n[<]c>@@END".lines() {
        let (o, cl) = row.split_once("@@").unwrap();
        let tc = json!({"open_pattern": o, "close_pattern": cl, "content": "json", "outer": ["<all>", "</all>"]});
        let p = tc_only(tc);
        for suf in ["</all>STOP", "STOP"] {
            let raw = format!(r#"<all><c>{{"name":"go","arguments":{{}}}}END{suf}"#);
            let m = raw.len() - 10;
            let f = p.parse_forced("", &raw, false, false, true).unwrap();
            let st = ce(push_all(&p, &[&raw[..8], &raw[8..m], &raw[m..]], true));
            let res = [f, check_splits(&p, &raw), st];
            assert!(res.iter().all(|t| t.tool_calls[0].function.name == "go"));
        }
    }
}
#[test]
fn backref_and_scoped_x() {
    let c = |p: &str| Closers::compile(vec![], Some(p.into())).unwrap();
    let fc = |p: &str, t: &str| c(p).find_consuming_for(t, true);
    for p in "(?=(E))|(N)(D)\\2|$\t(?x)(?=(E)) # c\n|(N)(D)\\2|$\t(?:(?=(E))|(N)(D)\\2)|$\t(?=(E))|(N)(D)(?(1)D|N)|$\t(?x)(?-x:(?=(N))|(N)(D)\\2|#)|$".split('\t') {
        assert!(fc(p, "FINxNDNSTOP") == Some((4, 3)) && fc(p, "FINxNDDSTOP").is_none());
    }
    assert!(fc(r"(?x)(?-x:(?=N)|NDN|#)|$", "FINx#STOP") == Some((4, 1)));
    assert!(fc(r"((?=(N)))|(N)(D)\3|$", "NDN") == Some((0, 3)));
    assert_eq!(consuming_pattern(r"(?=(E))|(?=(\1))|$"), ConsumingPat::None);
    for cp in "(?=(E))|(N)(D)\\2|$\t(?x)(?=(E)) # [\n|(N)(D)\\2|$\t(?=(N))(?#comment)|(N)(D)\\2|$\t(?=(N))(?#a\\) | [ )|(N)(D)\\2|$\t(?=(E))|(N)(D)(?(1)D|N)|$\t(?x)(?-x:(?=(N))|(N)(D)\\2|#)|$".split('\t') {
        let j = format!(r#"{{"fields":{{"content":{{"open_pattern":"<t>(?P<tag>[^<]+)>","close_pattern":{cp:?},"content":"text"}}}},"stop":["STOP"]}}"#);
        let p = make_parser(&j);
        for row in "FINxNDNSTOP@@FINx\nFINxNDDSTOP@@FINxNDD\n<t>ok>hiNDNSTOP@@hi\n<t>ok>hiNDDSTOP@@hiNDD".lines() {
            let (raw, w) = row.split_once("@@").unwrap();
            assert!(ce(push_all(&p, &[raw], true)).content == w && ce(push_all(&p, &chars_of(raw), true)).content == w);
        }
    }
    let j = r#"{"fields":{"content":{"open_pattern":"<t>(?P<tag>[^<]+)>","close_pattern":"(?x)(?-x:(?=N)|NDN|#)|$","content":"text"}},"stop":["STOP"]}"#;
    let m2p = make_parser(j);
    assert!(check_splits(&m2p, "FINxNDNSTOP").content == "FINx");
    assert!(check_splits(&m2p, "FINx#STOP").content == "FINx");
}
#[test]
fn outer_and_opt_prefix() {
    let ok = |p| fancy_regex::Regex::new(p).is_ok_and(|r| r.is_match("c").unwrap());
    assert!(ok(r"(?#a\)b)c") && ok(r"(?#a\\)c") && fancy_regex::Regex::new(r"(?#a\)c").is_err());
    let tf = json!({"type":"function","function":{"name":"{name}","arguments":"{content}"}});
    let rej = |p: &ResponseParser, s: &str| {
        p.parse_forced("", s, false, false, true).is_none() && !vf(p, "", s)
    };
    for open in [r"(?P<name>[a-z]+)>", r"(?P<name>go)>"] {
        let p = combo(Some(open), r"(?:<R>)?go>(?=\{)", Some("go>X"));
        let raw = r#"<R>go>{"x":1}END</R>STOP"#;
        let r = check_splits(&p, raw);
        assert!(rej(&p, raw) && r.tool_calls.is_empty() && r.content.is_empty());
        assert_eq!(r.reasoning, r#"{"x":1}END"#);
    }
    for row in "(?:<R>)?go>(?<=xgo>)@@1\tgo>(?<=xgo>)@@1\t(?:<R>)?go>(?<!xgo>)@@0".split('\t') {
        let ((th, b), raw) = (row.split_once("@@").unwrap(), r#"xgo>{"x":1}END</R>STOP"#);
        let j = json!({"fields":{"thinking":{"open_pattern":th,"close_pattern":"</R>|$","content":"text"},"tool_calls":{"open_pattern":"(?P<name>go)>","close_pattern":"END|$","content":"json","transform":tf}},"stop":["xgo>X","STOP"]});
        let (block, p) = (b == "1", make_parser(&j.to_string()));
        let (r, ev) = (check_splits(&p, raw), push_all(&p, &["x", &raw[1..]], true));
        assert!(rej(&p, raw) == block && r.tool_calls.is_empty() == block);
        let ok_b = block && !ev.iter().any(has_tc) && r.content == r#"xgo>{"x":1}END</R>"#;
        let ok_o = !block && r.tool_calls[0].function.arguments == json!({"x": 1});
        assert!(ok_b || ok_o);
    }
    for open in [r"(?P<name>[a-z]+)>", r"(?P<name>\w+)>"] {
        let tc = json!({"open_pattern": open, "close_pattern": "END|$", "content": "json", "transform": tf, "outer": ["<ALL>", "</ALL>"]});
        let p = tc_only(tc);
        assert!(rej(&p, r#"<ALL> STOP go>{"x":1}END</ALL>STOP"#));
        let cs = ["<ALL>", " STOP ", r#"go>{"x":"#, "1}END</ALL>STOP"];
        let lc = ["<ALL>", " ", r#"go>{"x":"#];
        assert!(push_all(&p, &cs, true).is_empty() && is_live(&push_all(&p, &lc, false)));
    }
    for r in "v1@@</v1>@@<all></v1\t>tail@@tail\nv1>@@</v1>X@@<all></v1>\tXtail@@tail\n<c>|</a@@</all>@@<all>\t</a\tll>STOP@@\n(?P<name>[a-z]+)>@@go>!@@<all>\tgo>\t!STOP@@".lines().map(|l| l.split("@@").collect::<Vec<_>>()) {
        let tc = json!({"open_pattern": r[0], "close_pattern": "END|$", "content": "json", "outer": ["<all>", r[1]]});
        let ev = push_all(&tc_only(tc), &r[2].split('\t').collect::<Vec<_>>(), true);
        let ok = (r[3].is_empty() && ev.is_empty()) || (!r[3].is_empty() && ce(ev).content == r[3]);
        assert!(ok);
    }
    for row in "(?:<R>[^!]*)?ab!c@@0@@<R>xxab!chi</R>STOP@@hi\n(?:<R>[^!]*)?g!>@@1@@<R>foo>{\"x\":1}ENDg!>hi</R>STOP@@hi\n(?:<R>[^!]*)?a!b@@0@@<R>αa!bhi</R>STOP@@hi\n(?:<R>[^!]*)?α!b@@0@@<R>β!bhi</R>STOP@@\n(?:<R>[^!]*)?α!b@@0@@<R>€!bhi</R>STOP@@\n(?:<R>[^!]*)?α!b@@0@@<R>a!bhi</R>STOP@@".lines() {
        let c: Vec<&str> = row.split("@@").collect();
        let tc = (c[1] == "1").then_some(r"(?P<name>[a-z]+)>");
        let r = check_splits(&combo(tc, c[0], None), c[2]);
        assert!(r.tool_calls.is_empty() && r.reasoning == c[3] && (c[3].is_empty() || r.content.is_empty()));
    }
}
#[test]
fn r20_regressions() {
    let raw = r#"<t>go>{"name":"go","arguments":{"x":1}}ENDSTOP"#;
    let (rp, xr) = (tc_pat(r"<t>go>(?<!x<t>go>)(?!.*END)"), format!("x{raw}"));
    assert!(check_splits(&rp, &xr).tool_calls.is_empty() && !vf(&rp, "", &xr));
    let no = |p| check_splits(&tc_pat(p), raw).tool_calls.is_empty();
    assert!(no(r"<t>go>\K") && no(r"<t>go>(?<=x<t>go>)"));
    let tc1 = json!({"open_pattern": r"<t>go>(?<=go>)(?!.*END)", "close_pattern": "END|$", "content": "json", "outer": ["<all>", "</all>"]});
    let r1 = r#"<all><t>go>{"name":"go","arguments":{"x":1}}END</all>STOP"#;
    go_forced(&tc_only(tc1), "<all><t>go>", r1);
    let tc2 = json!({"open_pattern": r"<t>go>(?<=go>)(?!.*END)", "close_pattern": "END|$", "content": "tags", "content_args": {"pattern": r"<parameter=(?P<key>[^>]+)>(?P<value>[\s\S]*?)</parameter>"}, "transform": {"name": "go", "arguments": "{content}"}});
    let r2 = "<t>go><parameter=x>1</parameter>ENDSTOP";
    go_forced(&tc_only(tc2), "<t>go>", r2);
    let sp = "Z(?#c)?@@\tZ(?#c)*@@\tZ(?#c){0,1}@@\tab(?#c)?@@a\tZ(?x )?@@\tZ(?x(?#a))?@@";
    for (p, w) in sp.split('\t').map(|r| r.split_once("@@").unwrap()) {
        assert_eq!(super::pattern::split_opt_prefix(p), (None, w.into(), false));
    }
    let m5r = r#"[TOOL_CALLS]go[ARGS]{"x":1}</s>"#;
    let c1 = r#"[TOOL_CALLS]go[ARGS]{"x":"#;
    for f in ["thinking", "content"] {
        for pat in "Z(?#()|\\[TOOL_CALLS\\]\\b\tZ(?#x)|\\[TOOL_CALLS\\]\\b\tZ|\\[TOOL_CALLS\\]\\b\tZ(?x:# ( ignored\n)|\\[TOOL_CALLS\\]\tZ(?x:# [ ignored\n)|\\[TOOL_CALLS\\]\tZ(?#c)?\\[TOOL_CALLS\\]\t(?x)(?=( ?#c\n-x)#)|\\[TOOL_CALLS\\]\\b(?#\n\\))\t(?x)(? - :\\[TOOL_CALLS\\])\t(?-(?#c):\\[TOOL_CALLS\\])\t(?x)(? )\\[TOOL_CALLS\\]\t(?x)(? - )\\[TOOL_CALLS\\]\t(?-(?#c))\\[TOOL_CALLS\\]".split('\t') {
            let p = m5_with(f, pat);
            let (r, ev) = (check_splits(&p, m5r), push_all(&p, &[c1, "1}</s>"], true));
            assert!(!ev.iter().any(has_tc) && r.tool_calls.is_empty() && !vf(&p, "", m5r));
            assert_eq!([r.reasoning, r.content][usize::from(f != "thinking")], r#"go[ARGS]{"x":1}"#);
        }
        for pat in [r"\[TOOL_CALLS\]\KX", r"\[TOOL_CALLS\]\Kg"] {
            let p = m5_with(f, pat);
            live_three(&p, c1, "1}", &["</s>"], "go");
            live_three(&p, &format!("1234567{c1}"), "1}", &["</s>"], "go");
        }
        let p = m5_with(f, r"\[THINK\]\K\[TOOL_CALLS\]");
        let tr = format!("[THINK]{m5r}");
        assert!(check_splits(&p, &tr).tool_calls.is_empty());
    }
    let ps =
        r"\[THINK\]\KX	\[THINK\]\b	\[THINK\](?<=x\[THINK\])	\[TOOL_CALLS\](?<=x\[TOOL_CALLS\])";
    for pat in ps.split('\t') {
        let p = m5_with("thinking", pat);
        for pre in ["[THINK]", "", "1234567"] {
            live_three(&p, &format!("{pre}{c1}"), "1}", &["</s>"], "go");
        }
    }
    let px = m5_with("thinking", r"\[TOOL_CALLS\](?<=x\[TOOL_CALLS\])");
    assert!(check_splits(&px, &format!("x{m5r}")).tool_calls.is_empty());
}
#[test]
fn bounded_capture_anchors() {
    let xf = json!({"name": "{name}", "arguments": "{content}"});
    for row in "(?:(?<=x)<t>re|<t>)(?P<name>new|renew)(?!.*END)@@new\t(?:(?<=x)<t>re|<t>)(?P<name>new|renew)@@new\t<t>(?:(?<=x<t>)re|)(?P<name>new|renew)(?!.*END)@@new\t<t>(?:(?<=x<t>)re|)(?P<name>new|renew)@@new\t(?:x\\K<t>re|<t>)(?P<name>new|renew)(?!.*END)@@new\t(?:x\\K<t>re|<t>)(?P<name>new|renew)@@new\t(?:(?<!x)<t>re|<t>)(?P<name>new|renew)(?!.*END)@@renew\t(?:(?<!x)<t>re|<t>)(?P<name>new|renew)@@renew".split('\t') {
        let (pat, want) = row.split_once("@@").unwrap();
        let (p, raw) = (tc_tf(pat, xf.clone()), "x<t>renew{}ENDSTOP");
        let ok = |r: &ParsedResponse| r.content == "x" && r.tool_calls.len() == 1 && r.tool_calls[0].function.name == want && r.tool_calls[0].function.arguments == json!({});
        assert!(ok(&check_splits(&p, raw)), "{pat}");
        for fp in ["", "x<t>renew"] {
            let f = p.parse_forced(fp, raw, false, false, true).unwrap();
            assert!(vf(&p, fp, raw) && ok(&f), "{pat} {fp}");
        }
    }
    let go_raw = r#"x<t>{"name":"go","arguments":{"x":1}}ENDSTOP"#;
    let rs =
        r"(?<=x)<t>(?!.*END)@1	x\K<t>@1	<t>(?<=x<t>)(?!.*END)@1	\G<t>@0	\G<t>(?!.*END)@0	\A<t>@0";
    for row in rs.split('\t') {
        let (pat, ok) = row.split_once('@').unwrap();
        let (p, h) = (tc_pat(pat), ok == "1");
        let r = check_splits(&p, go_raw);
        let n = r.tool_calls.first().map(|c| &*c.function.name);
        let good = h && r.content == "x" && r.tool_calls.len() == 1 && n == Some("go");
        let none = !h && r.tool_calls.is_empty() && r.content == go_raw[..go_raw.len() - 4];
        assert!((good || none) && vf(&p, "", go_raw) == h, "{pat}");
        let is_g = pat.starts_with(r"\G");
        let _ = is_g.then(|| go_forced(&p, "<t>", &go_raw[1..]));
    }
    let go_t = json!({"name": "go", "arguments": "{content}"});
    for pat in r"<t>(?<=<t>)(?!..E)	(?:<h>)?<t>(?=\{\}$)	(?:<h>)?<t>(?!\{\}END)".split('\t') {
        let tc = json!({"open_pattern": pat, "close_pattern": "END|$", "content": "json", "transform": go_t});
        let mut tc2 = tc.clone();
        tc2["outer"] = json!(["<all>", "</all>"]);
        let j = json!({"fields": {"tool_calls": tc, "thinking": {"open": "R", "close_pattern": "</R>|$", "content": "text"}}, "stop": ["STOP"]});
        let c0 = (tc_only(tc), "<t>{}ENDSTOP", "");
        let c1 = (make_parser(&j.to_string()), "<t>{}ENDRabcSTOP", "abc");
        let c2 = (tc_only(tc2), "<all><t>{}END</all>STOP", "");
        for (p, raw, wr) in [c0, c1, c2] {
            let r = check_splits(&p, raw);
            let n = r.tool_calls.first().map(|c| &*c.function.name);
            let ok = r.tool_calls.len() == 1 && n == Some("go") && r.reasoning == wr;
            assert!(ok && vf(&p, "", raw));
        }
    }
    for row in "a(?x)# [\nx\\K<t>(?!.*END)@@END|$@@ax<t>{}ENDSTOP@@[{}]\ta(?x)# [\n\\K<t>(?!.*END)@@END|$@@a<t>{}ENDSTOP@@[{}]\t(?:\\G|y)<t>(?=.*Z)@@END|$@@y<t>{}ENDy<t>{\"Z\":1}END@@[{\"Z\":1}]\ta(?x)(b)(?-x:(?(1)b|c)#\\K<t>(?!.*END))@@END@@abb#<t>{}ENDSTOP@@[{}]\t(?x)(b)?(?-x:(?(1)b|)(?:#|\\G<t>))(?=.*Z)@@(?=<t>)|$@@#<t>{\"Z\":1}@@[]\t(?:.*END\\K|<t>)@@END|$@@<t>{}END@@[{}]\t(?:.*END\\K<t>|<t>)@@END|$@@<t>{\"a\":1}END<t>{\"b\":2}END@@[{\"a\":1},{\"b\":2}]\t(?:x.*END\\K|<t>)@@END|$@@x<t>{}END@@[{}]".split('\t') {
        let c: Vec<_> = row.split("@@").collect();
        let tc = json!({"open_pattern": c[0], "close_pattern": c[1], "content": "json", "transform": go_t});
        let (p, w) = (tc_only(tc), from_str::<Vec<Value>>(c[3]).unwrap());
        let r = check_splits(&p, c[2]);
        let (t, e) = (&r.tool_calls, w.is_empty());
        let m = |i: usize| t[i].function.name == "go" && t[i].function.arguments == w[i];
        assert!(t.len() == w.len() && (!e || r.content == c[2]) && vf(&p, "", c[2]) != e);
        assert!((0..w.len()).all(m), "{}", c[0]);
    }
    let pm = tc_tf(r"(?<=x)<t>(?P<name>.+):", xf);
    let (s2, s1) = ("x<t>foo:{}ENDx<t>bar:{}END", "x<t>foo:{}ENDbar:baz");
    let (t2, r1) = (check_splits(&pm, s2).tool_calls, check_splits(&pm, s1));
    let ok2 = t2.len() == 2 && t2[0].function.name == "foo" && t2[1].function.name == "bar";
    assert!(ok2 && vf(&pm, "", s2) && r1.tool_calls.len() == 1);
    assert!(r1.tool_calls[0].function.name == "foo" && vf(&pm, "", s1));
    let long = "aEND".repeat(1000);
    for pat in [r"(?<=x)<t>", r"(?<=x)<t>(?!.*END)"] {
        let r = tc_pat(pat).parse(&long, true, false);
        assert!(r.tool_calls.is_empty() && r.content == long);
    }
}
