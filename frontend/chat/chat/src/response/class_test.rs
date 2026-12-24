use super::opener_test::{check_splits as cs, fmt_json, make_parser as mp, push_all, tc_only, vf};
use super::{
    ParsedResponse as Pr, ResponseEvent as E, ResponseParser as Rp, class, closer,
    opener::FallbackOpener as Fo,
    pattern::{self, max_consume_chars as mc},
};
use serde_json::{Value, from_str, json};
fn one(t: &Pr, c: &str, n: &str, a: &Value) -> bool {
    let x = &t.tool_calls;
    t.content == c && x.len() == 1 && x[0].function.name == n && &x[0].function.arguments == a
}
fn pf(p: &Rp, f: &str, s: &str) -> Pr {
    p.parse_forced(f, s, false, false, true).unwrap()
}
fn rows(s: &str) -> Vec<Vec<&str>> {
    s.split('\t').map(|r| r.split("@@").collect()).collect()
}
fn mk_tc(op: &str, cl: &str, ca: &Value, tf: &Value, o: &str) -> Rp {
    let t = json!({"open_pattern":op,"close_pattern":cl,"content":"json","content_args":ca,"transform":tf,"outer":(!o.is_empty()).then(||[format!("<{o}>"),format!("</{o}>")])});
    tc_only(t)
}
#[test]
fn class_self_delim() {
    let ok = r"\[TOOL_CALLS\](?P<name>[a-z][a-z0-9_]*)\[ARGS\]	\[TOOL_CALLS\](?P<name>(?:go|run))\[ARGS\]	<t>(?<name>go)>	<t>(?P<name>(?:go|run))>	(?P<name>go)>	(?<name>go|run)>	(?P<name>[a-z][a-z0-9_]*)>	\[TOOL_CALLS\](?P<name>[^0-9\[]+)\[ARGS\]	<t>(?P<name>[^0-9>]+)>	<t>(?P<name>[a-z]{2})a	\[TOOL_CALLS\](?P<name>[^&\[]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^~\[]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>\p{L}{2})\[ARGS\]	\[TOOL_CALLS\](?P<name>[a-z]++)\[ARGS\]	\[TOOL_CALLS\](?P<name>(?>[a-z]+))\[ARGS\]	\[TOOL_CALLS\](?P<name>[[:alpha:]]{2})\[ARGS\]	\[TOOL_CALLS\](?P<name>[[:alpha:]]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^[:punct:]]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>(?>[a-z]{1,4}+))\[ARGS\]	\[TOOL_CALLS\](?P<name>[\p{L}_]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>\p{letter}+)\[ARGS\]	\[TOOL_CALLS\](?P<name>\p{Lowercase_Letter}+)\[ARGS\]	\[TOOL_CALLS\](?P<name>\p{Latin}+)\[ARGS\]	\[TOOL_CALLS\](?P<name>\p{Alphabetic}+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^\W\[]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^\W]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^\D\[]+)\[ARGS\]	(?P<name>[^x>]+)>";
    let bad = r"<t>(?P<name>[^<]+)>	\[TOOL_CALLS\](?P<name>[A-z]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[a-z\[]+)\[ARGS\]	(?i)<t>(?P<name>[a-z]+)>	<t>(?P<name>\w+)α	<t>(?P<name>\S+)>	<t>(?P<name>[^>]+)>\s*	(?P<name>go|run)	\[TOOL_CALLS\](?P<name>[^0-9]+)\[ARGS\]	<t>(?P<name>[a-z]{1,2})a	<t>(?P<name>[a-z]+)a	<t>(?P<name>(?:a|ab))a	<t>(?P<name>.+)>	(?i)<t>(?P<name>go)>	\[TOOL_CALLS\](?P<name>[^a&&b]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^a~~b]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^a--b]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[[:^alpha:]]+)\[ARGS\]	<t>(?P<name>[^\W]+)a";
    let (sd, fb) = (class::self_delimiting_opener, Fo::compile);
    let f = |p| fb(p) == Fo::SelfDelim;
    assert!(ok.split('\t').all(sd) && !bad.split('\t').any(sd) && f(r"(?P<name>[^x>]+)>"));
    assert!(matches!(fb(r"(?P<name>go)>"), Fo::Ordered(_)) && f(r"(?P<name>[a-z][a-z0-9_]*)>"));
    for (op, ok) in "(?P<name>\\pα)>@0\t(?P<name>\\Pé)>@0\t<t>(?=\\p🚩)@0\t<t>(?P<name>\\pL)>@1\t<t>(?P<name>\\p{Letter})>@1".split('\t').map(|r| r.split_once('@').unwrap()) {
        let cfg = json!({"response_template": {"fields": {"tool_calls": {"open_pattern": op, "close": "</t>", "content": "json"}}}}).to_string();
        assert_eq!(Rp::from_config(&cfg).is_ok(), ok == "1", "{op}");
    }
    let rs = r#"\[TOOL_CALLS\](?P<name>[a-z][a-z0-9_]*)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>(?:go|run))\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>[^0-9\[]+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>[^&\[]+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>[^~\[]+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>\p{L}{2})\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>[a-z]++)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>(?>[a-z]+))\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>[[:alpha:]]{2})\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>\p{letter}+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>\p{Lowercase_Letter}+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>\p{Latin}+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>\p{Alphabetic}+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>[^\W\[]+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>[^\W]+)\[ARGS\]@@[TOOL_CALLS]go[ARGS]{"x":@@</s>@@1@@go	\[TOOL_CALLS\](?P<name>[^\D\[]+)\[ARGS\]@@[TOOL_CALLS]99[ARGS]{"x":@@</s>@@1@@99	<t>(?<name>go)>@@<t>go>{"x":@@END@@0@@go	<t>(?P<name>(?:go|run))>@@<t>go>{"x":@@END@@0@@go	<t>(?P<name>[^0-9>]+)>@@<t>go>{"x":@@END@@0@@go	<t>(?P<name>[a-z]{2})a@@<t>goa{"x":@@END@@0@@go	(?P<name>go)>@@go>{"x":@@END@@0@@go	(?<name>go|run)>@@go>{"x":@@END@@0@@go	(?P<name>[a-z][a-z0-9_]*)>@@go>{"x":@@END@@0@@go"#;
    for r in rows(rs) {
        let mut v: Value = from_str(fmt_json("mistral5")).unwrap();
        v["fields"]["tool_calls"]["open_pattern"] = json!(r[0]);
        let j = json!({"open_pattern": r[0], "close_pattern": "END|$", "content": "json", "transform": {"name": "{name}", "arguments": "{content}"}});
        let p = &[tc_only(j), mp(&v.to_string())][usize::from(r[3] == "1")];
        super::opener_test::live_three(p, r[1], "1}", &[r[2]], r[4]);
    }
}
#[test]
fn r26_regressions() {
    let xf = json!({"name": "{name}", "arguments": "{content}"});
    let go = json!({"name": "go", "arguments": "{content}"});
    let (e0, x1) = (json!({}), json!({"x": 1}));
    let b1 = "END(?=STOP)|$@@@@x<t>renew{}ENDSTOP@@x<t>{}ENDSTOP\tENDSTOP|$@@@@x<t>renew{}ENDSTOP@@x<t>{}ENDSTOP\tEND(?=</all>)|$@@all@@<all>x<t>renew{}END</all>STOP@@<all>x<t>{}END</all>STOP\t(?<!x<t>renew\\{\\})END|$@@@@x<t>renew{}ENDSTOP@@";
    for c in rows(b1) {
        let (wc, fp) = [("x", "x<t>renew"), ("", "<all>x<t>renew")][usize::from(!c[1].is_empty())];
        for (a, w) in [("(?=", "renew"), ("(?!", "new")] {
            let pat = format!("(?:{a}.*END)<t>re|<t>)(?P<name>new|renew)");
            let p = mk_tc(&pat, c[0], &e0, &xf, c[1]);
            let ok = one(&cs(&p, c[2]), wc, w, &e0) && one(&pf(&p, "", c[2]), wc, w, &e0);
            assert!(ok && one(&pf(&p, fp, c[2]), wc, w, &e0) && vf(&p, fp, c[2]));
        }
        let ops = [("(?=.*END)", 0), ("(?!.*END)", 1), (r"(?=.*\}$)", 1)];
        for (op, n) in ops.into_iter().filter(|_| !c[3].is_empty()) {
            let p = mk_tc(&format!("(?<=x)<t>{op}"), c[0], &e0, &go, c[1]);
            assert!(cs(&p, c[3]).tool_calls.len() == n && vf(&p, "", c[3]) == (n == 1));
        }
    }
    let m5c = "-@@@@g</s>o@@[TOOL_CALLS]g</s>o[ARGS]{\"x\":1}\t-@@STOP@@gSTOPo@@[TOOL_CALLS]gSTOPo[ARGS]{\"x\":1}\tEND|$@@END@@SEND@@[TOOL_CALLS]SEND[ARGS]{\"x\":1}";
    let ctrl = "</s>[TOOL_CALLS]go[ARGS]{\"x\":1}\tx</s>[TOOL_CALLS]go[ARGS]{\"x\":1}";
    let tops = r"<t>(?P<name>[^>]+)>(?=\{)	<t>(?P<name>[^>]+)>(?!.*END)";
    let ts = r#"x<t>gSTOPo>{"x":1}ENDSTOP"#;
    for pre in ["(?:<h>)?", "(?i)", r"\A", "(?<!z)"] {
        for c in rows(m5c) {
            let mut v: Value = from_str(fmt_json("mistral5")).unwrap();
            let tc = v["fields"]["tool_calls"].as_object_mut().unwrap();
            tc["open_pattern"] = json!(format!("{pre}{}", tc["open_pattern"].as_str().unwrap()));
            let _ = (c[0] != "-").then(|| tc["close_pattern"] = json!(c[0]));
            let _ = (!c[1].is_empty()).then(|| v["stop"] = json!([c[1]]));
            let p = mp(&v.to_string());
            let ct = |s| cs(&p, s).tool_calls.is_empty() && !vf(&p, "", s);
            assert!(one(&cs(&p, c[3]), "", c[2], &x1) && one(&pf(&p, "", c[3]), "", c[2], &x1));
            assert!(vf(&p, "", c[3]) && (!c[1].is_empty() || ctrl.split('\t').all(ct)));
        }
        for op in tops.split('\t').filter(|_| pre != r"\A") {
            let p = mk_tc(&format!("{pre}{op}"), "END|$", &e0, &xf, "");
            assert!(one(&cs(&p, ts), "x", "gSTOPo", &x1) && vf(&p, "", ts));
        }
    }
    let b3 = "Z(?x :# (\n)|END|$@@0\tZ(?x:# (\n)|END|$@@0\tZ(?#()|END|$@@0\tZ(?#()|END@@0\tZ(?x:# [\n)|END@@0\tZ(?x)|E N D@@0\tZ(?x )| E N D(?=.)@@0\tZ(?i)|end|$@@0\t(?:Z|END)|Y(?=X)@@0\t(?=Z|END)|Y(?=X)@@1";
    let b3w = [("", "abc"), ("", "abcEND"), ("abc", ""), ("abc", "END")];
    for f in ["thinking", "content"] {
        for (cl, pk) in b3.split('\t').map(|r| r.split_once("@@").unwrap()) {
            let j = json!({"fields": {f: {"open": "R", "close_pattern": cl, "content": "text"}, "tool_calls": {"open": "<t>", "close_pattern": "END|$", "content": "json", "transform": go}}, "stop": ["STOP"]});
            let (p, s) = (mp(&j.to_string()), r#"RabcEND<t>{"x":1}ENDSTOP"#);
            let (wr, wc) = b3w[usize::from(f == "thinking") * 2 + usize::from(pk == "1")];
            let r = cs(&p, s);
            assert!(r.reasoning == wr && one(&r, wc, "go", &x1) && vf(&p, "", s));
        }
    }
    let r27 = "(?<=x)<t>(?P<name>[^\"]+\")(?!.*END)@@END|$@@json@@{\"string_delims\":[[\"<<\",\">>\"]]}@@1@@x<t>fn\"{\"a\":\"b\"}END@@x@@fn\"@@{\"a\":\"b\"}\t(?<!z)<t>(?P<name>go)>(?=.*OK)@@END|$@@tags@@{\"pattern\":\"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>\",\"json_tag\":[\"<json>\",\"</json>\"]}@@1@@<t>go><json>{\"a\":\"END\",\"b\":\"OK\"}</json>END@@@@go@@{\"a\":\"END\",\"b\":\"OK\"}\t(?<=x)<t>\"(?P<name>a\\{\\}END\"|a)@@END|$@@json@@{\"string_delims\":[[\"<<\",\">>\"]]}@@1@@x<t>\"a{}END\"{}END@@x\"{}END@@a@@{}\t(?:<aEND|<b)(?P<name>foo)(?!.*END)@@(?<=^<a)END|(?<=^<aENDfoo\\{\\})END|$@@json@@{}@@1@@x<aENDfoo{}END@@x@@foo@@{}\t(?<=x)(?x)<t>(?=\\s*\\{)#comment@@END|$@@json@@{}@@0@@x<t>{}END@@x@@go@@{}\t(?<=x)<t>(?x)(?=\\s*\\{)#comment@@END|$@@json@@{}@@0@@x<t> {}END@@x@@go@@{}\t(?<=x)<t>(?x)(?=\\s*\\{)#comment@@END|$@@json@@{}@@0@@x<t> {\"a\":1}END@@x@@go@@{\"a\":1}\t(?<=x)<t>(?P<name>[^\"]+\")(?=.*OK)@@END|$@@json@@{\"string_delims\":[[\"<<\",\">>\"]]}@@1@@x<t>fn\"{\"a\":\"b\",\"k\":\"OK\"}END@@x@@fn\"@@{\"a\":\"b\",\"k\":\"OK\"}\t(?:<t>(?=a)a|x)@@\\n|$@@json@@{}@@0@@<t>a{}\n@@@@go@@{}\t(?i)<t>(?!bad)(?:(?=a)a|b):@@\\n|$@@json@@{}@@0@@<t>a:{}\n@@@@go@@{}\t(?i)<t>(?!bad)(?:(?=a)a|b):@@\\n|$@@json@@{}@@0@@<t>b:{}\n@@@@go@@{}\t(?i)<t>(?!bad)[^€]*€:@@\\n|$@@json@@{}@@0@@<t>€:{}\n@@@@go@@{}\t(?:(?<=z)|<t>(?!bad)[^:]*:)@@\\n|$@@json@@{}@@0@@<t>ok:{}\n@@@@go@@{}\t(?<=x)<t>(?P<name>renew)(?=.*OK)(?!.*END)@@END$|STOP|$@@tags@@{\"pattern\":\"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>\",\"json_tag\":[\"<json>\",\"</json>\"]}@@1@@x<t>renew<json>{\"a\":\"fooSTOPbar\",\"b\":\"bazSTOPOK\"}</json>ENDSTOP@@x@@renew@@{\"a\":\"fooSTOPbar\",\"b\":\"bazSTOPOK\"}";
    for r in rows(r27) {
        let (tf, ca): (_, Value) = (if r[4] == "1" { &xf } else { &go }, from_str(r[3]).unwrap());
        let j = json!({"open_pattern": r[0], "close_pattern": r[1], "content": r[2], "content_args": ca, "transform": tf});
        let p = tc_only(j);
        assert!(one(&cs(&p, r[5]), r[6], r[7], &from_str(r[8]).unwrap()) && vf(&p, "", r[5]));
    }
    let b1r = "(?:(?=.*\\n)<t>re|<t>)(?P<name>new|renew)@@\\n$|$@@x<t>renew{}\nSTOP\t(?:(?=.*\\n)<t>re|<t>)(?P<name>new|renew)@@\\n(?!STOP)|$@@x<t>renew{}\nSTOP\t(?:(?=.*\\n)<t>re|<t>)(?P<name>new|renew)@@\\n(?=STOP)|$@@x<t>renew{}\nSTOP\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@END$|$@@x<t>renew{}ENDSTOP\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@END(?!STOP)|$@@x<t>renew{}ENDSTOP\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@END(?=STOP)|$@@x<t>renew{}ENDSTOP\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@END$|STOP|$@@x<t>renew{}ENDSTOP\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@END$|STOP_END|$@@x<t>renew{}ENDSTOP\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@END$|STOP_END|$@@x<t>renew{}ENDSTOP_END\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@END$|(?=STOP)|$@@x<t>renew{}ENDSTOP\t(?:(?=.*\\n)<t>re|<t>)(?P<name>new|renew)@@\\n$|STOP|$@@x<t>renew{}\nSTOP\t(?:(?=.*\\n)<t>re|<t>)(?P<name>new|renew)@@\\n$|STOP_END|$@@x<t>renew{}\nSTOP\t(?:(?=.*\\n)<t>re|<t>)(?P<name>new|renew)@@\\n$|STOP_END|$@@x<t>renew{}\nSTOP_END\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@STOP@@x<t>renew{}STOPafter\t(?:(?=.*END)<t>re|<t>)(?P<name>new|renew)@@STOP|$@@x<t>renew{}STOPafter";
    let sd = [json!({}), json!({"string_delims": [["<<", ">>"]]})];
    for r in rows(b1r) {
        for ca in &sd {
            let p = mk_tc(r[0], r[1], ca, &xf, "");
            let o = |t| one(&t, "x", "renew", &e0);
            let a = o(cs(&p, r[2])) && o(pf(&p, "", r[2])) && o(pf(&p, "x<t>renew", r[2]));
            assert!(a && vf(&p, "x<t>renew", r[2]));
        }
    }
    let neg = "END$|STOP|$@@(?<=x)<t>(?P<name>renew)(?=.*END)@@0@@x<t>renew{}ENDSTOP\tEND$|STOP|$@@(?<=x)<t>(?P<name>renew)(?!.*END)@@1@@x<t>renew{}ENDSTOP\tEND$|$@@(?<=x)<t>(?P<name>renew)(?=.*END)@@0@@x<t>renew{}ENDSTOP\tEND$|$@@(?<=x)<t>(?P<name>renew)(?!.*END)@@1@@x<t>renew{}ENDSTOP\tEND(?!STOP)|$@@(?<=x)<t>(?P<name>renew)(?=.*END)@@0@@x<t>renew{}ENDSTOP\tEND(?!STOP)|$@@(?<=x)<t>(?P<name>renew)(?!.*END)@@1@@x<t>renew{}ENDSTOP\tEND$|STOP|$@@x\\K<t>(?P<name>renew)(?=.*END)@@0@@x<t>renew{}ENDSTOP\tEND$|STOP|$@@x\\K<t>(?P<name>renew)(?!.*END)@@1@@x<t>renew{}ENDSTOP\t(?<=\\{\\})END$|STOP|$@@(?<=x)<t>(?P<name>renew)(?!.*END)@@1@@x<t>renew{}ENDSTOP\t(?<!bad)END$|STOP|$@@(?<=x)<t>(?P<name>renew)(?!.*END)@@1@@x<t>renew{}ENDSTOP\t(?<!x<t>renew\\{\\})END$|STOP|$@@(?<=x)<t>(?P<name>renew)(?!.*END)@@1@@x<t>renew{}ENDSTOP\t\\n$|$@@(?<=x)<t>renew(?=.*\\n)@@0@@x<t>renew{}\nSTOP\t\\n$|$@@(?<=x)<t>renew(?=.*\\n)@@0@@x<t>renew{}\n\t\\n$|$@@(?<=x)<t>renew(?!.*\\n)@@1@@x<t>renew{}\nSTOP\t\\n$|$@@(?<=x)<t>renew(?!.*\\n)@@1@@x<t>renew{}\n\t\\n(?!STOP)|$@@(?<=x)<t>renew(?=.*\\n)@@0@@x<t>renew{}\nSTOP\t\\n(?!STOP)|$@@(?<=x)<t>renew(?=.*\\n)@@0@@x<t>renew{}\n\t\\n(?!STOP)|$@@(?<=x)<t>renew(?!.*\\n)@@1@@x<t>renew{}\nSTOP\t\\n(?!STOP)|$@@(?<=x)<t>renew(?!.*\\n)@@1@@x<t>renew{}\n\t\\n$|STOP|$@@(?<=x)<t>renew(?=.*\\n)@@0@@x<t>renew{}\nSTOP\t\\n$|STOP|$@@(?<=x)<t>renew(?!.*\\n)@@1@@x<t>renew{}\nSTOP";
    for r in rows(neg) {
        let (e, b) = (r[0].contains("END"), r[2] == "1");
        for ca in &sd {
            let p = mk_tc(r[1], r[0], ca, if e { &xf } else { &go }, "");
            let (got, v) = (cs(&p, r[3]), |f| vf(&p, f, r[3]) == b);
            assert!(got.tool_calls.len() == usize::from(b) && v("") && v("x<t>renew"));
            assert!(!e || (b && one(&got, "x", "renew", &e0)) || (!b && got.content == r[3][..14]));
        }
    }
    for pre in ["(?i)", "(?<=x)", "(?:<h>)?"] {
        let op = format!(r"{pre}<t>(?=(?P<name>.+)\{{)\k<name>(?=\{{\}})");
        for ca in &sd {
            let p = mk_tc(&op, "END|$", ca, &xf, "");
            let ok = |s, w| one(&cs(&p, s), w, "go", &e0) && vf(&p, "", s);
            assert!(ok("x<t>go{}ENDSTOP{", "x") && ok("x<t>go{}ENDpost{a}STOP", "xpost{a}"));
        }
    }
    std::thread::spawn(|| {
        for (u, n) in [("(?s)", 768), ("(?s)", 4096), ("(?#a)", 768), ("(?:a)", 768), ("(?=a)", 768)] {
            let cfg = json!({"response_template": {"fields": {"thinking": {"open_pattern": format!("<t>{}", u.repeat(n)), "close_pattern": "END|$", "content": "text"}}}}).to_string();
            assert!(Rp::from_config(&cfg).unwrap().is_some(), "{u}*{n}");
        }
    }).join().unwrap();
    let m1 = "(?<=x)<t>(?=\\{)@@<t>\n@@128@@@@@@\\n|$@@{}\t(?i)<t>(?!.*\\n)@@abc\n@@512@@@@@@\\n|$@@{}\t(?i)<t>(?=\\{)@@<T>a@@256@@@@@@\\n|$@@{}\t(?<=x)<t>(?x)(?=\\s*\\{)#c@@x<t>\n@@128@@@@@@\\n|$@@{}\t(?<=x)<t>(?P<name>[^\"]+\")(?=.*OK)@@x<t>a\"END@@64@@@@@@END|$@@{\"string_delims\":[[\"<<\",\">>\"]]}\t(?i)<t>(?!bad)[^:]*:@@<t>\n@@2048@@@@<t>ok:{}\n@@\\n|$@@{}\t(?<=x)<t>(?!bad)[^:]*:@@x<t>\n@@2048@@@@x<t>ok:{}\n@@\\n|$@@{}\t(?i)<t>(?!bad)[a-zA-Z]*:@@<t>\n@@2048@@@@<t>ok:{}\n@@\\n|$@@{}\t(?i)<t>(?!bad)[^:]*:(?=\\{)@@<t>\n@@512@@:x\n@@<t>ok:{}\n@@\\n|$@@{}\t(?i)<t>[^:]*:(?!bad)@@<t>\n@@256@@:bad\n@@<t>ok:{}\n@@\\n|$@@{}\t(?i)<t>(?!bad)[^:\\n]*(?=\\{)@@<t>\n@@512@@@@<t>ok{}\n@@\\n|$@@{}\t(?i)<t>(?!bad)[^:]*:@@<t>bad\n@@512@@:\n@@@@\\n|$@@{}";
    for r in rows(m1) {
        let p = mk_tc(r[0], r[5], &from_str(r[6]).unwrap(), &go, "");
        let b = format!("{}{}", r[1].repeat(r[2].parse().unwrap()), r[3]);
        let (res, h) = (p.parse(&b, true, false), r[1].repeat(4) + r[4]);
        assert!(res.tool_calls.is_empty() && res.content == b, "{}", r[0]);
        assert!(r[4].is_empty() || (cs(&p, &h).tool_calls.len() == 1 && vf(&p, "", &h)));
    }
    let r32 = "(?<=x)<t>(?P<name>renew)(?!.*END)@@END$|STOP|$@@1@@1@@x<t>renew~@@aSTOP@@512@@x<t>renewa\tx\\K<t>(?P<name>renew)(?!.*END)@@END$|STOP|$@@0@@1@@x<t>renew~@@aSTOP@@512@@x<t>renewa\t(?<=x)<t>(?P<name>renew)(?!.*END)@@(?<=\\{\\})END$|STOP|$@@1@@1@@x<t>renew~@@aSTOP@@256@@x<t>renewa\tx\\K<t>(?P<name>renew)(?!.*END)@@(?<=\\{\\})END$|STOP|$@@0@@1@@x<t>renew~@@aSTOP@@512@@x<t>renewa\tx\\K<t>(?P<name>renew)(?!.*END)@@(?<=\\{\\})END$|OTHER|$@@0@@0@@x<t>renew~@@abc@@512@@\t(?<=x)<t>(?P<name>renew)(?!.*END)@@(?<=\\{\\})END$|OTHER|$@@1@@0@@x<t>renew~@@abc@@512@@\t(?<=x)<t>(?P<name>renew)(?!.*END)@@END$|STOP|$@@1@@1@@x<t>renew{\"a\":\"~\"}ENDSTOP@@aSTOP@@256@@x<t>renew{\"a\":\"a\t(?<=x)<t>(?P<name>renew)(?=.*OK)(?!.*END)@@END$|STOP|$@@1@@1@@x<t>renew{\"a\":<<fooSTOPOK>>}ENDSTOP@@@@0@@x<t>renew{\"a\":<<foo\t(?<=x)<t>(?P<name>renew)(?=.*OK)(?!.*END)@@END$|STOP|$@@1@@1@@x<t>renew{\"a\":\"foo\\\"STOPOK\"}ENDSTOP@@@@0@@x<t>renew{\"a\":\"foo\\\"\t(?<=x)<t>(?P<name>renew)(?=.*OK)(?!.*END)@@END$|STOP|$@@1@@1@@x<t>renew{\"a\":\"foo\\\\STOPOK\"}ENDSTOP@@@@0@@x<t>renew{\"a\":\"foo\\\\";
    for r in rows(r32) {
        let v = json!({"fields":{"tool_calls":{"open_pattern":r[0],"close_pattern":r[1],"content":"json","content_args":sd[usize::from(r[2]=="1")],"transform":xf}},"stop":(r[3]=="1").then_some(["STOP"])});
        let p = mp(&v.to_string());
        let b = r[4].replace('~', &r[5].repeat(r[6].parse().unwrap()));
        let wc = if r[7].is_empty() { b.as_str() } else { r[7] };
        let res = p.parse(&b, true, false);
        assert!(res.tool_calls.is_empty() && res.content == wc && !vf(&p, "", &b));
    }
}
#[test]
fn r33_zero_padded_backrefs() {
    let (go, e0) = (json!({"name": "go", "arguments": "{content}"}), json!({}));
    let delims = [json!({}), json!({"string_delims": [["<<", ">>"]]})];
    let chk = |p: &Rp, s| one(&cs(p, s), "x", "go", &e0) && vf(p, "", s);
    for br in [r"\01", r"\001", r"\1"] {
        for pre in ["(?:<h>)?", "(?i)", "(?<=x)"] {
            let op = format!(r"{pre}<t>(?=-([a-z]+))(-+){br}(?!bad)");
            assert!(pattern::strip_zero_width(&op).is_none(), "{op}");
            for ca in &delims {
                let (p, s) = (mk_tc(&op, "END|$", ca, &go, ""), "x<t>-go{}ENDSTOP");
                let ok = chk(&p, s) && one(&pf(&p, "", s), "x", "go", &e0);
                assert!(ok && one(&pf(&p, "x<t>-go", s), "x", "go", &e0) && vf(&p, "x<t>-go", s));
            }
        }
        let op = format!(r"(?i)<t>(?=(.+)\{{){br}(?=\{{\}})");
        let op2 = format!(r"(?:<h>)?<t>(?!bad)(?=-?([a-z]+)\{{)(@?){br}(?=\{{\}})");
        assert!(pattern::max_consume_chars(&op).is_none(), "{op}");
        for ca in &delims {
            let p = mk_tc(&op, "END|$", ca, &go, "");
            assert!(chk(&p, "x<t>go{}ENDSTOP{") && chk(&p, "x<t>goENDfoo{}ENDSTOP"));
            assert!(chk(&mk_tc(&op2, "END|$", ca, &go, ""), "x<t>go{}ENDSTOP{"));
        }
    }
    let cp = closer::consuming_pattern(r"((?=(N)))|(N)(D)\03|$");
    assert!(matches!(cp, closer::ConsumingPat::Filtered(ref s) if s.contains("(?!)(?:((?=(N))))")));
    let cl = closer::Closers::compile(vec![], Some(r"((?=(N)))|(N)(D)\03|$".into())).unwrap();
    let d = |p| matches!(pattern::stream_rule(p), closer::StreamRule::DeferEof);
    assert!(cl.find_consuming_for("xxNDNyy", true) == Some((2, 3)) && d(r"(a)\01(?!bad)"));
    assert!(d(r"(a)\01") && [r"(?i)<t>\U{0}", r"(?i)<t>\U00000041"].map(mc) == [Some(4); 2]);
    let xf = json!({"name": "{name}", "arguments": "{content}"});
    let mut g54: Value = from_str(fmt_json("glm53")).unwrap();
    let bad59 = r"<t>(?P<name>a).*(?=\{\}ENDSTOPOK|!)@@END(?!\U{43})@@0@@@@<t>a{}ENDSTOPOK@@!	<t>(?P<name>a).*(?=\{\}ENDSTOPOK|!)@@END(?!\U{43}{2})@@0@@@@<t>a{}ENDSTOPOK@@!	<t>(?P<name>a)(?:\{\}ENDSTOPOK)?(?=\{\}ENDSTOPOK|!)@@END(?!\U{43}{2})@@0@@@@<t>a{}ENDSTOPOK@@!	<t>(?P<name>a).*(?=\{\}ENDSTOP)@@END(?!\U{43})@@0@@@@<t>a{}ENDSTOP@@{}ENDSTOP	<t>(?P<name>a).*(?=\{\}ENDSTOPOK|!)@@END(?!\U{43})@@0@@o@@<o><t>a{}ENDSTOPOK@@!	<t>.*(?=\{\}ENDSTOPOK|!)@@END(?!\U{43})@@1@@@@<t>a{}ENDSTOPOK@@!";
    for c in rows(bad59) {
        let f = format!("{}{}", c[4], c[5]);
        let p = mk_tc(c[0], c[1], &e0, if c[2] == "1" { &go } else { &xf }, c[3]);
        let (r, e) = (cs(&p, &f), push_all(&p, &[c[4]], false).is_empty());
        let np = p.parse_forced("", &f, false, false, true).is_none();
        assert!(e && r.content == "<t>a{}END" && r.tool_calls.is_empty() && np && !vf(&p, "", &f));
    }
    let ok59 = r"0@@<t>(?P<name>a)(?=\{\}ENDSTOP|!)@@END(?!\U{43})@@<t>a{}ENDSTOP@@!@@a	2@@\s*<tool_call>\s*(?P<name>[^<]*?)\s*(?=<arg_key>|</tool_call>)@@</tool_call>@@<tool_call>go<arg_key>k</arg_key><arg_value>v</arg_value>@@</tool_call>@@go	1@@<t>(?P<name>\w+)(?=</t>|\(\))@@</t>@@<t>go</t>@@@@go";
    for c in rows(ok59) {
        let f = format!("{}{}", c[3], c[4]);
        let a: Value = from_str(if c[0] == "2" { r#"{"k":"v"}"# } else { "{}" }).unwrap();
        let t = &mut g54["fields"]["tool_calls"];
        (t["open_pattern"], t["close"]) = (json!(c[1]), json!(c[2]));
        let p = &[mp(&g54.to_string()), mk_tc(c[1], c[2], &e0, &xf, "")][usize::from(c[0] == "0")];
        let ok = |e: &E| matches!(e, E::ToolCallStart { name, .. } if name == c[5]);
        let h = one(&cs(p, &f), "", c[5], &a) && one(&pf(p, "", &f), "", c[5], &a);
        assert!(push_all(p, &[c[3]], false).iter().any(ok) && h && vf(p, "", &f));
    }
    let r60 = r#"<t>(?P<name>[a-z]++)(?=\{\}ENDSTOP!)@@(?=END)@@{"unquoted_keys":true}@@["ENDSTOPX","STOP"]@@<t>a{}ENDSTOP@@!@@END	<t>(?P<name>(?>[a-z]+))(?=\{\}ENDSTOP!)@@(?=END)@@{"unquoted_keys":true}@@["ENDSTOPX","STOP"]@@<t>a{}ENDSTOP@@!@@END	<t>(?P<name>[a-z]++)(?=\{\}ENDSTOP!)@@(?=END)@@{"string_delims":[["<<",">>"]]}@@["ENDSTOPX","STOP"]@@<t>a{}ENDSTOP@@!@@END	<t>(?P<name>[a-z]++)(?=\{\}END!)@@(?=END)@@{"unquoted_keys":true}@@["ENDX","ND"]@@<t>a{}END@@!@@E	<t>(?P<name>[a-z]++)(?=\{\}END!)@@END@@{}@@["STOP"]@@<t>a{}END@@!@@!	<t>(?P<name>(?>[a-z]+))(?=\{\}END!)@@END@@{}@@["STOP"]@@<t>a{}END@@!@@!	<t>(?P<name>[a-z]+)(?=\{\}END!)@@(?=END)@@{"unquoted_keys":true}@@["ENDX","ND"]@@<t>a{}END@@!@@E	<t>(?P<name>a)(?=\{\}END!)@@(?=END)@@{"unquoted_keys":true}@@["ENDX","ND"]@@<t>a{}END@@!@@E	<t>(?P<name>[a-z]{1})(?=\{\}END!)@@(?=END)@@{"unquoted_keys":true}@@["ENDX","ND"]@@<t>a{}END@@!@@E	<t>(?P<name>\w+)(?=\{\}END!)@@(?=END)@@{"unquoted_keys":true}@@["ENDX","ND"]@@<t>a{}END@@!@@E	<t>(?P<name>[a-z]+?)(?=\{\}END!)@@(?=END)@@{"unquoted_keys":true}@@["ENDX","ND"]@@<t>a{}END@@!@@E	<t>(?P<name>[a-z]+)(?=\{\}END!)@@(?=END)@@{"string_delims":[["<<",">>"]]}@@["ENDX","ND"]@@<t>a{}END@@!@@E	<t>(?P<name>[a-z]+)(?=\{\}ENDSTOP!)@@(?=END)@@{"unquoted_keys":true}@@["ENDSTOPX","STOP"]@@<t>a{}ENDSTOP@@!@@END	<t>(?P<name>a)(?=\{\}ENDSTOP!)@@(?=END)@@{"unquoted_keys":true}@@["ENDSTOPX","STOP"]@@<t>a{}ENDSTOP@@!@@END	<t>(?P<name>[a-z]+)(?=\{\}END!)@@(?=END)|X@@{"unquoted_keys":true}@@["ENDX","ND"]@@<t>a{}END@@!@@E	<t>(?P<name>[a-z]+)(?=\{\}END!)@@(?=END)@@{"unquoted_keys":true}@@["END!X","ND"]@@<t>a{}END!@@?@@E	<t>(?P<name>a)(?=\{x:"END"\}STOP!)@@(?=END)@@{"unquoted_keys":true}@@["STOP"]@@<t>a{x:"END"}@@STOP!@@<t>a{x:"END"}@@-	<t>(?P<name>a)(?=\{"x":<<END>>\}STOP!)@@(?=END)@@{"string_delims":[["<<",">>"]]}@@["STOP"]@@<t>a{"x":<<END>>}@@STOP!@@<t>a{"x":<<END>>}@@-	<t>(?P<name>a)(?=\{"k":"END"\}STOP!)@@(?=END)@@{"unquoted_keys":true}@@["STOP"]@@<t>a{"k":"END"}@@STOP!@@<t>a{"k":"END"}@@-	<t>(?P<name>a)(?=\{x:"END"\}STOP!)@@(?=END)|X@@{"unquoted_keys":true}@@["STOP"]@@<t>a{x:"END"}@@STOP!@@<t>a{x:"END"}@@-	<t>(?P<name>a)(?=\{x:"END"\}STOP!)@@(?=END)@@{"unquoted_keys":true}@@["STOP"]@@<t>a{x:"END"}@@STOP!END@@<t>a{x:"END"}@@-	<t>(?P<name>a)(?=\{x:"END"\}ENDSTOP!)@@(?=END)@@{"unquoted_keys":true}@@["ENDSTOPX","STOP"]@@<t>a{x:"END"}ENDSTOP@@!@@END@@0	<t>(?P<name>a)(?=\{x:"END"\})@@(?=END)@@{"unquoted_keys":true}@@["STOP"]@@<t>a{x:"END"}@@STOP!@@@@1"#;
    let xe = json!({"x": "END"});
    for c in rows(r60) {
        let j = json!({"fields":{"tool_calls":{"open_pattern":c[0],"close_pattern":c[1],"content":"json","content_args":from_str::<Value>(c[2]).unwrap(),"transform":xf}},"stop":from_str::<Value>(c[3]).unwrap()});
        let (p, f) = (mp(&j.to_string()), format!("{}{}", c[4], c[5]));
        let (r, q) = (cs(&p, &f), p.parse_forced("", &f, false, false, true));
        let (k, m) = (c.get(7) == Some(&"-"), c.get(7).copied().unwrap_or(""));
        let ev = push_all(&p, &[c[4], c[5]][..1 + usize::from(k)], k);
        let st = ev.iter().any(|e| matches!(e, E::ToolCallStart { .. }));
        let o = |t: &Pr| one(t, c[6], "a", [&e0, &xe][usize::from(!m.is_empty())]);
        let (v, e) = (vf(&p, "", &f), [ev.is_empty(), st][usize::from(m == "1")]);
        let n = !st && !v && q.is_none() && r.content == c[6] && r.tool_calls.is_empty();
        let g = e && v && o(&r) && q.as_ref().is_some_and(o) && vf(&p, "<t>a", &f);
        assert!((k && n) || (!k && g && o(&pf(&p, "<t>a", &f))));
    }
}
