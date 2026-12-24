use super::closer::{Closer, Closers, ConsumingPat, consuming_pattern};
use super::json::ObjScan;
use super::opener::{FallbackOpener, self_delimiting_opener};
use super::opener_test::{chars_of as chs, fmt_json, make_parser as tpl, push_all as evs};
use super::pattern::{TagDelims, parse_block_closers, parse_literal_closers, split_opt_prefix};
use super::spec::{AttrScan, find_attr_closer};
use super::{ResponseEvent, ResponseParser, collect_events as ce};
use fancy_regex::Regex;
use serde_json::{Value, from_str, json};
use tessera_chat_formats as _;
fn patch(f: &str, cl: &str, ca: &str, stop: &str) -> String {
    let mut v: Value = from_str(fmt_json(f)).unwrap();
    let tc = v["fields"]["tool_calls"].as_object_mut().unwrap();
    let _ = (cl != "-").then(|| tc.remove("close"));
    let _ = (!cl.is_empty() && cl != "-").then(|| tc.insert("close_pattern".into(), json!(cl)));
    let _ = (!ca.is_empty()).then(|| tc.insert("content_args".into(), from_str(ca).unwrap()));
    let _ = (!stop.is_empty()).then(|| v["stop"] = json!([stop]));
    v.to_string()
}
#[test]
fn tag_inline_flags() {
    let base = r"<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>";
    assert!(TagDelims::from_pattern(&format!("(?s){base}")).is_some());
    for name in ["qwen35", "glm53", "deepseek_v41"] {
        let v: Value = from_str(fmt_json(name)).unwrap();
        let p = v["fields"]["tool_calls"]["content_args"]["pattern"].as_str();
        let p = p.unwrap();
        let pre = if p.starts_with("(?") { "" } else { "(?s)" };
        assert!(TagDelims::from_pattern(&format!("{pre}{p}")).is_some());
    }
    let no = |p| TagDelims::from_pattern(&format!("{p}{base}")).is_none();
    let bad = "(?is) (?i) (?-s) (?U) (?x) (?m) (?s)(?i)";
    assert!(bad.split(' ').all(no));
}
#[test]
fn tag_capture_allowlist() {
    let ok = "(?s)<parameter=(?P<key>[^>\n]+)>\n?(?P<value>.*?)\n?</parameter>\t(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>\t<arg_key>(?P<key>[\\s\\S]*?)</arg_key>\\s*<arg_value>(?P<value>[\\s\\S]*?)</arg_value>\t(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)(?:</parameter>|STOP)\t(?s)<k=(?P<key>[^>]+)>(?P<value>.*?)(?=a|b)";
    let bad = r#"(?s)<parameter=(?P<key>(?i)[^>]+)>(?P<value>.*?)</parameter>	(?s)<parameter=(?P<key>[^>]+)>(?P<value>"[^"]*")</parameter>	(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*)</parameter>	(?s)<parameter=(?P<key>[^>]+)>(?P<value>.+)</parameter>	(?s)<parameter=(?P<key>[^>]+)>(?P<value>.+?)</parameter>	(?s)<parameter=(?P<key>[^>]+)>(?P<value>[^<]+)</parameter>	(?s)<parameter=(?P<key>[^>]+)>(?P<value>\w+)</parameter>	(?s)<parameter=(?P<key>[^>]+)>(?P<value>[\s\S]*)</parameter>	<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>	(?s)<parameter=(?P<key>\w+)>(?P<value>.*?)</parameter>	(?s)<parameter=(?P<key>[^>\s]+)>(?P<value>.*?)</parameter>	(?s)<parameter=(?P<key>[^<]+)>(?P<value>.*?)</parameter>	(?s)<parameter=(?P<key>[^>]+)</key>(?P<value>.*?)</parameter>	(?s)<parameter=(?P<key>[^>]+)>\s*(?P<value>.*?)</parameter>	(?s)<parameter=(?P<key>.+?)>(?P<value>.*?)</parameter>	(?s)<parameter=(?P<key>[\s\S]+?)>(?P<value>.*?)</parameter>	(?s)<k=(?P<key>[^>]+)>\s*<v>(?P<value>.*?)</v>	<arg_key>(?P<key>[\s\S]*?)</arg_key>\s* <arg_value>(?P<value>[\s\S]*?)</arg_value>	(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>|STOP	(?s)<parameter=(?P<key>[^>]+)>\n?(?P<value>.*?)\n</parameter>	(?s)<parameter=(?P<key>[^>]+)>\n?(?P<value>.*?)(?:\n</parameter>|\n</p>)	(?s)<k=(?P<key>[^>]+)>(?P<value>.*?)(?=a|$)	(?s)<k=(?P<key>[^>]+)>(?P<value>.*?)(?:a|$)	(?s)<k=(?P<key>[^>]+)>(?P<value>.*?)a|$	(?s)<k=(?P<key>[^>]+)>(?P<value>.*?)(?=\<|\>)	(?s)\<k=(?P<key>[^>]+)>(?P<value>.*?)</k>"#;
    let (ok, td) = (ok.replace('\n', "\\n"), TagDelims::from_pattern);
    assert!(ok.split('\t').all(|p| td(p).is_some()) && bad.split('\t').all(|p| td(p).is_none()));
}
#[test]
fn forced_call_syntax() {
    let vf = |p: &ResponseParser, a: &str, b: &str, t, s| p.valid_forced_reply(a, b, t, false, s);
    let chk = |j: &str, name: Option<&str>, ok: &str, bad: &str| {
        let p = tpl(j);
        let pr = p.call_prefix(name).unwrap();
        let go = |g: &str| {
            let m = format!("{pr}{g}");
            let r = p.parse_forced(&pr, &m, false, false, true).is_some();
            assert_eq!(r, vf(&p, &pr, &m, false, true));
            r
        };
        ok.split('\t').for_each(|g| assert!(go(g), "{g}"));
        bad.split('\t').for_each(|g| assert!(!go(g), "{g}"));
    };
    let s = Some("go");
    let fmts = "glm53@@go@@</tool_call>\t\n<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>@@\t\n\t\nfree\t\nfree</tool_call>\t</function></tool_call>\t\n<tool_call>other<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>\t\n<arg_key>x</arg_key><arg_value>1</arg_value>\n<tool_call>other</tool_call>\x1fqwen35@@go@@</function>\n</tool_call>\t\n<parameter=x>1</parameter>\n</function>\n</tool_call>@@\t\nfree</tool_call>\t\nfree</function></tool_call>\t\n<parameter=x>1</parameter>\n<tool_call>other</tool_call>\x1fqwen35@@@@<function=go></function></tool_call>\t<function=go><parameter=x>1</parameter></function></tool_call>@@<function=go>free</function></tool_call>\x1fhy4@@go@@</tool_call:opensource>@@</function></tool_call:opensource>\t\n\x1fdeepseek@@go@@{\"x\":1}<｜tool▁call▁end｜>\t```json\n{\"x\":1}```<｜tool▁call▁end｜>\t{\"x\":1}\u{00a0}<｜tool▁call▁end｜>@@\tfree\tfalse\tnull\t{\"x\":\"<｜tool▁call▁end｜>\"}\n<｜tool▁call▁end｜>\t{\"x\":1}\n<｜tool▁call▁e\t{\"x\":1}\u{00a0}\t\"{}\"<｜tool▁call▁end｜>\t\"{\\\"x\\\":1}\"<｜tool▁call▁end｜>\x1fdeepseek_v41@@go@@</｜DSML｜ invoke>\n</｜DSML｜ calls>\t<｜DSML｜ parameter name=\"p\" string=\"true\">8443</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"o\" string=\"false\">{\"s\":\"</｜DSML｜ parameter>\"}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>@@\tfree\tfree</｜DSML｜ invoke>\n</｜DSML｜ calls>\x1fdeepseek_v41@@@@ name=\"go\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>@@ name=\"go\">\nfree</｜DSML｜ invoke>\x1fgemma4@@go@@{x:<|\"|>1<|\"|>}<tool_call|>\t{x:<|\"|>a <tool_call|> b<|\"|>}<tool_call|>\t{x:\"text <tool_call|> text\"}<tool_call|>\t{x:\"a \\\"<tool_call|>\\\" b\"}<tool_call|>@@\nfree text\tfalse\t\"{}\"<tool_call|>\t\"{\\\"x\\\":1}\"<tool_call|>\x1fgemma4@@@@go{}<tool_call|>@@go\nfree text\x1fqwen3@@go@@{}}\t{}}\n</tool_call>\t{}}\n</tool\t{},\"id\":\"c1\"}</tool_call>\t{},\"type\":\"custom\"}</tool_call>\t{\"x\":\"<|im_end|>\"}}</tool_call>\t{}}</tool_call><tool_call>\n{\"name\":\"go\",\"arguments\":{\"x\":1}}</tool_call>@@{\tfree\t\"s\"}\tnull}\t{}}garbage</tool_call>\t{},\"id\":\"c1\",\"id\":\"c2\"}</tool_call>\t{\"x\":\"</tool_call>\"}}</tool_call>\t{}}</tool_call><tool_call>\n{\"name\":\"go\",\"arguments\":{\"x\":\"</tool_call>\"}}</tool_call>\t{}}</tool_call>\n<tool_call>\nfree text</tool_call>\t{}}</tool_call>\n<tool_call>\n{\"name\":\"go\",\"argu\t{}}</tool_call><tool_call>\n{\"arguments\":{\"x\":1},\"name\":\"go\"}</tool\t{},\"function\":{\"name\":\"other\",\"arguments\":{\"x\":1}}}</tool_call>\t{},\"name\":\"other\",\"arguments\":{\"x\":1}}</tool_call>\t{},\"arguments\":{\"x\":1}}</tool_call>\x1fqwen3@@@@{\"name\":\"go\",\"arguments\":{},\"id\":\"c1\"}</tool_call>\t{\"id\":\"c1\",\"name\":\"go\",\"arguments\":{}}</tool_call>\t{\"arguments\":{},\"name\":\"go\",\"id\":\"c1\"}</tool_call>\t{\"function\":{\"name\":\"go\",\"arguments\":{\"function\":\"ok\",\"name\":\"ok\"}}}</tool_call>@@{\"name\":\"go\",\"arguments\":{},\"id\":\"c1\",\"id\":\"c2\"}</tool_call>\t{\"function\":{\"name\":\"go\",\"arguments\":{},\"function\":{\"name\":\"other\"}}}</tool_call>\x1finkling2@@go@@{}}\t{\"function\":\"ok\",\"name\":\"ok\"}}<|end_message|>\t{}}<|end_mess\t{}}<|end_message|><|content_text|>see <|content_invoke_tool_json|> docs<|end_message|>\t{}}<|end_message|><|content_text|>see <|content_invoke_tool_json|><|end_message|>@@null}\t{}} junk\t{},\"function\":{\"name\":\"other\",\"arguments\":{}}}<|end_message|>\tnull,\"function\":{\"args\":{}}}<|end_message|>\t{\"x\":\"<|end_message|>\"}}<|end_message|>\t{}}<|end_message|><|content_text|><|content_invoke_tool_json|>{\"name\":\"go\",\"args\":{<|end_message|>\t{}}<|end_message|><|content_text|>go <|content_invoke_tool_json|>{\"name\":\"other\",\"args\":{}}<|end_mess\x1finkling2@@@@{\"id\":\"c1\",\"name\":\"go\",\"args\":{\"function\":\"ok\"}}<|end_message|>@@{\"id\":\"c1\",\"name\":\"go\",\"args\":null}<|end_message|>\t{\"name\":\"go\",\"args\":{},\"function\":{\"name\":\"other\",\"arguments\":{}}}<|end_message|>\x1fgranite@@go@@{}}@@free\t{\tnull}\t{}}<|end_of_text|>\x1fmistral5@@go@@{\"x\":1}</s>\t{\"x\":1}\t{\"x\":1}[TOOL_CALLS]go[ARGS]{\"y\":2}</s>\t{}\u{00a0}\t{\"x\":1}\u{00a0}\t{\"x\":1}\u{2002}</s>@@free\tfalse\tnull\t{\t{\"a\":1} junk\t{\"x\":1}[TOOL_CALLS]go[ARGS]{\"y\":\t{oops}\t{} junk\x1fsmollm2@@@@[{\"name\":\"go\",\"arguments\":{}}]</tool_call>@@[]</tool_call>\t[{\"name\":\"go\",\"arguments\":null}]</tool_call>\tfree\t[{\"name\":\"go\",\"arguments\":{}}]</tool_call><tool_call>[{\"name\":\"go\",\"arguments\":{\"x\":1}}]</tool\t[{\"name\":\"go\",\"arguments\":{},\"name\":\"other\"}]</tool_call>";
    for row in fmts.split('\x1f') {
        let r: Vec<&str> = row.split("@@").collect();
        let nm = (!r[1].is_empty()).then_some(r[1]);
        chk(fmt_json(r[0]), nm, r[2], r[3]);
    }
    let (qp, gp) = (tpl(fmt_json("qwen3")), tpl(fmt_json("glm53")));
    let qpr = qp.call_prefix(s).unwrap();
    let qbs = "{p}{\"x\":\"</tool_call>\"}}</tool_call>\x1f<tool_call>\nfree</tool_call>\n<tool_call>\n{\"name\":\"go\",\"arguments\":{}}\n</tool_call>\x1f<tool_call>\n{garbage}</tool_call><tool_call>\n{\"name\":\"go\",\"arguments\":{}}\n</tool_call>\x1f{p}{}}</tool_call><tool_call>\n{\"arguments\":{\"x\":1},\"name\":\"go\"}</tool".replace("{p}", &qpr);
    assert!(qbs.split('\x1f').all(|b| !vf(&qp, "", b, false, true)));
    let c2 = format!("{qpr}{{}}}}</tool_call>\n<tool_call>\n{{\"name\":\"go\",\"argu");
    let cfb = qbs.rsplit('\x1f').next().unwrap();
    assert!(!vf(&qp, &qpr, &c2, false, false) && !vf(&qp, &qpr, cfb, false, false));
    assert!(!vf(&gp, "", "<tool_call>go\nfree text", true, true));
    assert!(vf(&gp, "", "<tool_call>go</tool_call>", true, true));
    let kp = tpl(include_str!("../../../kimi/kimi_k31.json"));
    let kpr = kp.call_prefix(s).unwrap();
    let ka = "<|open|>argument key=\"o\" type=\"object\"<|sep|>{\"s\":\"";
    let kb = "\"}<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|end_of_msg|>";
    let kj = "<|open|>json type=\"object\"<|sep|>{\"s\":\"<|end_of_msg|>\"}<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|>";
    for cl in "<|close|>argument<|sep|>\t<|close|>call<|sep|>\t<|end_of_msg|>\t".split('\t') {
        let b = (!cl.is_empty()).then(|| format!("{ka}{cl}{kb}"));
        let m = format!("{kpr}{}", b.as_deref().unwrap_or(kj));
        assert!(vf(&kp, &kpr, &m, false, true) && vf(&kp, "", &m, false, true));
    }
    let xj = r#"{"fields":{"tool_calls":{"open_pattern":"<tool_call><function=(?P<name>[^>]+)>","close_pattern":"</function>","content":"xml-inline","content_args":{"pattern":"<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter></function></tool_call>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}"#;
    let xa = "<tool_call><function=ping><parameter=x>1</parameter></function></tool_call>";
    assert!(vf(&tpl(xj), "", &format!("{xa} All done."), false, true));
    let rows = r#"{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"id":"{content.id}","type":"function","function":{"name":"{content.name}","arguments":"{content.arguments}"}}}}}@@{"id":"t","name":"go","arguments":{}}</tool>@@{"id":"t","name":"other","name":"go","arguments":{}}</tool>||{"id":"t","name":"go"}</tool>||{"id":"t","name":"go","arguments":null}</tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"id":"{content.id}","function":"{content.payload}"}}}}@@{"id":"t","payload":{"name":"go","arguments":{}}}</tool>@@{"id":"t","payload":{"name":"go"}}</tool>||{"id":"t","payload":{"name":"go","arguments":null}}</tool>||{"id":"t","payload":{"name":"other","name":"go","arguments":{}}}</tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"id":"{content.id}","function":{"name":"{content.meta.name}","arguments":"{content.payload.args}"}}}}}@@{"meta":{"name":"go"},"payload":{"args":{}},"id":"t"}</tool>@@{"meta":{"name":"other","name":"go"},"payload":{"args":{}},"id":"t"}</tool>||{"meta":{"name":"go"},"payload":{"args":null},"id":"t"}</tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"function":{"name":"{content.function.name}","arguments":"{content.function.arguments}"}}}}}@@{"function":{"name":"go","arguments":{"function":"ok","name":"ok"}}}</tool>@@{"name":"other","arguments":{},"function":{"name":"go","arguments":{}}}</tool>||{"function":{"name":"go","arguments":{},"function":{"name":"other"}}}</tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":"{content.payload}"}}}@@{"payload":{"function":{"name":"go","arguments":{"x":1}}}}</tool>||{"payload":[{"name":"go","arguments":{"x":1}}]}</tool>@@{"payload":{"arguments":{},"function":{"name":"go","arguments":null}}}</tool>||{"payload":{"arguments":{},"function":{"name":"go"}}}</tool>||{"payload":[{"name":"other","name":"go","arguments":{}}]}</tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>","json_tag":["<json>","</json>"]},"transform":"{content.payload}"}}}@@<json>{"payload":{"name":"go","arguments":{}}}</json></tool>||<k=payload>{"name":"go","arguments":{}}</k></tool>@@<json>{"payload":{"name":"go","arguments":null}}</json></tool>||<json>{"payload":{"name":"other","name":"go","arguments":{}}}</json></tool>||<k=payload>{"name":"other","name":"go","arguments":{}}</k></tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>"}}}}@@<k=name>go</k><k=arguments>{}</k></tool>@@</tool>||<k=name>go</k><k=arguments>null</k></tool>||<k=name>go</k></tool>||<k=name>other</k><k=name>go</k><k=arguments>{}</k></tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"text","transform":{"name":"go","arguments":"{content}"}}}}@@{"x":1}</tool>@@null</tool>||free</tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":{"name":"go","arguments":{"query":"{content}"}}}}}@@"abc"</tool>||42</tool>@@free</tool>###{"fields":{"tool_calls":{"open":"<tool>","close":"</tool>","content":"json","transform":"{content.}"}}}@@{"":{"name":"go","arguments":{}}}</tool>@@{"":{"name":"other","name":"go","arguments":{}}}</tool>###{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"[<]/tool>","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>"}}}}@@<k=name>go</k><k=arguments>{}</k></tool>@@<k=name>go</k><k=arguments>{}</k><k=name>other###{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"</tool>(?!-literal)","content":"json"}}}@@{"name":"go","arguments":{}}</tool>@@{"name":"go","arguments":{}}</tool>-literal junk###{"fields":{"tool_calls":{"open":"<tool>","close_pattern":"<\\|end>(?!-literal)","content":"tags","content_args":{"pattern":"<k=(?P<key>[^>]+)>(?P<value>.*?)</k>","xtml_attrs":true,"json_tag":["<json>","</json>"]}}}}@@<json>{"name":"go","arguments":{}}</json><|end>@@<json>{"name":"go","arguments":{}}<|end>-literal junk||<json>{"name":"go","arguments":{}}</json><|end>-literal junk###{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>[^<\\s]+)(?=\\s|<)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go</tool_call>@@go free</tool_call>###{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>[^<\\s]+)(?=\\s|<)","close_pattern":"[<]/tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go </tool_call>@@go</tool_call>||go free</tool_call>###{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>[^<\\s]+)(?=\\s|$)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go</tool_call>@@go free</tool_call>###{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>[^<\\s]+)(?=\\s|$)","close_pattern":"[<]/tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go</tool_call>@@go free</tool_call>###{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>[a-z]+)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go-now</tool_call>@@go-now free</tool_call>###{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close_pattern":"[<]/tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>[a-z]+)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}@@go-now</tool_call>@@go-now free</tool_call>###{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":{"params":"{content}"}}}}}}@@go-now</tool_call>@@go-now free</tool_call>###{"fields":{"tool_calls":{"open_pattern":"<tool_call>(?P<name>\\w+(?:-\\w+(?=\\s|$))?)","close_pattern":"[<]/tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*?)</arg_key><arg_value>(?P<value>.*?)</arg_value>"},"transform":{"type":"function","function":{"name":"{name}","arguments":{"params":"{content}"}}}}}}@@go-now</tool_call>@@go-now free</tool_call>###{"fields":{"tool_calls":{"open_pattern":"<t>(?P<name>\\w+(?:-\\w+(?=<k>.*</v>$))?)","close":"</t>","content":"tags","content_args":{"pattern":"<k>(?P<key>.*?)</k><v>(?P<value>.*?)</v>"},"transform":{"name":"{name}","arguments":"{content}"}}},"stop":["<end>"]}@@go-now<k>x</k><v>1</v>@@go-now<k>x</k><v>1</v><end>||go-now<k>x</k><v>1</v></t>"#;
    let mut js = Vec::new();
    for row in rows.split("###") {
        let r: Vec<&str> = row.split("@@").collect();
        let (ok, bad) = (r[1].replace("||", "\t"), r[2].replace("||", "\t"));
        js.push(r[0]);
        chk(r[0], None, &ok, &bad);
    }
    let (gn, g) = (tpl(js[19]), "<tool_call>go-now</tool_call>");
    assert!(vf(&gn, "", g, false, true) && vf(&gn, "<tool_call>go-now", g, false, true));
    assert!(gn.parse(g, true, false).tool_calls[0].function.name == "go-now");
    let sb = "<t>go-now<k>x</k><v>1</v><end>";
    assert!(!vf(&tpl(js[21]), "<t>go", sb, false, true));
    let xl = tpl(js[12]);
    let xs = r#"<tool><json>{"name":"go","arguments":{}}<|e	<tool><json>{"name":"go","arguments":{}}</json><|"#;
    let one = |x| xl.parse(x, true, false).tool_calls.len() == 1;
    assert!(xs.split('\t').all(one));
    let m1 = "qwen3@@-@@<|im_end|>@@{}}</tool_call>@@{\"x\":\"<|im_end|>\"}}</tool_call>\x1fglm53@@@@@@\n<arg_key>x</arg_key><arg_value>1</arg_value>@@\n||\n<|endoftext|>\x1fmistral5@@(?=END|FIN)@@END@@{\"x\":1}END@@\"{}\"END||\"{\\\"x\\\":1}\"END\x1fmistral5@@(?=END|FIN)@@@@{\"x\":1}END@@\"{}\"END||\"{\\\"x\\\":1}\"END\x1fmistral5@@(?=END)@@END@@{\"x\":1}END@@\"{}\"END||\"{\\\"x\\\":1}\"END\x1fmistral5@@(?=END)@@@@{\"x\":1}END@@\"{}\"END||\"{\\\"x\\\":1}\"END\x1fmistral5@@(?=END)|(?=FIN)@@END@@{\"x\":1}END@@\"{}\"END||\"{\\\"x\\\":1}\"END\x1fmistral5@@(?=END)|(?=FIN)@@@@{\"x\":1}END@@\"{}\"END||\"{\\\"x\\\":1}\"END\x1fmistral5@@END(?!MORE)@@@@{\"x\":1}END@@\"{}\"END||\"{\\\"x\\\":1}\"END\x1fgemma4@@(?=<tool_call\\|>)@@@@{x:<|\"|>1<|\"|>}<tool_call|>@@\"{}\"<tool_call|>||\"{\\\"x\\\":1}\"<tool_call|>\x1fdeepseek@@(?=<｜tool▁call▁end｜>)@@@@{\"x\":1}<｜tool▁call▁end｜>@@\"{}\"<｜tool▁call▁end｜>||\"{\\\"x\\\":1}\"<｜tool▁call▁end｜>";
    for row in m1.split('\x1f') {
        let r: Vec<&str> = row.split("@@").collect();
        let (j, bad) = (patch(r[0], r[1], "", r[2]), r[4].replace("||", "\t"));
        chk(&j, s, r[3], &bad);
    }
}
#[test]
fn lookahead_eof_closers() {
    let c = |p: &str| Closers::compile(Vec::new(), Some(p.into())).unwrap();
    let (pl, pb) = (parse_literal_closers, parse_block_closers);
    let m5p = r"(?=\[TOOL_CALLS\]|</s>|$)";
    let m5 = c(m5p);
    let pk = ["[TOOL_CALLS]", "</s>"].map(|s| Closer::peek(s.into()));
    assert_eq!((pl(m5p), pb(m5p)), (None, Some((pk.to_vec(), true, false))));
    assert!(!m5.needs_buffer() && !m5.is_empty() && m5.consuming().is_empty() && m5.is_extended());
    assert!(m5.slice().is_none() && m5.literals().is_none() && !c("END(?!MORE)").is_extended());
    assert_eq!((m5.tail_hold("x[TOOL_"), m5.tail_hold("x</")), (6, 2));
    assert!(m5.is_literal_prefix("[TOOL_") && m5.is_literal_prefix("</"));
    assert!(!m5.is_literal_prefix("</s>"));
    let tbl = "(?=END|FIN)\t000\t\t\n(?=END|FIN|$)\t101\t\t\n(?=(?:END|FIN))\t001\t\t\n(?=(?:END)|(?:FIN))\t001\t\t\n(?=(?=END))\t001\t\t\n(?=(?=END|FIN))\t001\t\t\n(?:(?=(?:END|FIN)))\t001\t\t\na|(?=(?:END|FIN))\t001\ta\t\n(?=END|(?=(?:FIN)))\t000\t\t\n(?=END|(?=(?:FIN|STOP)))\t000\t\t\n(?=END|(?=(?=END)))\t000\t\t\n(?=END|(?=(?=END|FIN)))\t000\t\t\na|(?=b|c)\t001\ta\t\na|(?=b|c)|$\t101\ta\t\na|(?:b|$)\t101\ta,b\t\na|(?=$)\t101\ta\t\n$|a\t101\ta\t\n\\$\t010\t$\t$\n(?=\\$|a)\t000\t\t\n\\\\\t010\t\\\t\\\n(?=<>|$)\t101\t\t\n(?=END)\t010\t\t\n(?=END)|(?=FIN)\t010\t\t\na|(?=END)\t010\ta\t\nEND|$\t101\tEND\t";
    for row in tbl.lines() {
        let r: Vec<&str> = row.split('\t').collect();
        let (p, fl) = (r[0], r[1].as_bytes());
        let cons: Vec<&str> = r[2].split(',').filter(|x| !x.is_empty()).collect();
        let lits = (!r[3].is_empty()).then(|| r[3].split(',').collect());
        let ((l, eof, leg), cl) = (pb(p).expect(p), c(p));
        let got = (eof, leg, !l.is_empty(), pl(p).is_some(), cl.is_extended());
        let (b0, b1, b2) = (fl[0] == b'1', fl[1] == b'1', fl[2] == b'1');
        assert!(got == (b0, b1, true, !b0, b2), "{p}");
        assert!(!cl.needs_buffer() && !cl.is_empty() && cl.consuming() == cons);
        assert!(cl.slice().is_some() == !b0 && cl.literals() == lits, "{p}");
    }
    for p in ["$", "(?=$)", "$|$"] {
        let cl = c(p);
        assert!(pl(p).is_none() && pb(p).is_none() && cl.needs_buffer() && !cl.is_empty());
        assert!(cl.slice().is_none() && cl.literals().is_none());
    }
    let bad = r"a| (?=a|) (?=a)(?=b) (?m:a|$) (?i:a) (?s)a|$ a(?=b) (?:a|b)$ (?=a|b)$ a|(?!b) (?=\<|$) \>|$ (?=\>|\<) \< \>";
    assert!(bad.split(' ').all(|p| pl(p).is_none() && pb(p).is_none()));
    let d =
        r"(?=\[TOOL_CALLS\]|</s>|$) a|(?=b)|$ $|a (?=ab|a|$) (?=a|ab|$) (?=\<|$) \>|$ (?=\>|\<)";
    for (i, p) in d.split(' ').enumerate() {
        let (cl, rx) = (c(p), Regex::new(p).unwrap());
        assert_eq!(cl.needs_buffer(), i >= 5, "{p}");
        for t in "\tabc\tabc\n\tabc</s>\tabc[TOOL_CALLS]x\tab\tabc>\t<abc>".split('\t') {
            for f in 0..=t.len() {
                let m = rx.find_from_pos(t, f).unwrap();
                let w = m.map(|m| (m.start(), m.end() - m.start()));
                assert_eq!(cl.find_from_for(t, f, true), w, "{p}@{t:?}[{f}]");
            }
        }
    }
    let (fc, r) = (|p, t, e| c(p).find_consuming_for(t, e), "END|(?=F[I]N)");
    let s = |a| Some((a, 3));
    assert!(fc(r, "FINxEND", false).is_none() && fc(r, "FINxENDxxx", false).is_none());
    assert!(fc(r, "FINxEND", true) == s(4) && fc("[E]ND", "END", false).is_none());
    assert!(fc("[E]ND", "ENDx", false) == s(0) && fc("(?=[α])|END", "αEND", true) == s(2));
    assert!(fc("(?=α)|END", "αEND", false) == s(2));
    let (cp, fb) = (consuming_pattern, FallbackOpener::compile);
    let pats = "(?=END)|END|$\t(?=E[N]D)|END|$\t(?s)(?=END)|END|$\t(?=END)|(?s)END|$\t((?=END)|END)|$\t(?=END)|(?i)end|$\t(?x)(?=END)|END|$\t(?s:(?=END)|END)|$\t(?x) (?=END) # peek\n | END | $\t(?P<g>(?=END))(?P<h>$)|END|$";
    for p in pats.split('\t') {
        assert!(fc(p, "FINxENDSTOP", true) == s(4) && fc(p, "ENDSTOP", true) == s(0));
    }
    let cfs = "(?s:(?=END)|END)|$@@(?s:END)\t((?=END)|END)|$@@(END)\t(?=END)|(?s)END|$@@(?s)END\t(?=END)|(?i)end|$@@(?i)end\t(?x)(?=END)|END|$@@(?x)END\t(?P<g>(?=END))(?P<h>$)|END|$@@END\t(?P<a>(?=END))|(?P=a)|END|$@@(?!)(?:(?P<a>(?=END)))|(?P=a)|END";
    for (p, w) in cfs.split('\t').map(|r| r.split_once("@@").unwrap()) {
        assert!(
            cp(p) == ConsumingPat::Filtered(w.into()) && Regex::new(w).is_ok(),
            "{p}"
        );
    }
    assert!(fc("(?P<a>(?=END))|(?P=a)|END|$", "END", true) == s(0));
    assert!(cp("(?=E[N]D)|$") == ConsumingPat::None);
    let ord = |p| matches!(fb(p), FallbackOpener::Ordered(v) if v.len() == 2);
    let (def, zw) = (FallbackOpener::DeferEof, FallbackOpener::ZeroWidth);
    assert!(ord("(?=END)|<c>") && ord("(?=α)|<c>") && fb("[<]c>") == def && fb("(?:a)?") == def);
    assert!(fb("(?=END)") == zw && fb("(?=$)") == zw && fb("(?x)(?=END)") == zw);
    let none = (None, "".into(), false);
    assert!(fb("(?P<g>(?=END))") == zw && split_opt_prefix("(?:foo)?bar|<c>") == none);
    assert!(split_opt_prefix("(?:foo|bar)?<c>") == none);
    let b = std::thread::Builder::new().stack_size(2 << 20);
    b.spawn(move || {
        for open in ["(?=", "(?:"] {
            for (n, ok) in [(20, true), (128, false), (8192, false)] {
                let p = format!("{}a{}", open.repeat(n), ")".repeat(n));
                let r = Closers::compile(vec![], Some(p.clone())).is_ok();
                assert!(pl(&p).is_none() && pb(&p).is_none() && r == ok);
            }
        }
    })
    .unwrap()
    .join()
    .unwrap();
    let o = |s| ObjScan::default().find_closer(&m5, s, true);
    let fa = |s| find_attr_closer(&mut AttrScan::default(), &m5, s, true);
    assert!(o(r#"{"s":"</s>"}"#) == Some((12, 0)) && o(r#"{"s":"u"#).is_none());
    assert!(o(r#"{"s":"a\"#).is_none() && fa(r#"a="</s>" x"#) == Some((10, 0)));
    assert!(fa(r#"a="</s>"#) == Some((3, 0)) && fa(r#"a="unclosed"#) == Some((11, 0)));
}
#[test]
fn stream_closer_regressions() {
    use ResponseEvent as E;
    let ns = |ev: &[E]| !ev.iter().any(|e| matches!(e, E::ToolCallStart { .. }));
    let pf = |p: &ResponseParser, pr, s| p.parse_forced(pr, s, false, false, true);
    let (pr, m5) = ("[TOOL_CALLS]a[ARGS]", tpl(fmt_json("mistral5")));
    let ts = "[TOOL_CALLS]a[ARGS]{\"x\":1}</s>\t[TOOL_CALLS]a[ARGS]{\"x\":1}";
    let c0 = r#"{"fields":{"tool_calls":{"open_pattern":"<t>(?P<name>[^>]+)>","close":"</t>","content":"json","content_args":{"string_delims":__D__},"transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}}}"#;
    let eq = |p: &ResponseParser, ev: Vec<_>, t| ns(&ev) && ce(ev) == p.parse(t, true, false);
    for (d, ok) in [(r#"[["",""]]"#, false), (r#"[["","!!"]]"#, true)] {
        let ca = format!(r#"{{"string_delims":{d}}}"#);
        let mp = tpl(&patch("mistral5", "-", &ca, ""));
        for t in ts.split('\t') {
            assert!(eq(&mp, evs(&mp, &[t], true), t) && pf(&mp, pr, t).is_some() == ok);
        }
        let (cp, ct) = (tpl(&c0.replace("__D__", d)), "<t>a>{\"x\":1}</t>");
        let ev = evs(&cp, &["<t>a>{\"x\":", "1}</t>"], true);
        assert!(eq(&cp, ev, ct) && pf(&cp, "<t>a>", ct).is_some() == ok);
    }
    let fn0 = |p: &ResponseParser, s| pf(p, "", s).unwrap().tool_calls.remove(0).function.name;
    let nbsp = "[TOOL_CALLS]a[ARGS]{\u{00a0}\"x\":1}";
    let ev = evs(&m5, &["[TOOL_CALLS]a[ARGS]{\u{00a0}", "\"x\":1}"], true);
    assert!(eq(&m5, ev, nbsp) && pf(&m5, pr, nbsp).is_none());
    assert_eq!(fn0(&m5, "[TOOL_CALLS]g</s>o[ARGS]{\"x\":1}"), "g</s>o");
    for ca in r#"{"unquoted_keys":true}	{"string_delims":[["~","~"]]}	{"unquoted_keys":true,"string_delims":[["~","~"]]}"#.split('\t') {
        let p = tpl(&patch("mistral5", "-", ca, ""));
        let ev = evs(&p, &["[TOOL_CALLS]a[ARGS]{\u{00a0}", "\"x\":1}"], true);
        assert!(ns(&ev) && pf(&p, pr, nbsp).is_some() && ce(ev).tool_calls[0].function.arguments == json!({"x": 1}));
    }
    let m5s = tpl(&patch("mistral5", "-", "", "STOP"));
    assert_eq!(fn0(&m5s, "[TOOL_CALLS]gSTOPo[ARGS]{\"x\":1}"), "gSTOPo");
    let tc = |s| ce(evs(&m5s, &[s], false)).tool_calls.len();
    assert!(tc("[TOOL_CALLS]a[ARGS]{\"x\":1}STOP") == 1 && tc("[TOOL_CALLS]a[ARGS]freeSTOP") == 0);
    let b2t = r#"{"fields":{"content":{"open_pattern":"<t>(?P<tag>[^<]+)>","close_pattern":"__P__","content":"text"}},"stop":["STOP"]}"#;
    let p1 = tpl(&b2t.replace("__P__", "(?=END|$)"));
    let p2 = tpl(&b2t.replace("__P__", "END|$"));
    let s2 = "<t>SEND>helloEND";
    assert!(ce(evs(&p1, &[s2], false)).content == "helloEND");
    assert!(ce(evs(&p2, &[s2], false)).content == "hello");
    assert!(evs(&p2, &["<t>badEND<t>ok>h"], false).is_empty());
    let zt = r#"{"fields":{"__F__":{"open_pattern":"__O__","close_pattern":"(?=END|$)","content":"text"}},"stop":["STOP"]}"#;
    let zr = "content\t(?=END)\tEND\tEND\nthinking\t(?=END)\tEND\tEND\ncontent\t(?=$)\thi\thi\ncontent\t(?=END)|<c>\tEND<c>hiEND\tENDhiEND\ncontent\t(?=α)|<c>\tα<c>hiEND\tαhiEND\ncontent\t[<]c>\tEND<c>hiEND\tENDhiEND";
    for row in zr.lines() {
        let r: Vec<&str> = row.split('\t').collect();
        let p = tpl(&zt.replace("__F__", r[0]).replace("__O__", r[1]));
        let (_, got) = (evs(&p, &[r[2]], false), p.parse(r[2], true, false));
        assert!(ce(evs(&p, &[r[2]], true)) == got && got.content == r[3]);
    }
    let g_j = r#"{"fields":{"tool_calls":{"open_pattern":"<t>(?P<name>[^<]+)>","close_pattern":"END|$","content":"json","transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}},"stop":["STOP"]}"#;
    let (gp, gs, sd) = (tpl(g_j), r#"<t>go>{"x":">"}"#, self_delimiting_opener);
    let sd_ok = r"\[TOOL_CALLS\](?P<name>[^\[]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[a-z]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[A-Za-z0-9_-]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>\w+)\[ARGS\]	\[TOOL_CALLS\](?P<name>go)\[ARGS\]	<t>(?P<name>[^>]+)>	<t>(?P<name>[a-z]+)>	<t>(?P<name>\w+)>	<t>(?P<name>go)>	<t>(?P<name>[^>]{1,20})>	<t>(?P<name>[^>]{1,20}?)>	\[TOOL_CALLS\](?P<name>[a-z]{1,20}?)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^\[]{1,20}?)\[ARGS\]	<t>(?P<name>[^}]?)\}";
    let sd_no = r"<t>(?P<name>[^<]+)>	<t>(?P<name>[^>]+)	<t>(?P<name>[^>]+)>\s*	\[TOOL_CALLS\](?P<name>[^a-z]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[^<>]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[A-z]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>[a-z\[]+)\[ARGS\]	(?i)<t>(?P<name>[a-z]+)>	<t>(?P<name>[^>]{5,2}?)>";
    let (ok_c, no_c) = (sd_ok.split('\t').all(sd), sd_no.split('\t').any(sd));
    assert!(ok_c && !no_c && pf(&gp, "<t>go>", gs).is_none());
    let sp = |i| ce(evs(&gp, &[&gs[..i], &gs[i..]], true));
    assert!((8..=12).all(|i| sp(i).tool_calls.is_empty()));
    let incs = r"\[TOOL_CALLS\](?P<name>[a-z]+)\[ARGS\]	\[TOOL_CALLS\](?P<name>\w+)\[ARGS\]	\[TOOL_CALLS\](?P<name>go)\[ARGS\]	\[TOOL_CALLS\](?P<name>[a-z]{1,20}?)\[ARGS\]";
    for o in incs.split('\t') {
        let mut v: Value = from_str(fmt_json("mistral5")).unwrap();
        v["fields"]["tool_calls"]["open_pattern"] = json!(o);
        let p = tpl(&v.to_string());
        let ev = evs(&p, &[r#"[TOOL_CALLS]go[ARGS]{"x":"#], false);
        assert!(!ns(&ev) && ev.iter().any(|e| matches!(e, E::ToolCallArgs(_))));
        assert!(!ev.iter().any(|e| matches!(e, E::ToolCall(_))));
    }
    assert!(ns(&evs(&gp, &[r#"<t>go>{"x":"#], false)));
    let ot = r#"{"fields":{"tool_calls":{"open_pattern":"__O__","close_pattern":"(?=END|$)","content":"json"}},"stop":["STOP"]}"#;
    let ots = "(?=END)|<c><d>\\\\{|<d>@@END<c><d>{\"name\":\"go\",\"arguments\":{}}END@@0\t(?=END)|<c><d>X|<d>@@END<c><d>X{\"name\":\"go\",\"arguments\":{}}END@@1";
    for r in ots.split('\t').map(|r| r.split("@@").collect::<Vec<_>>()) {
        let (p, s) = (tpl(&ot.replace("__O__", r[0])), r[1]);
        let n = usize::from(r[2] == "1");
        let cnt = |c: &[&str]| ce(evs(&p, c, true)).tool_calls.len();
        assert!(cnt(&[&s[..9], &s[9..]]) == n && cnt(&chs(s)) == n);
    }
    let qp = tpl(&patch("qwen3", "</tool_call>|$", "", ""));
    let qs = "<tool_call>\n{\"name\":\"go\",\"arguments\":{\"x\":1},\"id\":\"abc\"}</tool_call>\t<tool_call>\n{\"name\":\"go\",\"arguments\":{\"x\":1},\"type\":\"custom\"}</tool_call>";
    for (i, s) in qs.split('\t').enumerate() {
        let p = qp.parse(s, true, false);
        assert!(p == pf(&qp, "", s).unwrap() && p == ce(evs(&qp, &[&s[..30], &s[30..]], true)));
        let c = &p.tool_calls[0];
        assert!((i == 0 && c.id.as_deref() == Some("abc")) || (i == 1 && c.kind == "custom"));
    }
}
