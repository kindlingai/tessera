//! Built-in `response_template`s, and the block markers of any.
use super::call::{
    MatchedOpen, json_wrapper_keys, json_wrapper_prefixes, parse_tool_strict, strip_bounded,
    strip_open, unique_wrapper_keys,
};
use super::closer::Closers;
use super::json::ObjScan;
use super::spec::{AttrScan, ContentArgs, TagType, find_attr_closer, find_tags_close};
use super::spec::{json_tag_inner, next_tag, unescape_attr};
use super::tool_stream::ToolState;
use super::{BlockSpec, Body, Opener, ParsedResponse, ResponseEvent, ResponseParser};
use crate::template::{FunctionCall, Template, ToolCall};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::error::Error;
/// Text the chat template must hold besides the opener.
#[derive(Deserialize)]
struct Needs {
    #[serde(default)]
    requires: Vec<String>,
}
/// A built-in reply format: its name and its JSON text.
pub struct Format {
    pub name: &'static str,
    pub json: &'static str,
}
tessera_frontend_registry::registry! {
    /// Every registered built-in reply format.
    pub static FORMATS: Ordered<Format>;
}
/// Registers a built-in reply format: name, rank, then JSON text.
#[macro_export]
macro_rules! reply_format {
    ($name:literal, $rank:expr, $json:expr) => {
        $crate::register! {
            [$crate::FORMATS]: Ordered($rank)<$crate::Format>,
            $name => $crate::Format { name: $name, json: $json }
        }
    };
}
/// Escapes `&` and `"` for XTML attribute values.
pub fn escape_attr(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}
type Picked = Option<(&'static str, ResponseParser)>;
/// The first format `chat` writes, from the lowest rank up.
pub fn pick(chat: &Template) -> Result<Picked, Box<dyn Error + Send + Sync>> {
    let found = tessera_frontend_registry::ordered(&FORMATS, |f| fits(chat, f).transpose());
    found.ok().transpose()
}
/// The parser for `format`, if `chat` writes its markers.
fn fits(chat: &Template, format: &Format) -> Result<Picked, Box<dyn Error + Send + Sync>> {
    let needs: Needs = serde_json::from_str(format.json)?;
    let parser = ResponseParser::compile(serde_json::from_str(format.json)?)?;
    let opener = parser
        .tool_calls
        .as_ref()
        .and_then(|t| t.open.triggers().first().copied());
    let Some(opener) = opener else {
        return Ok(None);
    };
    if chat.mentions(opener.trim()) && needs.requires.iter().all(|s| chat.mentions(s)) {
        return Ok(Some((format.name, parser)));
    }
    Ok(None)
}
/// Something for each marker that opens or closes a block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Markers<T> {
    pub think_open: T,
    pub think_close: T,
    pub call_open: T,
    pub call_close: T,
}
/// Tool-call dialect metadata for a response parser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolGrammar {
    pub outer: Option<[String; 2]>,
    pub open: Vec<String>,
    pub close: Vec<String>,
    pub call_prefix: Option<String>,
    pub body: ToolBody,
}
/// Body syntax of a parsed tool-call block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolBody {
    JsonObject,
    JsonWrapped {
        name_key: String,
        args_key: String,
    },
    JsonCustom {
        unquoted_keys: bool,
        string_delims: Vec<[String; 2]>,
    },
    Tags {
        pattern: String,
        xtml_attrs: bool,
        json_tag: Option<[String; 2]>,
    },
    Atem,
    Text,
}
fn open(b: &Option<BlockSpec>) -> Vec<&str> {
    b.as_ref().map_or(Vec::new(), |b| b.open.triggers())
}
/// Whether two blocks share opener sources and literal closers.
fn same(a: &Option<BlockSpec>, b: &Option<BlockSpec>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => {
            a.open.source() == b.open.source() && a.close.literals() == b.close.literals()
        }
        _ => false,
    }
}
fn close(b: &Option<BlockSpec>) -> Vec<&str> {
    b.as_ref().map_or(Vec::new(), |b| b.close.consuming())
}
impl ResponseParser {
    /// Each marker's texts. Pattern openers give their fixed start.
    pub fn markers(&self) -> Markers<Vec<&str>> {
        if self.atem {
            // Recipient markers require the leading space.
            return Markers {
                call_open: vec!["<atem:function_calls>"],
                call_close: vec!["</atem:function_calls>"],
                ..Default::default()
            };
        }
        Markers {
            think_open: open(&self.thinking),
            think_close: close(&self.thinking),
            call_open: open(&self.tool_calls),
            call_close: close(&self.tool_calls),
        }
    }
    /// Tool-call dialect metadata, or `None` without tool support.
    pub fn tool_grammar(&self) -> Option<ToolGrammar> {
        let block = self.tool_calls.as_ref()?;
        if self.atem {
            return Some(ToolGrammar {
                outer: None,
                open: vec!["<atem:function_calls>".into()],
                close: vec!["</atem:function_calls>".into()],
                call_prefix: None,
                body: ToolBody::Atem,
            });
        }
        let body = match &block.body {
            Body::Json(args) if args.unquoted_keys || !args.string_delims.is_empty() => {
                ToolBody::JsonCustom {
                    unquoted_keys: args.unquoted_keys,
                    string_delims: args.string_delims.clone(),
                }
            }
            Body::Json(_) => match json_wrapper_keys(block.transform.as_ref()) {
                Some((name_key, args_key)) => ToolBody::JsonWrapped {
                    name_key: name_key.into(),
                    args_key: args_key.into(),
                },
                None => ToolBody::JsonObject,
            },
            Body::Tags {
                regex,
                xtml_attrs,
                json_tag,
                ..
            } => ToolBody::Tags {
                pattern: regex.as_str().into(),
                xtml_attrs: *xtml_attrs,
                json_tag: json_tag.clone(),
            },
            Body::Text => ToolBody::Text,
        };
        Some(ToolGrammar {
            outer: block.outer.clone(),
            open: block.open.triggers().into_iter().map(Into::into).collect(),
            close: block
                .close
                .consuming()
                .into_iter()
                .map(Into::into)
                .collect(),
            call_prefix: block.call_prefix.clone(),
            body,
        })
    }
    /// Copies `thinking_off`, its budget and `in_text` from a matching built-in.
    pub(crate) fn inherit_builtin(
        &mut self,
        chat: &Template,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let Some((_, builtin)) = pick(chat)? else {
            return Ok(());
        };
        if builtin.markers() != self.markers() || open(&builtin.content) != open(&self.content) {
            return Ok(());
        }
        if self.thinking_off.is_none() {
            self.thinking_off = builtin.thinking_off;
            self.thinking_off_budget = builtin.thinking_off_budget;
        }
        if same(&self.content, &builtin.content)
            && same(&self.tool_calls, &builtin.tool_calls)
            && self.hosts_fit()
            && let (Some(own), Some(theirs)) = (&mut self.tool_calls, builtin.tool_calls)
            && own.in_text.is_none()
            && own.transform == theirs.transform
        {
            own.in_text = theirs.in_text;
        }
        Ok(())
    }
    /// Prefix text that opens a tool call, optionally naming `name`.
    pub fn call_prefix(&self, name: Option<&str>) -> Option<String> {
        self.call_prefix_for(name, false, false)
    }
    /// Call prefix including any framed-content transition for the prompt state.
    pub fn call_prefix_for(
        &self,
        name: Option<&str>,
        in_thinking: bool,
        in_content: bool,
    ) -> Option<String> {
        if self.atem {
            return super::reply::atem::prefix(name?);
        }
        let block = self.tool_calls.as_ref()?;
        let base = self.base_call_prefix(block, name)?;
        if block.outer.is_some()
            && let Some(BlockSpec {
                open: Opener::Literal(opens),
                close,
                ..
            }) = &self.content
            && opens.len() == 1
            && let Some(cc) = close.consuming().into_iter().next()
        {
            if in_content {
                return Some(format!("{cc}{base}"));
            }
            if in_thinking {
                return Some(format!("{}{cc}{base}", opens[0]));
            }
        }
        Some(base)
    }
    fn base_call_prefix(&self, block: &BlockSpec, name: Option<&str>) -> Option<String> {
        let outer = block.outer.as_ref().map_or("", |[o, _]| o.as_str());
        let Some(name) = name else {
            let trigger = block.open.triggers().into_iter().next()?;
            return Some(format!("{outer}{trigger}"));
        };
        if let Some(tmpl) = &block.call_prefix {
            let shown = if block.xtml_attrs() {
                escape_attr(name)
            } else {
                name.to_string()
            };
            return Some(format!("{outer}{}", tmpl.replace("{name}", &shown)));
        }
        let json_wrap = |open: &str, sp: &str| {
            let (nk, ak) = json_wrapper_keys(block.transform.as_ref())?;
            let (nk, ak, q) = (
                serde_json::to_string(nk).ok()?,
                serde_json::to_string(ak).ok()?,
                serde_json::to_string(name).ok()?,
            );
            Some(format!("{outer}{open}{{{nk}:{sp}{q},{sp}{ak}:{sp}"))
        };
        match &block.open {
            Opener::Pattern {
                opt_prefix,
                prefix,
                regex,
                ..
            } if !prefix.is_empty() => {
                if matches!(block.body, Body::Json(_))
                    && json_wrapper_keys(block.transform.as_ref()).is_some()
                {
                    let open = opt_prefix
                        .as_deref()
                        .map(|opt| format!("{opt}{name}{prefix}"))
                        .filter(|c| matches!(block.open.strip(c), Some((_, r)) if r.is_empty()))
                        .or_else(|| {
                            matches!(block.open.strip(prefix), Some((_, r)) if r.is_empty())
                                .then(|| prefix.clone())
                        });
                    if let Some(open) = open {
                        return json_wrap(&open, "");
                    }
                }
                let cand = if prefix.ends_with("<function=") {
                    format!("{prefix}{name}>")
                } else if regex.as_str().contains("<function=(?P<name>") {
                    format!("{prefix}\n<function={name}>\n")
                } else {
                    format!("{prefix}{name}")
                };
                let (caps, rest) = block.open.strip(&cand)?;
                if caps.get("name").map(String::as_str) != Some(name) || !rest.trim().is_empty() {
                    return None;
                }
                Some(format!("{outer}{cand}"))
            }
            Opener::Literal(opens) if matches!(block.body, Body::Json(_)) => {
                json_wrap(opens.first()?, " ")
            }
            _ => None,
        }
    }
    /// Validates and parses a forced-tool reply with bounded JSON depth.
    pub fn parse_forced(
        &self,
        forced_prefix: &str,
        text: &str,
        in_thinking: bool,
        in_content: bool,
        stopped: bool,
    ) -> Option<ParsedResponse> {
        if !forced_prefix.is_empty() && text.strip_prefix(forced_prefix).is_none_or(str::is_empty) {
            return None;
        }
        let mut stream = self.stream_with(true, in_thinking, in_content);
        stream.bad_call = Some(CallCheck::default());
        let mut events = Vec::new();
        stream.push(text, &mut events);
        stream.finish_with(stopped, &mut events);
        if stopped && stream.unclosed_initial_thinking() {
            return self.parse_forced(forced_prefix, text, false, in_content, false);
        }
        (stream.bad_call.is_none_or(|c| !c.bad) && valid_call_events(&events))
            .then(|| super::collect_events(events))
    }
    /// Checks whether a forced-tool reply has valid tool-call blocks.
    pub fn valid_forced_reply(
        &self,
        forced_prefix: &str,
        text: &str,
        in_thinking: bool,
        in_content: bool,
        stopped: bool,
    ) -> bool {
        self.parse_forced(forced_prefix, text, in_thinking, in_content, stopped)
            .is_some()
    }
    /// Validates one tool-call block starting `text`, returning its strict calls.
    pub(super) fn valid_call_block(
        &self,
        text: &str,
        matched: Option<&MatchedOpen>,
        force_buffered: bool,
    ) -> Option<Vec<ToolCall>> {
        let block = self.tool_calls.as_ref()?;
        let bounded_ctx = |limit: usize, end: usize, close_len: Option<usize>, is_tags: bool| {
            let eff = &text[..limit];
            let ctx = match close_len {
                Some(clen) if !is_tags => &eff[..end + clen],
                Some(_) => eff,
                None => &eff[..end],
            };
            let (c, a, len) = strip_bounded(block, matched, ctx, end)?;
            let ol = ctx.len() - a.len();
            Some((c, ol, a, &a[..len], close_len.is_some(), None))
        };
        let is_tags = matches!(&block.body, Body::Tags { .. });
        let (captures, open_len, after_open, mut body, has_close, json_header) = if let Some((
            captures,
            after_open,
        )) =
            strip_open(matched, block, text)
        {
            let open_len = text.len() - after_open.len();
            let (body, close_len, limit) =
                find_call_body_in(block, &self.stops, text, open_len, after_open);
            let (eff, end) = (&text[..limit], open_len + body.len());
            let mut state = ToolState::with_open(matched.cloned());
            let probe_src = if close_len.is_some() || state.header_before(block, eff, end) {
                eff
            } else {
                &eff[..end]
            };
            let mut probe_out = Vec::new();
            if !force_buffered {
                let mut probe = probe_src.to_string();
                state.step(
                    block,
                    &self.arg_types,
                    &mut probe,
                    &mut probe_out,
                    true,
                    true,
                );
            }
            if state.started() {
                let json_header = state
                    .is_json_args()
                    .then(|| match probe_out.pop() {
                        Some(ResponseEvent::ToolCallStart { id, kind, name }) => {
                            Some((id, kind, name))
                        }
                        _ => None,
                    })
                    .flatten();
                let m_exact = matched.filter(|m| m.end == end);
                let (c, a) =
                    if probe_src.len() == text.len() && (matched.is_none() || m_exact.is_some()) {
                        (captures, after_open)
                    } else {
                        strip_open(m_exact, block, probe_src)?
                    };
                let ol = probe_src.len() - a.len();
                let tail = &a[..end.checked_sub(ol)?];
                (c, ol, a, tail, close_len.is_some(), json_header)
            } else {
                let json_fb = matches!(
                    &block.body,
                    Body::Tags { json_tag: Some([o, _]), .. } if eff[open_len..].trim_start().starts_with(o.as_str())
                );
                bounded_ctx(limit, end, close_len, is_tags && !json_fb)?
            }
        } else {
            let from = block.open.min_close_offset(text);
            let (body, close_len, limit) =
                find_call_body_in(block, &self.stops, text, from, &text[from..]);
            let end = from + body.len();
            if end == text.len() {
                return None;
            }
            bounded_ctx(limit, end, close_len, is_tags)?
        };
        if json_header.is_some()
            && !has_close
            && !block.close.is_empty()
            && let Some(end) = ObjScan::value_end(body)
        {
            let tail = body[end..].trim_start();
            if block.close.is_literal_prefix(tail) {
                body = &body[..end];
            }
        }
        let strict = || {
            let mut calls =
                parse_tool_strict(block, captures, after_open, body.len(), &self.arg_types)
                    .filter(|calls| !calls.is_empty())?;
            if let Some((id, kind, name)) = json_header {
                if calls.len() != 1 || calls[0].function.name != name {
                    return None;
                }
                calls[0].id = id;
                calls[0].kind = kind;
            }
            Some(calls)
        };
        match &block.body {
            Body::Json(args) => {
                let prefixes = json_wrapper_prefixes(block.transform.as_ref());
                (prefixes.is_empty() || unique_wrapper_keys(body.trim(), args, &prefixes))
                    .then(strict)?
            }
            Body::Tags {
                xtml_attrs,
                json_tag,
                ..
            } => {
                let prefixes = json_wrapper_prefixes(block.transform.as_ref());
                if let Some([open, close]) = json_tag
                    && body.trim_start().starts_with(open.as_str())
                {
                    let args = ContentArgs::default();
                    let uniq = prefixes.is_empty()
                        || json_tag_inner(
                            after_open,
                            body.len(),
                            open,
                            close,
                            *xtml_attrs,
                            &block.close,
                            true,
                        )
                        .is_some_and(|s| unique_wrapper_keys(s.trim(), &args, &prefixes));
                    return uniq.then(strict)?;
                }
                let end_fn = text[..open_len].contains("<function=");
                valid_tag_body(after_open, body.len(), block, has_close, end_fn, &prefixes)?;
                strict()
            }
            Body::Text => strict(),
        }
    }
}
pub(super) fn find_call_body_in<'a>(
    block: &BlockSpec,
    stops: &Closers,
    text: &'a str,
    from: usize,
    after: &'a str,
) -> (&'a str, Option<usize>, usize) {
    let json_tag_off = match &block.body {
        Body::Tags {
            json_tag: Some([o, _]),
            ..
        } => {
            let t = after.trim_start();
            t.starts_with(o.as_str())
                .then(|| after.len() - t.len() + o.len())
        }
        _ => None,
    };
    let find_end = |closers: &Closers, full: &str, tail: &str| match json_tag_off {
        Some(off) if off <= tail.len() => ObjScan::default()
            .find_closer_from(closers, full, from + off, true)
            .map(|(at, len)| (at - from, len)),
        Some(_) => None,
        None => find_tags_close(block, closers, full, from, true).map(|(at, len)| (at - from, len)),
    };
    let stop_at = find_end(stops, text, after).map(|(at, _)| at);
    let close_at =
        find_end(&block.close, text, after).filter(|&(at, _)| stop_at.is_none_or(|s| at < s));
    match (close_at, stop_at) {
        (Some((at, len)), _) => (&after[..at], Some(len), text.len()),
        (None, Some(s)) => {
            let limit = from + s;
            match find_end(&block.close, &text[..limit], &after[..s]) {
                Some((at, len)) => (&after[..at], Some(len), limit),
                None => (&after[..s], None, limit),
            }
        }
        (None, None) => (after, None, text.len()),
    }
}
pub(super) fn skip_json_str(buf: &str, from: usize, mut esc: bool) -> Option<usize> {
    for (i, &b) in buf.as_bytes().iter().enumerate().skip(from) {
        if esc || b == b'\\' {
            esc = !esc;
        } else if b == b'"' {
            return Some(i + 1);
        }
    }
    None
}
pub(super) fn reachable_stops(sp: &BlockSpec, st: &Closers, buf: &str, fs: usize) -> Vec<usize> {
    let mut out = vec![fs];
    let mut push = |h: Option<(usize, usize)>, b: usize| {
        if let Some((s, _)) = h.filter(|&(s, _)| !out.contains(&(b + s))) {
            out.push(b + s);
        }
    };
    let (dc, has_q) = (find_delim_closer, buf[..fs].contains('"'));
    let qs = [false, true]
        .into_iter()
        .filter(|&e| has_q && (!e || buf[..fs].ends_with('\\')));
    let q_ends: Vec<_> = qs.filter_map(|e| skip_json_str(buf, fs, e)).collect();
    match &sp.body {
        Body::Json(args) if !args.string_delims.is_empty() || args.unquoted_keys => {
            let (ds, uq) = (&args.string_delims, args.unquoted_keys);
            let mut go = |p| push(dc(buf, (p, &[], false), ds, uq, st, true), 0);
            q_ends.into_iter().for_each(&mut go);
            let at = |a, n: &str| buf.is_char_boundary(a) && buf[a..].starts_with(n);
            for [o, c] in ds.iter().filter(|[o, c]| !o.is_empty() && !c.is_empty()) {
                let (o, c) = (o.as_str(), c.as_str());
                let find_c = |e| buf[e..].find(c).map(|r| e + r + c.len());
                if buf[..fs].contains(o) {
                    let r = fs.saturating_sub(c.len() - 1)..fs;
                    r.filter(|&a| at(a, c) && buf[..a].contains(o))
                        .for_each(|a| go(a + c.len()));
                    let _ = find_c(fs).map(&mut go);
                }
                let r = fs.saturating_sub(o.len() - 1)..fs;
                r.filter(|&a| at(a, o))
                    .filter_map(|a| find_c(a + o.len()))
                    .for_each(&mut go);
            }
        }
        Body::Tags {
            delims: dl,
            xtml_attrs: xa,
            json_tag: jt,
            ..
        } => {
            let (ob, fc) = (ObjScan::default(), |p| {
                find_tags_close(sp, st, buf, p, true)
            });
            for &p in q_ends.iter().filter(|_| jt.is_some()) {
                push(ob.find_closer_from(st, buf, p, true), 0);
                push(dc(buf, (p, &[], false), &[], false, st, true), 0);
                push(st.find_from_for(buf, p, true), 0);
            }
            if let Some(q) = (*xa && has_q).then(|| buf[fs..].find('"')).flatten() {
                let (a, mut at) = (fs + q + 1, AttrScan::default());
                push(find_attr_closer(&mut at, st, &buf[a..], true), a);
                push(fc(a), 0);
                push(st.find_from_for(buf, a, true), 0);
            }
            let d = dl.as_ref().filter(|d| d.type_forbid.is_some());
            if let Some(d) = d.filter(|d| buf[..fs].contains(d.key_open.as_str())) {
                let vc = Closers::lit(d.val_close.clone(), false, false);
                for &p in &q_ends {
                    let vh0 = ob
                        .find_closers(&d.val_close, &buf[p..], true)
                        .map(|(a, l)| (p + a, l));
                    let a = (ob.find_closer_from(st, buf, p, true), vh0);
                    for (ch, vh) in [
                        a,
                        (
                            dc(buf, (p, &[], false), &[], false, st, true),
                            dc(buf, (p, &[], false), &[], false, &vc, true),
                        ),
                    ] {
                        let h = ch.filter(|&(ca, _)| vh.is_none_or(|(va, _)| ca <= va));
                        let h = h.map(|(ca, _)| (ca, 0));
                        push(h.or_else(|| vh.and_then(|(va, vl)| fc(va + vl))), 0);
                    }
                }
            }
        }
        _ => {}
    }
    out
}
fn earliest_unresolved(text: &str, pos: usize, pairs: &[(&str, &str)]) -> Option<(usize, usize)> {
    let f = |(j, &(o, _)): (usize, &(&str, &str))| {
        let s = pos.max(text.len().saturating_sub(o.len() - 1));
        (s..text.len())
            .find(|&p| text.is_char_boundary(p) && o.starts_with(&text[p..]))
            .map(|p| (p, j))
    };
    pairs
        .iter()
        .enumerate()
        .filter(|(_, (o, _))| o.len() > 1)
        .filter_map(f)
        .min()
}
pub(super) fn find_delim_closer(
    text: &str,
    (from, st, mut ek): (usize, &[bool], bool),
    delims: &[[String; 2]],
    unquoted_keys: bool,
    closers: &Closers,
    eof: bool,
) -> Option<(usize, usize)> {
    let mut hit = closers.find_from_for(text, from, eof)?;
    let pairs: Vec<_> = delims
        .iter()
        .filter(|[o, c]| !o.is_empty() && !c.is_empty())
        .map(|[o, c]| (o.as_str(), c.as_str()))
        .collect();
    let (mut next_d, mut next_q, bs) = (
        vec![None::<Option<usize>>; pairs.len()],
        None,
        text.as_bytes(),
    );
    let (mut pos, mut stack) = (from, st.to_vec());
    let unres = |p| {
        (!eof)
            .then(|| earliest_unresolved(text, p, &pairs))
            .flatten()
    };
    let step_st = |b: u8, st: &mut Vec<bool>| match b {
        b'{' => (st.push(true), true).1,
        b'[' => (st.push(false), false).1,
        b'}' | b']' => (st.pop(), false).1,
        b',' => st.last().copied().unwrap_or(false),
        _ => false,
    };
    let find_c = |slot: &mut Option<Option<usize>>, p, n: &str| match *slot {
        Some(Some(at)) if at >= p => Some(at),
        Some(None) => None,
        _ => *slot.insert(text[p..].find(n).map(|r| p + r)),
    };
    while pos <= text.len() {
        if ek {
            pos = text.len() - text[pos..].trim_start().len();
            if pos >= hit.0 {
                return Some(hit);
            }
            let b = bs[pos];
            if let Some((i, &(o, c))) = pairs
                .iter()
                .enumerate()
                .find(|(_, (o, _))| text[pos..].starts_with(o))
            {
                (!unres(pos).is_some_and(|u| u < (pos, i))).then_some(())?;
                (ek, pos) = (
                    false,
                    pos + o.len() + text[pos + o.len()..].find(c)? + c.len(),
                );
            } else if unres(pos).is_some_and(|(p, _)| p == pos) {
                return None;
            } else if b == b'"' {
                (ek, pos) = (false, skip_json_str(text, pos + 1, false)?);
            } else if b"{}[],:".contains(&b) {
                (ek, pos) = (step_st(b, &mut stack), pos + 1);
            } else if let Some(r) = bs[pos..].iter().position(|b| b":{}[],".contains(b)) {
                let d = pos + r;
                if d >= hit.0 && bs[d] != b':' {
                    return Some(hit);
                }
                (ek, pos) = (false, d + usize::from(bs[d] == b':'));
            } else {
                return eof.then_some(hit);
            }
        } else {
            let best_d = pairs.iter().enumerate().filter_map(|(j, &(o, c))| {
                find_c(&mut next_d[j], pos, o)
                    .filter(|&a| a < hit.0)
                    .map(|a| (a, j, Some((o.len(), c))))
            });
            let best_q = find_c(&mut next_q, pos, "\"")
                .filter(|&a| a < hit.0)
                .map(|a| (a, pairs.len(), None));
            let best = best_d.chain(best_q).min_by_key(|&(a, j, _)| (a, j));
            let lim = best.map_or(hit.0, |(a, _, _)| a);
            if unquoted_keys && let Some(r) = bs[pos..lim].iter().position(|b| b"{}[],".contains(b))
            {
                (!unres(pos).is_some_and(|(p, _)| p <= pos + r)).then_some(())?;
                (ek, pos) = (step_st(bs[pos + r], &mut stack), pos + r + 1);
                continue;
            }
            let Some((s_at, s_prio, custom)) = best else {
                return (!unres(pos).is_some_and(|(p, _)| p < hit.0)).then_some(hit);
            };
            (!unres(pos).is_some_and(|u| u < (s_at, s_prio))).then_some(())?;
            pos = match custom {
                Some((ol, cl)) => s_at + ol + text[s_at + ol..].find(cl)? + cl.len(),
                None => skip_json_str(text, s_at + 1, false)?,
            };
        }
        if pos > hit.0 {
            hit = closers.find_from_for(text, pos, eof)?;
        }
    }
    None
}
#[derive(Default)]
pub(super) struct CallCheck {
    pub(super) bad: bool,
    start: usize,
    want: Option<Vec<ToolCall>>,
}
impl CallCheck {
    pub(super) fn enter(&mut self, p: &ResponseParser, t: &str, m: Option<&MatchedOpen>, n: usize) {
        (self.start, self.want) = (n, p.valid_call_block(t, m, false));
        self.bad |= self.want.is_none();
    }
    pub(super) fn exit(&mut self, out: &[ResponseEvent]) {
        self.bad |= !self
            .want
            .take()
            .is_some_and(|w| calls_match(&out[self.start..], &w));
    }
    pub(super) fn check_calls(&mut self, p: &ResponseParser, t: &str, calls: &[ToolCall]) {
        self.bad |= !p
            .valid_call_block(t, None, true)
            .is_some_and(|w| w == calls);
    }
}
fn calls_match(events: &[ResponseEvent], want: &[ToolCall]) -> bool {
    let (mut got, mut cur) = (Vec::new(), None::<(Option<String>, String, String, String)>);
    for ev in events {
        match ev {
            ResponseEvent::ToolCall(tc) if cur.is_none() => got.push(tc.clone()),
            ResponseEvent::ToolCallStart { id, kind, name } if cur.is_none() => {
                cur = Some((id.clone(), kind.clone(), name.clone(), String::new()));
            }
            ResponseEvent::ToolCallArgs(chunk) => match &mut cur {
                Some(c) => c.3.push_str(chunk),
                None => return false,
            },
            ResponseEvent::ToolCallEnd => {
                let Some((id, kind, name, args)) = cur.take() else {
                    return false;
                };
                let Ok(arguments) = serde_json::from_str::<Value>(&args) else {
                    return false;
                };
                if !arguments.is_object() {
                    return false;
                }
                got.push(ToolCall {
                    id,
                    kind,
                    function: FunctionCall { name, arguments },
                });
            }
            _ => return false,
        }
    }
    cur.is_none() && !got.is_empty() && got == want
}
fn valid_call_events(events: &[ResponseEvent]) -> bool {
    let (mut count, mut open) = (0usize, None::<String>);
    for ev in events {
        match ev {
            ResponseEvent::ToolCall(tc) if tc.function.arguments.is_object() => count += 1,
            ResponseEvent::ToolCall(_) => return false,
            ResponseEvent::ToolCallStart { .. } if open.is_none() => open = Some(String::new()),
            ResponseEvent::ToolCallStart { .. } => return false,
            ResponseEvent::ToolCallArgs(frag) => {
                let _ = open.as_mut().map(|r| r.push_str(frag));
            }
            ResponseEvent::ToolCallEnd => {
                let Some(raw) = open.take() else { return false };
                let ok = raw.trim_matches([' ', '\t', '\n', '\r']).is_empty()
                    || serde_json::from_str::<Value>(&raw).is_ok_and(|v| v.is_object());
                if !ok {
                    return false;
                }
                count += 1;
            }
            _ => {}
        }
    }
    open.is_none() && count > 0
}
fn valid_tag_body(
    full: &str,
    body_len: usize,
    block: &BlockSpec,
    has_close: bool,
    allow_end_fn: bool,
    prefixes: &BTreeSet<Vec<String>>,
) -> Option<usize> {
    let Body::Tags {
        regex,
        delims,
        xtml_attrs,
        ..
    } = &block.body
    else {
        return None;
    };
    let body = &full[..body_len];
    let (mut pos, mut count) = (0, 0);
    let mut seen = BTreeSet::new();
    while pos < body_len {
        let from_full = if full.len() > body_len {
            next_tag(regex, full, pos, body_len)?
        } else {
            None
        };
        let from_body = next_tag(regex, body, pos, body_len)?;
        let Some((start, mut end, raw_key, kind, val_start, mut raw)) =
            (match (from_full, from_body) {
                (Some(f), Some(b)) if b.0 < f.0 => Some(b),
                (Some(f), _) => Some(f),
                (None, b) => b,
            })
        else {
            break;
        };
        if !body[pos..start].trim().is_empty() {
            return None;
        }
        let tag_type = TagType::parse(kind);
        if tag_type.is_structured()
            && let Some(d) = delims
        {
            let (at, len) =
                ObjScan::default().find_closers(&d.val_close, &body[val_start..], true)?;
            raw = &body[val_start..val_start + at];
            if d.trim_trail_nl {
                raw = raw.strip_suffix('\n').unwrap_or(raw);
            }
            end = val_start + at + len;
        }
        if !prefixes.is_empty() {
            let key = if *xtml_attrs {
                unescape_attr(raw_key)
            } else {
                Cow::Borrowed(raw_key)
            };
            if prefixes.contains(&[][..]) && !seen.insert(key.to_string()) {
                return None;
            }
            let sub: BTreeSet<Vec<String>> = prefixes
                .iter()
                .filter(|p| p.first().map(String::as_str) == Some(key.as_ref()))
                .map(|p| p[1..].to_vec())
                .collect();
            if !sub.is_empty() && !matches!(tag_type, TagType::String) {
                let trimmed = raw.trim();
                if serde_json::from_str::<Value>(trimmed)
                    .is_ok_and(|v| v.is_object() || v.is_array())
                    && !unique_wrapper_keys(trimmed, &ContentArgs::default(), &sub)
                {
                    return None;
                }
            }
        }
        count += 1;
        let step = body[pos..].chars().next().map_or(1, char::len_utf8);
        pos = end.min(body_len).max(pos + step);
    }
    let tail = body[pos..].trim();
    if count == 0 {
        return (has_close && (tail.is_empty() || (allow_end_fn && tail == "</function>")))
            .then_some(0);
    }
    let tail = if allow_end_fn {
        tail.strip_prefix("</function>").map_or(tail, str::trim)
    } else {
        tail
    };
    (tail.is_empty() || (!has_close && block.close.is_literal_prefix(tail))).then_some(count)
}
