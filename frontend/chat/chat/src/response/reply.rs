//! The incremental parser for one assistant reply.
pub(super) mod atem;
use super::ResponseEvent;
use super::ResponseParser;
use super::call::{MatchedOpen, parse_tool_in};
use super::closer::{close_from, tail_hold};
use super::eof_scan::find_tool_start;
use super::formats::CallCheck;
use super::opener::{head_hold, head_start, hit_ready, object_start, pending_hits};
use super::spec::{BlockSpec, Body, Opener};
use super::tool_stream::{StepOutcome, ToolState};
/// Where a reply stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Text,
    Thinking,
    /// Inside a framed content block.
    Content,
    ToolCall,
    /// Inside an `outer` run of calls.
    Calls,
    Closed,
}
/// A marker the stream found, or a block end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Hit {
    Thinking,
    Content,
    ToolCall,
    Calls,
    Close,
    Stop,
    End,
}
/// Picks the next mode after each hit.
pub(super) trait Turns: Send {
    fn next(&mut self, mode: Mode, hit: Hit) -> Mode;
}
/// Thinking, calls and `outer` runs as the template declares.
#[derive(Default)]
pub(super) struct Blocks {
    /// A call ends back inside an `outer` run.
    calls: bool,
}
impl Turns for Blocks {
    fn next(&mut self, mode: Mode, hit: Hit) -> Mode {
        match (mode, hit) {
            (Mode::Closed, _) | (_, Hit::Close | Hit::Stop) => Mode::Closed,
            (Mode::Text, Hit::Thinking) => Mode::Thinking,
            (Mode::Text, Hit::Content) => Mode::Content,
            (Mode::Text | Mode::Calls, Hit::ToolCall) => Mode::ToolCall,
            (Mode::Text, Hit::Calls) => {
                self.calls = true;
                Mode::Calls
            }
            (Mode::ToolCall, Hit::End) if self.calls => Mode::Calls,
            _ => {
                self.calls = false;
                Mode::Text
            }
        }
    }
}
#[derive(Clone, Copy)]
struct TokenSpan {
    token: usize,
    start: usize,
    end: usize,
    counted: bool,
}
/// Incremental state machine for one assistant reply.
pub struct ResponseStream<'a> {
    parser: &'a ResponseParser,
    parse_tools: bool,
    mode: Mode,
    atem: atem::Frame,
    /// Prompt opened thinking and the closer has not appeared yet.
    initial_thinking: bool,
    /// `buf` starts with an unstripped pattern opener.
    opening: bool,
    /// The open text block may hold a call.
    text_calls: bool,
    /// Picks each next mode.
    turns: Box<dyn Turns>,
    buf: String,
    /// Drops newlines that open the content after a thinking block.
    lead: bool,
    /// Active incremental tool-call state.
    tool: ToolState,
    /// Confirmed reasoning tokens pushed so far.
    reasoning_tokens: usize,
    /// Auto-assigned token counter for `push`.
    next_token: usize,
    /// Most recent token id pushed via `push_for`.
    last_token: usize,
    /// Whether `last_token` was already counted as reasoning.
    last_counted: bool,
    /// Buffered token byte ranges in `buf`.
    spans: Vec<TokenSpan>,
    /// Flags any malformed or unemitted tool-call block during single-shot checks.
    pub(super) bad_call: Option<CallCheck>,
}
impl<'a> ResponseStream<'a> {
    /// Number of pushed chunks that contributed to thinking blocks.
    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }
    /// Whether prompt-opened thinking stayed open until stream end.
    pub fn unclosed_initial_thinking(&self) -> bool {
        self.initial_thinking
    }
    /// Feeds raw decoded text and appends completed events.
    pub fn push(&mut self, piece: &str, out: &mut Vec<ResponseEvent>) {
        self.next_token += 1;
        self.push_for(self.next_token, piece, out);
    }
    /// Feeds decoded text tagged with its monotonic `token` id.
    pub fn push_for(&mut self, token: usize, piece: &str, out: &mut Vec<ResponseEvent>) {
        if self.mode == Mode::Closed {
            return;
        }
        let start = self.buf.len();
        self.buf.push_str(piece);
        let end = self.buf.len();
        if token == self.last_token
            && let Some(last) = self.spans.last_mut()
            && last.token == token
        {
            last.end = end;
        } else {
            if token != self.last_token {
                (self.last_token, self.last_counted) = (token, false);
            }
            let counted = self.last_counted;
            self.spans.push(TokenSpan {
                token,
                start,
                end,
                counted,
            });
        }
        if !piece.is_empty() {
            self.drain(out, false);
        }
    }
    /// Flushes remaining buffered text when generation ends.
    pub fn finish(&mut self, out: &mut Vec<ResponseEvent>) {
        if self.mode != Mode::Closed {
            self.drain(out, true);
        }
        if self.mode == Mode::Closed || self.bad_call.as_ref().is_some_and(|c| c.bad) {
            self.buf.clear();
            self.spans.clear();
            return;
        }
        if self.mode == Mode::ToolCall {
            let (args, bounded) = (&self.parser.arg_types, self.bad_call.is_some());
            if let Some(spec) = &self.parser.tool_calls
                && (self.tool.started() || !self.buf.is_empty())
            {
                let rest = std::mem::take(&mut self.buf);
                self.tool.finish(spec, args, &rest, out, bounded);
            }
            self.spans.clear();
            self.exit_tool(out);
            return;
        }
        if self.buf.is_empty() {
            if self.mode == Mode::Thinking && !self.opening {
                self.count_all_spans();
            } else {
                self.spans.clear();
            }
            return;
        }
        let mut rest = std::mem::take(&mut self.buf);
        if std::mem::take(&mut self.opening) {
            let reasoning = self.mode == Mode::Thinking;
            match self.opener_len(&rest, reasoning) {
                Some(cut) => {
                    self.shift_spans(cut, reasoning);
                    drop(rest.drain(..cut));
                }
                None => {
                    self.spans.clear();
                    self.mode = self.turns.next(self.mode, Hit::End);
                }
            }
            if rest.is_empty() {
                if self.mode == Mode::Thinking {
                    self.count_all_spans();
                } else {
                    self.spans.clear();
                }
                return;
            }
        }
        match self.mode {
            Mode::Thinking => {
                self.count_all_spans();
                let clean = self.trim_partial(&rest, true);
                if !clean.is_empty() {
                    out.push(ResponseEvent::Reasoning(clean.to_string()));
                }
            }
            Mode::Text | Mode::Content | Mode::ToolCall => {
                self.spans.clear();
                let clean = self.trim_partial(&rest, false);
                if !clean.is_empty() {
                    out.push(ResponseEvent::Content(clean.to_string()));
                }
            }
            Mode::Calls | Mode::Closed => self.spans.clear(),
        }
    }
    fn trim_partial<'s>(&self, text: &'s str, reasoning: bool) -> &'s str {
        if !self
            .parser
            .tool_calls
            .as_ref()
            .is_some_and(BlockSpec::xtml_attrs)
        {
            return text;
        }
        let mut hold = self
            .parser
            .content_close
            .tail_hold(text)
            .max(self.parser.stops.tail_hold(text));
        if let Some(spec) = self.block(reasoning) {
            hold = hold.max(spec.close.tail_hold(text));
        }
        if hold >= 2 && text[text.len() - hold..].starts_with("<|") {
            &text[..text.len() - hold]
        } else {
            text
        }
    }
    fn drain_buf(&mut self, cut: usize, reasoning: bool) {
        if cut == 0 {
            return;
        }
        self.buf.drain(..cut);
        self.shift_spans(cut, reasoning);
    }
    fn shift_spans(&mut self, cut: usize, reasoning: bool) {
        if cut == 0 {
            return;
        }
        let mut kept = 0;
        for i in 0..self.spans.len() {
            let mut span = self.spans[i];
            if reasoning && !span.counted && span.start < cut {
                span.counted = true;
                self.reasoning_tokens += 1;
                if span.token == self.last_token {
                    self.last_counted = true;
                }
            }
            if span.end > cut || (span.start == span.end && span.start == cut) {
                span.start = span.start.saturating_sub(cut);
                span.end -= cut;
                self.spans[kept] = span;
                kept += 1;
            }
        }
        self.spans.truncate(kept);
    }
    fn count_all_spans(&mut self) {
        for span in &self.spans {
            if !span.counted {
                self.reasoning_tokens += 1;
                if span.token == self.last_token {
                    self.last_counted = true;
                }
            }
        }
        self.spans.clear();
    }
    fn drain(&mut self, out: &mut Vec<ResponseEvent>, eof: bool) {
        if self.parser.atem {
            return self.drain_atem(out, eof);
        }
        while !self.bad_call.as_ref().is_some_and(|c| c.bad) {
            let moved = match self.mode {
                Mode::Text => self.step_text(out, eof),
                Mode::Thinking => self.step_text_block(true, out, eof),
                Mode::Content => self.step_text_block(false, out, eof),
                Mode::ToolCall => self.step_tool(out, eof),
                Mode::Calls => self.step_calls(out.len(), eof),
                Mode::Closed => false,
            };
            if !moved {
                break;
            }
        }
    }
    fn step_text(&mut self, out: &mut Vec<ResponseEvent>, eof: bool) -> bool {
        if self.lead {
            let kept = self.buf.trim_start_matches('\n').len();
            self.drain_buf(self.buf.len() - kept, false);
            if self.buf.is_empty() {
                return false;
            }
            self.lead = false;
        }
        let (mut other_hold, mut stop_hold) = (0, 0);
        if !eof {
            other_hold = self.parser.content_close.tail_hold(&self.buf);
            stop_hold = self.parser.stops.tail_hold(&self.buf);
            if let Some(t) = &self.parser.thinking {
                other_hold = other_hold.max(t.open.hold(&self.buf));
            }
            if let Some(c) = &self.parser.content {
                other_hold = other_hold
                    .max(c.open.hold(&self.buf))
                    .max(c.close.consuming_tail_hold(&self.buf));
            }
            if self.parse_tools
                && let Some(t) = &self.parser.tool_calls
            {
                other_hold = other_hold.max(t.open.hold(&self.buf));
                if let Some([o, _]) = &t.outer {
                    other_hold = other_hold.max(tail_hold(&self.buf, &[o.as_str()]));
                }
            }
        }
        let other_safe = self.buf.len() - other_hold;
        let pending = if eof {
            [(Hit::Stop, None); 7]
        } else {
            pending_hits(self.parser, self.parse_tools, &self.buf)
        };
        let found = self.find_hit(eof);
        let ready = hit_ready(
            found.as_ref().map(|&(at, skip, hit, _)| (at, skip, hit)),
            &pending,
            other_safe,
            eof,
        );
        if ready && let Some((at, skip, hit, matched)) = found {
            if at > 0 {
                out.push(ResponseEvent::Content(self.buf[..at].to_string()));
                self.drain_buf(at, false);
            }
            let is_pat = matches!(hit, Hit::Thinking | Hit::Content)
                && self
                    .block(hit == Hit::Thinking)
                    .is_some_and(|s| matches!(s.open, Opener::Pattern { .. }));
            if skip > 0 && is_pat {
                self.drain_buf(skip, hit == Hit::Thinking);
                self.lead = hit == Hit::Thinking;
                return true;
            }
            if hit == Hit::Content {
                self.text_calls = self.hosts(&self.buf[..skip]);
            }
            self.drain_buf(skip, hit == Hit::Thinking);
            match hit {
                Hit::Thinking | Hit::Content => self.opening = is_pat,
                Hit::Close | Hit::Stop => {
                    self.buf.clear();
                    self.spans.clear();
                }
                _ => {}
            }
            self.mode = self.turns.next(self.mode, hit);
            if self.mode == Mode::ToolCall {
                self.enter_tool(out.len(), matched);
            }
            return self.mode != Mode::Closed;
        }
        if eof {
            return false;
        }
        let mut keep = other_hold.max(stop_hold);
        if let Some((at, _, _, _)) = found {
            keep = keep.max(self.buf.len() - at);
        }
        for p in pending.iter().filter_map(|&(_, p)| p) {
            keep = keep.max(self.buf.len().saturating_sub(p));
        }
        let emit = self.buf.len() - keep;
        if emit > 0 {
            out.push(ResponseEvent::Content(self.buf[..emit].to_string()));
            self.drain_buf(emit, false);
        }
        false
    }
    fn block(&self, reasoning: bool) -> Option<&'a BlockSpec> {
        if reasoning {
            self.parser.thinking.as_ref()
        } else {
            self.parser.content.as_ref()
        }
    }
    fn step_text_block(
        &mut self,
        reasoning: bool,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> bool {
        let Some(spec) = self.block(reasoning) else {
            if reasoning {
                self.initial_thinking = false;
            }
            self.mode = self.turns.next(self.mode, Hit::End);
            return true;
        };
        if self.opening {
            let stop_safe =
                self.buf.len() - usize::from(!eof) * self.parser.stops.tail_hold(&self.buf);
            let raw_stop = self.parser.stops.find_for(&self.buf, eof);
            let stop_ready = raw_stop.filter(|&(s_at, _)| {
                eof || spec
                    .close
                    .pending_start(&self.buf)
                    .is_none_or(|p| p >= s_at)
            });
            let open = match (raw_stop, self.opener_len(&self.buf, reasoning)) {
                (Some((s_at, _)), Some(cut)) if cut > s_at => {
                    self.opener_len(&self.buf[..s_at], reasoning)
                }
                (_, open) => open,
            };
            let close = match (raw_stop, open) {
                (Some((s_at, _)), None) => {
                    let head = &self.buf[..s_at];
                    close_from(&spec.open, &spec.close, head, true)
                        .and_then(|from| spec.close.find_from_for(head, from, true))
                        .filter(|&(at, _)| at < s_at)
                }
                _ => close_from(&spec.open, &spec.close, &self.buf, eof)
                    .and_then(|from| spec.close.find_from_for(&self.buf, from, eof)),
            };
            if let Some((s_at, _)) = stop_ready
                && open.is_none_or(|cut| s_at < cut)
                && close.is_none_or(|(at, len)| s_at < at + len)
            {
                if s_at > 0 {
                    out.push(ResponseEvent::Content(self.buf[..s_at].to_string()));
                }
                self.buf.clear();
                self.spans.clear();
                self.opening = false;
                self.mode = Mode::Closed;
                return false;
            }
            match (open, close) {
                // Text after the match shows that the opener is complete.
                (Some(cut), _)
                    if raw_stop.is_none_or(|(s_at, _)| cut <= s_at)
                        && ((cut < self.buf.len() && cut <= stop_safe) || eof) =>
                {
                    self.text_calls = !reasoning && self.hosts(&self.buf[..cut]);
                    self.drain_buf(cut, reasoning);
                    self.opening = false;
                }
                (None, Some((at, len)))
                    if raw_stop.is_none_or(|(s_at, _)| at + len <= s_at)
                        && (eof || at + len <= stop_safe) =>
                {
                    out.push(ResponseEvent::Content(self.buf[..at + len].to_string()));
                    self.drain_buf(at + len, false);
                    self.opening = false;
                    self.mode = self.turns.next(self.mode, Hit::End);
                    return true;
                }
                _ => return false,
            }
        }
        let event = [ResponseEvent::Content, ResponseEvent::Reasoning][usize::from(reasoning)];
        let close = spec.close.find_for(&self.buf, eof);
        let raw_stop = self.parser.stops.find_for(&self.buf, eof);
        let stop_wins =
            raw_stop.is_some_and(|(s_at, _)| close.is_none_or(|(c_at, _)| s_at <= c_at));
        let stop = raw_stop.filter(|&(s_at, _)| {
            eof || spec
                .close
                .pending_start(&self.buf)
                .is_none_or(|p| p >= s_at)
        });
        let stop_first = stop_wins && stop.is_some();
        let stop_safe = self.buf.len() - usize::from(!eof) * self.parser.stops.tail_hold(&self.buf);
        let safe_close = if stop_wins {
            None
        } else {
            close.filter(|&(c_at, _)| eof || c_at < stop_safe)
        };
        let bound = if stop_first { stop } else { safe_close };
        if !reasoning && let Some(moved) = self.text_call(bound, out, eof) {
            if stop_first && moved {
                self.buf.clear();
                self.spans.clear();
                self.mode = Mode::Closed;
                return false;
            }
            return moved;
        }
        if stop_first && let Some((s_at, _)) = stop {
            if s_at > 0 {
                out.push(event(self.buf[..s_at].to_string()));
                self.drain_buf(s_at, reasoning);
            }
            self.buf.clear();
            self.spans.clear();
            self.mode = Mode::Closed;
            return false;
        }
        if let Some((at, len)) = safe_close {
            if at > 0 {
                out.push(event(self.buf[..at].to_string()));
            }
            self.drain_buf(at + len, reasoning);
            if reasoning {
                self.initial_thinking = false;
            }
            self.mode = self.turns.next(self.mode, Hit::End);
            self.lead = reasoning;
            return true;
        }
        if eof {
            return false;
        }
        let mut keep = spec
            .close
            .tail_hold(&self.buf)
            .max(self.parser.stops.tail_hold(&self.buf));
        if let Some((s_at, _)) = raw_stop {
            keep = keep.max(self.buf.len() - s_at);
        }
        if let Some((c_at, _)) = close {
            keep = keep.max(self.buf.len() - c_at);
        }
        if let Some((calls, _)) = self.in_text().filter(|_| !reasoning && self.text_calls) {
            keep = keep.max(head_hold(calls, &self.buf));
        }
        let emit = self.buf.len() - keep;
        if emit > 0 {
            out.push(event(self.buf[..emit].to_string()));
            self.drain_buf(emit, reasoning);
        }
        false
    }
    /// The tool block and text openers that may hold it.
    fn in_text(&self) -> Option<(&'a BlockSpec, &'a [String])> {
        let calls = self
            .parser
            .tool_calls
            .as_ref()
            .filter(|_| self.parse_tools)?;
        Some((calls, calls.in_text.as_deref()?))
    }
    /// Whether a block opened by `opener` may hold a call.
    fn hosts(&self, opener: &str) -> bool {
        self.in_text()
            .is_some_and(|(_, ends)| ends.iter().any(|end| opener.ends_with(end.as_str())))
    }
    /// A call inside the open text block, before its `close`.
    fn text_call(
        &mut self,
        close: Option<(usize, usize)>,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> Option<bool> {
        let (spec, _) = self.in_text().filter(|_| self.text_calls)?;
        let text = self.parser.content.as_ref()?;
        let trigger = spec.open.triggers().into_iter().next()?;
        // Bytes past `safe` may still start a closer or stop.
        let hold = text
            .close
            .tail_hold(&self.buf)
            .max(self.parser.stops.tail_hold(&self.buf));
        let safe = self.buf.len() - hold;
        let end = close.map_or(self.buf.len(), |(at, _)| at);
        let done = close.is_some() || eof;
        let mut from = 0;
        while let Some(found) = self.buf[from..end].find(trigger) {
            let at = from + found;
            from = at + self.buf[at..].chars().next().map_or(1, char::len_utf8);
            let body = at + trigger.len();
            let start = head_start(spec, &self.buf, at);
            if !done {
                if self.bad_call.is_some() {
                    let lead = self.buf[body..safe.max(body)].trim_start();
                    if !lead.is_empty() && !lead.starts_with('{') {
                        continue;
                    }
                } else {
                    let next = self.buf[from..safe.max(from)].find(trigger);
                    if !object_start(&self.buf[body..next.map_or(safe, |n| from + n).max(body)]) {
                        continue;
                    }
                }
                let cut = start.min(safe);
                if cut > 0 {
                    out.push(ResponseEvent::Content(self.buf[..cut].to_string()));
                    self.drain_buf(cut, false);
                }
                return Some(false);
            }
            let calls = parse_tool_in(
                spec,
                &self.buf[start..],
                end - start,
                &self.parser.arg_types,
                self.bad_call.is_some(),
            );
            let Some(calls) = calls.filter(|c| !c.is_empty()) else {
                if let Some(c) = &mut self.bad_call {
                    c.bad |= self.buf[body..end].trim_start().starts_with('{');
                }
                continue;
            };
            if start > 0 {
                out.push(ResponseEvent::Content(self.buf[..start].to_string()));
            }
            if let Some(c) = &mut self.bad_call {
                c.check_calls(self.parser, &self.buf[start..], &calls);
            }
            out.extend(calls.into_iter().map(ResponseEvent::ToolCall));
            self.drain_buf(close.map_or(self.buf.len(), |(at, len)| at + len), false);
            self.text_calls = false;
            self.mode = self.turns.next(self.mode, Hit::End);
            return Some(true);
        }
        None
    }
    fn enter_tool(&mut self, out_len: usize, matched: Option<MatchedOpen>) {
        if let Some(c) = &mut self.bad_call {
            c.enter(self.parser, &self.buf, matched.as_ref(), out_len);
        }
        self.tool = ToolState::with_open(matched);
    }
    fn exit_tool(&mut self, out: &[ResponseEvent]) {
        if let Some(c) = &mut self.bad_call {
            c.exit(out);
        }
    }
    fn step_tool(&mut self, out: &mut Vec<ResponseEvent>, eof: bool) -> bool {
        let Some(spec) = &self.parser.tool_calls else {
            self.mode = self.turns.next(self.mode, Hit::End);
            return true;
        };
        if !eof && !self.tool.started() && spec.open.is_unstable_right() {
            return false;
        }
        let (args, bounded) = (&self.parser.arg_types, self.bad_call.is_some());
        let (stop_c, close_c, n) = (&self.parser.stops, &spec.close, self.buf.len());
        let (mut close_safe, mut hold) = (n, 0);
        if !eof {
            close_safe -= close_c.tail_hold(&self.buf);
            hold = stop_c.tail_hold(&self.buf);
        }
        let raw_stop = self.tool.find_closer(spec, stop_c, 0, (&self.buf, n), eof);
        let mut raw_close = self.tool.find_closer(spec, close_c, 1, (&self.buf, n), eof);
        if !eof
            && matches!(&spec.body, Body::Json(a) if a.unquoted_keys || !a.string_delims.is_empty())
            && let (Some((s, sl)), Some((c, cl))) = (raw_stop, raw_close)
            && c < s
            && s <= close_safe
        {
            let mut lim = (s + sl).max(c + cl);
            while lim < n && lim - close_c.tail_hold(&self.buf[..lim]) < s {
                lim = self.buf.ceil_char_boundary(lim + 1);
            }
            if lim < n {
                raw_close = self
                    .tool
                    .find_closer(spec, close_c, 1, (&self.buf, lim), false);
            }
        }
        let stop_earlier = |s_at: usize| raw_close.is_none_or(|(c_at, _)| s_at <= c_at);
        if let Some((s_at, _)) = raw_stop
            && (eof || s_at <= close_safe)
            && !self.tool.header_before(spec, &self.buf, s_at)
            && stop_earlier(s_at)
        {
            let rest = self.buf.split_off(s_at);
            let mut head = std::mem::take(&mut self.buf);
            let mut done = false;
            while !head.is_empty() {
                match self.tool.step(spec, args, &mut head, out, true, bounded) {
                    StepOutcome::Continue => continue,
                    StepOutcome::Done => {
                        self.tool = ToolState::default();
                        done = true;
                        break;
                    }
                    StepOutcome::Wait => break,
                }
            }
            if done && !head.is_empty() {
                self.exit_tool(out);
                head.push_str(&rest);
                (self.buf, self.mode) = (head, self.turns.next(self.mode, Hit::End));
                self.spans.clear();
                return true;
            }
            self.spans.clear();
            if !done && (self.tool.started() || !head.is_empty()) {
                self.tool.finish(spec, args, &head, out, bounded);
            }
            self.exit_tool(out);
            self.mode = Mode::Closed;
            return false;
        }
        if !eof
            && let Some((s_at, _)) = raw_stop
            && stop_earlier(s_at)
            && !self.tool.header_before(spec, &self.buf, s_at)
        {
            hold = hold.max(n - s_at);
        }
        if !eof
            && let Some((c_at, c_len)) = raw_close
            && n - hold > c_at
        {
            hold = hold.min(n - (c_at + c_len));
        }
        if !eof
            && self.tool.is_buffer()
            && (raw_close.is_none_or(|(c, l)| c + l > n - hold)
                || raw_stop.is_some_and(|(s, _)| stop_earlier(s)))
        {
            return false;
        }
        let tail = self.buf.split_off(n - hold);
        let before = self.buf.len();
        let outcome = self.tool.step(spec, args, &mut self.buf, out, eof, bounded);
        let drained = before.checked_sub(self.buf.len());
        self.buf.push_str(&tail);
        match drained {
            Some(d) => self.shift_spans(d, false),
            None => self.spans.clear(),
        }
        match outcome {
            StepOutcome::Wait => drained.is_some_and(|d| d > 0) && !tail.is_empty(),
            StepOutcome::Continue => true,
            StepOutcome::Done => {
                self.exit_tool(out);
                self.tool = ToolState::default();
                self.mode = self.turns.next(self.mode, Hit::End);
                true
            }
        }
    }
    fn step_calls(&mut self, out_len: usize, eof: bool) -> bool {
        let Some(spec) = &self.parser.tool_calls else {
            self.mode = self.turns.next(self.mode, Hit::End);
            return true;
        };
        let stop = self.parser.stops.find_for(&self.buf, eof).map(|(at, _)| at);
        let close = spec
            .outer
            .as_ref()
            .and_then(|[_, c]| Some((self.buf.find(c.as_str())?, c.len())));
        let outer_close = spec.outer.as_ref().map(|[_, c]| c.as_str());
        let open = find_tool_start(spec, &self.parser.stops, outer_close, &self.buf, eof);
        let open_at = open.as_ref().map(|&(at, _)| at);
        let (stop_pending, close_pending, open_pending) = if eof {
            (None, None, None)
        } else {
            let cp = spec
                .outer
                .as_ref()
                .filter(|_| close.is_none())
                .and_then(|[_, c]| {
                    let h = tail_hold(&self.buf, &[c.as_str()]);
                    (h > 0).then_some(self.buf.len() - h)
                });
            (
                self.parser.stops.pending_start(&self.buf),
                cp,
                spec.open.pending_start(&self.buf),
            )
        };
        if let Some(s_at) = stop
            && close.is_none_or(|(c_at, _)| s_at <= c_at)
            && open_at.is_none_or(|o_at| s_at <= o_at)
        {
            if open_pending.is_some_and(|p| p < s_at) || close_pending.is_some_and(|p| p < s_at) {
                return false;
            }
            self.buf.clear();
            self.spans.clear();
            self.mode = Mode::Closed;
            return false;
        }
        if let Some((c_at, c_len)) = close
            && open_at.is_none_or(|o_at| c_at <= o_at)
        {
            if stop_pending.is_some_and(|p| p <= c_at) || open_pending.is_some_and(|p| p < c_at) {
                return false;
            }
            self.drain_buf(c_at + c_len, false);
            self.mode = self.turns.next(self.mode, Hit::End);
            return true;
        }
        if let Some((o_at, matched)) = open {
            if stop_pending.is_some_and(|p| p <= o_at)
                || close_pending.is_some_and(|p| p <= o_at)
                || open_pending.is_some_and(|p| p <= o_at)
            {
                return false;
            }
            self.drain_buf(o_at, false);
            self.mode = self.turns.next(self.mode, Hit::ToolCall);
            if self.mode == Mode::ToolCall {
                self.enter_tool(out_len, matched);
            }
            return true;
        }
        false
    }
    /// Byte length of the block opener that starts `text`.
    fn opener_len(&self, text: &str, reasoning: bool) -> Option<usize> {
        let spec = self.block(reasoning)?;
        let (_, rest) = spec.open.strip(text)?;
        Some(text.len() - rest.len())
    }
    fn find_hit(&self, eof: bool) -> Option<(usize, usize, Hit, Option<MatchedOpen>)> {
        let mut best: Option<(usize, usize, Hit, Option<MatchedOpen>)> = None;
        let mut pick = |at: usize, skip: usize, hit: Hit, matched: Option<MatchedOpen>| {
            if best.as_ref().is_none_or(|(b, _, _, _)| at < *b) {
                best = Some((at, skip, hit, matched));
            }
        };
        if let Some((at, len)) = self.parser.stops.find_for(&self.buf, eof) {
            pick(at, len, Hit::Stop, None);
        }
        if let Some(t) = &self.parser.thinking
            && let Some((at, skip)) = t.open.find_for_close(&self.buf, Some(&t.close), eof)
        {
            pick(at, skip, Hit::Thinking, None);
        }
        if let Some(c) = &self.parser.content
            && let Some((at, skip)) = c.open.find_for_close(&self.buf, Some(&c.close), eof)
        {
            pick(at, skip, Hit::Content, None);
        }
        // A framed content closer also ends bare text.
        if let Some(c) = &self.parser.content
            && let Some((at, len)) = c.close.find_consuming_for(&self.buf, eof)
        {
            pick(at, len, Hit::End, None);
        }
        if self.parse_tools
            && let Some(t) = &self.parser.tool_calls
            && let Some((at, matched)) =
                find_tool_start(t, &self.parser.stops, None, &self.buf, eof)
        {
            // Keep opener bytes for matching when the block closes.
            pick(at, 0, Hit::ToolCall, matched);
        }
        if self.parse_tools
            && let Some([open, _]) = self
                .parser
                .tool_calls
                .as_ref()
                .and_then(|t| t.outer.as_ref())
            && let Some(at) = self.buf.find(open.as_str())
        {
            pick(at, open.len(), Hit::Calls, None);
        }
        if let Some((at, len)) = self.parser.content_close.find_for(&self.buf, eof) {
            pick(at, len, Hit::Close, None);
        }
        best
    }
}
impl ResponseParser {
    /// Starts an incremental parser for one assistant reply.
    pub fn stream(&self, parse_tools: bool, in_thinking: bool) -> ResponseStream<'_> {
        self.stream_with(parse_tools, in_thinking, false)
    }
    /// Starts an incremental parser with optional prompt-opened content framing.
    pub fn stream_with(
        &self,
        parse_tools: bool,
        in_thinking: bool,
        in_content: bool,
    ) -> ResponseStream<'_> {
        let initial_thinking = in_thinking && self.thinking.is_some();
        let mode = if initial_thinking {
            Mode::Thinking
        } else if in_content && self.content.is_some() {
            Mode::Content
        } else {
            Mode::Text
        };
        let parse_tools = parse_tools && self.tool_calls.is_some();
        let text_calls = mode == Mode::Content && parse_tools && self.content_calls();
        ResponseStream {
            parser: self,
            parse_tools,
            mode,
            atem: atem::Frame::header(true),
            initial_thinking,
            opening: false,
            text_calls,
            turns: Box::new(Blocks::default()),
            buf: String::new(),
            lead: false,
            tool: ToolState::default(),
            reasoning_tokens: 0,
            next_token: 0,
            last_token: 0,
            last_counted: true,
            spans: Vec::new(),
            bad_call: None,
        }
    }
}
