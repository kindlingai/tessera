//! Streams a tool-call block as call events, chunk by chunk.
use super::ResponseEvent;
use super::call::{
    BufJson, MatchedOpen, close_from_matched, json_wrapper_keys, parse_tool_matched, step_buffer,
    step_buffer_json, strip_open, transform_meta,
};
use super::closer::{
    Closers, JsonStart, cap_tag_emit, check_json_start, find_closers, find_closers_for,
    pick_tag_hit, safe_value_emit, tail_hold,
};
use super::json::{
    HeaderScan, ObjScan, PrefixScan, RelaxedState, finish_relaxed, json_escape_inner, json_str,
    scan_json_header, step_relaxed,
};
use super::pattern::TagDelims;
use super::schema::{ArgType, ArgTypes};
use super::spec::{
    AttrScan, BlockSpec, Body, KeyScan, Opener, TagType, find_attr_closer, find_key_end,
    find_tags_close, scan_typed_key, trim_partial_tag, trim_xtml_tail, unescape_attr,
    unescape_caps,
};
/// Incremental parser state while inside `Mode::ToolCall`.
#[derive(Default)]
pub(super) struct ToolState {
    phase: ToolPhase,
    matched: Option<MatchedOpen>,
}
enum ToolPhase {
    Start([AttrScan; 2]),
    /// Falls back to whole-block parsing on close.
    Buffer,
    /// Buffers a `json_tag` fallback block with incremental quote tracking.
    BufferJson(BufJson),
    /// Streams raw JSON body until the close tag.
    RawJson,
    /// Streams relaxed JSON with custom string delimiters or bare keys.
    RelaxedJson(RelaxedState),
    /// Streams tag-based key/value pairs as a JSON object.
    Tags(TagState),
    /// Streams the `arguments` JSON object from a literal-opened wrapper.
    JsonArgs {
        depth: usize,
        in_str: bool,
        escaped: bool,
        started: bool,
    },
    /// Consumes trailing wrapper bytes up to the block close tag.
    DrainClose,
}
impl Default for ToolPhase {
    fn default() -> Self {
        Self::Start([AttrScan::default(); 2])
    }
}
pub(super) struct TagState {
    tool: String,
    phase: TagPhase,
}
pub(super) struct TagVal {
    first: bool,
    key: String,
    tag_type: TagType,
}
pub(super) enum TagPhase {
    SeekKey {
        first: bool,
    },
    ReadKey {
        first: bool,
        scans: [AttrScan; 3],
        key_scanned: [usize; 2],
    },
    WaitValLead(TagVal),
    DetectVal {
        meta: TagVal,
        held: String,
        scan: ObjScan,
        prefix: PrefixScan,
    },
    StreamString,
}
/// Progress result of one tool-call streaming step.
pub(super) enum StepOutcome {
    Wait,
    Continue,
    Done,
}
impl ToolState {
    pub(super) fn with_open(matched: Option<MatchedOpen>) -> Self {
        Self {
            phase: ToolPhase::default(),
            matched,
        }
    }
    pub(super) fn is_buffer(&self) -> bool {
        matches!(self.phase, ToolPhase::Buffer)
    }
    pub(super) fn is_json_args(&self) -> bool {
        matches!(self.phase, ToolPhase::JsonArgs { .. })
    }
    /// Whether `ToolCallStart` has already been emitted for this block.
    pub(super) fn started(&self) -> bool {
        !matches!(
            self.phase,
            ToolPhase::Start(_) | ToolPhase::Buffer | ToolPhase::BufferJson(_)
        )
    }
    /// Finds `closers` while respecting JSON strings and XTML attributes.
    pub(super) fn find_closer(
        &mut self,
        spec: &BlockSpec,
        closers: &Closers,
        slot: usize,
        (buf, lim): (&str, usize),
        eof: bool,
    ) -> Option<(usize, usize)> {
        let (m, head) = (self.matched.as_ref(), &buf[..lim]);
        match &mut self.phase {
            ToolPhase::Start(scans) if spec.xtml_attrs() => {
                find_attr_closer(&mut scans[slot], closers, head, eof)
            }
            p @ (ToolPhase::Buffer | ToolPhase::Start(_))
                if matches!(p, ToolPhase::Buffer) || slot == 1 || spec.close.is_extended() =>
            {
                close_from_matched(m, &spec.open, &spec.close, buf, eof)
                    .filter(|&from| from <= lim)
                    .and_then(|from| match (&*p, &spec.body, slot) {
                        (ToolPhase::Buffer, Body::Tags { .. }, _) | (_, Body::Json(_), 1) => {
                            find_tags_close(spec, closers, head, from, eof)
                        }
                        _ => closers.find_from_for(head, from, eof),
                    })
            }
            ToolPhase::BufferJson(s) => s.scan.find_closer_from(closers, head, s.scanned, eof),
            ToolPhase::RelaxedJson(s) if slot == 1 => match &spec.body {
                Body::Json(args) => s.find_closer(args, closers, head, eof),
                _ => unreachable!(),
            },
            ToolPhase::Tags(TagState {
                phase: TagPhase::ReadKey { scans, .. },
                ..
            }) if spec.xtml_attrs() => find_attr_closer(&mut scans[slot], closers, head, eof),
            ToolPhase::Tags(TagState {
                phase: TagPhase::DetectVal { meta, scan, .. },
                ..
            }) if meta.tag_type.is_structured() => scan.find_closer(closers, head, eof),
            _ => closers.find_for(head, eof),
        }
    }
    /// Whether a header step finishes strictly before `limit`.
    pub(super) fn header_before(&self, spec: &BlockSpec, buf: &str, limit: usize) -> bool {
        let head = &buf[..limit];
        if matches!(self.phase, ToolPhase::Start(_)) {
            let Some((_, rest)) = strip_open(self.matched.as_ref(), spec, head) else {
                return false;
            };
            return match &spec.body {
                Body::Tags {
                    json_tag: Some([open, _]),
                    ..
                } => {
                    let t = rest.trim_start();
                    !t.is_empty() && (t.starts_with(open.as_str()) || !open.starts_with(t))
                }
                Body::Json(args) if spec.close.is_extended() => {
                    if !spec.open.is_self_delimiting()
                        || json_wrapper_keys(spec.transform.as_ref()).is_some()
                    {
                        return false;
                    }
                    let c = head.len() - rest.len();
                    matches!(
                        check_json_start(&spec.close, args, head, c, false),
                        JsonStart::Ready
                    )
                }
                _ => !rest.is_empty(),
            };
        }
        let (
            ToolPhase::Tags(tags),
            Body::Tags {
                delims: Some(d), ..
            },
        ) = (&self.phase, &spec.body)
        else {
            return false;
        };
        match &tags.phase {
            TagPhase::SeekKey { .. } => head.contains(d.key_open.as_str()),
            TagPhase::ReadKey { .. } => head.strip_prefix(d.key_open.as_str()).is_some_and(|t| {
                if d.type_forbid.is_some() {
                    let mut p = [0, 0];
                    matches!(scan_typed_key(t, d, &mut p), KeyScan::Found(..))
                } else {
                    find_key_end(t, d).is_some()
                }
            }),
            TagPhase::WaitValLead(_) => !head.is_empty(),
            _ => false,
        }
    }
    /// Advances the active tool-call block using `buf`.
    pub(super) fn step(
        &mut self,
        spec: &BlockSpec,
        args: &ArgTypes,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
        bounded: bool,
    ) -> StepOutcome {
        let m = self.matched.as_ref();
        match &mut self.phase {
            ToolPhase::Start(_) => self.step_start(spec, buf, out, eof),
            ToolPhase::Buffer => step_buffer(spec, m, args, buf, out, eof, bounded),
            ToolPhase::BufferJson(s) => {
                step_buffer_json(spec, m, args, s, buf, out, (eof, bounded))
            }
            ToolPhase::RawJson => step_raw_json(spec, buf, out, eof),
            ToolPhase::RelaxedJson(state) => step_relaxed(spec, state, buf, out, eof),
            ToolPhase::Tags(_) => self.step_tags(spec, args, buf, out, eof),
            ToolPhase::JsonArgs { .. } => self.step_json_args(spec, buf, out, eof),
            ToolPhase::DrainClose => step_drain_close(spec, buf, eof),
        }
    }
    /// Flushes a truncated tool call when generation finishes.
    pub(super) fn finish(
        &mut self,
        spec: &BlockSpec,
        arg_types: &ArgTypes,
        rest: &str,
        out: &mut Vec<ResponseEvent>,
        bounded: bool,
    ) {
        match &mut self.phase {
            ToolPhase::Start(_) | ToolPhase::Buffer | ToolPhase::BufferJson(_) => {
                if let Some(calls) = parse_tool_matched(
                    spec,
                    self.matched.as_ref(),
                    rest,
                    rest.len(),
                    arg_types,
                    bounded,
                ) {
                    out.extend(calls.into_iter().map(ResponseEvent::ToolCall));
                } else {
                    out.push(ResponseEvent::Content(rest.to_string()));
                }
            }
            ToolPhase::RawJson => {
                let tail = rest.trim_end();
                if !tail.is_empty() {
                    out.push(ResponseEvent::ToolCallArgs(tail.to_string()));
                }
                out.push(ResponseEvent::ToolCallEnd);
            }
            ToolPhase::RelaxedJson(state) => finish_relaxed(state, rest, out),
            ToolPhase::Tags(tags) => {
                finish_tags(tags, spec, arg_types, rest, out);
                out.push(ResponseEvent::ToolCallEnd);
            }
            ToolPhase::JsonArgs { .. } => {
                if !rest.is_empty() {
                    out.push(ResponseEvent::ToolCallArgs(rest.to_string()));
                }
                out.push(ResponseEvent::ToolCallEnd);
            }
            ToolPhase::DrainClose => {}
        }
        *self = Self::default();
    }
    fn buffer(&mut self) -> StepOutcome {
        self.phase = ToolPhase::Buffer;
        StepOutcome::Continue
    }
    fn step_start(
        &mut self,
        spec: &BlockSpec,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> StepOutcome {
        if spec.close.needs_buffer() {
            return self.buffer();
        }
        let ext = spec.close.is_extended();
        match (&spec.open, &spec.body) {
            (Opener::Pattern { .. }, Body::Json(args))
                if !ext
                    || (args.string_delims.is_empty()
                        && !args.unquoted_keys
                        && spec.open.is_self_delimiting()
                        && json_wrapper_keys(spec.transform.as_ref()).is_none()) =>
            {
                self.start_pattern(spec, buf, out, eof)
            }
            (
                Opener::Pattern { .. },
                Body::Tags {
                    delims: Some(_), ..
                },
            ) if !ext => self.start_pattern(spec, buf, out, eof),
            (Opener::Literal(_), Body::Json(args))
                if !ext && args.string_delims.is_empty() && !args.unquoted_keys =>
            {
                match json_wrapper_keys(spec.transform.as_ref()) {
                    Some((nk, ak)) => self.start_json_wrapper(spec, buf, out, nk, ak, eof),
                    None => self.buffer(),
                }
            }
            _ => self.buffer(),
        }
    }
    fn start_pattern(
        &mut self,
        spec: &BlockSpec,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> StepOutcome {
        let Some((mut caps, rest)) = strip_open(self.matched.as_ref(), spec, buf) else {
            if close_from_matched(self.matched.as_ref(), &spec.open, &spec.close, buf, eof)
                .and_then(|from| spec.close.find_from_for(buf, from, eof))
                .is_some()
            {
                return self.buffer();
            }
            return StepOutcome::Wait;
        };
        if rest.is_empty() {
            return StepOutcome::Wait;
        }
        let cut = buf.len() - rest.len();
        if let Body::Json(args) = &spec.body {
            match check_json_start(&spec.close, args, buf, cut, eof) {
                JsonStart::Ready => {}
                JsonStart::Wait => return StepOutcome::Wait,
                JsonStart::Buffer => return self.buffer(),
            }
        }
        if let Body::Tags {
            json_tag: Some([j_open, _]),
            ..
        } = &spec.body
        {
            let close_at = spec.close.find_for(rest, eof).map(|(at, _)| at);
            let rest_end = rest.trim_end();
            let before_close = if let Some(at) = close_at {
                &rest[..at]
            } else {
                let hold = spec.close.tail_hold(rest_end);
                if !eof {
                    &rest_end[..rest_end.len() - hold]
                } else if spec.xtml_attrs() {
                    trim_xtml_tail(rest_end, hold, true)
                } else {
                    rest_end
                }
            };
            let trimmed_start = before_close.trim_start();
            let ws = before_close.len() - trimmed_start.len();
            let trimmed = trimmed_start.trim_end();
            if trimmed.starts_with(j_open.as_str()) {
                let open_end = cut + ws + j_open.len();
                self.phase = ToolPhase::BufferJson(BufJson {
                    open_end,
                    scanned: open_end,
                    scan: ObjScan::default(),
                });
                return StepOutcome::Continue;
            }
            if !trimmed.is_empty() && j_open.starts_with(trimmed) {
                if eof || close_at.is_some() {
                    return self.buffer();
                }
                return StepOutcome::Wait;
            }
            if !eof && trimmed.is_empty() && close_at.is_none() {
                return StepOutcome::Wait;
            }
        }
        let Some(tmpl) = &spec.transform else {
            return self.buffer();
        };
        unescape_caps(spec, &mut caps);
        let Some((id, kind, name)) = transform_meta(tmpl, &caps) else {
            if let Body::Json(args) = &spec.body
                && args.string_delims.is_empty()
                && !args.unquoted_keys
                && let Some((nk, ak)) = json_wrapper_keys(Some(tmpl))
            {
                return self.start_json_wrapper(spec, buf, out, nk, ak, eof);
            }
            return self.buffer();
        };
        self.matched = None;
        buf.drain(..cut);
        out.push(ResponseEvent::ToolCallStart {
            id,
            kind,
            name: name.clone(),
        });
        match &spec.body {
            Body::Tags { .. } => {
                out.push(ResponseEvent::ToolCallArgs("{".into()));
                self.phase = ToolPhase::Tags(TagState {
                    tool: name,
                    phase: TagPhase::SeekKey { first: true },
                });
            }
            Body::Json(args) if args.string_delims.is_empty() && !args.unquoted_keys => {
                let trim = buf.len() - buf.trim_start().len();
                buf.drain(..trim);
                self.phase = ToolPhase::RawJson;
            }
            Body::Json(_) => {
                self.phase = ToolPhase::RelaxedJson(RelaxedState::default());
            }
            Body::Text => unreachable!(),
        }
        StepOutcome::Continue
    }
    fn start_json_wrapper(
        &mut self,
        spec: &BlockSpec,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        name_key: &str,
        args_key: &str,
        eof: bool,
    ) -> StepOutcome {
        let Some((_, rest)) = strip_open(self.matched.as_ref(), spec, buf) else {
            return self.buffer();
        };
        let open_len = buf.len() - rest.len();
        match scan_json_header(rest, name_key, args_key) {
            HeaderScan::Wait => match spec.close.find_from_for(buf, open_len, eof) {
                Some(_) => self.buffer(),
                None => StepOutcome::Wait,
            },
            HeaderScan::Fallback => self.buffer(),
            HeaderScan::Ready {
                id,
                kind,
                name,
                args_offset,
            } => {
                self.matched = None;
                buf.drain(..open_len + args_offset);
                out.push(ResponseEvent::ToolCallStart { id, kind, name });
                self.phase = ToolPhase::JsonArgs {
                    depth: 0,
                    in_str: false,
                    escaped: false,
                    started: false,
                };
                StepOutcome::Continue
            }
        }
    }
    fn step_tags(
        &mut self,
        spec: &BlockSpec,
        arg_types: &ArgTypes,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> StepOutcome {
        let Body::Tags {
            delims: Some(delims),
            xtml_attrs,
            ..
        } = &spec.body
        else {
            unreachable!()
        };
        let ToolPhase::Tags(TagState { tool, phase }) = &mut self.phase else {
            unreachable!()
        };
        let safe_end = if eof {
            buf.len()
        } else {
            buf.len() - spec.close.tail_hold(buf)
        };
        match phase {
            TagPhase::SeekKey { first } => {
                let first = *first;
                let key_at = buf.find(delims.key_open.as_str());
                let close = spec.close.find_for(buf, eof);
                match (key_at, close) {
                    (Some(at), c)
                        if c.is_none_or(|(end, _)| at + delims.key_open.len() <= end)
                            && (eof || c.is_some() || at + delims.key_open.len() <= safe_end) =>
                    {
                        buf.drain(..at);
                        *phase = TagPhase::ReadKey {
                            first,
                            scans: [AttrScan::default(); 3],
                            key_scanned: [0, 0],
                        };
                        StepOutcome::Continue
                    }
                    (_, Some((at, len))) => close_tags(buf, out, at + len),
                    _ => {
                        let mut keep = tail_hold(buf, &[delims.key_open.as_str()])
                            .max(spec.close.tail_hold(buf));
                        if let Some(at) = key_at {
                            keep = keep.max(buf.len() - at);
                        }
                        buf.drain(..buf.len() - keep);
                        StepOutcome::Wait
                    }
                }
            }
            TagPhase::ReadKey {
                first,
                scans,
                key_scanned,
            } => {
                let first = *first;
                let start = delims.key_open.len();
                let tail = &buf[start..];
                let close = if *xtml_attrs {
                    find_attr_closer(&mut scans[2], &spec.close, buf, eof)
                } else {
                    spec.close.find_for(buf, eof)
                };
                if delims.has_type {
                    match scan_typed_key(tail, delims, key_scanned) {
                        KeyScan::Found(k, end, tag_type)
                            if close.is_none_or(|(c_at, _)| start + end <= c_at)
                                && (eof || close.is_some() || start + end <= safe_end) =>
                        {
                            if delims.key_nonempty && k == 0 {
                                return reject_key(buf, phase, first);
                            }
                            let key = if *xtml_attrs {
                                unescape_attr(&tail[..k]).into_owned()
                            } else {
                                tail[..k].to_string()
                            };
                            buf.drain(..start + end);
                            *phase = next_after_val_open(delims, first, key, tag_type);
                            return StepOutcome::Continue;
                        }
                        KeyScan::Reject(at) => {
                            if let Some((c_at, c_len)) = close
                                && c_at <= start + at
                            {
                                return close_tags(buf, out, c_at + c_len);
                            }
                            if eof || close.is_some() || start + at < safe_end {
                                return reject_key(buf, phase, first);
                            }
                            return StepOutcome::Wait;
                        }
                        _ => {
                            if let Some((at, len)) = close {
                                return close_tags(buf, out, at + len);
                            }
                            return StepOutcome::Wait;
                        }
                    }
                }
                let key_hit = find_key_end(tail, delims);
                if let Some(nl) = delims.key_forbid_nl.then(|| tail.find('\n')).flatten()
                    && key_hit.is_none_or(|(k, _)| nl < k)
                {
                    if let Some((c_at, c_len)) = close
                        && c_at <= start + nl
                    {
                        return close_tags(buf, out, c_at + c_len);
                    }
                    if eof || close.is_some() || start + nl < safe_end {
                        return reject_key(buf, phase, first);
                    }
                    return StepOutcome::Wait;
                }
                if let Some((k, end)) = key_hit
                    && close.is_none_or(|(c_at, _)| start + end <= c_at)
                    && (eof || close.is_some() || start + end <= safe_end)
                {
                    let key = delims.clean_key(&tail[..k]);
                    if delims.key_nonempty && key.is_empty() {
                        return reject_key(buf, phase, first);
                    }
                    let key = key.to_string();
                    buf.drain(..start + end);
                    *phase = next_after_val_open(delims, first, key, TagType::Any);
                    return StepOutcome::Continue;
                }
                if let Some((at, len)) = close {
                    return close_tags(buf, out, at + len);
                }
                StepOutcome::Wait
            }
            TagPhase::WaitValLead(meta) => {
                if buf.is_empty() {
                    return StepOutcome::Wait;
                }
                if buf.starts_with('\n') {
                    buf.drain(..1);
                }
                let meta = TagVal {
                    first: meta.first,
                    key: std::mem::take(&mut meta.key),
                    tag_type: meta.tag_type,
                };
                *phase = TagPhase::DetectVal {
                    meta,
                    held: String::new(),
                    scan: ObjScan::default(),
                    prefix: PrefixScan::default(),
                };
                StepOutcome::Continue
            }
            TagPhase::DetectVal {
                meta,
                held,
                scan,
                prefix,
            } => {
                let (first, key, tag_type) = (meta.first, &meta.key, meta.tag_type);
                let hint = arg_type(arg_types, tool, key);
                let structured = tag_type.is_structured();
                let val_needles = delims.val_needles();
                let (mut val_hit, mut blk_hit) = if structured {
                    (
                        scan.find_closers(&delims.val_close, buf, eof),
                        scan.find_closer(&spec.close, buf, eof),
                    )
                } else {
                    (
                        find_closers_for(buf, &delims.val_close, eof),
                        spec.close.find_for(buf, eof),
                    )
                };
                if eof && structured && val_hit.is_none() && blk_hit.is_none() {
                    let mut probe = scan.clone();
                    probe.feed(trim_partial_tag(buf, delims, spec, true));
                    if !probe.done() {
                        held.push_str(buf);
                        *buf = std::mem::take(held);
                        val_hit = find_closers_for(buf, &delims.val_close, true);
                        blk_hit = spec.close.find_for(buf, true);
                    }
                }
                let val_safe = buf.len() - usize::from(!eof) * tail_hold(buf, &val_needles);
                if let Some(hit) = pick_tag_hit(val_hit, blk_hit, safe_end, val_safe, eof) {
                    held.push_str(&buf[..hit.at]);
                    buf.drain(..hit.drain);
                    if hit.trim && delims.trim_trail_nl && held.ends_with('\n') {
                        held.pop();
                    }
                    let prefix = if first { "" } else { "," };
                    let suffix = if hit.done { "}" } else { "" };
                    let encoded = tag_type.encode(held, hint);
                    out.push(ResponseEvent::ToolCallArgs(format!(
                        "{prefix}{}:{encoded}{suffix}",
                        json_str(key)
                    )));
                    if hit.done {
                        out.push(ResponseEvent::ToolCallEnd);
                        return StepOutcome::Done;
                    }
                    *phase = TagPhase::SeekKey { first: false };
                    return StepOutcome::Continue;
                }
                let raw = safe_value_emit(buf, &val_needles, &spec.close, delims.trim_trail_nl);
                let emit = cap_tag_emit(buf, raw, val_hit, blk_hit, delims.trim_trail_nl);
                if emit > 0 {
                    if structured {
                        scan.feed(&buf[..emit]);
                    }
                    prefix.feed_with(&buf[..emit], tag_type.bool_ci(hint));
                    held.push_str(&buf[..emit]);
                    buf.drain(..emit);
                }
                if !held.is_empty()
                    && (tag_type == TagType::String
                        || (!structured && hint == Some(ArgType::String))
                        || !prefix.ok())
                {
                    let prefix = if first { "" } else { "," };
                    let body = json_escape_inner(held);
                    out.push(ResponseEvent::ToolCallArgs(format!(
                        "{prefix}{}:\"{body}",
                        json_str(key)
                    )));
                    *phase = TagPhase::StreamString;
                    return StepOutcome::Continue;
                }
                StepOutcome::Wait
            }
            TagPhase::StreamString => {
                let val_needles = delims.val_needles();
                let val_hit = find_closers_for(buf, &delims.val_close, eof);
                let blk_hit = spec.close.find_for(buf, eof);
                let val_safe = buf.len() - usize::from(!eof) * tail_hold(buf, &val_needles);
                if let Some(hit) = pick_tag_hit(val_hit, blk_hit, safe_end, val_safe, eof) {
                    let mut chunk = &buf[..hit.at];
                    if hit.trim && delims.trim_trail_nl {
                        chunk = chunk.strip_suffix('\n').unwrap_or(chunk);
                    }
                    let escaped = json_escape_inner(chunk);
                    let suffix = if hit.done { "\"}" } else { "\"" };
                    buf.drain(..hit.drain);
                    out.push(ResponseEvent::ToolCallArgs(format!("{escaped}{suffix}")));
                    if hit.done {
                        out.push(ResponseEvent::ToolCallEnd);
                        return StepOutcome::Done;
                    }
                    *phase = TagPhase::SeekKey { first: false };
                    return StepOutcome::Continue;
                }
                let raw = safe_value_emit(buf, &val_needles, &spec.close, delims.trim_trail_nl);
                let emit = cap_tag_emit(buf, raw, val_hit, blk_hit, delims.trim_trail_nl);
                if emit > 0 {
                    let escaped = json_escape_inner(&buf[..emit]);
                    buf.drain(..emit);
                    out.push(ResponseEvent::ToolCallArgs(escaped));
                }
                StepOutcome::Wait
            }
        }
    }
    fn step_json_args(
        &mut self,
        spec: &BlockSpec,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> StepOutcome {
        let ToolPhase::JsonArgs {
            depth,
            in_str,
            escaped,
            started,
        } = &mut self.phase
        else {
            unreachable!()
        };
        let close = spec.close.find_for(buf, eof);
        let limit = match close {
            Some((at, _)) => at,
            None => buf.len() - spec.close.tail_hold(buf),
        };
        let bytes = buf.as_bytes();
        let mut end = None;
        for (i, &b) in bytes[..limit].iter().enumerate() {
            if *in_str {
                if *escaped {
                    *escaped = false;
                } else if b == b'\\' {
                    *escaped = true;
                } else if b == b'"' {
                    *in_str = false;
                }
                continue;
            }
            match b {
                b'"' => *in_str = true,
                b'{' => {
                    *depth += 1;
                    *started = true;
                }
                b'}' => {
                    *depth = depth.saturating_sub(1);
                    if *started && *depth == 0 {
                        end = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(cut) = end {
            out.push(ResponseEvent::ToolCallArgs(buf[..cut].to_string()));
            out.push(ResponseEvent::ToolCallEnd);
            buf.drain(..cut);
            self.phase = ToolPhase::DrainClose;
            return StepOutcome::Continue;
        }
        if limit > 0 {
            out.push(ResponseEvent::ToolCallArgs(buf[..limit].to_string()));
            buf.drain(..limit);
        }
        if let Some((at, len)) = spec.close.find_for(buf, eof) {
            buf.drain(..at + len);
            out.push(ResponseEvent::ToolCallEnd);
            return StepOutcome::Done;
        }
        StepOutcome::Wait
    }
}
fn step_raw_json(
    spec: &BlockSpec,
    buf: &mut String,
    out: &mut Vec<ResponseEvent>,
    eof: bool,
) -> StepOutcome {
    if let Some((at, len)) = spec.close.find_for(buf, eof) {
        let tail = buf[..at].trim_end();
        if !tail.is_empty() {
            out.push(ResponseEvent::ToolCallArgs(tail.to_string()));
        }
        buf.drain(..at + len);
        out.push(ResponseEvent::ToolCallEnd);
        return StepOutcome::Done;
    }
    let safe = &buf[..buf.len() - spec.close.tail_hold(buf)];
    let emit = if spec.close.is_extended() {
        safe.trim_end().len()
    } else {
        safe.len()
    };
    if emit > 0 {
        out.push(ResponseEvent::ToolCallArgs(buf[..emit].to_string()));
        buf.drain(..emit);
    }
    StepOutcome::Wait
}
fn step_drain_close(spec: &BlockSpec, buf: &mut String, eof: bool) -> StepOutcome {
    if let Some((at, len)) = spec.close.find_for(buf, eof) {
        buf.drain(..at + len);
        return StepOutcome::Done;
    }
    let keep = spec.close.tail_hold(buf);
    buf.drain(..buf.len() - keep);
    StepOutcome::Wait
}
fn arg_type(arg_types: &ArgTypes, tool: &str, key: &str) -> Option<ArgType> {
    arg_types.get(tool).and_then(|keys| keys.get(key).copied())
}
fn finish_tags(
    tags: &mut TagState,
    spec: &BlockSpec,
    arg_types: &ArgTypes,
    rest: &str,
    out: &mut Vec<ResponseEvent>,
) {
    let Body::Tags {
        delims: Some(delims),
        ..
    } = &spec.body
    else {
        return;
    };
    match &mut tags.phase {
        TagPhase::StreamString => {
            let mut chunk = rest;
            if let Some((at, _)) = find_closers(chunk, &delims.val_close) {
                chunk = &chunk[..at];
            }
            chunk = trim_partial_tag(chunk, delims, spec, false);
            if delims.trim_trail_nl {
                chunk = chunk.strip_suffix('\n').unwrap_or(chunk);
            }
            out.push(ResponseEvent::ToolCallArgs(format!(
                "{}\"}}",
                json_escape_inner(chunk)
            )));
        }
        TagPhase::DetectVal {
            meta, held, scan, ..
        } => {
            let allow_lt = meta.tag_type.is_structured() && rest.ends_with('<') && {
                let mut probe = scan.clone();
                probe.feed(&rest[..rest.len() - 1]);
                probe.done()
            };
            held.push_str(trim_partial_tag(rest, delims, spec, allow_lt));
            if !held.is_empty() {
                let prefix = if meta.first { "" } else { "," };
                let hint = arg_type(arg_types, &tags.tool, &meta.key);
                let encoded = meta.tag_type.encode(held, hint);
                out.push(ResponseEvent::ToolCallArgs(format!(
                    "{prefix}{}:{encoded}}}",
                    json_str(&meta.key)
                )));
            } else {
                out.push(ResponseEvent::ToolCallArgs("}".into()));
            }
        }
        _ => out.push(ResponseEvent::ToolCallArgs("}".into())),
    }
}
fn next_after_val_open(
    delims: &TagDelims,
    first: bool,
    key: String,
    tag_type: TagType,
) -> TagPhase {
    let meta = TagVal {
        first,
        key,
        tag_type,
    };
    if delims.trim_lead_nl {
        TagPhase::WaitValLead(meta)
    } else {
        TagPhase::DetectVal {
            meta,
            held: String::new(),
            scan: ObjScan::default(),
            prefix: PrefixScan::default(),
        }
    }
}
fn close_tags(buf: &mut String, out: &mut Vec<ResponseEvent>, drain: usize) -> StepOutcome {
    buf.drain(..drain);
    out.push(ResponseEvent::ToolCallArgs("}".into()));
    out.push(ResponseEvent::ToolCallEnd);
    StepOutcome::Done
}
fn reject_key(buf: &mut String, phase: &mut TagPhase, first: bool) -> StepOutcome {
    buf.drain(..buf.chars().next().map_or(1, char::len_utf8));
    *phase = TagPhase::SeekKey { first };
    StepOutcome::Continue
}
