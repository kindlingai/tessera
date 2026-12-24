//! Block and tag closers: literal, lookahead and regex.
use super::class::{
    FlagHeader, apply_flag_header, esc_next, has_capture, is_backref_esc, line_end,
    matching_paren_x, parse_flag_header, pop_group_x, skip_class, skip_inline_comment,
    skip_trivia_pos, split_alt_x,
};
use super::pattern::{
    MAX_CLOSER_DEPTH, branches, parse_block_closers, split_leading_flags, stream_rule,
    trim_x_trivia,
};
use super::spec::{ContentArgs, Opener};
use fancy_regex::Regex;
use std::error::Error;
/// One literal closer: consuming or zero-width positive lookahead.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Closer {
    pub needle: String,
    pub consume: bool,
}
impl Closer {
    pub(super) fn consume(needle: String) -> Self {
        Self {
            needle,
            consume: true,
        }
    }
    pub(super) fn peek(needle: String) -> Self {
        Self {
            needle,
            consume: false,
        }
    }
    pub(super) fn consumed_len(&self) -> usize {
        if self.consume { self.needle.len() } else { 0 }
    }
}
/// Streaming settlement rule for regex closers.
#[derive(Clone)]
pub(super) enum StreamRule {
    AfterEnd,
    NotPrefixes(Vec<String>),
    TrailingChars(usize),
    DeferEof,
}
impl StreamRule {
    fn settled(&self, text: &str, end: usize) -> bool {
        let after = &text[end..];
        match self {
            Self::AfterEnd => !after.is_empty(),
            Self::NotPrefixes(gs) => !after.is_empty() && !gs.iter().any(|g| g.starts_with(after)),
            Self::TrailingChars(n) => {
                !after.is_empty() && after.chars().nth(n.saturating_sub(1)).is_some()
            }
            Self::DeferEof => false,
        }
    }
}
#[derive(Clone)]
pub(super) enum ConsumingRegex {
    All,
    None,
    Filtered(Box<Regex>),
}
fn list_needles(list: &[Closer], only_consume: bool) -> Vec<&str> {
    list.iter()
        .filter(|c| !only_consume || c.consume)
        .map(|c| c.needle.as_str())
        .collect()
}
/// Compiled close condition for a block or content field.
#[derive(Clone)]
pub(super) enum Closers {
    Literals {
        list: Vec<Closer>,
        eof: bool,
        extended: bool,
    },
    Pattern {
        regex: Regex,
        consuming_regex: ConsumingRegex,
        needles: Vec<String>,
        consuming: Vec<String>,
        unanchored: bool,
        rule: StreamRule,
    },
}
impl Closers {
    pub(super) fn lit(list: Vec<Closer>, eof: bool, extended: bool) -> Self {
        Self::Literals {
            list,
            eof,
            extended,
        }
    }
    pub(super) fn empty() -> Self {
        Self::lit(Vec::new(), false, false)
    }
    pub(super) fn compile(
        close: Vec<String>,
        pattern: Option<String>,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        if !close.is_empty() {
            return Ok(Self::lit(
                close.into_iter().map(Closer::consume).collect(),
                false,
                false,
            ));
        }
        let Some(pat) = pattern else {
            return Ok(Self::empty());
        };
        if let Some((list, eof, legacy)) = parse_block_closers(&pat) {
            let ext =
                !legacy && (matches!(stream_rule(&pat), StreamRule::DeferEof) || branches(&pat).2);
            return Ok(Self::lit(list, eof, ext));
        }
        let regex = Regex::new(&pat)?;
        let consuming_regex = match consuming_pattern(&pat) {
            ConsumingPat::All => ConsumingRegex::All,
            ConsumingPat::None => ConsumingRegex::None,
            ConsumingPat::Filtered(s) => Regex::new(&s).map_or(ConsumingRegex::All, |r| {
                ConsumingRegex::Filtered(Box::new(r))
            }),
        };
        let (rule, (needles, consuming, unanchored)) = (stream_rule(&pat), branches(&pat));
        Ok(Self::Pattern {
            regex,
            consuming_regex,
            needles,
            consuming,
            unanchored,
            rule,
        })
    }
    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::Literals { list, eof: false, .. } if list.is_empty())
    }
    /// Whether this closer uses lookahead-alt or EOF syntax.
    pub(super) fn is_extended(&self) -> bool {
        matches!(self, Self::Literals { extended: true, .. })
    }
    pub(super) fn pattern_str(&self) -> Option<&str> {
        match self {
            Self::Pattern { regex, .. } => Some(regex.as_str()),
            Self::Literals { .. } => None,
        }
    }
    pub(super) fn needs_left_context(&self) -> bool {
        matches!(self, Self::Pattern { regex, .. } if super::opener::needs_left_context(regex.as_str()))
    }
    pub(super) fn needs_buffer(&self) -> bool {
        match self {
            Self::Literals { list, .. } => list.is_empty(),
            Self::Pattern {
                rule: StreamRule::DeferEof,
                ..
            } => true,
            Self::Pattern { unanchored, .. } => *unanchored,
        }
    }
    pub(super) fn find_for(&self, text: &str, eof: bool) -> Option<(usize, usize)> {
        self.find_from_for(text, 0, eof)
    }
    /// Matches only consuming closers (never zero-width lookaheads or EOF).
    pub(super) fn find_consuming_for(&self, text: &str, eof: bool) -> Option<(usize, usize)> {
        match self {
            Self::Literals { list, .. } if list.iter().all(|c| c.consume) => {
                find_closers_for(text, list, eof)
            }
            Self::Literals { list, .. } => {
                let consuming = list_needles(list, true);
                (!consuming.is_empty())
                    .then(|| find_settled(text, &consuming, eof, |s| *s, |s| s.len()))
                    .flatten()
            }
            Self::Pattern {
                regex,
                consuming_regex: cr,
                rule,
                ..
            } => {
                (eof || !matches!(rule, StreamRule::DeferEof)).then_some(())?;
                let rx = match cr {
                    ConsumingRegex::All => regex,
                    ConsumingRegex::Filtered(r) => r,
                    ConsumingRegex::None => return None,
                };
                let (at, len) = find_nonempty_from(rx, text, 0)?;
                (eof || rule.settled(text, at + len)).then_some((at, len))
            }
        }
    }
    pub(super) fn consuming_tail_hold(&self, buf: &str) -> usize {
        match self {
            Self::Literals { list, .. } => tail_hold(buf, &list_needles(list, true)),
            Self::Pattern {
                consuming_regex: ConsumingRegex::None,
                ..
            } => 0,
            Self::Pattern { .. } => self.tail_hold(buf),
        }
    }
    /// Earliest byte offset where an unresolved closer could start.
    pub(super) fn pending_start(&self, buf: &str) -> Option<usize> {
        self.pending_offset(buf, false)
    }
    /// Earliest byte offset where a consuming closer could start.
    pub(super) fn consuming_pending_start(&self, buf: &str) -> Option<usize> {
        self.pending_offset(buf, true)
    }
    fn pending_offset(&self, buf: &str, consuming: bool) -> Option<usize> {
        let inactive = if consuming {
            matches!(
                self,
                Self::Pattern {
                    consuming_regex: ConsumingRegex::None,
                    ..
                }
            ) || self.find_consuming_for(buf, false).is_some()
        } else {
            self.is_empty() || self.find_for(buf, false).is_some()
        };
        (!inactive).then_some(())?;
        if matches!(
            self,
            Self::Pattern {
                rule: StreamRule::DeferEof,
                ..
            }
        ) {
            return (!buf.is_empty()).then_some(0);
        }
        let h = if consuming {
            self.consuming_tail_hold(buf)
        } else {
            self.tail_hold(buf)
        };
        (h > 0).then_some(buf.len() - h)
    }
    pub(super) fn find_from_for(&self, s: &str, from: usize, eof: bool) -> Option<(usize, usize)> {
        (from <= s.len()).then_some(())?;
        match self {
            Self::Literals {
                list,
                eof: eof_close,
                ..
            } => find_closers_for(&s[from..], list, eof)
                .map(|(at, len)| (from + at, len))
                .or_else(|| (eof && *eof_close).then_some((s.len(), 0))),
            Self::Pattern { regex, rule, .. } => {
                (eof || !matches!(rule, StreamRule::DeferEof)).then_some(())?;
                let m = regex.find_from_pos(s, from).ok().flatten()?;
                (eof || rule.settled(s, m.end())).then_some((m.start(), m.end() - m.start()))
            }
        }
    }
    /// Trailing bytes held to match closers across chunk boundaries.
    pub(super) fn tail_hold(&self, buf: &str) -> usize {
        match self {
            Self::Literals { .. } => self.literal_tail_hold(buf),
            Self::Pattern {
                unanchored: true, ..
            } => buf.len(),
            Self::Pattern { needles, .. } => needles
                .iter()
                .filter_map(|n| buf.find(n.as_str()).map(|at| buf.len() - at))
                .fold(self.literal_tail_hold(buf), usize::max),
        }
    }
    pub(super) fn consuming(&self) -> Vec<&str> {
        match self {
            Self::Literals { list, .. } => list_needles(list, true),
            Self::Pattern { consuming, .. } => consuming.iter().map(String::as_str).collect(),
        }
    }
    /// The literal closer slice when not EOF-closed or regex.
    pub(super) fn slice(&self) -> Option<&[Closer]> {
        match self {
            Self::Literals {
                list, eof: false, ..
            } => Some(list),
            _ => None,
        }
    }
    /// Whether `tail` is a strict prefix of a closer needle.
    pub(super) fn is_literal_prefix(&self, tail: &str) -> bool {
        let has = |n: &str| !tail.is_empty() && n.len() > tail.len() && n.starts_with(tail);
        match self {
            Self::Literals { list, .. } => list.iter().any(|c| has(&c.needle)),
            Self::Pattern { needles, .. } => needles.iter().any(|n| has(n)),
        }
    }
    pub(super) fn literal_tail_hold(&self, buf: &str) -> usize {
        match self {
            Self::Literals { list, .. } => tail_hold(buf, &list_needles(list, false)),
            Self::Pattern { needles, .. } => {
                tail_hold(buf, &needles.iter().map(String::as_str).collect::<Vec<_>>())
            }
        }
    }
    /// Consumed literal needles when not EOF-closed.
    pub(super) fn literals(&self) -> Option<Vec<&str>> {
        self.slice()?
            .iter()
            .map(|c| c.consume.then_some(c.needle.as_str()))
            .collect()
    }
}
/// Start offset for closer search past incomplete openers.
pub(super) fn close_from(open: &Opener, closers: &Closers, buf: &str, eof: bool) -> Option<usize> {
    (eof || !closers.is_extended() || open.is_self_delimiting()).then_some(())?;
    if let Some((_, rest)) = open.strip(buf) {
        return Some(buf.len() - rest.len());
    }
    (eof || closers.literals().is_some()).then(|| open.min_close_offset(buf))
}
/// Finds the first non-empty match from `pos`.
pub(super) fn find_nonempty_from(rx: &Regex, text: &str, mut pos: usize) -> Option<(usize, usize)> {
    while pos <= text.len() {
        let m = rx.find_from_pos(text, pos).ok().flatten()?;
        if m.end() > m.start() {
            return Some((m.start(), m.end() - m.start()));
        }
        (m.start() < text.len()).then_some(())?;
        pos = m.start() + text[m.start()..].chars().next().map_or(1, char::len_utf8);
    }
    None
}
/// Whether a branch matches only zero-width text.
pub(super) fn is_zero_width(b: &str, depth: usize, x_mode: bool, allow_cap: bool) -> bool {
    is_zw(b, depth, x_mode, allow_cap).is_some()
}
fn is_zw(mut b: &str, depth: usize, mut xm: bool, allow_cap: bool) -> Option<()> {
    let all_zw = |s: &str, x: bool| {
        depth + 1 < MAX_CLOSER_DEPTH
            && split_alt_x(s, x)
                .into_iter()
                .all(|(a, ax)| is_zero_width(a, depth + 1, ax, allow_cap))
    };
    while !b.is_empty() {
        b = &b[skip_trivia_pos(b, 0, xm)?..];
        if b.is_empty() {
            break;
        }
        if let Some(rest) = b.strip_prefix('^').or_else(|| b.strip_prefix('$')) {
            b = rest;
        } else if b.starts_with('\\')
            && matches!(
                b.as_bytes().get(1),
                Some(b'A' | b'z' | b'Z' | b'b' | b'B' | b'<' | b'>')
            )
        {
            b = &b[2..];
        } else if b.starts_with('(') {
            if let Some(FlagHeader::Bare { end, next_x, .. }) = parse_flag_header(b, 0, xm) {
                (xm, b) = (next_x, &b[end + 1..]);
                continue;
            }
            let end = matching_paren_x(b, 0, xm)?;
            if let Some(FlagHeader::Scoped { colon, inner_x, .. }) = parse_flag_header(b, 0, xm) {
                all_zw(&b[colon + 1..end], inner_x).then_some(())?;
                b = &b[end + 1..];
                continue;
            }
            let pos = skip_trivia_pos(b, 1, xm)?;
            let leak = if b.as_bytes().get(pos) == Some(&b'?') {
                let rest = &b[skip_trivia_pos(b, pos + 1, xm)?..end];
                if let Some(body) = ["<=", "<!", "=", "!"]
                    .into_iter()
                    .find_map(|p| rest.strip_prefix(p))
                {
                    body
                } else if allow_cap && (rest.starts_with("P<") || rest.starts_with('<')) {
                    let tail = &rest[rest.find('>')? + 1..];
                    all_zw(tail, xm).then_some(tail)?
                } else {
                    return None;
                }
            } else {
                (allow_cap && all_zw(&b[1..end], xm)).then_some(&b[1..end])?
            };
            (xm, b) = (branch_bare_flags(leak, xm).1, &b[end + 1..]);
        } else {
            return None;
        }
    }
    Some(())
}
fn has_backref(pat: &str) -> bool {
    let (bytes, mut stack, mut i) = (pat.as_bytes(), vec![(false, true)], 0);
    while i < bytes.len() {
        let cur_x = stack.last().is_some_and(|t| t.0);
        i = match bytes[i] {
            b'\\' if bytes.get(i + 1).is_some_and(|&b| is_backref_esc(b)) => return true,
            b'\\' => esc_next(pat, i),
            b'[' => skip_class(bytes, i).unwrap_or(bytes.len()),
            b'#' if cur_x => line_end(pat, i),
            b'(' => {
                if let Some(next) =
                    skip_inline_comment(pat, i).or_else(|| apply_flag_header(pat, i, &mut stack))
                {
                    next
                } else if let Some(pos) = skip_trivia_pos(pat, i + 1, cur_x)
                    && bytes.get(pos) == Some(&b'?')
                    && let Some(q) = skip_trivia_pos(pat, pos + 1, cur_x)
                    && (pat[q..].starts_with("P=") || pat[q..].starts_with('('))
                {
                    return true;
                } else {
                    stack.push((cur_x, false));
                    i + 1
                }
            }
            b')' => {
                pop_group_x(&mut stack);
                i + 1
            }
            _ => i + 1,
        };
    }
    false
}
fn branch_bare_flags(branch: &str, mut x_mode: bool) -> (String, bool) {
    let (bytes, mut out, mut i) = (branch.as_bytes(), String::new(), 0);
    while i < bytes.len() {
        i = match bytes[i] {
            b'\\' => esc_next(branch, i),
            b'[' => skip_class(bytes, i).unwrap_or(bytes.len()),
            b'#' if x_mode => line_end(branch, i),
            b'(' => skip_inline_comment(branch, i).unwrap_or_else(|| {
                match parse_flag_header(branch, i, x_mode) {
                    Some(FlagHeader::Bare { end, next_x, .. }) => {
                        out.push_str(&branch[i..=end]);
                        x_mode = next_x;
                        end + 1
                    }
                    Some(FlagHeader::Scoped { .. }) => {
                        matching_paren_x(branch, i, x_mode).map_or(bytes.len(), |e| e + 1)
                    }
                    None => i + 1,
                }
            }),
            _ => i + 1,
        };
    }
    (out, x_mode)
}
/// Result of dropping pure zero-width branches from a pattern.
#[derive(Debug, PartialEq)]
pub(super) enum ConsumingPat {
    All,
    None,
    Filtered(String),
}
/// Strips pure zero-width alternatives from a closer pattern.
pub(super) fn consuming_pattern(pat: &str) -> ConsumingPat {
    filter_consuming(pat, 0, false, !has_backref(pat), true)
}
fn filter_sub(
    sub: &str,
    d: usize,
    xm: bool,
    cap: bool,
    top: bool,
    wrap: impl FnOnce(String) -> String,
) -> ConsumingPat {
    match filter_consuming(sub, d + 1, xm, cap, top) {
        ConsumingPat::Filtered(s) => ConsumingPat::Filtered(wrap(s)),
        other => other,
    }
}
fn filter_consuming(
    pat: &str,
    depth: usize,
    x_mode: bool,
    allow_cap: bool,
    top: bool,
) -> ConsumingPat {
    if depth >= MAX_CLOSER_DEPTH {
        return ConsumingPat::All;
    }
    let branches = split_alt_x(pat, x_mode);
    if branches.len() > 1 {
        let (mut kept, mut pending, mut changed, mut has_real) =
            (Vec::new(), String::new(), false, false);
        for (b, bx) in branches {
            let (b_flags, bx_end) = branch_bare_flags(b, bx);
            let res = if is_zero_width(b, 0, bx, true) {
                ConsumingPat::None
            } else {
                filter_consuming(b, depth + 1, bx, allow_cap, false)
            };
            match res {
                ConsumingPat::None => {
                    changed = true;
                    if !allow_cap && has_capture(b, bx) {
                        let nl = if bx_end { "\n" } else { "" };
                        kept.push(format!("{}(?!)(?:{b}{nl})", std::mem::take(&mut pending)));
                    }
                    pending.push_str(&b_flags);
                }
                ConsumingPat::All => {
                    has_real = true;
                    kept.push(format!("{}{b}", std::mem::take(&mut pending)));
                }
                ConsumingPat::Filtered(s) => {
                    (changed, has_real) = (true, true);
                    kept.push(format!("{}{s}", std::mem::take(&mut pending)));
                }
            }
        }
        return match (changed, has_real) {
            (false, _) => ConsumingPat::All,
            (true, false) => ConsumingPat::None,
            (true, true) => ConsumingPat::Filtered(kept.join("|")),
        };
    }
    if is_zero_width(pat, 0, x_mode, true) {
        return ConsumingPat::None;
    }
    let (flags, rest, x2) = split_leading_flags(pat, x_mode);
    let wrap = |s: String| {
        if flags.is_empty() {
            s
        } else {
            format!("{flags}{s}")
        }
    };
    let body = trim_x_trivia(rest, x2);
    if body.starts_with('(') && matching_paren_x(body, 0, x2) == Some(body.len() - 1) {
        if let Some(FlagHeader::Scoped {
            colon,
            delta,
            inner_x,
        }) = parse_flag_header(body, 0, x2)
        {
            let (plain, sub) = (!delta.any(), &body[colon + 1..body.len() - 1]);
            let f = |s| {
                wrap(if plain && top {
                    s
                } else {
                    format!("{}{s})", &body[..=colon])
                })
            };
            return filter_sub(sub, depth, inner_x, allow_cap, plain && top, f);
        }
        let inner = &body[1..body.len() - 1];
        if let Some(q) = inner.strip_prefix('?') {
            let named = q.starts_with("P<")
                || (q.starts_with('<') && !q.starts_with("<=") && !q.starts_with("<!"));
            if named && let Some(gt) = q.find('>') {
                let (hdr, sub) = (&body[..gt + 3], &q[gt + 1..]);
                return filter_sub(sub, depth, x2, allow_cap, false, |s| {
                    wrap(format!("{hdr}{s})"))
                });
            }
        } else {
            return filter_sub(inner, depth, x2, allow_cap, false, |s| {
                wrap(format!("({s})"))
            });
        }
    }
    ConsumingPat::All
}
pub(super) enum JsonStart {
    Ready,
    Wait,
    Buffer,
}
pub(super) fn check_json_start(
    close: &Closers,
    args: &ContentArgs,
    buf: &str,
    cut: usize,
    eof: bool,
) -> JsonStart {
    if args.string_delims.iter().any(|[o, _]| o.is_empty())
        || (close.is_extended() && (!args.string_delims.is_empty() || args.unquoted_keys))
    {
        return JsonStart::Buffer;
    }
    let (rest, hit) = (&buf[cut..], close.find_from_for(buf, cut, eof));
    let trimmed = rest.trim_start();
    let fb = |w| {
        if w {
            JsonStart::Wait
        } else {
            JsonStart::Buffer
        }
    };
    if !close.is_extended() {
        let ok = trimmed.as_bytes().first().is_some_and(|b| {
            matches!(
                b,
                b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
            )
        });
        return if ok {
            JsonStart::Ready
        } else {
            fb(hit.is_none())
        };
    }
    let Some(after) = trimmed
        .strip_prefix('{')
        .map(|s| s.trim_start_matches([' ', '\t', '\r', '\n']))
        .filter(|s| s.starts_with('"'))
    else {
        return fb(!eof && hit.is_none());
    };
    let need = rest.len() - after.len();
    if hit.is_some_and(|(at, _)| at <= cut + need) {
        JsonStart::Buffer
    } else if close.tail_hold(rest) >= rest.len() - need {
        fb(!eof)
    } else {
        JsonStart::Ready
    }
}
/// Selected tag boundary action against a block closer.
pub(super) struct TagHit {
    pub at: usize,
    pub drain: usize,
    pub done: bool,
    pub trim: bool,
}
/// Resolves value and block closer hits without consuming overlap.
pub(super) fn pick_tag_hit(
    val_hit: Option<(usize, usize)>,
    blk_hit: Option<(usize, usize)>,
    safe_end: usize,
    val_safe: usize,
    eof: bool,
) -> Option<TagHit> {
    let mk = |at, drain, done, trim| TagHit {
        at,
        drain,
        done,
        trim,
    };
    if let Some((at, len)) = val_hit {
        let end = at + len;
        if blk_hit.is_none_or(|(b, _)| end <= b) && (eof || blk_hit.is_some() || end <= safe_end) {
            return Some(mk(at, end, false, true));
        }
    }
    let (b_at, b_len) = blk_hit?;
    (eof || val_hit.is_some() || val_safe > b_at).then_some(())?;
    let (at, trim) = match val_hit {
        Some((v_at, _)) if v_at <= b_at => (v_at, true),
        _ => (b_at, false),
    };
    Some(mk(at, b_at + b_len, true, trim))
}
/// Caps safe emission before any held closer match.
pub(super) fn cap_tag_emit(
    buf: &str,
    emit: usize,
    val_hit: Option<(usize, usize)>,
    blk_hit: Option<(usize, usize)>,
    trim_nl: bool,
) -> usize {
    let mut out = emit;
    for (mut cap, _) in [val_hit, blk_hit].into_iter().flatten() {
        cap -= usize::from(trim_nl && cap > 0 && buf.as_bytes()[cap - 1] == b'\n');
        out = out.min(cap);
    }
    out
}
/// Finds the earliest match among literal and lookahead closers.
pub(super) fn find_closers(text: &str, closers: &[Closer]) -> Option<(usize, usize)> {
    find_closers_for(text, closers, true)
}
/// Finds a settled literal or lookahead match for streaming/EOF.
pub(super) fn find_closers_for(s: &str, cls: &[Closer], eof: bool) -> Option<(usize, usize)> {
    find_settled(s, cls, eof, |c| c.needle.as_str(), Closer::consumed_len)
}
/// Finds a settled literal match for streaming or EOF.
pub(super) fn find_literals_for(s: &str, lits: &[String], eof: bool) -> Option<(usize, usize)> {
    find_settled(s, lits, eof, String::as_str, String::len)
}
fn pick_settled<T>(
    text: &str,
    items: &[T],
    eof: bool,
    at_fn: impl Fn(usize, &T) -> Option<usize>,
    needle: impl Fn(&T) -> &str,
    len: impl Fn(&T) -> usize,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    for (idx, item) in items.iter().enumerate() {
        if let Some(at) = at_fn(idx, item)
            && best.is_none_or(|(b_at, _, _)| at < b_at)
        {
            best = Some((at, len(item), idx));
        }
    }
    let (best_at, best_len, best_idx) = best?;
    if !eof {
        for (idx, item) in items.iter().enumerate() {
            if let Some(hi) = best_at.checked_sub(usize::from(idx >= best_idx))
                && pending_at(text, needle(item), hi)
            {
                return None;
            }
        }
    }
    Some((best_at, best_len))
}
fn find_settled<T>(
    text: &str,
    items: &[T],
    eof: bool,
    needle: impl Fn(&T) -> &str,
    len: impl Fn(&T) -> usize,
) -> Option<(usize, usize)> {
    pick_settled(
        text,
        items,
        eof,
        |_, it| text.find(needle(it)),
        &needle,
        len,
    )
}
/// Incremental multi-closer scanner avoiding rescans of absent needles.
pub(super) struct CloserCursor<'a> {
    closers: &'a [Closer],
    text: &'a str,
    eof: bool,
    next: Vec<Option<usize>>,
}
impl<'a> CloserCursor<'a> {
    pub(super) fn new(closers: &'a [Closer], text: &'a str, eof: bool) -> Self {
        let next = closers
            .iter()
            .map(|c| text.find(c.needle.as_str()))
            .collect();
        Self {
            closers,
            text,
            eof,
            next,
        }
    }
    pub(super) fn next_from(&mut self, pos: usize) -> Option<(usize, usize)> {
        for (i, c) in self.closers.iter().enumerate() {
            if self.next[i].is_some_and(|a| a < pos) {
                self.next[i] = self.text[pos..].find(c.needle.as_str()).map(|r| pos + r);
            }
        }
        pick_settled(
            self.text,
            self.closers,
            self.eof,
            |i, _| self.next[i],
            |c| c.needle.as_str(),
            Closer::consumed_len,
        )
    }
}
fn pending_at(text: &str, needle: &str, hi: usize) -> bool {
    let max_len = needle.len().saturating_sub(1);
    let lo = text.len().saturating_sub(max_len);
    max_len > 0 && (lo..=hi).any(|p| text.is_char_boundary(p) && needle.starts_with(&text[p..]))
}
/// Longest suffix of `buf` that prefixes any trigger.
pub(super) fn tail_hold(buf: &str, needles: &[&str]) -> usize {
    let mut hold = 0;
    for needle in needles {
        let limit = buf.len().min(needle.len().saturating_sub(1));
        for len in (1..=limit).rev() {
            let start = buf.len() - len;
            if buf.is_char_boundary(start) && needle.starts_with(&buf[start..]) {
                hold = hold.max(len);
                break;
            }
        }
    }
    hold
}
pub(super) fn safe_value_emit(buf: &str, vc: &[&str], bc: &Closers, trim_nl: bool) -> usize {
    let emit = buf.len() - tail_hold(buf, vc).max(bc.tail_hold(buf));
    emit - usize::from(trim_nl && emit > 0 && buf.as_bytes()[emit - 1] == b'\n')
}
