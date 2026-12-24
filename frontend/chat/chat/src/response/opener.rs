//! Compiled block openers and fallback streaming strategies.
use super::ResponseParser;
pub(super) use super::class::self_delimiting_opener;
use super::class::{
    apply_flag_header, esc_next, has_forward_assert, has_forward_assert_x, inline_comment_end,
    is_backref_esc, is_escaped, line_end, matching_paren_x, pop_group_x, self_delimiting_before,
    skip_class, skip_inline_comment, skip_trivia_pos, split_alt_x, split_name_cap, unwrap_nc,
};
use super::closer::{Closer, Closers, StreamRule, find_literals_for, is_zero_width, tail_hold};
use super::eof_scan::EofPlan;
use super::opt_lit::{
    OptBranch, compile_opt_branches, compile_prefix_branches, has_inline_flags, opt_lit_scan,
};
use super::pattern::{
    literal_prefix, max_match_chars, opener_literal_opens, parse_block_closers, split_alt,
    split_leading_flags, split_literal_prefix, split_opt_prefix, stream_rule, unescape_lit,
};
use super::reply::Hit;
use super::spec::{BlockSpec, Strings};
use fancy_regex::{Captures, Regex};
use std::collections::BTreeMap;
use std::error::Error;
use std::sync::{Arc, OnceLock};
#[derive(Clone)]
pub(super) enum Opener {
    /// Any one of these strings.
    Literal(Vec<String>),
    Pattern {
        opt_prefix: Option<String>,
        prefix: String,
        lead_ws: bool,
        alt_opens: Vec<String>,
        fallback: FallbackOpener,
        self_delim: bool,
        unstable_right: bool,
        regex: Box<Regex>,
        eof: Arc<OnceLock<Box<EofPlan>>>,
    },
}
impl Opener {
    pub(super) fn compile(
        open: Option<Strings>,
        pattern: Option<String>,
        is_tool: bool,
        has_close: bool,
    ) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        if let Some(pat) = pattern {
            let regex = Box::new(Regex::new(&pat)?);
            let (opt_prefix, prefix, lead_ws, mut fallback) =
                FallbackOpener::compile_pattern(&pat, is_tool);
            if has_close && fallback == FallbackOpener::ZeroWidth {
                let (flags, body, _) = split_leading_flags(&pat, false);
                if !flags.contains(['i', 'm', 'x'])
                    && !needs_left_context(body)
                    && let Some((bs, false, _)) = parse_block_closers(body)
                {
                    fallback = FallbackOpener::Ordered(bs);
                } else if pat.contains("(?=") {
                    fallback = FallbackOpener::DeferEof;
                }
            }
            let alt_opens = if prefix.is_empty() && opt_prefix.is_none() {
                opener_literal_opens(&pat)
            } else {
                Vec::new()
            };
            let self_delim = self_delimiting_opener(&pat);
            return Ok(Some(Opener::Pattern {
                opt_prefix,
                prefix,
                lead_ws,
                alt_opens,
                fallback,
                self_delim,
                unstable_right: !self_delim && is_unstable_right(&pat),
                regex,
                eof: Arc::new(OnceLock::new()),
            }));
        }
        let mut opens = open.map(Strings::list).unwrap_or_default();
        opens.retain(|s| !s.is_empty());
        Ok((!opens.is_empty()).then_some(Opener::Literal(opens)))
    }
    pub(super) fn literal_opens(&self) -> &[String] {
        match self {
            Opener::Literal(o) | Opener::Pattern { alt_opens: o, .. } => o,
        }
    }
    /// Whether a byte-zero match cannot grow with more text.
    pub(super) fn is_self_delimiting(&self) -> bool {
        match self {
            Opener::Literal(o) => !o.iter().any(|a| {
                o.iter()
                    .any(|b| b.len() > a.len() && b.starts_with(a.as_str()))
            }),
            Opener::Pattern { self_delim, .. } => *self_delim,
        }
    }
    pub(super) fn is_unstable_right(&self) -> bool {
        match self {
            Opener::Literal(_) => false,
            Opener::Pattern { unstable_right, .. } => *unstable_right,
        }
    }
    /// The literals, or the pattern's source.
    pub(super) fn source(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { regex, .. } => vec![regex.as_str()],
        }
    }
    pub(super) fn triggers(&self) -> Vec<&str> {
        match self {
            Opener::Literal(opens) => opens.iter().map(String::as_str).collect(),
            Opener::Pattern { prefix, .. } if !prefix.is_empty() => vec![prefix.as_str()],
            Opener::Pattern { alt_opens, .. } => alt_opens.iter().map(String::as_str).collect(),
        }
    }
    pub(super) fn find_for(&self, text: &str, eof: bool) -> Option<(usize, usize)> {
        self.find_for_close(text, None, eof)
    }
    pub(super) fn find_for_close(
        &self,
        t: &str,
        c: Option<&Closers>,
        eof: bool,
    ) -> Option<(usize, usize)> {
        match self {
            Opener::Literal(opens) => find_literals_for(t, opens, eof),
            Opener::Pattern {
                opt_prefix: o,
                prefix: p,
                lead_ws: w,
                regex,
                fallback,
                ..
            } => {
                if *fallback == FallbackOpener::Prefix && !p.is_empty() {
                    let at = t.find(p.as_str())?;
                    return Some((if *w { t[..at].trim_end().len() } else { at }, 0));
                }
                fallback.find_for(regex, o.as_deref(), c, t, eof)
            }
        }
    }
    /// Trailing bytes held to match this opener across chunks.
    pub(super) fn hold(&self, buf: &str) -> usize {
        match self {
            Opener::Literal(o) => tail_hold(buf, &o.iter().map(String::as_str).collect::<Vec<_>>()),
            Opener::Pattern {
                opt_prefix: o,
                prefix: p,
                lead_ws: w,
                fallback: f,
                ..
            } => f.hold(buf, o.as_deref(), p, *w),
        }
    }
    pub(super) fn pending_start(&self, buf: &str) -> Option<usize> {
        self.pending_start_with(buf, None)
    }
    /// Earliest byte offset where an unresolved opener could start.
    pub(super) fn pending_start_with(&self, buf: &str, c: Option<&Closers>) -> Option<usize> {
        use FallbackOpener as F;
        match self {
            Opener::Literal(o) => find_literals_for(buf, o, false)
                .is_none()
                .then(|| hold_start(buf, &o.iter().map(String::as_str).collect::<Vec<_>>()))
                .flatten(),
            Opener::Pattern {
                opt_prefix: o,
                prefix: p,
                lead_ws: w,
                fallback: f,
                regex,
                ..
            } => {
                let opt = o.as_deref();
                match f {
                    F::OptLit(excl, bs) => opt_lit_scan(buf, opt, *excl, bs).1,
                    F::OptGeneral(_, _) if *w => {
                        let k = opt_gen_hold(buf, opt, p).map_or(0, |k| buf.len() - k);
                        let h = ws_hold(buf, k, true);
                        (h > 0).then_some(buf.len() - h)
                    }
                    F::OptGeneral(_, meta) => opt_gen_pending(regex, buf, opt, p, meta.as_deref()),
                    F::Prefix if !p.is_empty() => (!buf.contains(p.as_str()))
                        .then(|| ws_hold(buf, tail_hold(buf, &[p.as_str()]), *w))
                        .filter(|&h| h > 0)
                        .map(|h| buf.len() - h),
                    _ => f.pending_start(regex, c, buf),
                }
            }
        }
    }
    /// Earliest byte offset where a block closer can match.
    pub(super) fn min_close_offset(&self, text: &str) -> usize {
        let floor = text.chars().next().map_or(0, char::len_utf8);
        match self {
            Opener::Literal(o) => o
                .iter()
                .find(|s| text.starts_with(s.as_str()))
                .map_or(floor, String::len),
            Opener::Pattern {
                opt_prefix: None,
                prefix: p,
                lead_ws: w,
                regex,
                ..
            } if !p.is_empty() && !regex.as_str().contains("\\K") => {
                let ws = usize::from(*w) * (text.len() - text.trim_start().len());
                text[ws..].strip_prefix(p).map_or(floor, |_| ws + p.len())
            }
            Opener::Pattern { .. } => floor,
        }
    }
    /// Strips the opener at byte zero and returns captures.
    pub(super) fn strip<'a>(&self, block: &'a str) -> Option<(BTreeMap<String, String>, &'a str)> {
        match self {
            Opener::Literal(opens) => {
                let rest = opens.iter().find_map(|s| block.strip_prefix(s.as_str()))?;
                Some((BTreeMap::new(), rest))
            }
            Opener::Pattern { regex, .. } => {
                let caps = regex.captures(block).ok()??;
                let whole = caps.get(0).filter(|m| m.start() == 0 && m.end() > 0)?;
                Some((caps_map(regex, &caps), &block[whole.end()..]))
            }
        }
    }
}
pub(super) fn caps_map(regex: &Regex, caps: &Captures<'_>) -> BTreeMap<String, String> {
    let f = |n: &str| {
        caps.name(n)
            .map(|m| (n.to_string(), m.as_str().to_string()))
    };
    regex.capture_names().flatten().filter_map(f).collect()
}
fn is_unstable_right(pat: &str) -> bool {
    let ok = pat
        .strip_suffix(')')
        .and_then(|s| s.rfind("(?="))
        .is_some_and(|i| {
            !is_escaped(pat, i)
                && matching_paren_x(pat, i, false) == Some(pat.len() - 1)
                && !scan_pat_syntax(&format!("{}X", &pat[..i]), PatCheck::RightBound)
                && parse_block_closers(&pat[i + 3..pat.len() - 1]).is_some_and(|(bs, eof, _)| {
                    !eof && bs.iter().all(|c| c.consume && !c.needle.is_empty()) && {
                        let nx: Vec<_> =
                            bs.iter().filter_map(|c| c.needle.chars().next()).collect();
                        self_delimiting_before(&pat[..i], &nx)
                    }
                })
        });
    scan_pat_syntax(pat, PatCheck::RightBound) && !ok
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PatCheck {
    LeftContext,
    NegLeftContext,
    LeftBeforePrefix,
    SearchAnchor,
    KeepOut,
    RightBound,
    NegRightBound,
}
pub(super) fn next_char(s: &str, i: usize) -> usize {
    i + s[i..].chars().next().map_or(1, char::len_utf8)
}
pub(super) fn scan_pat_syntax(pat: &str, check: PatCheck) -> bool {
    scan_pat_syntax_x(pat, check, false)
}
pub(super) fn scan_pat_syntax_x(pat: &str, check: PatCheck, x: bool) -> bool {
    use PatCheck::*;
    let fb = check != SearchAnchor;
    (|| -> Option<bool> {
        let (bytes, mut stack, mut i) = (pat.as_bytes(), vec![(x, true)], 0);
        let is_left = matches!(check, LeftContext | LeftBeforePrefix);
        let is_nlc = check == NegLeftContext;
        let is_rb = matches!(check, RightBound | NegRightBound);
        while i < bytes.len() {
            let cur_x = stack.last().is_some_and(|t| t.0);
            i = match bytes[i] {
                b'\\' => {
                    let b1 = *bytes.get(i + 1)?;
                    let hit = match check {
                        LeftBeforePrefix => b"AGK".contains(&b1),
                        LeftContext | NegLeftContext => {
                            b"AbB<>GK".contains(&b1) || is_backref_esc(b1)
                        }
                        SearchAnchor => b1 == b'G',
                        KeepOut => b1 == b'K',
                        RightBound | NegRightBound => b"zZbB<>".contains(&b1) || is_backref_esc(b1),
                    };
                    if hit {
                        return Some(true);
                    }
                    esc_next(pat, i)
                }
                b'[' => skip_class(bytes, i)?,
                b'#' if cur_x => line_end(pat, i),
                b'^' if is_left || is_nlc => return Some(true),
                b'$' if is_rb => return Some(true),
                b'*' | b'+' | b'?' | b'}'
                    if is_rb
                        && skip_trivia_pos(pat, i + 1, cur_x)
                            .is_none_or(|p| bytes.get(p) == Some(&b'+')) =>
                {
                    return Some(true);
                }
                b'(' if pat[i..].starts_with("(?#") => inline_comment_end(pat, i)? + 1,
                b'(' => {
                    if let Some(next) = apply_flag_header(pat, i, &mut stack) {
                        next
                    } else {
                        let pos = skip_trivia_pos(pat, i + 1, cur_x)?;
                        stack.push((cur_x, false));
                        if bytes.get(pos) != Some(&b'?') {
                            i + 1
                        } else {
                            let q = skip_trivia_pos(pat, pos + 1, cur_x)?;
                            let rest = &pat[q..];
                            if rest.starts_with("<=") || rest.starts_with("<!") {
                                let neg = rest.starts_with("<!");
                                let bad_nrb = neg
                                    && check == NegRightBound
                                    && matching_paren_x(pat, i, cur_x).is_none_or(|e| {
                                        has_forward_assert_x(&pat[q + 2..e], cur_x)
                                    });
                                if is_left || bad_nrb || (is_nlc && neg) {
                                    return Some(true);
                                }
                                q + 2
                            } else if rest.starts_with(['=', '!', '>', '(']) {
                                let neg = is_nlc || check == NegRightBound;
                                if check == RightBound
                                    || (neg && !rest.starts_with('='))
                                    || (rest.starts_with('(') && is_left)
                                {
                                    return Some(true);
                                }
                                q + usize::from(!rest.starts_with('('))
                            } else if let Some(a) =
                                rest.strip_prefix("P<").or_else(|| rest.strip_prefix('<'))
                            {
                                q + 1 + usize::from(rest.starts_with("P<")) + a.find('>')? + 1
                            } else {
                                (!fb).then_some(q)?
                            }
                        }
                    }
                }
                b')' => (pop_group_x(&mut stack), i + 1).1,
                _ => i + 1,
            };
        }
        Some(false)
    })()
    .unwrap_or(fb)
}
/// Whether `pat` can inspect text before the match start.
pub(super) fn needs_left_context(pat: &str) -> bool {
    scan_pat_syntax(pat, PatCheck::LeftContext)
}
/// Metadata for narrowing left-context `OptGeneral` pending starts.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct LeftCtxMeta(usize, Option<String>, Option<usize>);
/// Streaming strategy for a fallback pattern opener.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum FallbackOpener {
    Prefix,
    OptLit(Option<char>, Vec<OptBranch>),
    OptGeneral(bool, Option<Box<LeftCtxMeta>>),
    ZeroWidth,
    Ordered(Vec<Closer>),
    SelfDelim,
    DeferEof,
}
impl FallbackOpener {
    pub(super) fn compile_pattern(
        pat: &str,
        is_tool: bool,
    ) -> (Option<String>, String, bool, Self) {
        let (opt_prefix, prefix, lead_ws) = split_opt_prefix(pat);
        let no_l = !scan_pat_syntax(pat, PatCheck::LeftBeforePrefix);
        if is_tool && opt_prefix.is_none() && !prefix.is_empty() && no_l {
            return (None, prefix, lead_ws, Self::Prefix);
        }
        let opt_gen = Self::OptGeneral(false, None);
        let rbound = is_tool && scan_pat_syntax(pat, PatCheck::RightBound);
        if needs_left_context(pat) {
            let base = Self::compile(pat);
            if base == Self::ZeroWidth || prefix.is_empty() {
                return (None, String::new(), false, base);
            }
            let m = (!lead_ws && opt_prefix.is_none())
                .then(|| left_ctx_meta(pat, !rbound))
                .flatten()
                .map(Box::new);
            return (opt_prefix, prefix, lead_ws, Self::OptGeneral(true, m));
        }
        let fallback = if opt_prefix.is_some() {
            (!lead_ws && !rbound)
                .then(|| compile_opt_branches(pat))
                .flatten()
                .map_or(opt_gen, |(e, b)| Self::OptLit(e, b))
        } else if prefix.is_empty() {
            Self::compile(pat)
        } else if has_forward_assert(pat) || has_inline_flags(pat) {
            (!lead_ws)
                .then(|| compile_prefix_branches(pat))
                .flatten()
                .map_or(opt_gen, |b| Self::OptLit(None, b))
        } else {
            Self::Prefix
        };
        (opt_prefix, prefix, lead_ws, fallback)
    }
    pub(super) fn compile(pat: &str) -> Self {
        let (flags, body, x_mode) = split_leading_flags(pat, false);
        let zw = split_alt_x(body, x_mode)
            .into_iter()
            .all(|(b, bx)| is_zero_width(b, 0, bx, true));
        if zw {
            return Self::ZeroWidth;
        }
        if !flags.contains(['i', 'm', 'x']) && !needs_left_context(body) {
            if let Some(bs) = parse_block_closers(body)
                .filter(|(bs, _, _)| bs.iter().any(|c| c.consume))
                .map(|(bs, _, _)| bs)
                .or_else(|| expand_name_lits(body))
            {
                return Self::Ordered(bs);
            }
            if self_delimiting_opener(pat) {
                return Self::SelfDelim;
            }
        }
        Self::DeferEof
    }
    pub(super) fn find_for(
        &self,
        re: &Regex,
        opt: Option<&str>,
        close: Option<&Closers>,
        t: &str,
        eof: bool,
    ) -> Option<(usize, usize)> {
        let f = || find_open_or_bare(re, close, t, eof);
        match self {
            Self::Prefix | Self::SelfDelim => f(),
            Self::OptLit(excl, bs) if !eof => opt_lit_scan(t, opt, *excl, bs).0.map(|a| (a, 0)),
            Self::OptLit(..) | Self::OptGeneral(..) | Self::DeferEof => eof.then(f).flatten(),
            Self::ZeroWidth => None,
            Self::Ordered(bs) => ordered_scan(bs, close, t, eof).0,
        }
    }
    pub(super) fn hold(&self, buf: &str, opt: Option<&str>, pre: &str, lead_ws: bool) -> usize {
        let sub = |p: Option<usize>| p.map_or(0, |p| buf.len() - p);
        match self {
            Self::ZeroWidth => 0,
            Self::DeferEof | Self::SelfDelim | Self::OptGeneral(true, _) => buf.len(),
            Self::Ordered(bs) => tail_hold(
                buf,
                &bs.iter().map(|c| c.needle.as_str()).collect::<Vec<_>>(),
            ),
            Self::OptLit(excl, bs) => sub(opt_lit_scan(buf, opt, *excl, bs).1),
            Self::OptGeneral(false, _) => ws_hold(buf, sub(opt_gen_hold(buf, opt, pre)), lead_ws),
            Self::Prefix if pre.is_empty() => 0,
            Self::Prefix => ws_hold(buf, tail_hold(buf, &[pre]), lead_ws),
        }
    }
    pub(super) fn pending_start(
        &self,
        re: &Regex,
        c: Option<&Closers>,
        buf: &str,
    ) -> Option<usize> {
        match self {
            Self::ZeroWidth | Self::Prefix | Self::OptLit(..) | Self::OptGeneral(..) => None,
            Self::DeferEof => (!buf.is_empty()).then_some(0),
            Self::SelfDelim => {
                (find_open_or_bare(re, c, buf, false).is_none() && !buf.is_empty()).then_some(0)
            }
            Self::Ordered(bs) => ordered_scan(bs, c, buf, false).1,
        }
    }
}
fn find_open_or_bare(
    re: &Regex,
    c: Option<&Closers>,
    t: &str,
    eof: bool,
) -> Option<(usize, usize)> {
    let mut pos = 0;
    while pos <= t.len() {
        let m = re.find_from_pos(t, pos).ok().flatten()?;
        if m.end() > m.start() {
            return Some((m.start(), 0));
        }
        let hit = c.and_then(|c| c.find_for(&t[m.start()..], eof));
        if let Some((_, len)) = hit.filter(|&(a, l)| a == 0 && l > 0) {
            return Some((m.start(), len));
        }
        (m.start() < t.len()).then_some(())?;
        pos = next_char(t, m.start());
    }
    None
}
fn ws_hold(buf: &str, keep: usize, lead_ws: bool) -> usize {
    let trim = || buf.len() - buf[..buf.len() - keep].trim_end().len();
    if lead_ws { trim() } else { keep }
}
fn ordered_scan(
    bs: &[Closer],
    c: Option<&Closers>,
    text: &str,
    eof: bool,
) -> (Option<(usize, usize)>, Option<usize>) {
    for (p, _) in text.char_indices() {
        let tail = &text[p..];
        for b in bs {
            if tail.starts_with(b.needle.as_str()) {
                if b.consume {
                    return (Some((p, 0)), None);
                }
                if let Some(c) = c {
                    match c.find_for(tail, eof) {
                        Some((0, l)) if l > 0 => return (Some((p, l)), None),
                        Some((0, _)) => {}
                        _ if !eof && c.pending_start(tail) == Some(0) => return (None, Some(p)),
                        _ => {}
                    }
                }
                break;
            }
            if !eof && b.needle.starts_with(tail) {
                return (None, Some(p));
            }
        }
    }
    (None, None)
}
fn hold_start(buf: &str, needles: &[&str]) -> Option<usize> {
    let h = tail_hold(buf, needles);
    (h > 0).then_some(buf.len() - h)
}
fn split_first_k(pat: &str) -> Option<(&str, &str)> {
    let (bytes, mut i) = (pat.as_bytes(), 0);
    while i < bytes.len() {
        i = match bytes[i] {
            b'\\' if bytes.get(i + 1) == Some(&b'K') => return Some((&pat[..i], &pat[i + 2..])),
            b'\\' => esc_next(pat, i),
            b'[' => skip_class(bytes, i)?,
            b'(' => skip_inline_comment(pat, i).unwrap_or(i + 1),
            _ => i + 1,
        };
    }
    None
}
fn left_ctx_meta(pat: &str, allow_probe: bool) -> Option<LeftCtxMeta> {
    if let Some((before_k, after_k)) = split_first_k(pat) {
        let pre_lit = unescape_lit(before_k).filter(|s| !s.is_empty())?;
        let k_suffix = (!scan_pat_syntax(after_k, PatCheck::KeepOut)
            && split_alt_x(after_k, false).len() == 1)
            .then(|| literal_prefix(after_k))
            .filter(|s| !s.is_empty());
        return Some(LeftCtxMeta(pre_lit.len(), k_suffix, None));
    }
    allow_probe.then_some(())?;
    let (_, after_prefix) = split_literal_prefix(pat);
    let need = match stream_rule(pat) {
        StreamRule::AfterEnd => 0,
        StreamRule::TrailingChars(n) => n,
        _ => return None,
    };
    let probe = max_match_chars(after_prefix).and_then(|m| m.checked_add(need))?;
    Some(LeftCtxMeta(0, None, Some(probe)))
}
pub(super) fn advance_chars(s: &str, from: usize, n: usize) -> Option<usize> {
    n.checked_sub(1).map_or(Some(from), |k| {
        s[from..]
            .char_indices()
            .nth(k)
            .map(|(o, c)| from + o + c.len_utf8())
    })
}
fn expand_name_lits(body: &str) -> Option<Vec<Closer>> {
    let (pre_raw, cap_raw, suf_raw) = split_name_cap(body)?;
    let (pre, suf) = (unescape_lit(pre_raw)?, unescape_lit(suf_raw)?);
    let mut out = Vec::new();
    for b in split_alt(unwrap_nc(cap_raw)) {
        let needle = format!("{pre}{}{suf}", unescape_lit(unwrap_nc(b))?);
        (!needle.is_empty()).then(|| out.push(Closer::consume(needle)))?;
    }
    (!out.is_empty()).then_some(out)
}
fn opt_gen_hold(buf: &str, opt: Option<&str>, prefix: &str) -> Option<usize> {
    let ns: Vec<_> = opt
        .into_iter()
        .chain((!prefix.is_empty()).then_some(prefix))
        .collect();
    ns.iter()
        .filter_map(|n| buf.find(n))
        .chain(hold_start(buf, &ns))
        .min()
}
fn opt_gen_pending(
    regex: &Regex,
    buf: &str,
    opt: Option<&str>,
    prefix: &str,
    meta: Option<&LeftCtxMeta>,
) -> Option<usize> {
    let Some(LeftCtxMeta(k_shift, k_suffix, probe_chars)) =
        meta.filter(|_| opt.is_none() && !prefix.is_empty())
    else {
        return opt_gen_hold(buf, opt, prefix);
    };
    let mut scan = 0;
    while let Some(rel) = buf[scan..].find(prefix) {
        let p = scan + rel;
        if *k_shift > 0 {
            let start = p + k_shift;
            if k_suffix.as_deref().is_none_or(|suf| {
                let tail = &buf[start..];
                tail.starts_with(suf) || suf.starts_with(tail)
            }) {
                return Some(start);
            }
        } else if let Some(need) = *probe_chars {
            let hit = |end| {
                regex
                    .find_from_pos(&buf[..end], p)
                    .ok()
                    .flatten()
                    .is_some_and(|m| m.start() == p && m.end() > p)
            };
            if advance_chars(buf, p + prefix.len(), need).is_none_or(hit) {
                return Some(p);
            }
        }
        scan = next_char(buf, p);
    }
    hold_start(buf, &[prefix]).map(|p| p + k_shift)
}
/// Unresolved candidate starts for each text-mode hit kind.
pub(super) fn pending_hits(
    p: &ResponseParser,
    tools: bool,
    buf: &str,
) -> [(Hit, Option<usize>); 7] {
    let tools = p.tool_calls.as_ref().filter(|_| tools);
    let calls = tools
        .and_then(|t| t.outer.as_ref())
        .filter(|[o, _]| !buf.contains(o.as_str()))
        .and_then(|[o, _]| hold_start(buf, &[o.as_str()]));
    let opt = |b: &Option<BlockSpec>| {
        b.as_ref()
            .and_then(|s| s.open.pending_start_with(buf, Some(&s.close)))
    };
    let end = p
        .content
        .as_ref()
        .and_then(|c| c.close.consuming_pending_start(buf));
    [
        (Hit::Stop, p.stops.pending_start(buf)),
        (Hit::Thinking, opt(&p.thinking)),
        (Hit::Content, opt(&p.content)),
        (Hit::End, end),
        (Hit::ToolCall, tools.and_then(|t| t.open.pending_start(buf))),
        (Hit::Calls, calls),
        (Hit::Close, p.content_close.pending_start(buf)),
    ]
}
/// Whether `found` is settled against all competing pending hits.
pub(super) fn hit_ready(
    found: Option<(usize, usize, Hit)>,
    pending: &[(Hit, Option<usize>); 7],
    other_safe: usize,
    eof: bool,
) -> bool {
    found.is_some_and(|(at, _, hit)| {
        eof || {
            let prio = pending.iter().position(|&(o, _)| o == hit).unwrap();
            let blk = |(i, &(_, p)): (usize, &(Hit, Option<usize>))| {
                p.is_some_and(|p| p < at || (p == at && i <= prio))
            };
            (hit != Hit::Stop || at <= other_safe) && !pending.iter().enumerate().any(blk)
        }
    })
}
/// Whether `body` may still grow into a JSON object.
pub(super) fn object_start(body: &str) -> bool {
    let body = body.trim_start();
    let parse = |t: &str| serde_json::from_str::<serde::de::IgnoredAny>(t);
    let open = |t: &str| parse(t).err().is_none_or(|e| e.is_eof());
    let cut = body.ends_with(['-', '+', '.', 'e', 'E', '\\']);
    body.is_empty()
        || (body.starts_with('{')
            && (open(body)
                || parse(body.trim_end()).is_ok()
                || (cut && ["0", "n"].iter().any(|m| open(&format!("{body}{m}"))))))
}
/// Start of a call header before the opener at `at`.
pub(super) fn head_start(spec: &BlockSpec, buf: &str, at: usize) -> usize {
    let Opener::Pattern {
        opt_prefix: Some(h),
        prefix: p,
        ..
    } = &spec.open
    else {
        return at;
    };
    let empty = |k| {
        spec.open
            .strip(&buf[k..at + p.len()])
            .is_some_and(|(_, r)| r.is_empty())
    };
    buf[..at]
        .rfind('<')
        .filter(|&k| buf[k..].starts_with(h.as_str()) && empty(k))
        .unwrap_or(at)
}
/// Trailing bytes that may still grow into a call opener.
pub(super) fn head_hold(spec: &BlockSpec, buf: &str) -> usize {
    let mut needles = spec.open.triggers();
    let Opener::Pattern {
        opt_prefix: Some(head),
        ..
    } = &spec.open
    else {
        return tail_hold(buf, &needles);
    };
    let _ = (!head.is_empty()).then(|| needles.push(head));
    let keep = tail_hold(buf, &needles);
    let Some(h) = buf.rfind(head.as_str()).filter(|_| !head.is_empty()) else {
        return keep;
    };
    let rest = &buf[h + head.len()..];
    let tail = &rest[rest.find('<').unwrap_or(rest.len())..];
    let ok = needles.iter().any(|n| n.starts_with(tail));
    if ok { keep.max(buf.len() - h) } else { keep }
}
