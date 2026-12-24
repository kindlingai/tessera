//! The literal text inside closer and tag regexes.
use super::class::{
    FlagHeader, esc_next, has_forward_assert, has_forward_assert_flat, has_forward_assert_x,
    inline_comment_end, is_backref_esc, legacy_needs_left_context, line_end, matching_paren_x,
    parse_brace_quant_x, parse_flag_header, pop_group_x, scan_flat, skip_class, skip_class_flat,
    skip_quant_suffix, skip_trivia_pos, split_alt_checked, split_alt_x, step_x_token,
    unescape_atom,
};
use super::closer::{Closer, StreamRule, is_zero_width};
use super::opener::needs_left_context;
use super::opt_lit::{has_bare_flags, has_inline_flags};
use fancy_regex::Regex;
/// Literal tag boundaries extracted from a `tags` body regex.
#[derive(Clone, Debug)]
pub(super) struct TagDelims {
    pub key_open: String,
    pub key_close: String,
    pub val_open: String,
    pub val_close: Vec<Closer>,
    pub trim_lead_nl: bool,
    pub trim_trail_nl: bool,
    pub key_nonempty: bool,
    pub key_forbid_nl: bool,
    pub has_type: bool,
    pub key_forbid: Option<char>,
    pub type_forbid: Option<char>,
    pub trim_key_lead: bool,
    pub trim_key_trail: bool,
}
impl TagDelims {
    /// Extracts literal delimiters from an allowlisted `key`/`value` regex.
    pub(super) fn from_pattern(pattern: &str) -> Option<Self> {
        let (rest, dotall) = strip_dotall_flag(pattern);
        let key_at = rest.find("(?P<key>")?;
        let ko = &rest[..key_at];
        let (raw_ko, trim_key_lead) = ko.strip_suffix("\\s*").map_or((ko, false), |r| (r, true));
        let (key_open, key_end) = (unescape_lit(raw_ko)?, matching_paren(rest, key_at)?);
        let (key_body, after_key) = (&rest[key_at + 8..key_end], &rest[key_end + 1..]);
        let val_at = after_key.find("(?P<value>")?;
        let m = &after_key[..val_at];
        let (mid, trim_key_trail) = m.strip_prefix("\\s*").map_or((m, false), |r| (r, true));
        let val_end = matching_paren(after_key, val_at)?;
        is_lazy_any(&after_key[val_at + 10..val_end], dotall).then_some(())?;
        fn strip_nl(s: &str) -> (&str, bool) {
            s.strip_suffix("\\n?").map_or((s, false), |r| (r, true))
        }
        let (key_close, val_open, trim_lead_nl, has_type, type_forbid) = if let Some(type_at) =
            mid.find("(?P<type>")
        {
            let type_end = matching_paren(mid, type_at)?;
            let kc = unescape_lit(&mid[..type_at])?;
            let (vo, nl) = strip_nl(&mid[type_end + 1..]);
            let vo = unescape_lit(vo)?;
            let (nonempty, tf) = allow_attr_body(&mid[type_at + 9..type_end], &vo)?;
            (!kc.is_empty() && !vo.is_empty() && nonempty).then_some(())?;
            (kc, vo, nl, true, Some(tf))
        } else if let Some((kc, vo)) = mid.split_once("\\s*") {
            let (vo, nl) = strip_nl(vo);
            let val_open = unescape_lit(vo)?;
            (!val_open.is_empty() && !val_open.starts_with(char::is_whitespace)).then_some(())?;
            (unescape_lit(kc)?, val_open, nl, false, None)
        } else {
            let (kc, nl) = strip_nl(mid);
            (unescape_lit(kc)?, String::new(), nl, false, None)
        };
        let (key_nonempty, key_forbid_nl, key_forbid) = if has_type {
            let (nonempty, kf) = allow_attr_body(key_body, &key_close)?;
            (nonempty, false, Some(kf))
        } else {
            let (nonempty, forbid_nl) = allow_key_body(key_body, &key_close, &val_open, dotall)?;
            (nonempty, forbid_nl, None)
        };
        let a = &after_key[val_end + 1..];
        (!has_top_level_alt(a)).then_some(())?;
        let (vc, trim_trail_nl) = a.strip_prefix("\\n?").map_or((a, false), |r| (r, true));
        let val_close = parse_literal_closers(vc)?;
        let ok = !key_open.is_empty() && !key_close.is_empty() && !val_close.is_empty();
        let nl = val_close.iter().any(|c| c.needle.starts_with('\n'));
        (ok && !((trim_lead_nl || trim_trail_nl) && nl)).then_some(Self {
            key_open,
            key_close,
            val_open,
            val_close,
            trim_lead_nl,
            trim_trail_nl,
            key_nonempty,
            key_forbid_nl,
            has_type,
            key_forbid,
            type_forbid,
            trim_key_lead,
            trim_key_trail,
        })
    }
    pub(super) fn clean_key<'a>(&self, r: &'a str) -> &'a str {
        let (a, b) = (self.trim_key_lead, self.trim_key_trail);
        let s = if a { r.trim_start() } else { r };
        if b { s.trim_end() } else { s }
    }
    pub(super) fn val_needles(&self) -> Vec<&str> {
        self.val_close.iter().map(|c| c.needle.as_str()).collect()
    }
}
/// Branch starts, branch literals, and whether a start can vary.
pub(super) fn branches(pat: &str) -> (Vec<String>, Vec<String>, bool) {
    let lc = needs_left_context(pat) || legacy_needs_left_context(pat) || has_inline_flags(pat);
    let mut st = (Vec::new(), Vec::new(), lc);
    collect_branches(pat, false, 0, &mut st);
    st
}
fn collect_branches(pat: &str, peek: bool, d: usize, st: &mut (Vec<String>, Vec<String>, bool)) {
    let Some(alts) = (d < MAX_CLOSER_DEPTH)
        .then(|| split_alt_checked(pat, false))
        .flatten()
    else {
        st.2 = true;
        return;
    };
    st.2 |= alts.iter().any(|t| t.1);
    for b in scan_flat(pat, None).1 {
        if let Some(inner) = strip_wrap(b, "(?:", true) {
            collect_branches(inner, peek, d + 1, st);
        } else if let Some(inner) = strip_wrap(b, "(?=", true) {
            st.2 |= !peek && literal_prefix(inner).is_empty();
            collect_branches(inner, true, d + 1, st);
        } else if b.starts_with("(?") {
            st.2 = true;
        } else {
            let p = literal_prefix(b);
            if p.is_empty() {
                st.2 = true;
            } else {
                st.0.push(p);
            }
            if !peek && let Some(lit) = unescape_lit(b).filter(|l| !l.is_empty()) {
                st.1.push(lit);
            }
        }
    }
}
pub(super) const MAX_CLOSER_DEPTH: usize = 16;
/// Parses an alternation of literal and `(?=literal)` closer branches.
pub(super) fn parse_literal_closers(pat: &str) -> Option<Vec<Closer>> {
    parse_closers_inner(pat, false).map(|t| t.0)
}
/// Parses literal/lookahead closer branches with optional `$` EOF close.
pub(super) fn parse_block_closers(pat: &str) -> Option<(Vec<Closer>, bool, bool)> {
    parse_closers_inner(pat, true)
}
fn parse_closers_inner(pat: &str, allow_eof: bool) -> Option<(Vec<Closer>, bool, bool)> {
    let mut st = (Vec::new(), false, true);
    collect_literal_closers(pat, false, allow_eof, 0, &mut st)?;
    (!st.0.is_empty()).then_some(st)
}
fn collect_literal_closers(
    pat: &str,
    pk: bool,
    eof: bool,
    depth: usize,
    st: &mut (Vec<Closer>, bool, bool),
) -> Option<()> {
    let (pat, depth) = strip_group_bounded(pat, depth)?;
    for branch in split_alt(pat) {
        let (b, d) = strip_group_bounded(branch, depth)?;
        if b == "$" {
            eof.then_some(())?;
            (st.1, st.2) = (true, false);
        } else if let Some(inner) = strip_wrap(b, "(?=", false) {
            (d + 1 < MAX_CLOSER_DEPTH).then_some(())?;
            st.2 &= !(pk || has_top_level_alt(inner) || inner.starts_with("(?"));
            collect_literal_closers(inner, true, eof, d + 1, st)?;
        } else if has_top_level_alt(b) {
            (d < MAX_CLOSER_DEPTH).then_some(())?;
            st.2 = false;
            collect_literal_closers(b, pk, eof, d, st)?;
        } else {
            let lit = unescape_lit(b).filter(|l| !l.is_empty())?;
            st.0.push((if pk { Closer::peek } else { Closer::consume })(lit));
        }
    }
    Some(())
}
/// Splits optional leading `\s*` and `(?:...)?` prefix from `pat`.
pub(super) fn split_opt_prefix(pat: &str) -> (Option<String>, String, bool) {
    let single = |s| split_alt_checked(s, false).is_some_and(|v| v.len() == 1);
    if !single(pat) {
        return (None, String::new(), false);
    }
    let (lead_ws, rest) = pat.strip_prefix("\\s*").map_or((false, pat), |r| (true, r));
    let prefix = literal_prefix(rest);
    if !prefix.is_empty() {
        return (None, prefix, lead_ws);
    }
    if let Some(FlagHeader::Scoped { colon, delta, .. }) = parse_flag_header(rest, 0, false)
        && !delta.any()
        && let Some(end) = matching_paren_x(rest, 0, false)
        && rest.as_bytes().get(end + 1) == Some(&b'?')
        && single(&rest[colon + 1..end])
        && single(&rest[end + 2..])
    {
        let (a, b) = (&rest[colon + 1..end], &rest[end + 2..]);
        let (o, r) = (literal_prefix(a), literal_prefix(b));
        if !o.is_empty() && !r.is_empty() {
            return (Some(o), r, lead_ws);
        }
    }
    (None, String::new(), false)
}
/// Consuming literal opens from a literal-branch opener alternation.
pub(super) fn opener_literal_opens(pat: &str) -> Vec<String> {
    let mut out = parse_literal_closers(pat).unwrap_or_default();
    out.retain(|c| c.consume);
    out.into_iter().map(|c| c.needle).collect()
}
fn paren_at(s: &str, a: usize, x: bool, flat: bool) -> Option<usize> {
    if flat {
        scan_flat(s, Some(a)).0
    } else {
        matching_paren_x(s, a, x)
    }
}
fn strip_wrap<'a>(s: &'a str, pre: &str, flat: bool) -> Option<&'a str> {
    let end = paren_at(s, 0, false, flat);
    (s.starts_with(pre) && end == Some(s.len() - 1)).then(|| &s[pre.len()..s.len() - 1])
}
fn strip_group_flat(mut s: &str) -> &str {
    while let Some(inner) = strip_wrap(s, "(?:", true) {
        s = inner;
    }
    s
}
fn strip_group_bounded(mut s: &str, mut depth: usize) -> Option<(&str, usize)> {
    while let Some(inner) = strip_wrap(s, "(?:", false) {
        (s, depth) = (inner, depth + 1);
        (depth < MAX_CLOSER_DEPTH).then_some(())?;
    }
    Some((s, depth))
}
/// Whether `s` contains an ungrouped top-level `|` alternative.
pub(super) fn has_top_level_alt(s: &str) -> bool {
    split_alt(s).len() > 1
}
/// Splits `s` on top-level unescaped `|` outside groups and classes.
pub(super) fn split_alt(s: &str) -> Vec<&str> {
    split_alt_x(s, false).into_iter().map(|t| t.0).collect()
}
/// Byte offset of the `)` matching `(` at `open_at`.
pub(super) fn matching_paren(s: &str, open_at: usize) -> Option<usize> {
    matching_paren_x(s, open_at, false)
}
/// Unescapes a regex fragment containing only literal characters.
pub(super) fn unescape_lit(s: &str) -> Option<String> {
    let (mut out, mut chars) = (String::with_capacity(s.len()), s.chars());
    while let Some(c) = chars.next() {
        if c == '\\' {
            out.push(unescape_atom(chars.next()?, false)?);
            continue;
        }
        (!"()[]{}.*+?|^$".contains(c)).then(|| out.push(c))?;
    }
    Some(out)
}
/// Splits leading literal text and remaining suffix from `pattern`.
pub(super) fn split_literal_prefix(pattern: &str) -> (String, &str) {
    let (mut out, mut i, mut last_start) = (String::new(), 0, 0);
    while let Some(c) = pattern[i..].chars().next() {
        let start = i;
        let (ch, next_i) = if c == '\\' {
            let Some((e, n)) = pattern[i + 1..]
                .chars()
                .next()
                .and_then(|x| unescape_atom(x, false).map(|e| (e, i + 1 + x.len_utf8())))
            else {
                break;
            };
            (e, n)
        } else if "()[]{}.*+?|^$".contains(c) {
            if c == '(' && !out.is_empty() {
                let (mut p, mut x, mut skipped) = (i, false, false);
                loop {
                    let Some(next) = skip_trivia_pos(pattern, p, x) else {
                        return (String::new(), pattern);
                    };
                    (skipped, p) = (skipped | (next > p), next);
                    let Some(FlagHeader::Bare { end, next_x, .. }) =
                        parse_flag_header(pattern, p, x)
                    else {
                        break;
                    };
                    (x, skipped, p) = (next_x, true, end + 1);
                }
                if skipped && matches!(pattern.as_bytes().get(p), Some(b'?' | b'*' | b'{')) {
                    out.pop();
                    return (out, &pattern[last_start..]);
                }
            }
            break;
        } else {
            (c, i + c.len_utf8())
        };
        if matches!(pattern.as_bytes().get(next_i), Some(b'?' | b'*' | b'{')) {
            break;
        }
        out.push(ch);
        (last_start, i) = (start, next_i);
    }
    (out, &pattern[i..])
}
/// Extracts the leading literal text from a regex pattern.
pub(super) fn literal_prefix(pattern: &str) -> String {
    split_literal_prefix(pattern).0
}
/// Determines when a regex closer match settles mid-stream.
pub(super) fn stream_rule(pat: &str) -> StreamRule {
    if let Some(guards) = parse_neg_guards(pat) {
        return StreamRule::NotPrefixes(guards);
    }
    (|| -> Option<StreamRule> {
        let (bytes, mut i, mut max_la) = (pat.as_bytes(), 0, 0usize);
        while i < bytes.len() {
            i = match bytes[i] {
                b'\\' => match *bytes.get(i + 1)? {
                    b if is_backref_esc(b) || matches!(b, b'z' | b'Z' | b'K' | b'G') => {
                        return None;
                    }
                    b'b' | b'B' | b'<' | b'>' => (max_la = max_la.max(1), i + 2).1,
                    _ => esc_next(pat, i),
                },
                b'[' => skip_class_flat(bytes, i)?,
                b'$' | b'|' | b'*' | b'+' | b'?' => return None,
                b'{' => fixed_brace(pat, i)?,
                b'(' if bytes.get(i + 1) == Some(&b'?') => {
                    if let Some(fh) = parse_flag_header(pat, i, false) {
                        let (next, xm) = match fh {
                            FlagHeader::Bare { end, delta, .. } => (end + 1, delta.xm),
                            FlagHeader::Scoped { colon, delta, .. } => (colon + 1, delta.xm),
                        };
                        (xm.is_none() && !pat[i..next].contains("(?#")).then_some(next)?
                    } else {
                        let end = scan_flat(pat, Some(i)).0?;
                        if matches!(bytes.get(i + 2..i + 4), Some(b"<=" | b"<!")) {
                            let b = &pat[i + 4..end];
                            let ok = !has_bare_flags(b, false) && !has_forward_assert(b);
                            (ok && !has_forward_assert_flat(b)).then_some(end + 1)?
                        } else if matches!(bytes.get(i + 2), Some(b'=' | b'!')) {
                            let body = &pat[i + 3..end];
                            (!has_bare_flags(body, false)).then_some(())?;
                            max_la = max_la.max(max_chars(body, false, false, 0, false)?);
                            end + 1
                        } else {
                            return None;
                        }
                    }
                }
                _ => i + 1,
            };
        }
        Some(match max_la {
            0 => StreamRule::AfterEnd,
            n => StreamRule::TrailingChars(n),
        })
    })()
    .unwrap_or(StreamRule::DeferEof)
}
/// Extracts literal guards from a fixed body plus trailing `(?!...)`.
fn parse_neg_guards(pat: &str) -> Option<Vec<String>> {
    let branches = scan_flat(strip_group_flat(pat), None).1;
    let b = (branches.len() == 1).then(|| strip_group_flat(branches[0]))?;
    let (bytes, mut i, mut depth) = (b.as_bytes(), 0, 0usize);
    while i < bytes.len() {
        i = match bytes[i] {
            b'\\' => esc_next(b, i),
            b'[' => skip_class_flat(bytes, i)?,
            b'(' if depth == 0 && b[i..].starts_with("(?!") => {
                let end = scan_flat(b, Some(i)).0?;
                (end + 1 == b.len() && is_fixed_consuming(&b[..i])).then_some(())?;
                let guards: Vec<String> = scan_flat(strip_group_flat(&b[i + 3..end]), None)
                    .1
                    .into_iter()
                    .map(|alt| unescape_lit(strip_group_flat(alt)).filter(|l| !l.is_empty()))
                    .collect::<Option<_>>()?;
                return (!guards.is_empty()).then_some(guards);
            }
            b'(' => (depth += 1, i + 1).1,
            b')' => (depth = depth.saturating_sub(1), i + 1).1,
            _ => i + 1,
        };
    }
    None
}
fn fixed_brace(s: &str, i: usize) -> Option<usize> {
    let ok = |t: &(usize, Option<usize>, usize)| {
        s.as_bytes().get(i + 1) != Some(&b',') && t.1 == Some(t.0) && !s[i..t.2].contains("(?#")
    };
    parse_brace_quant_x(s, i, false).filter(ok).map(|t| t.2)
}
/// Whether `body` consumes a fixed length without context assertions.
fn is_fixed_consuming(body: &str) -> bool {
    (|| -> Option<()> {
        (!body.is_empty()).then_some(())?;
        let (bytes, mut i) = (body.as_bytes(), 0);
        while i < bytes.len() {
            i = match bytes[i] {
                b'\\' => match bytes.get(i + 1) {
                    Some(&b) if !is_backref_esc(b) && !b"bB<>zZAGK".contains(&b) => {
                        esc_next(body, i)
                    }
                    _ => return None,
                },
                b'[' => skip_class_flat(bytes, i)?,
                b'^' | b'$' | b'|' | b'*' | b'+' | b'?' => return None,
                b'{' => fixed_brace(body, i)?,
                b'(' if bytes.get(i + 1) == Some(&b'?') => {
                    (bytes.get(i + 2) == Some(&b':')).then_some(i + 3)?
                }
                _ => i + 1,
            };
        }
        Some(())
    })()
    .is_some()
}
fn matches_empty(s: &str, xm: bool) -> Option<bool> {
    let (p, n) = if xm { ("(?x)", "\n") } else { ("", "") };
    let rx = Regex::new(&format!("{p}(?:{s}{n})")).ok()?;
    rx.is_match("").ok()
}
fn tail_is_zero_width(pat: &str, start: usize, stack: &[(bool, bool, bool, bool)]) -> bool {
    (|| -> Option<()> {
        let bytes = pat.as_bytes();
        let mut stk: Vec<(bool, bool)> = stack.iter().map(|&(x, s, _, _)| (x, s)).collect();
        let mut i = start;
        while i < bytes.len() {
            let cur_x = stk.last().is_some_and(|t| t.0);
            i = skip_trivia_pos(pat, i, cur_x)?;
            if i >= bytes.len() {
                return Some(());
            }
            (!matches!(bytes[i], b'?' | b'*' | b'+' | b'{')).then_some(())?;
            match bytes[i] {
                b'|' => {
                    if stk.len() <= 1 {
                        return Some(());
                    }
                    let target = stk.len() - 1;
                    while i < bytes.len() && stk.len() > target {
                        i = step_x_token(pat, i, &mut stk).0;
                    }
                    (stk.len() == target).then_some(())?;
                }
                b')' => {
                    (stk.len() > 1).then_some(())?;
                    pop_group_x(&mut stk);
                    i += 1;
                }
                b'^' | b'$' => i += 1,
                b'\\' => {
                    let ok = bytes.get(i + 1).is_some_and(|b| b"AzZbB<>".contains(b))
                        && bytes.get(i + 2) != Some(&b'{');
                    ok.then_some(())?;
                    i += 2;
                }
                b'(' => {
                    if let Some(FlagHeader::Bare { end, next_x, .. }) =
                        parse_flag_header(pat, i, cur_x)
                    {
                        stk.last_mut()?.0 = next_x;
                        i = end + 1;
                    } else {
                        let end = matching_paren_x(pat, i, cur_x)?;
                        let frag = &pat[i..=end];
                        let leak = parse_flag_header(pat, i, cur_x).is_none()
                            && has_bare_flags(frag, cur_x);
                        (is_zero_width(frag, 0, cur_x, true) && !leak).then_some(())?;
                        i = end + 1;
                    }
                }
                _ => return None,
            }
        }
        Some(())
    })()
    .is_some()
}
/// Builds a linear consuming superset and optional positive-lookahead superset.
pub(super) fn strip_zero_width(pat: &str) -> Option<(String, Option<String>)> {
    let mut dp = false;
    let sup = strip_zw_inner(pat, false, 0, false, &mut dp)?;
    let pos = dp
        .then(|| strip_zw_inner(pat, false, 0, true, &mut false))
        .flatten();
    Some((sup, pos))
}
fn strip_zw_inner(pat: &str, xm: bool, depth: usize, kp: bool, dp: &mut bool) -> Option<String> {
    (depth < MAX_CLOSER_DEPTH).then_some(())?;
    let (bytes, mut stack, mut i) = (pat.as_bytes(), vec![(xm, true, false, false)], 0);
    let mut out = String::with_capacity(pat.len());
    while i < bytes.len() {
        let cur_x = stack.last().is_some_and(|t| t.0);
        let (rep, next) = match bytes[i] {
            b'\\' => match *bytes.get(i + 1)? {
                b if is_backref_esc(b) || matches!(b, b'K' | b'G' | b'Q') => return None,
                b'b' | b'B' if bytes.get(i + 2) == Some(&b'{') => return None,
                b'A' | b'z' | b'Z' | b'b' | b'B' | b'<' | b'>' => (Some("(?:)"), i + 2),
                _ => (None, esc_next(pat, i)),
            },
            b'[' => (None, skip_class(bytes, i)?),
            b'#' if cur_x => (None, line_end(pat, i)),
            b'^' | b'$' => (Some("(?:)"), i + 1),
            b'|' => (stack.last_mut()?.2 = false, (None, i + 1)).1,
            b'*' | b'+' | b'?' | b'}' => {
                let pos = skip_trivia_pos(pat, i + 1, cur_x)?;
                (bytes.get(pos) != Some(&b'+')).then_some((None, i + 1))?
            }
            b'(' if pat[i..].starts_with("(?#") => (None, inline_comment_end(pat, i)? + 1),
            b'(' => match parse_flag_header(pat, i, cur_x) {
                Some(FlagHeader::Bare { end, next_x, .. }) => {
                    stack.last_mut()?.0 = next_x;
                    (None, end + 1)
                }
                Some(FlagHeader::Scoped { colon, inner_x, .. }) => {
                    stack.push((inner_x, true, false, false));
                    (None, colon + 1)
                }
                None => {
                    let pos = skip_trivia_pos(pat, i + 1, cur_x)?;
                    if bytes.get(pos) == Some(&b'?') {
                        let q = skip_trivia_pos(pat, pos + 1, cur_x)?;
                        let rest = &pat[q..];
                        if rest.starts_with("<=")
                            || rest.starts_with("<!")
                            || matches!(rest.as_bytes().first(), Some(b'=' | b'!'))
                        {
                            let end = matching_paren_x(pat, i, cur_x)?;
                            let body = &pat[q + 1 + usize::from(rest.starts_with('<'))..end];
                            (!has_bare_flags(body, cur_x)).then_some(())?;
                            if rest.starts_with('=') {
                                let nl = if cur_x { "\n" } else { "" };
                                let sub =
                                    |k, d: &mut bool| strip_zw_inner(body, cur_x, depth + 1, k, d);
                                if kp {
                                    let inner = sub(true, &mut false)?;
                                    if matches_empty(&inner, cur_x) != Some(true) {
                                        out.push_str(&format!("(?={inner}{nl})"));
                                        i = end + 1;
                                        continue;
                                    }
                                } else {
                                    let mut sub_dp = false;
                                    let promo = !stack.iter().any(|t| t.2)
                                        && tail_is_zero_width(pat, end + 1, &stack);
                                    match sub(false, &mut sub_dp)
                                        .map(|s| (matches_empty(&s, cur_x), s))
                                    {
                                        Some((Some(false), inner)) if promo => {
                                            *dp |= sub_dp;
                                            out.push_str(&format!("(?:{inner}{nl})"));
                                            let top = stack.last_mut()?;
                                            (top.2, top.3, i) = (true, true, end + 1);
                                            continue;
                                        }
                                        Some((Some(true), _)) if !sub_dp => {}
                                        _ => *dp = true,
                                    }
                                }
                            }
                            (Some("(?:)"), end + 1)
                        } else {
                            let after =
                                rest.strip_prefix("P<").or_else(|| rest.strip_prefix('<'))?;
                            let off = 1 + usize::from(rest.starts_with("P<")) + after.find('>')?;
                            stack.push((cur_x, false, false, false));
                            (None, q + off + 1)
                        }
                    } else {
                        stack.push((cur_x, false, false, false));
                        (None, i + 1)
                    }
                }
            },
            b')' => {
                if stack.len() > 1
                    && let Some((cx, sc, _, gp)) = stack.pop()
                    && let Some(top) = stack.last_mut()
                {
                    (top.0, top.2, top.3) = (if sc { top.0 } else { cx }, top.2 | gp, top.3 | gp);
                }
                (None, i + 1)
            }
            _ => (None, i + pat[i..].chars().next()?.len_utf8()),
        };
        out.push_str(rep.unwrap_or(&pat[i..next]));
        i = next;
    }
    Some(out)
}
/// Earliest UTF-8 end `>= lo_e` matching `sa` at `at`.
pub(super) fn sup_floor(
    sa: &Regex,
    buf: &str,
    at: usize,
    lo_e: usize,
    hi_e: Option<usize>,
) -> Option<usize> {
    let ok = |e: usize| sa.is_match(&buf[at..e]).unwrap_or(true);
    let hi0 = (lo_e <= buf.len()).then(|| hi_e.map_or(buf.len(), |h| h.min(buf.len())))?;
    if ok(lo_e) {
        return Some(lo_e);
    }
    (hi0 > lo_e && (hi_e.is_some() || ok(hi0))).then_some(())?;
    let (mut lo, mut hi, mut step) = (lo_e, hi0, 1usize);
    while step < hi0 - lo {
        let p = buf.ceil_char_boundary(lo + step);
        if p >= hi0 || ok(p) {
            hi = p.min(hi0);
            break;
        }
        (lo, step) = (p, step.saturating_mul(2));
    }
    if hi == hi0 {
        let prev = buf.floor_char_boundary(hi0 - 1);
        if prev <= lo || !ok(prev) {
            return Some(hi0);
        }
        hi = prev;
    }
    while lo < hi {
        let m = buf.floor_char_boundary(lo + (hi - lo) / 2);
        let mid = m.max(buf.ceil_char_boundary(lo + 1));
        if mid >= hi {
            break;
        }
        if ok(mid) { hi = mid } else { lo = mid }
    }
    Some(hi)
}
/// Whether `sup_anc.find` returns the max match end.
pub(super) fn sup_exact_max(pat: &str) -> bool {
    sup_exact_max_opt(pat).is_some()
}
fn sup_exact_max_opt(pat: &str) -> Option<()> {
    let (bs, mut stk, mut i) = (pat.as_bytes(), vec![(false, true)], 0);
    let (mut qs, mut opt, mut one, mut og) = (0u8, false, false, false);
    while i < bs.len() {
        let cx = stk.last().is_some_and(|t| t.0);
        i = skip_trivia_pos(pat, i, cx)?;
        if i >= bs.len() {
            break;
        }
        let b = bs[i];
        if b == b'(' {
            (i, one, og) = (sup_open(pat, i, cx, &mut stk)?, false, false);
            continue;
        }
        if matches!(b, b'*' | b'+' | b'?' | b'{') {
            i += if b == b'{' {
                pat[i + 1..].find('}')? + 2
            } else {
                1
            };
            let nx = skip_trivia_pos(pat, i, cx)?;
            (!matches!(bs.get(nx), Some(b'?' | b'+'))).then_some(())?;
            let gq = b == b'?' && og;
            (opt, qs) = (opt | gq, qs + u8::from(!gq));
            (qs <= 1 && (!opt || one || gq)).then_some(())?;
            (one, og) = (false, false);
            continue;
        }
        og = b == b')' && stk.len() == 2 && qs == 0 && !opt;
        let b1 = *bs.get(i + 1).unwrap_or(&0);
        let br = b"pPxuU".contains(&b1) && bs.get(i + 2) == Some(&b'{');
        let w = pat[i..].chars().next()?.len_utf8();
        (i, one) = match b {
            b'\\' if br => (i + 4 + pat[i + 3..].find('}')?, true),
            b'\\' => (esc_next(pat, i), !b"RXAzZbB<>KGkg123456789".contains(&b1)),
            b'[' => (skip_class(bs, i)?, true),
            b'|' => return None,
            b')' => (pop_group_x(&mut stk), (i + 1, false)).1,
            _ => (i + w, !matches!(b, b'^' | b'$')),
        };
    }
    Some(())
}
fn sup_open(pat: &str, i: usize, cx: bool, stk: &mut Vec<(bool, bool)>) -> Option<usize> {
    match parse_flag_header(pat, i, cx) {
        Some(FlagHeader::Bare { end, next_x, .. }) if !pat[i..=end].contains('U') => {
            stk.last_mut()?.0 = next_x;
            Some(end + 1)
        }
        Some(FlagHeader::Scoped { colon, inner_x, .. }) if !pat[i..=colon].contains('U') => {
            stk.push((inner_x, true));
            Some(colon + 1)
        }
        Some(_) => None,
        None => {
            let p = skip_trivia_pos(pat, i + 1, cx)?;
            stk.push((cx, false));
            if pat.as_bytes().get(p) != Some(&b'?') {
                return Some(i + 1);
            }
            let q = skip_trivia_pos(pat, p + 1, cx)?;
            let r = &pat[q..];
            let a = r.strip_prefix("P<").or_else(|| r.strip_prefix('<'))?;
            (!a.starts_with(['=', '!'])).then_some(())?;
            Some(q + 2 + usize::from(r.starts_with("P<")) + a.find('>')?)
        }
    }
}
/// Max chars matched by `pat`, or `None` if unbounded.
pub(super) fn max_match_chars(pat: &str) -> Option<usize> {
    max_match_chars_x(pat, false)
}
pub(super) fn max_match_chars_x(pat: &str, x: bool) -> Option<usize> {
    max_chars(pat, false, x, 0, true)
}
/// Max chars consumed by `pat` (ignoring lookarounds/anchors), or `None`.
pub(super) fn max_consume_chars(pat: &str) -> Option<usize> {
    max_chars(pat, true, false, 0, true)
}
fn max_chars(pat: &str, consume: bool, x: bool, depth: usize, ext: bool) -> Option<usize> {
    (depth < MAX_CLOSER_DEPTH).then_some(())?;
    let alts = if ext {
        split_alt_checked(pat, x)?
    } else {
        let v = scan_flat(pat, None).1;
        v.into_iter().map(|b| (b, false)).collect()
    };
    alts.into_iter().try_fold(0usize, |m, (b, bx)| {
        Some(m.max(branch_max_chars(b, consume, bx, depth, ext)?))
    })
}
fn branch_max_chars(s: &str, consume: bool, mut x: bool, depth: usize, ext: bool) -> Option<usize> {
    use FlagHeader::{Bare, Scoped};
    let (mut i, mut total, mut last, bs) = (0, 0usize, None::<usize>, s.as_bytes());
    let ok_flag = |at, end, xm: Option<bool>| ext || (xm.is_none() && !s[at..=end].contains("(?#"));
    while i < bs.len() {
        i = if ext { skip_trivia_pos(s, i, x)? } else { i };
        if i >= bs.len() {
            break;
        }
        if matches!(bs[i], b'*' | b'+') {
            return None;
        }
        if matches!(bs[i], b'?' | b'{') {
            let prev = last.take()?;
            let (w, next) = if bs[i] == b'?' {
                (prev, i + 1)
            } else {
                let (_, max, n) = parse_brace_quant_x(s, i, x)?;
                let b = &s[i + 1..n - 1];
                let hi = b.split_once(',').map_or(b, |t| t.1);
                (ext || (!b.contains('}') && hi.bytes().all(|c| c.is_ascii_digit())))
                    .then_some(())?;
                (prev.checked_mul(max?)?, n)
            };
            total = total.checked_add(w)?;
            i = next + usize::from(!ext && bs.get(next) == Some(&b'?'));
            if ext {
                i = skip_quant_suffix(s, next, x)?;
            } else if i > next && bs.get(i) == Some(&b'+') {
                return None;
            }
            continue;
        }
        if let Some(prev) = last.take() {
            total = total.checked_add(prev)?;
        }
        let (w, next) = match bs[i] {
            b'$' if !consume => return None,
            b'^' | b'$' => (None, i + 1),
            b'\\' => escape_width(s, i, consume, ext).map(|(w, n)| (Some(w), n))?,
            b'[' if ext => (Some(1), skip_class(bs, i)?),
            b'[' => (Some(1), skip_class_flat(bs, i)?),
            b'(' => match parse_flag_header(s, i, x) {
                Some(Bare { end, delta, next_x }) => {
                    (x, i) = (ok_flag(i, end, delta.xm).then_some(next_x)?, end + 1);
                    continue;
                }
                Some(Scoped {
                    colon: c,
                    delta: d,
                    inner_x: ix,
                }) => {
                    let e = ok_flag(i, c, d.xm).then(|| paren_at(s, i, x, !ext))??;
                    let g = max_chars(&s[c + 1..e], consume, ix, depth + 1, ext)?;
                    (Some(g), e + 1)
                }
                None => {
                    let e = paren_at(s, i, x, !ext)?;
                    (!has_bare_flags(&s[i + 1..e], x)).then_some(())?;
                    let g = group_max_chars(&s[i + 1..e], consume, x, depth + 1, ext)?;
                    (Some(g), e + 1)
                }
            },
            _ => (Some(1), i + s[i..].chars().next()?.len_utf8()),
        };
        (last, i) = (w, next);
    }
    last.map_or(Some(total), |prev| total.checked_add(prev))
}
fn group_max_chars(s: &str, consume: bool, x: bool, depth: usize, ext: bool) -> Option<usize> {
    let p = if ext { skip_trivia_pos(s, 0, x)? } else { 0 };
    if s.as_bytes().get(p) != Some(&b'?') {
        return max_chars(s, consume, x, depth, ext);
    }
    let q = p + 1;
    let r = &s[if ext { skip_trivia_pos(s, q, x)? } else { q }..];
    if let Some(b) = r.strip_prefix('=').or_else(|| r.strip_prefix('!')) {
        consume
            .then_some(0)
            .or_else(|| max_chars(b, false, x, depth, ext))
    } else if let Some(b) = r.strip_prefix("<=").or_else(|| r.strip_prefix("<!")) {
        let ok = !has_forward_assert_x(b, x) && (ext || !has_forward_assert_flat(b));
        (consume || ok).then_some(0)
    } else if let Some(a) = r.strip_prefix("P<").or_else(|| r.strip_prefix('<')) {
        max_chars(&a[a.find('>')? + 1..], consume, x, depth, ext)
    } else {
        None
    }
}
fn escape_width(s: &str, at: usize, consume: bool, ext: bool) -> Option<(usize, usize)> {
    let bs = s.as_bytes();
    let brace = |def: usize| match bs.get(at + 2) {
        Some(&b'{') => Some((1, at + 4 + s[at + 3..].find('}')?)),
        _ => (at + def <= bs.len() && s.is_char_boundary(at + def)).then_some((1, at + def)),
    };
    match *bs.get(at + 1)? {
        b'z' | b'Z' => consume.then_some((0, at + 2)),
        b if is_backref_esc(b) || matches!(b, b'K' | b'G' | b'Q') => None,
        b'A' => Some((0, at + 2)),
        b'b' | b'B' | b'<' | b'>' => Some((usize::from(!consume), at + 2)),
        b'p' | b'P' => brace(3),
        b'x' => brace(4),
        b'u' => brace(6),
        b'U' if ext => brace(10),
        b'U' if bs.get(at + 2) == Some(&b'{') => {
            let d = s[at + 3..].split_once('}')?.0;
            let ok = d.bytes().all(|b| b.is_ascii_digit()) && d.parse::<usize>().is_ok();
            ok.then_some((1, at + 4 + d.len()))
        }
        _ => Some((1, esc_next(s, at))),
    }
}
fn is_lazy_any(body: &str, dotall: bool) -> bool {
    body == r"[\s\S]*?" || (dotall && body == ".*?")
}
fn excl_class(body: &str) -> Option<(&str, bool)> {
    let r = body.strip_prefix("[^")?;
    [("]+?", true), ("]+", true), ("]*?", false), ("]*", false)]
        .into_iter()
        .find_map(|(k, n)| r.strip_suffix(k).map(|x| (x, n)))
}
fn allow_attr_body(body: &str, close: &str) -> Option<(bool, char)> {
    let (inner, nonempty) = excl_class(body)?;
    let ch = close.chars().next().filter(|c| !"\\[]-^\n".contains(*c))?;
    (inner.len() == ch.len_utf8() && inner.starts_with(ch)).then_some((nonempty, ch))
}
fn allow_key_body(body: &str, kc: &str, vo: &str, dotall: bool) -> Option<(bool, bool)> {
    if is_lazy_any(body, dotall) {
        return Some((false, false));
    }
    let (inner, nonempty) = vo.is_empty().then(|| excl_class(body)).flatten()?;
    let ch = kc.chars().next().filter(|c| !"\\[]-^\n".contains(*c))?;
    (kc.len() == ch.len_utf8()).then_some(())?;
    let nl = inner == format!("{ch}\\n") || inner == format!("\\n{ch}");
    (inner == kc || nl).then_some((nonempty, nl))
}
fn strip_dotall_flag(mut s: &str) -> (&str, bool) {
    let n = s.len();
    while let Some(r) = s.strip_prefix("(?s)") {
        s = r;
    }
    (s, s.len() != n)
}
/// Skips `(?x)` whitespace and comments.
pub(super) fn skip_x_trivia(s: &str) -> &str {
    skip_trivia_pos(s, 0, true).map_or("", |p| &s[p..])
}
/// Trims leading and trailing `(?x)` trivia and `(?#...)` comments.
pub(super) fn trim_x_trivia(s: &str, x_mode: bool) -> &str {
    let s = skip_trivia_pos(s, 0, x_mode).map_or("", |p| &s[p..]);
    let (mut stack, mut i, mut last) = (vec![(x_mode, true)], 0, 0);
    while i < s.len() {
        let (next, trivia) = step_x_token(s, i, &mut stack);
        (i, last) = (next, if trivia { last } else { next });
    }
    &s[..last]
}
/// Splits leading bare inline flag modifiers.
pub(super) fn split_leading_flags(s: &str, mut x: bool) -> (&str, &str, bool) {
    let mut cut = 0;
    while let Some(FlagHeader::Bare { end, next_x, .. }) =
        skip_trivia_pos(s, cut, x).and_then(|o| parse_flag_header(s, o, x))
    {
        (x, cut) = (next_x, end + 1);
    }
    (&s[..cut], &s[cut..], x)
}
