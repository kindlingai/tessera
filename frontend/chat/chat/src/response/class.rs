//! Character-class scanning and self-delimiting opener checks.
use super::pattern::{
    MAX_CLOSER_DEPTH, has_top_level_alt, matching_paren, split_alt, unescape_lit,
};
use fancy_regex::Regex;
pub(super) fn esc_next(s: &str, i: usize) -> usize {
    i + 1 + s[i + 1..].chars().next().map_or(0, char::len_utf8)
}
pub(super) fn line_end(s: &str, i: usize) -> usize {
    i + s[i..].find('\n').map_or(s.len() - i, |n| n + 1)
}
/// Whether `b` is `fancy-regex` x-mode whitespace.
pub(super) fn is_x_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}
/// Whether `b` starts a backreference escape (`\0`-`\9`, `\k`, `\g`).
pub(super) fn is_backref_esc(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'k' | b'g')
}
/// Byte offset past x-mode trivia and `(?#...)` comments.
pub(super) fn skip_trivia_pos(s: &str, mut i: usize, xm: bool) -> Option<usize> {
    let bs = s.as_bytes();
    while i < bs.len() {
        i = match bs[i] {
            b if xm && is_x_ws(b) => i + 1,
            b'#' if xm => line_end(s, i),
            b'(' if s[i..].starts_with("(?#") => inline_comment_end(s, i)? + 1,
            _ => break,
        };
    }
    Some(i)
}
/// Inline regex flag changes parsed from a `(?...)` header.
#[derive(Clone, Copy, Default)]
pub(super) struct FlagDelta {
    pub(super) ci: Option<bool>,
    pub(super) ml: Option<bool>,
    pub(super) xm: Option<bool>,
    pub(super) other: bool,
}
impl FlagDelta {
    pub(super) fn any(self) -> bool {
        self.ci.is_some() || self.ml.is_some() || self.xm.is_some() || self.other
    }
}
/// Parsed bare `(?flags)` or scoped `(?flags:...)` group header.
pub(super) enum FlagHeader {
    Bare {
        end: usize,
        delta: FlagDelta,
        next_x: bool,
    },
    Scoped {
        colon: usize,
        delta: FlagDelta,
        inner_x: bool,
    },
}
/// Parses a bare or scoped flag header starting at `(`.
pub(super) fn parse_flag_header(s: &str, open_at: usize, cur_x: bool) -> Option<FlagHeader> {
    let bytes = s.as_bytes();
    (bytes.get(open_at) == Some(&b'(') && !s[open_at..].starts_with("(?#")).then_some(())?;
    let pos = skip_trivia_pos(s, open_at + 1, cur_x)?;
    (bytes.get(pos) == Some(&b'?')).then_some(())?;
    let start = pos + 1;
    let (mut i, mut x, mut neg, mut d) = (start, cur_x, false, FlagDelta::default());
    loop {
        i = skip_trivia_pos(s, i, x)?;
        match *bytes.get(i)? {
            b'i' => d.ci = Some(!neg),
            b'm' => d.ml = Some(!neg),
            b'x' => (x, d.xm) = (!neg, Some(!neg)),
            b's' | b'U' => d.other = true,
            b'u' if !neg => d.other = true,
            b'-' if !neg => neg = true,
            b')' if i != start && !(neg && i == start + 1) => {
                return Some(FlagHeader::Bare {
                    end: i,
                    delta: d,
                    next_x: x,
                });
            }
            b':' if !(neg && i == start + 1) => {
                return Some(FlagHeader::Scoped {
                    colon: i,
                    delta: d,
                    inner_x: x,
                });
            }
            _ => return None,
        }
        i += 1;
    }
}
/// Applies a bare or scoped flag header to `stack`.
pub(super) fn apply_flag_header(s: &str, i: usize, stack: &mut Vec<(bool, bool)>) -> Option<usize> {
    match parse_flag_header(s, i, stack.last().is_some_and(|t| t.0))? {
        FlagHeader::Bare { end, next_x, .. } => {
            if let Some(t) = stack.last_mut() {
                t.0 = next_x;
            }
            Some(end + 1)
        }
        FlagHeader::Scoped { colon, inner_x, .. } => {
            (stack.push((inner_x, true)), Some(colon + 1)).1
        }
    }
}
/// Byte offset past a `[...]` class, handling POSIX and nesting.
pub(super) fn skip_class(bs: &[u8], start: usize) -> Option<usize> {
    (bs.get(start) == Some(&b'[')).then_some(())?;
    let enter = |p: usize| {
        let p = p + usize::from(bs.get(p) == Some(&b'^'));
        p + usize::from(bs.get(p) == Some(&b']'))
    };
    let (mut i, mut depth) = (enter(start + 1), 1usize);
    while i < bs.len() {
        match bs[i] {
            b'\\' => i += 2,
            b'[' => {
                if bs.get(i + 1) == Some(&b':') {
                    let s = i + 2 + usize::from(bs.get(i + 2) == Some(&b'^'));
                    let j = s + bs[s..]
                        .iter()
                        .take_while(|b| b.is_ascii_alphabetic())
                        .count();
                    if j > s && bs.get(j..j + 2) == Some(b":]") {
                        i = j + 2;
                        continue;
                    }
                }
                (depth, i) = (depth + 1, enter(i + 1));
            }
            b']' => {
                (depth, i) = (depth - 1, i + 1);
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => i += 1,
        }
    }
    None
}
pub(super) fn split_name_cap(pat: &str) -> Option<(&str, &str, &str)> {
    let (at, hdr) = match (pat.find("(?P<name>"), pat.find("(?<name>")) {
        (Some(a), Some(b)) if a <= b => (a, 9),
        (Some(a), None) => (a, 9),
        (_, Some(b)) => (b, 8),
        (None, None) => return None,
    };
    let end = matching_paren(pat, at)?;
    Some((&pat[..at], &pat[at + hdr..end], &pat[end + 1..]))
}
pub(super) fn unwrap_nc(mut s: &str) -> &str {
    while s.starts_with("(?:") && matching_paren(s, 0) == Some(s.len() - 1) {
        s = &s[3..s.len() - 1];
    }
    s
}
pub(super) fn single_excl_char(s: &str) -> Option<char> {
    let mut i = 0;
    let ch = class_char(s, &mut i)?;
    (i == s.len()).then_some(ch)
}
/// Whether a pattern opener freezes once matched.
pub(super) fn self_delimiting_opener(pat: &str) -> bool {
    unescape_lit(pat).is_some_and(|s| !s.is_empty())
        || split_name_cap(pat).is_some_and(|(pr, cr, sr)| {
            let (Some(pre), Some(suf)) = (unescape_lit(pr), unescape_lit(sr)) else {
                return false;
            };
            let cap = unwrap_nc(cr);
            cap_fixed_len(cap, 0).is_some_and(|n| !pre.is_empty() || n > 0 || !suf.is_empty())
                || suf.chars().next().is_some_and(|c| cap_excludes(cap, c, 0))
        })
}
fn strip_ws_lit(raw: &str) -> Option<(String, bool)> {
    let (lw, r) = raw.strip_prefix(r"\s*").map_or((false, raw), |r| (true, r));
    let (tw, core) = r.strip_suffix(r"\s*").map_or((false, r), |r| (true, r));
    let lit = unescape_lit(core)?;
    (!lw || (!lit.is_empty() && !lit.starts_with(char::is_whitespace))).then_some((lit, tw))
}
/// Whether `pat` is self-delimiting before a lookahead starting with `next`.
pub(super) fn self_delimiting_before(pat: &str, next: &[char]) -> bool {
    let no_ws = !next.is_empty() && next.iter().all(|c| !c.is_whitespace());
    let lit = || strip_ws_lit(pat).is_some_and(|(l, tw)| !l.is_empty() && (!tw || no_ws));
    self_delimiting_opener(pat)
        || lit()
        || (|| -> Option<bool> {
            let (pr, cr, sr) = split_name_cap(pat)?;
            let (pre, ptw) = strip_ws_lit(pr)?;
            let ws = (sr == r"\s*").then_some((String::new(), true));
            let (suf, stw) = ws.or_else(|| strip_ws_lit(sr))?;
            ((!ptw && !stw) || no_ws).then_some(())?;
            let cap = unwrap_nc(cr);
            let f = (!ptw).then(|| cap_fixed_len(cap, 0)).flatten();
            Some(if suf.is_empty() {
                f.is_some_and(|n| !pre.is_empty() || n > 0)
                    || (!next.is_empty() && next.iter().all(|&c| cap_excludes(cap, c, 0)))
            } else {
                let c0 = suf.chars().next();
                f.is_some()
                    || c0.is_some_and(|c| (!ptw || !c.is_whitespace()) && cap_excludes(cap, c, 0))
            })
        })() == Some(true)
}
/// Decodes a regex literal escape (`\n`, `\r`, `\t`, punctuation, x-space).
pub(super) fn unescape_atom(next: char, allow_space: bool) -> Option<char> {
    match next {
        'n' => Some('\n'),
        'r' => Some('\r'),
        't' => Some('\t'),
        ' ' if allow_space => Some(' '),
        '<' | '>' => None,
        o if o.is_ascii_punctuation() => Some(o),
        _ => None,
    }
}
/// Parses `{m}`, `{m,}`, `{m,n}`, `{,n}`, `{,}` respecting `x`/comment trivia.
pub(super) fn parse_brace_quant_x(
    s: &str,
    st: usize,
    x: bool,
) -> Option<(usize, Option<usize>, usize)> {
    let bs = s.as_bytes();
    (bs.get(st) == Some(&b'{')).then_some(())?;
    let num = |i: usize| {
        let j = i + bs[i..].iter().take_while(|b| b.is_ascii_digit()).count();
        (j > i).then(|| s[i..j].parse::<usize>().ok().map(|v| (v, j)))?
    };
    let p = skip_trivia_pos(s, st + 1, x)?;
    let (lo, p) = match num(p) {
        Some((v, j)) => (v, skip_trivia_pos(s, j, x)?),
        None if bs.get(p) == Some(&b',') => (0, p),
        None => return None,
    };
    match *bs.get(p)? {
        b'}' => Some((lo, Some(lo), p + 1)),
        b',' => {
            let q = skip_trivia_pos(s, p + 1, x)?;
            if bs.get(q) == Some(&b'}') {
                return Some((lo, None, q + 1));
            }
            let (hi, j) = num(q)?;
            let r = skip_trivia_pos(s, j, x)?;
            (bs.get(r) == Some(&b'}') && lo <= hi).then_some((lo, Some(hi), r + 1))
        }
        _ => None,
    }
}
/// Byte offset past optional lazy `?` and/or possessive `+` quantifier suffixes.
pub(super) fn skip_quant_suffix(s: &str, after: usize, x: bool) -> Option<usize> {
    let bs = s.as_bytes();
    let nx = skip_trivia_pos(s, after, x)?;
    Some(match bs.get(nx) {
        Some(&b'?') => nx + 1 + usize::from(bs.get(nx + 1) == Some(&b'+')),
        Some(&b'+') => nx + 1,
        _ => after,
    })
}
fn parse_brace_quant(s: &str, start: usize, exact: bool) -> Option<(usize, usize)> {
    let (lo, hi, end) = parse_brace_quant_x(s, start, false)?;
    (!exact || hi == Some(lo)).then_some((lo, skip_quant_suffix(s, end, false)?))
}
fn valid_single_class(atom: &str) -> bool {
    let s = atom.strip_prefix("[^").or_else(|| atom.strip_prefix('['));
    s.and_then(|s| s.strip_suffix(']')).is_some_and(scan_class)
}
fn valid_atom_re(atom: &str) -> bool {
    Regex::new(&format!(r"\A(?:{atom})\z")).is_ok()
}
/// Whether `s` is a single-character regex atom.
pub(super) fn single_char_atom(s: &str) -> bool {
    matches!(s, r"\w" | r"\d" | r"\s" | r"\S" | r"\W" | r"\D")
        || parse_prop(s, 0).is_some_and(|(_, _, next)| next == s.len())
        || valid_single_class(s)
        || unescape_lit(s).is_some_and(|l| l.chars().count() == 1)
}
fn is_class_op(s: &str) -> bool {
    s.starts_with("&&") || s.starts_with("~~") || s.starts_with("--")
}
/// Expands a small positive character class into literals.
fn expand_small_class(atom: &str) -> Option<Vec<String>> {
    let cls = (!atom.starts_with("[^")).then(|| atom.strip_prefix('[')?.strip_suffix(']'))??;
    let (mut out, mut i, mut prev) = (Vec::new(), 0, None);
    while i < cls.len() {
        let rest = &cls[i..];
        (!is_class_op(rest) && !rest.starts_with('[')).then_some(())?;
        if rest.starts_with('-') && i > 0 && i + 1 < cls.len() {
            i += 1;
            let (lo, hi) = (prev.take()?, class_char(cls, &mut i)?);
            (lo <= hi).then_some(())?;
            for cp in (u32::from(lo) + 1)..=u32::from(hi) {
                out.push(char::from_u32(cp)?.to_string());
                (out.len() <= 16).then_some(())?;
            }
            continue;
        }
        let ch = class_range_char(cls, &mut i)?;
        out.push(ch.to_string());
        (out.len() <= 16).then_some(())?;
        prev = Some(ch);
    }
    (!out.is_empty()).then_some(out)
}
fn find_open_meta(s: &str) -> Option<(usize, u8)> {
    let (bytes, mut i) = (s.as_bytes(), 0);
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i = esc_next(s, i),
            b'(' | b'[' => return Some((i, bytes[i])),
            _ => i += 1,
        }
    }
    None
}
/// Expands a pure literal/class/non-capturing alternation fragment.
pub(super) fn expand_pure_lits(s: &str, depth: usize) -> Option<Vec<String>> {
    (depth < MAX_CLOSER_DEPTH).then_some(())?;
    if has_top_level_alt(s) {
        let mut out = Vec::new();
        for b in split_alt(s) {
            out.extend(expand_pure_lits(b, depth + 1)?);
            (out.len() <= 64).then_some(())?;
        }
        return Some(out);
    }
    let Some((open, ch)) = find_open_meta(s) else {
        return unescape_lit(s).map(|l| vec![l]);
    };
    let pre = unescape_lit(&s[..open])?;
    let (mid, after) = if ch == b'[' {
        let end = skip_class(s.as_bytes(), open)?;
        (expand_small_class(&s[open..end])?, &s[end..])
    } else if s[open..].starts_with("(?:") {
        let end = matching_paren(s, open)?;
        let m = expand_pure_lits(&s[open + 3..end], depth + 1)?;
        (m, &s[end + 1..])
    } else {
        return None;
    };
    let suf = expand_pure_lits(after, depth + 1)?;
    (mid.len().checked_mul(suf.len())? <= 64).then_some(())?;
    let pre = pre.as_str();
    Some(
        mid.iter()
            .flat_map(|m| suf.iter().map(move |sf| format!("{pre}{m}{sf}")))
            .collect(),
    )
}
/// Whether odd backslashes precede `pos`.
pub(super) fn is_escaped(s: &str, pos: usize) -> bool {
    s[..pos].bytes().rev().take_while(|&b| b == b'\\').count() % 2 == 1
}
/// Strips a trailing unescaped `+` or `*` quantifier.
pub(super) fn strip_trailing_quant(s: &str, q: u8) -> Option<&str> {
    let (bs, n) = (s.as_bytes(), s.len());
    let two = n >= 2 && bs[n - 2] == q && matches!(bs[n - 1], b'+' | b'?') && !is_escaped(s, n - 2);
    let one = n >= 1 && bs[n - 1] == q && !is_escaped(s, n - 1);
    let cut = two.then(|| n - 2).or_else(|| one.then(|| n - 1))?;
    let base = &s[..cut];
    let prev = base.chars().next_back()?;
    let ok = is_escaped(base, base.len() - prev.len_utf8()) || !"*?+}|(^$".contains(prev);
    ok.then_some(base)
}
/// Strips a trailing unescaped `+` quantifier.
pub(super) fn strip_trailing_plus(s: &str) -> &str {
    strip_trailing_quant(s, b'+').unwrap_or(s)
}
fn cap_fixed_len(cap: &str, depth: usize) -> Option<usize> {
    (depth < MAX_CLOSER_DEPTH).then_some(())?;
    if has_top_level_alt(cap) {
        let mut it = split_alt(cap)
            .into_iter()
            .map(|b| cap_fixed_len(b, depth + 1));
        let first = it.next()??;
        return it.all(|x| x == Some(first)).then_some(first);
    }
    let (bytes, mut i, mut total) = (cap.as_bytes(), 0, 0usize);
    while i < bytes.len() {
        let (atom_len, next_i) = match bytes[i] {
            b'[' => {
                let end = skip_class(bytes, i)?;
                let atom = &cap[i..end];
                (valid_single_class(atom) && valid_atom_re(atom)).then_some((1, end))?
            }
            b'(' if cap[i..].starts_with("(?:") || cap[i..].starts_with("(?>") => {
                let end = matching_paren(cap, i)?;
                (cap_fixed_len(&cap[i + 3..end], depth + 1)?, end + 1)
            }
            b'(' => return None,
            b'\\' => match parse_prop(cap, i) {
                Some((_, _, n)) => valid_atom_re(&cap[i..n]).then_some((1, n))?,
                None => match cap[i + 1..].chars().next()? {
                    'n' | 'r' | 't' | 'w' | 'd' | 's' | 'S' | 'W' | 'D' => (1, i + 2),
                    o if o.is_ascii_punctuation() && !matches!(o, '<' | '>') => {
                        (1, i + 1 + o.len_utf8())
                    }
                    _ => return None,
                },
            },
            _ => {
                let ch = cap[i..].chars().next()?;
                (!"^$()[]|?*+{}".contains(ch)).then_some((1, i + ch.len_utf8()))?
            }
        };
        i = next_i;
        let mult = match bytes.get(i) {
            Some(b'+' | b'*' | b'?') => return None,
            Some(b'{') => {
                let (m, end) = parse_brace_quant(cap, i, true)?;
                (i = end, m).1
            }
            _ => 1,
        };
        total = total.checked_add(atom_len.checked_mul(mult)?)?;
    }
    Some(total)
}
fn cap_excludes(cap: &str, first: char, depth: usize) -> bool {
    (|| -> Option<()> {
        (depth < MAX_CLOSER_DEPTH && !cap.is_empty()).then_some(())?;
        if has_top_level_alt(cap) {
            let f = |b: &str| !b.is_empty() && cap_excludes(b, first, depth + 1);
            return split_alt(cap).into_iter().all(f).then_some(());
        }
        let (bytes, mut i) = (cap.as_bytes(), 0);
        while i < bytes.len() {
            i = match bytes[i] {
                b'[' => skip_class(bytes, i).filter(|&e| {
                    valid_single_class(&cap[i..e]) && atom_excludes_re(&cap[i..e], first)
                })?,
                b'(' if cap[i..].starts_with("(?:") || cap[i..].starts_with("(?>") => {
                    let end = matching_paren(cap, i)?;
                    cap_excludes(&cap[i + 3..end], first, depth + 1).then_some(end + 1)?
                }
                b'(' => return None,
                b'\\' => match parse_prop(cap, i) {
                    Some((_, _, n)) => atom_excludes_re(&cap[i..n], first).then_some(n)?,
                    None => match cap[i + 1..].chars().next()? {
                        'w' | 'd' | 's' | 'S' | 'W' | 'D' => {
                            atom_excludes_re(&cap[i..i + 2], first).then_some(i + 2)?
                        }
                        c => unescape_atom(c, false)
                            .filter(|&ch| ch != first)
                            .map(|_| i + 1 + c.len_utf8())?,
                    },
                },
                _ => {
                    let ch = cap[i..].chars().next()?;
                    (!".^$()[]|?*+{}".contains(ch) && ch != first).then_some(i + ch.len_utf8())?
                }
            };
            i = match bytes.get(i) {
                Some(b'+' | b'*' | b'?') => skip_quant_suffix(cap, i + 1, false)?,
                Some(b'{') => parse_brace_quant(cap, i, false)?.1,
                _ => i,
            };
        }
        Some(())
    })()
    .is_some()
}
fn atom_excludes_re(atom: &str, first: char) -> bool {
    let mut buf = [0u8; 4];
    let ch = first.encode_utf8(&mut buf);
    let r = Regex::new(&format!(r"\A(?:{atom})\z")).ok();
    r.and_then(|re| re.is_match(ch).ok()) == Some(false)
}
fn scan_class(cls: &str) -> bool {
    (|| -> Option<()> {
        let (mut i, mut prev) = (0, None);
        while i < cls.len() {
            let rest = &cls[i..];
            (!is_class_op(rest)).then_some(())?;
            if rest.starts_with("[:") {
                (i, prev) = (parse_posix(cls, i)?.2, None);
            } else if rest.starts_with('-') && i > 0 && i + 1 < cls.len() {
                i += 1;
                (prev.take()? <= class_char(cls, &mut i)?).then_some(())?;
            } else if let Some(ab) = rest.strip_prefix('\\')
                && let Some(n) = parse_prop(cls, i)
                    .map(|t| t.2)
                    .or_else(|| ab.starts_with(|c| "wdsWDS".contains(c)).then_some(i + 2))
            {
                (i, prev) = (n, None);
            } else {
                prev = Some(class_range_char(cls, &mut i)?);
            }
        }
        (!cls.is_empty()).then_some(())
    })()
    .is_some()
}
fn class_range_char(cls: &str, i: &mut usize) -> Option<char> {
    cls[*i..]
        .starts_with('-')
        .then(|| (*i += 1, '-').1)
        .or_else(|| class_char(cls, i))
}
pub(super) fn class_char(s: &str, i: &mut usize) -> Option<char> {
    let rest = s.get(*i..).filter(|r| !is_class_op(r))?;
    match rest.chars().next()? {
        '\\' => {
            let next = rest[1..].chars().next()?;
            (*i += 1 + next.len_utf8(), Some(unescape_atom(next, false)?)).1
        }
        '[' | ']' | '-' => None,
        o => (*i += o.len_utf8(), Some(o)).1,
    }
}
fn parse_posix(s: &str, i: usize) -> Option<(bool, &str, usize)> {
    const N: &str =
        "alnum alpha ascii blank cntrl digit graph lower print punct space upper word xdigit";
    let rest = s.get(i..)?.strip_prefix("[:")?;
    let (neg, body) = rest.strip_prefix('^').map_or((false, rest), |b| (true, b));
    let end = body.find(":]")?;
    let name = &body[..end];
    N.split(' ')
        .any(|n| n == name)
        .then_some((neg, name, i + 4 + usize::from(neg) + end))
}
fn parse_prop(s: &str, i: usize) -> Option<(bool, &str, usize)> {
    let bs = s.as_bytes();
    (bs.get(i) == Some(&b'\\')).then_some(())?;
    let mut neg = match bs.get(i + 1)? {
        b'p' => false,
        b'P' => true,
        _ => return None,
    };
    if bs.get(i + 2) == Some(&b'{') {
        let rel = s[i + 3..].find('}')?;
        let raw = &s[i + 3..i + 3 + rel];
        let n = raw.strip_prefix('^').map_or(raw, |x| (neg = !neg, x).1);
        let ok = |b: u8| b.is_ascii_alphanumeric() || b"_-=: ".contains(&b);
        return (!n.is_empty() && n.bytes().all(ok)).then_some((neg, n, i + 4 + rel));
    }
    s.get(i + 2..)?
        .chars()
        .next()
        .filter(char::is_ascii_alphabetic)
        .map(|_| (neg, &s[i + 2..i + 3], i + 3))
}
pub(super) fn inline_comment_end(s: &str, open_at: usize) -> Option<usize> {
    s[open_at..].starts_with("(?#").then_some(())?;
    let (bytes, mut i) = (s.as_bytes(), open_at + 3);
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i = esc_next(s, i),
            b')' => return Some(i),
            _ => i += 1,
        }
    }
    None
}
/// Byte offset past a `(?#...)` inline comment starting at `at`.
pub(super) fn skip_inline_comment(s: &str, at: usize) -> Option<usize> {
    s[at..]
        .starts_with("(?#")
        .then(|| inline_comment_end(s, at).map_or(s.len(), |e| e + 1))
}
pub(super) fn pop_group_x(stack: &mut Vec<(bool, bool)>) {
    if stack.len() > 1
        && let Some((child_x, false)) = stack.pop()
        && let Some(top) = stack.last_mut()
    {
        top.0 = child_x;
    }
}
/// Advances one token while tracking `(?x)` group state.
pub(super) fn step_x_token(s: &str, i: usize, stk: &mut Vec<(bool, bool)>) -> (usize, bool) {
    let (bs, cx) = (s.as_bytes(), stk.last().is_some_and(|t| t.0));
    match bs[i] {
        b'\\' => (esc_next(s, i), false),
        b'[' => (skip_class(bs, i).unwrap_or(bs.len()), false),
        b'#' if cx => (line_end(s, i), true),
        b if cx && is_x_ws(b) => (i + 1, true),
        b'(' => skip_inline_comment(s, i)
            .map(|n| (n, true))
            .or_else(|| apply_flag_header(s, i, stk).map(|n| (n, false)))
            .unwrap_or_else(|| (stk.push((cx, false)), (i + 1, false)).1),
        b')' => (pop_group_x(stk), (i + 1, false)).1,
        _ => (i + s[i..].chars().next().map_or(1, char::len_utf8), false),
    }
}
fn known_q_group(s: &str, open_at: usize, cur_x: bool) -> bool {
    let pats = ["<=", "<!", "=", "!", ">", "(", "P=", "P<", "<"];
    skip_trivia_pos(s, open_at + 1, cur_x).is_some_and(|pos| {
        s.as_bytes().get(pos) != Some(&b'?')
            || skip_trivia_pos(s, pos + 1, cur_x)
                .is_some_and(|q| pats.iter().any(|p| s[q..].starts_with(p)))
    })
}
fn scan_x(s: &str, open: Option<usize>, xm: bool) -> (Option<usize>, Vec<(&str, bool)>, bool) {
    let (bs, mut stk, mut i) = (s.as_bytes(), vec![(xm, true)], open.unwrap_or(0));
    let (mut out, mut start, mut bx, mut ok) = (Vec::new(), 0, xm, true);
    while i < bs.len() {
        let cx = stk.last().map_or(xm, |t| t.0);
        if bs[i] == b'|' && open.is_none() && stk.len() == 1 {
            out.push((&s[start..i], bx));
            (start, bx, i) = (i + 1, cx, i + 1);
            continue;
        }
        if open == Some(i) && bs[i] == b'(' {
            let (nx, sc, ni) = match parse_flag_header(s, i, cx) {
                Some(FlagHeader::Scoped { colon, inner_x, .. }) => (inner_x, true, colon + 1),
                _ => (cx, false, i + 1),
            };
            stk.push((nx, sc));
            i = ni;
            continue;
        }
        if bs[i] == b'(' && s[i..].starts_with("(?#") {
            ok &= inline_comment_end(s, i).is_some();
        } else if bs[i] == b'(' && parse_flag_header(s, i, cx).is_none() {
            ok &= known_q_group(s, i, cx);
        }
        let was_close = bs[i] == b')';
        i = step_x_token(s, i, &mut stk).0;
        if was_close && open.is_some() && stk.len() == 1 {
            return (Some(i - 1), out, ok);
        }
    }
    let _ = open.is_none().then(|| out.push((&s[start..], bx)));
    (None, out, ok && stk.len() == 1)
}
/// Matching `)` offset respecting `(?x)` comments.
pub(super) fn matching_paren_x(s: &str, at: usize, xm: bool) -> Option<usize> {
    (s.as_bytes().get(at) == Some(&b'(')).then_some(())?;
    if s[at..].starts_with("(?#") {
        return inline_comment_end(s, at);
    }
    if let Some(FlagHeader::Bare { end, .. }) = parse_flag_header(s, at, xm) {
        return Some(end);
    }
    scan_x(s, Some(at), xm).0
}
/// Splits top-level `|`, tracking `(?x)` mode.
pub(super) fn split_alt_x(s: &str, x_mode: bool) -> Vec<(&str, bool)> {
    scan_x(s, None, x_mode).1
}
/// Splits top-level `|`, returning `None` on unproved group syntax.
pub(super) fn split_alt_checked(s: &str, x_mode: bool) -> Option<Vec<(&str, bool)>> {
    let (_, alts, ok) = scan_x(s, None, x_mode);
    ok.then_some(alts)
}
/// Whether `s` defines any capturing group, respecting `(?x)`.
pub(super) fn has_capture(s: &str, xm: bool) -> bool {
    let (bs, mut stk, mut i) = (s.as_bytes(), vec![(xm, true)], 0);
    while i < bs.len() {
        let cx = stk.last().map_or(xm, |t| t.0);
        i = match bs[i] {
            b'\\' => esc_next(s, i),
            b'[' => skip_class(bs, i).unwrap_or(bs.len()),
            b'#' if cx => line_end(s, i),
            b'(' => match skip_inline_comment(s, i).or_else(|| apply_flag_header(s, i, &mut stk)) {
                Some(n) => n,
                None => {
                    let Some(p) =
                        skip_trivia_pos(s, i + 1, cx).filter(|&p| bs.get(p) == Some(&b'?'))
                    else {
                        return true;
                    };
                    let q = skip_trivia_pos(s, p + 1, cx).unwrap_or(p + 1);
                    let r = &s[q..];
                    if r.starts_with("P<")
                        || (r.starts_with('<') && !r[1..].starts_with(['=', '!']))
                    {
                        return true;
                    }
                    (stk.push((cx, false)), q).1
                }
            },
            b')' => (pop_group_x(&mut stk), i + 1).1,
            _ => i + 1,
        };
    }
    false
}
/// Whether `pat` has a forward-looking anchor or lookahead.
pub(super) fn has_forward_assert(pat: &str) -> bool {
    has_forward_assert_x(pat, false)
}
/// Whether `pat` has a forward-looking anchor or lookahead, respecting `(?x)`.
pub(super) fn has_forward_assert_x(pat: &str, x: bool) -> bool {
    (|| -> Option<bool> {
        let (bs, mut stk, mut i) = (pat.as_bytes(), vec![(x, true)], 0);
        while i < bs.len() {
            let cx = stk.last().map_or(x, |t| t.0);
            i = match bs[i] {
                b'\\' if b"zZbB<>".contains(bs.get(i + 1)?) => return Some(true),
                b'\\' => esc_next(pat, i),
                b'[' => skip_class(bs, i)?,
                b'#' if cx => line_end(pat, i),
                b'$' => return Some(true),
                b'(' if pat[i..].starts_with("(?#") => inline_comment_end(pat, i)? + 1,
                b'(' => match apply_flag_header(pat, i, &mut stk) {
                    Some(n) => n,
                    None => {
                        let pos = skip_trivia_pos(pat, i + 1, cx)?;
                        stk.push((cx, false));
                        if bs.get(pos) != Some(&b'?') {
                            pos
                        } else {
                            let q = skip_trivia_pos(pat, pos + 1, cx)?;
                            let r = &pat[q..];
                            match r.as_bytes().first() {
                                Some(b'<') if r[1..].starts_with(['=', '!']) => q + 2,
                                Some(b'P') if r.starts_with("P<") => q + 3 + r[2..].find('>')?,
                                Some(b'<') => q + 2 + r[1..].find('>')?,
                                Some(b'>') => q + 1,
                                _ => return Some(true),
                            }
                        }
                    }
                },
                b')' => (pop_group_x(&mut stk), i + 1).1,
                _ => i + 1,
            };
        }
        Some(stk.len() != 1)
    })()
    .unwrap_or(true)
}
/// Flat legacy `[...]` class scan (leading `]` literal, no nesting).
pub(super) fn skip_class_flat(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1 + usize::from(bytes.get(start + 1) == Some(&b'^'));
    i += usize::from(bytes.get(i) == Some(&b']'));
    while let Some(&b) = bytes.get(i) {
        if b == b']' {
            return Some(i + 1);
        }
        i += 1 + usize::from(b == b'\\');
    }
    None
}
/// Flat legacy paren/alt scan with simple `in_class` toggle.
pub(super) fn scan_flat(s: &str, open_at: Option<usize>) -> (Option<usize>, Vec<&str>) {
    let (base, mut out, mut start, mut depth, mut cls) =
        (open_at.unwrap_or(0), Vec::new(), 0, 0usize, false);
    if open_at.is_some_and(|a| s.as_bytes().get(a) != Some(&b'(')) {
        return (None, out);
    }
    let mut chars = s[base..].char_indices();
    while let Some((rel, ch)) = chars.next() {
        match ch {
            '\\' => _ = chars.next(),
            '[' if !cls => cls = true,
            ']' if cls => cls = false,
            '(' if !cls => depth += 1,
            ')' if !cls && open_at.is_some() && depth <= 1 => {
                return ((depth == 1).then_some(base + rel), out);
            }
            ')' if !cls => depth = depth.saturating_sub(1),
            '|' if open_at.is_none() && depth == 0 && !cls => {
                out.push(&s[start..rel]);
                start = rel + 1;
            }
            _ => {}
        }
    }
    let _ = open_at.is_none().then(|| out.push(&s[start..]));
    (None, out)
}
/// Flat legacy forward-assertion check with simple `in_class` toggle.
pub(super) fn has_forward_assert_flat(pat: &str) -> bool {
    let (bs, mut i, mut cls) = (pat.as_bytes(), 0, false);
    while i < bs.len() {
        i = match bs[i] {
            b'\\' if !cls && bs.get(i + 1).is_some_and(|b| b"zZbB".contains(b)) => return true,
            b'\\' => esc_next(pat, i),
            b'[' if !cls => (cls = true, i + 1).1,
            b']' if cls => (cls = false, i + 1).1,
            b'$' if !cls => return true,
            b'(' if !cls && matches!(bs.get(i + 1..i + 3), Some(b"?=" | b"?!")) => return true,
            _ => i + 1,
        };
    }
    false
}
/// Flat legacy left-context check matching pre-PR `needs_left_context`.
pub(super) fn legacy_needs_left_context(pat: &str) -> bool {
    (|| -> Option<()> {
        let (bs, mut i) = (pat.as_bytes(), 0);
        while i < bs.len() {
            i = match bs[i] {
                b'\\' => {
                    (
                        bs.get(i + 1).filter(|b| !b"AbBGKk123456789".contains(b))?,
                        esc_next(pat, i),
                    )
                        .1
                }
                b'[' => skip_class_flat(bs, i)?,
                b'^' => return None,
                b'(' if bs.get(i + 1) == Some(&b'?') => {
                    let end = scan_flat(pat, Some(i)).0?;
                    (!matches!(bs.get(i + 2..i + 4), Some(b"<=" | b"<!"))).then_some(())?;
                    let h = &pat[i + 2..end];
                    matches!(bs.get(i + 2), Some(b':' | b'=' | b'!'))
                        .then_some(i + 3)
                        .or_else(|| {
                            (!h.split_once(':').map_or(h, |t| t.0).contains('x')).then_some(i + 2)
                        })?
                }
                _ => i + 1,
            };
        }
        Some(())
    })()
    .is_none()
}
