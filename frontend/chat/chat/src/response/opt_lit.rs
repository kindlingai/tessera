//! Structured optional-prefix and lookahead-guarded opener compiler.
use super::class::{
    FlagDelta, FlagHeader, esc_next, expand_pure_lits, inline_comment_end, is_escaped, line_end,
    matching_paren_x, parse_flag_header, pop_group_x, single_char_atom, single_excl_char,
    skip_class, skip_inline_comment, skip_trivia_pos, split_alt_x, strip_trailing_plus,
    strip_trailing_quant, unescape_atom,
};
use super::pattern::{
    MAX_CLOSER_DEPTH, literal_prefix, skip_x_trivia, trim_x_trivia, unescape_lit,
};
use fancy_regex::Regex;
/// Compiled single-character regex atom with source-based equality.
#[derive(Clone, Debug)]
pub(super) struct CharAtom(pub(super) Regex);
impl PartialEq for CharAtom {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_str() == other.0.as_str()
    }
}
/// Literal target inside an optional-prefix lookahead guard.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct LaLit(String, bool, bool, Option<String>);
impl LaLit {
    pub(super) fn new(text: String, eof: bool) -> Self {
        Self(text, eof, false, None)
    }
}
/// Lookahead guard attached to an optional-prefix literal branch.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum OptLa {
    Pos(Vec<LaLit>),
    Neg(Vec<LaLit>),
    Atom(CharAtom, bool, bool),
}
/// Ordered branch of a structured optional-prefix opener.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct OptBranch {
    pub(super) consume: String,
    pub(super) las: Vec<OptLa>,
    pub(super) defer: bool,
}
impl OptBranch {
    fn new(consume: String, las: Vec<OptLa>, defer: bool) -> Self {
        Self {
            consume,
            las,
            defer,
        }
    }
}
#[derive(Clone, Copy, Default)]
struct OptFlags {
    ci: bool,
    ml: bool,
    xm: bool,
    other: bool,
}
impl OptFlags {
    fn any(self) -> bool {
        self.ci || self.ml || self.xm || self.other
    }
    fn apply(mut self, d: FlagDelta) -> Self {
        (self.ci, self.ml) = (d.ci.unwrap_or(self.ci), d.ml.unwrap_or(self.ml));
        (self.xm, self.other) = (d.xm.unwrap_or(self.xm), self.other | d.other);
        self
    }
}
fn has_flags(pat: &str, x_mode: bool, include_scoped: bool) -> bool {
    let (bytes, mut stack, mut i) = (pat.as_bytes(), vec![(x_mode, true)], 0);
    while i < bytes.len() {
        let cur_x = stack.last().is_some_and(|t| t.0);
        i = match bytes[i] {
            b'\\' => esc_next(pat, i),
            b'[' => skip_class(bytes, i).unwrap_or(bytes.len()),
            b'#' if cur_x => line_end(pat, i),
            b'(' => match skip_inline_comment(pat, i) {
                Some(next) => next,
                None => match parse_flag_header(pat, i, cur_x) {
                    Some(FlagHeader::Bare { .. }) => return true,
                    Some(FlagHeader::Scoped { delta, .. }) if include_scoped && delta.any() => {
                        return true;
                    }
                    Some(FlagHeader::Scoped { colon, inner_x, .. }) => {
                        stack.push((inner_x, true));
                        colon + 1
                    }
                    None => {
                        stack.push((cur_x, false));
                        i + 1
                    }
                },
            },
            b')' => {
                pop_group_x(&mut stack);
                i + 1
            }
            _ => i + 1,
        };
    }
    false
}
/// Whether `pat` contains any bare or scoped inline flag modifier.
pub(super) fn has_inline_flags(pat: &str) -> bool {
    has_flags(pat, false, true)
}
/// Whether `pat` contains a bare inline flag modifier.
pub(super) fn has_bare_flags(pat: &str, x_mode: bool) -> bool {
    has_flags(pat, x_mode, false)
}
/// Compiles a non-optional literal-prefix pattern into structured branches.
pub(super) fn compile_prefix_branches(pat: &str) -> Option<Vec<OptBranch>> {
    expand_opt_branches(pat, true, OptFlags::default(), 0)
        .filter(|v| v.len() <= 64 && v.iter().all(|b| !b.consume.is_empty()))
}
/// Compiles an optional-prefix `(?:...)?...` pattern into `(excl, branches)`.
pub(super) fn compile_opt_branches(pat: &str) -> Option<(Option<char>, Vec<OptBranch>)> {
    let FlagHeader::Scoped { colon, delta, .. } = parse_flag_header(pat, 0, false)? else {
        return None;
    };
    let end = (!delta.any())
        .then(|| matching_paren_x(pat, 0, false))
        .flatten()?;
    (pat.as_bytes().get(end + 1) == Some(&b'?')).then_some(())?;
    let (opt_body, req_body) = (&pat[colon + 1..end], &pat[end + 2..]);
    let excl = if unescape_lit(opt_body).is_some_and(|s| !s.is_empty()) {
        None
    } else if let Some(before) = opt_body.strip_suffix("]*")
        && let Some(idx) = before.rfind("[^")
        && unescape_lit(&opt_body[..idx]).is_some_and(|s| !s.is_empty())
    {
        Some(single_excl_char(&before[idx + 2..])?)
    } else {
        return None;
    };
    let branches = expand_opt_branches(req_body, excl.is_none(), OptFlags::default(), 0)
        .filter(|v| v.len() <= 64 && v.iter().all(|b| !b.consume.is_empty()))?;
    Some((excl, branches))
}
fn find_open_paren_x(s: &str, xm: bool) -> Option<usize> {
    let (bytes, mut i) = (s.as_bytes(), 0);
    while i < bytes.len() {
        i = match bytes[i] {
            b'\\' => esc_next(s, i),
            b'[' => skip_class(bytes, i)?,
            b'#' if xm => line_end(s, i),
            b'(' => return Some(i),
            _ => i + 1,
        };
    }
    None
}
fn unwrap_nc_x(mut s: &str, xm: bool) -> &str {
    loop {
        s = trim_x_trivia(s, xm);
        if let Some(FlagHeader::Scoped { colon, delta, .. }) = parse_flag_header(s, 0, xm)
            && !delta.any()
            && matching_paren_x(s, 0, xm) == Some(s.len() - 1)
        {
            s = &s[colon + 1..s.len() - 1];
        } else {
            return s;
        }
    }
}
fn unescape_x_char(rest: &str, xm: bool) -> Option<(char, usize)> {
    let c = rest.chars().next()?;
    if c == '\\' {
        let next = rest[1..].chars().next()?;
        return Some((unescape_atom(next, xm)?, 1 + next.len_utf8()));
    }
    (!r"()[]{}.*+?|^$".contains(c)).then_some((c, c.len_utf8()))
}
fn unescape_lit_x(s: &str, xm: bool) -> Option<String> {
    if !xm {
        return unescape_lit(s);
    }
    let (mut out, mut rest) = (String::with_capacity(s.len()), s);
    while {
        rest = skip_x_trivia(rest);
        !rest.is_empty()
    } {
        let (ch, len) = unescape_x_char(rest, true)?;
        out.push(ch);
        rest = &rest[len..];
    }
    Some(out)
}
pub(super) fn literal_prefix_x(s: &str, xm: bool) -> String {
    if !xm {
        return literal_prefix(s);
    }
    let (mut out, mut i) = (String::new(), 0);
    while i < s.len() {
        let rest = skip_x_trivia(&s[i..]);
        i = s.len() - rest.len();
        let Some((ch, len)) = unescape_x_char(rest, true) else {
            break;
        };
        let (mut p, mut x) = (i + len, true);
        loop {
            let Some(next) = skip_trivia_pos(s, p, x) else {
                return String::new();
            };
            p = next;
            let Some(FlagHeader::Bare { end, next_x, .. }) = parse_flag_header(s, p, x) else {
                break;
            };
            (x, p) = (next_x, end + 1);
        }
        if matches!(s.as_bytes().get(p), Some(b'?' | b'*' | b'{')) {
            break;
        }
        out.push(ch);
        i += len;
    }
    out
}
fn expand_pure_lits_x(s: &str, xm: bool, depth: usize) -> Option<Vec<String>> {
    if xm {
        unescape_lit_x(s, true).map(|l| vec![l])
    } else {
        expand_pure_lits(s, depth)
    }
}
fn strip_leading_opt_flags<'a>(mut s: &'a str, flags: &mut OptFlags) -> Option<&'a str> {
    loop {
        s = &s[skip_trivia_pos(s, 0, flags.xm)?..];
        let Some(FlagHeader::Bare { end, delta, .. }) = parse_flag_header(s, 0, flags.xm) else {
            return Some(s);
        };
        *flags = flags.apply(delta);
        s = &s[end + 1..];
    }
}
fn scan_top_bare_flags(s: &str, mut flags: OptFlags) -> Option<OptFlags> {
    let (bytes, mut i) = (s.as_bytes(), 0);
    while i < bytes.len() {
        i = match bytes[i] {
            b'\\' => esc_next(s, i),
            b'[' => skip_class(bytes, i)?,
            b'#' if flags.xm => line_end(s, i),
            b'(' if s[i..].starts_with("(?#") => inline_comment_end(s, i)? + 1,
            b'(' => match parse_flag_header(s, i, flags.xm) {
                Some(FlagHeader::Bare { end, delta, .. }) => {
                    flags = flags.apply(delta);
                    end + 1
                }
                Some(FlagHeader::Scoped { .. }) => matching_paren_x(s, i, flags.xm)? + 1,
                None => i + 1,
            },
            _ => i + 1,
        };
    }
    Some(flags)
}
fn parse_eof_repeat(pre: &str, bx: bool, ci: bool) -> Option<LaLit> {
    let (raw, plus) = strip_trailing_quant(pre, b'+')
        .map(|b| (b, true))
        .or_else(|| strip_trailing_quant(pre, b'*').map(|b| (b, false)))?;
    let base = trim_x_trivia(raw, bx);
    if let Some(mut lit) = unescape_lit_x(base, bx).filter(|l| !l.is_empty()) {
        let last = lit.chars().next_back()?;
        let _ = (!plus).then(|| lit.pop());
        return Some(LaLit(lit, true, ci, Some(last.into())));
    }
    let inner = unwrap_nc_x(base, bx);
    let lit = (inner != base)
        .then(|| unescape_lit_x(inner, bx))
        .flatten()
        .filter(|l| !l.is_empty())?;
    Some(LaLit(
        if plus { lit.clone() } else { String::new() },
        true,
        ci,
        Some(lit),
    ))
}
enum ParsedLa {
    AlwaysTrue,
    Impossible,
    Defer,
    Guard(OptLa, bool),
}
fn push_unique(dst: &mut Vec<LaLit>, lit: LaLit) -> bool {
    dst.contains(&lit)
        || (dst.len() < 64 && {
            dst.push(lit);
            true
        })
}
fn parse_ci_pos_la(alts_f: &[(&str, OptFlags)], depth: usize) -> ParsedLa {
    use ParsedLa::*;
    let mut lits = Vec::new();
    for &(raw, mut bf) in alts_f {
        let Some(stripped) = strip_leading_opt_flags(raw, &mut bf) else {
            return Defer;
        };
        let (bx, b) = (bf.xm, unwrap_nc_x(stripped, bf.xm));
        if b.is_empty() {
            return AlwaysTrue;
        }
        let single = split_alt_x(b, bx).len() == 1;
        let has_eof = single && !bf.ml && b.ends_with('$') && !is_escaped(b, b.len() - 1);
        let core = trim_x_trivia(
            if has_eof {
                &b[..b.len() - 1]
            } else {
                strip_trailing_plus(b)
            },
            bx,
        );
        if let Some(xs) = expand_pure_lits_x(core, bx, depth + 1) {
            if !has_eof && xs.iter().any(String::is_empty) {
                return AlwaysTrue;
            }
            if !xs
                .into_iter()
                .all(|x| push_unique(&mut lits, LaLit(x, has_eof, bf.ci, None)))
            {
                return Defer;
            }
        } else if has_eof && let Some(rep) = parse_eof_repeat(core, bx, bf.ci) {
            if !push_unique(&mut lits, rep) {
                return Defer;
            }
        } else if single {
            let p = literal_prefix_x(if has_eof { core } else { b }, bx);
            if p.is_empty() || !push_unique(&mut lits, LaLit(p, false, bf.ci, None)) {
                return Defer;
            }
        } else {
            return Defer;
        }
    }
    if lits.is_empty() {
        Defer
    } else {
        Guard(OptLa::Pos(lits), true)
    }
}
fn necessary_pos_prefix(alts: &[(&str, bool)]) -> Option<ParsedLa> {
    let mut prefs = Vec::new();
    for &(raw, bx) in alts {
        let b = unwrap_nc_x(raw, bx);
        let p = (split_alt_x(b, bx).len() == 1)
            .then(|| literal_prefix_x(b, bx))
            .filter(|p| !p.is_empty())?;
        push_unique(&mut prefs, LaLit::new(p, false)).then_some(())?;
    }
    (!prefs.is_empty()).then_some(ParsedLa::Guard(OptLa::Pos(prefs), true))
}
fn push_lits(dst: &mut Vec<LaLit>, src: &str, bx: bool, eof: bool, depth: usize) -> Option<bool> {
    let xs = expand_pure_lits_x(src, bx, depth)?;
    (dst.len() + xs.len() <= 64).then_some(())?;
    let has_empty = xs.iter().any(String::is_empty);
    dst.extend(xs.into_iter().map(|t| LaLit::new(t, eof)));
    Some(has_empty)
}
fn parse_opt_la(
    inner: &str,
    neg: bool,
    allow_neg: bool,
    mut flags: OptFlags,
    depth: usize,
) -> Option<ParsedLa> {
    let body = strip_leading_opt_flags(inner, &mut flags)?;
    let alts = split_alt_x(unwrap_nc_x(body, flags.xm), flags.xm);
    let (mut cur, mut any_ci, mut any_f) = (flags, flags.ci, flags.any());
    let mut alts_f = Vec::with_capacity(alts.len());
    for &(raw, bx) in &alts {
        let bf = OptFlags { xm: bx, ..cur };
        (any_ci, any_f) = (any_ci | bf.ci, any_f | bf.any());
        alts_f.push((raw, bf));
        cur = scan_top_bare_flags(raw, bf)?;
    }
    (any_ci, any_f) = (any_ci | cur.ci, any_f | cur.any());
    use ParsedLa::*;
    if any_ci {
        return Some(if neg {
            Defer
        } else {
            parse_ci_pos_la(&alts_f, depth)
        });
    }
    let (mut lits, mut atoms, mut defer) = (Vec::new(), Vec::new(), any_f);
    let (mut all_lits, mut all_atoms, mut eof) = (true, allow_neg && !any_f, false);
    let empty_hit = if neg { Impossible } else { AlwaysTrue };
    for &(raw, bf) in &alts_f {
        let (bx, b) = (bf.xm, unwrap_nc_x(raw, bf.xm));
        if b.is_empty() {
            return Some(empty_hit);
        }
        if b.ends_with('$') && !is_escaped(b, b.len() - 1) && split_alt_x(b, bx).len() == 1 {
            let pre = trim_x_trivia(&b[..b.len() - 1], bx);
            if bf.ml {
                (all_atoms, defer) = (false, true);
                all_lits &= !neg
                    && !pre.is_empty()
                    && push_lits(&mut lits, pre, bx, false, depth + 1).is_some();
            } else if pre.is_empty() {
                eof = true;
                all_lits &= lits.len() < 64 && {
                    lits.push(LaLit::new(String::new(), true));
                    true
                };
            } else {
                all_atoms = false;
                if all_lits && push_lits(&mut lits, pre, bx, true, depth + 1).is_none() {
                    all_lits = parse_eof_repeat(pre, bx, false)
                        .filter(|_| lits.len() < 64)
                        .is_some_and(|rep| {
                            lits.push(rep);
                            true
                        });
                }
            }
            continue;
        }
        let norm = trim_x_trivia(strip_trailing_plus(b), bx);
        if all_lits {
            match push_lits(&mut lits, norm, bx, false, depth + 1) {
                Some(true) => return Some(empty_hit),
                Some(false) => {}
                None => all_lits = false,
            }
        }
        if all_atoms {
            let atom = unwrap_nc_x(norm, bx);
            all_atoms = single_char_atom(atom);
            let _ = all_atoms.then(|| atoms.push(atom));
        }
    }
    if all_lits && !lits.is_empty() {
        return Some(ParsedLa::Guard(
            if neg { OptLa::Neg } else { OptLa::Pos }(lits),
            defer,
        ));
    }
    if all_atoms && !atoms.is_empty() {
        let re = CharAtom(Regex::new(&format!(r"\A(?:{})\z", atoms.join("|"))).ok()?);
        return Some(ParsedLa::Guard(OptLa::Atom(re, neg, eof), defer));
    }
    Some(
        (!neg)
            .then(|| necessary_pos_prefix(&alts))
            .flatten()
            .unwrap_or(ParsedLa::Defer),
    )
}
fn push_combined(
    out: &mut Vec<OptBranch>,
    pre: &str,
    las: &[OptLa],
    defer: bool,
    sf: OptBranch,
) -> Option<()> {
    if let Some(b) = combine_la_suffix(pre, las, defer, sf)? {
        out.push(b);
        (out.len() <= 64).then_some(())?;
    }
    Some(())
}
fn merge_branches(acc: Vec<OptBranch>, suf: Vec<OptBranch>) -> Option<Vec<OptBranch>> {
    (acc.len().checked_mul(suf.len())? <= 64).then_some(())?;
    let mut out = Vec::with_capacity(acc.len() * suf.len());
    for a in &acc {
        for s in &suf {
            push_combined(&mut out, &a.consume, &a.las, a.defer, s.clone())?;
        }
    }
    Some(out)
}
fn expand_opt_branches(
    mut s: &str,
    allow_neg: bool,
    mut flags: OptFlags,
    depth: usize,
) -> Option<Vec<OptBranch>> {
    (depth < MAX_CLOSER_DEPTH).then_some(())?;
    let alts = split_alt_x(s, flags.xm);
    if alts.len() > 1 {
        let (mut out, mut cur) = (Vec::new(), flags);
        for (b, bx) in alts {
            let bf = OptFlags { xm: bx, ..cur };
            out.extend(expand_opt_branches(b, allow_neg, bf, depth + 1)?);
            (out.len() <= 64).then_some(())?;
            cur = scan_top_bare_flags(b, bf)?;
        }
        return Some(out);
    }
    let mut acc = vec![OptBranch::new(String::new(), Vec::new(), false)];
    loop {
        let Some(open) = find_open_paren_x(s, flags.xm) else {
            let t = trim_x_trivia(s, flags.xm);
            let eof = t.ends_with('$') && !is_escaped(t, t.len() - 1);
            let body = if eof {
                trim_x_trivia(&t[..t.len() - 1], flags.xm)
            } else {
                t
            };
            let consume = unescape_lit_x(body, flags.xm).filter(|c| !flags.ci || c.is_empty())?;
            let las = if eof && !flags.ml {
                vec![OptLa::Pos(vec![LaLit::new(String::new(), true)])]
            } else {
                Vec::new()
            };
            return merge_branches(acc, vec![OptBranch::new(consume, las, flags.any())]);
        };
        let pre = unescape_lit_x(trim_x_trivia(&s[..open], flags.xm), flags.xm)
            .filter(|p| !flags.ci || p.is_empty())?;
        let end = matching_paren_x(s, open, flags.xm)?;
        let rest = &s[end + 1..];
        let flat = |next: OptFlags| {
            let rt = trim_x_trivia(rest, next.xm);
            let bad =
                !pre.is_empty() && matches!(rt.as_bytes().first(), Some(b'?' | b'*' | b'+' | b'{'));
            (!bad).then(|| {
                let d = flags.any() || next.any();
                (vec![OptBranch::new(pre.clone(), Vec::new(), d)], next)
            })
        };
        let (step, next_flags) = if s[open..].starts_with("(?#") {
            flat(flags)?
        } else if let Some(fh) = parse_flag_header(s, open, flags.xm) {
            match fh {
                FlagHeader::Bare { delta, .. } => flat(flags.apply(delta))?,
                FlagHeader::Scoped { colon, delta, .. } => {
                    let inner_f = flags.apply(delta);
                    let d = flags.any() || inner_f.any();
                    let mid =
                        expand_opt_branches(&s[colon + 1..end], allow_neg, inner_f, depth + 1)?;
                    (prefix_branches(&pre, d, mid), flags)
                }
            }
        } else {
            let pos = skip_trivia_pos(s, open + 1, flags.xm)?;
            let bytes = s.as_bytes();
            let q = (bytes.get(pos) == Some(&b'?'))
                .then(|| skip_trivia_pos(s, pos + 1, flags.xm))??;
            let neg = match bytes.get(q) {
                Some(b'=') => false,
                Some(b'!') if allow_neg => true,
                _ => return None,
            };
            let (inner, after) = (&s[q + 1..end], scan_top_bare_flags(&s[q + 1..end], flags)?);
            let (las, defer) = match parse_opt_la(inner, neg, allow_neg, flags, depth)? {
                ParsedLa::Impossible => return Some(Vec::new()),
                ParsedLa::AlwaysTrue => (Vec::new(), flags.any() || after.any()),
                ParsedLa::Defer => (Vec::new(), true),
                ParsedLa::Guard(g, d) => (vec![g], d || flags.any() || after.any()),
            };
            (vec![OptBranch::new(pre, las, defer)], after)
        };
        acc = merge_branches(acc, step)?;
        if acc.is_empty() || trim_x_trivia(rest, next_flags.xm).is_empty() {
            return Some(acc);
        }
        (s, flags) = (rest, next_flags);
    }
}
fn prefix_branches(pre: &str, d: bool, mut bs: Vec<OptBranch>) -> Vec<OptBranch> {
    for b in &mut bs {
        b.consume.insert_str(0, pre);
        b.defer |= d;
    }
    bs
}
enum PrefixMatch<'a> {
    Full(&'a str),
    NeedMore(usize),
    Mismatch,
    Unknown,
}
fn match_prefix<'a>(r: &'a str, pat: &str, ci: bool) -> PrefixMatch<'a> {
    if !ci {
        return match r.strip_prefix(pat) {
            Some(rem) => PrefixMatch::Full(rem),
            None if pat.starts_with(r) => PrefixMatch::NeedMore(r.len()),
            None => PrefixMatch::Mismatch,
        };
    }
    let (mut ri, mut pi) = (0, 0);
    for p in pat.chars() {
        let Some(c) = r[ri..].chars().next() else {
            return PrefixMatch::NeedMore(pi);
        };
        if !c.is_ascii() || !p.is_ascii() {
            return PrefixMatch::Unknown;
        }
        if !c.eq_ignore_ascii_case(&p) {
            return PrefixMatch::Mismatch;
        }
        (ri, pi) = (ri + c.len_utf8(), pi + p.len_utf8());
    }
    PrefixMatch::Full(&r[ri..])
}
fn consume_repeat<'a>(mut rem: &'a str, rep: &str, ci: bool) -> PrefixMatch<'a> {
    while !rem.is_empty() {
        match match_prefix(rem, rep, ci) {
            PrefixMatch::Full(next) => rem = next,
            other => return other,
        }
    }
    PrefixMatch::Full("")
}
enum AdvanceLit {
    Match,
    Dead,
    Rem(LaLit),
    Defer,
}
fn shift_lit(l: &LaLit, consumed: &str) -> AdvanceLit {
    use {AdvanceLit as A, PrefixMatch as P};
    let rem = match match_prefix(consumed, &l.0, l.2) {
        P::Full(rem) => rem,
        P::NeedMore(u) => return A::Rem(LaLit(l.0[u..].into(), l.1, l.2, l.3.clone())),
        P::Mismatch => return A::Dead,
        P::Unknown => return A::Defer,
    };
    if let Some(rep) = l.3.as_deref().filter(|r| !r.is_empty()) {
        return match consume_repeat(rem, rep, l.2) {
            P::Full(_) => A::Rem(LaLit(String::new(), l.1, l.2, l.3.clone())),
            P::NeedMore(u) => A::Rem(LaLit(rep[u..].into(), l.1, l.2, l.3.clone())),
            P::Mismatch => A::Dead,
            P::Unknown => A::Defer,
        };
    }
    match (l.1, rem.is_empty()) {
        (true, true) => A::Rem(LaLit(String::new(), true, l.2, None)),
        (true, false) => A::Dead,
        (false, _) => A::Match,
    }
}
enum AdvanceLa {
    AlwaysTrue,
    Impossible,
    Defer,
    Rem(OptLa),
}
fn advance_la(la: &OptLa, consumed: &str) -> AdvanceLa {
    use AdvanceLa::*;
    match la {
        OptLa::Pos(lits) | OptLa::Neg(lits) => {
            let (neg, mut rem, mut defer) = (matches!(la, OptLa::Neg(_)), Vec::new(), false);
            for l in lits {
                match shift_lit(l, consumed) {
                    AdvanceLit::Match => return if neg { Impossible } else { AlwaysTrue },
                    AdvanceLit::Dead => {}
                    AdvanceLit::Defer => defer = true,
                    AdvanceLit::Rem(r) => rem.push(r),
                }
            }
            match (defer, rem.is_empty(), neg) {
                (true, _, _) => Defer,
                (false, true, true) => AlwaysTrue,
                (false, true, false) => Impossible,
                (false, false, true) => Rem(OptLa::Neg(rem)),
                (false, false, false) => Rem(OptLa::Pos(rem)),
            }
        }
        OptLa::Atom(re, neg, _) => match consumed.chars().next() {
            None => Rem(la.clone()),
            Some(c) if re.0.is_match(c.encode_utf8(&mut [0; 4])).unwrap_or(false) != *neg => {
                AlwaysTrue
            }
            Some(_) => Impossible,
        },
    }
}
fn intersect_pos(a: &[LaLit], b: &[LaLit]) -> Option<Vec<LaLit>> {
    (!a.iter().chain(b).any(|l| l.2 || l.3.is_some())).then_some(())?;
    let mut out = Vec::new();
    for x in a {
        for y in b {
            let hit = match (x.1, y.1) {
                (false, false) if x.0.starts_with(&y.0) => Some(x),
                (false, false) if y.0.starts_with(&x.0) => Some(y),
                (true, false) if x.0.starts_with(&y.0) => Some(x),
                (false, true) if y.0.starts_with(&x.0) => Some(y),
                (true, true) if x.0 == y.0 => Some(x),
                _ => None,
            };
            if let Some(l) = hit {
                push_unique(&mut out, l.clone()).then_some(())?;
            }
        }
    }
    Some(out)
}
fn fold_las(raw: Vec<OptLa>) -> Option<Vec<OptLa>> {
    let mut out: Vec<OptLa> = Vec::new();
    for g in raw {
        if out.contains(&g) {
            continue;
        }
        match g {
            OptLa::Pos(lits) => {
                if let Some(OptLa::Pos(cur)) = out.iter_mut().find(|e| matches!(e, OptLa::Pos(_)))
                    && let Some(inter) = intersect_pos(cur, &lits)
                {
                    (!inter.is_empty()).then_some(())?;
                    *cur = inter;
                } else {
                    out.push(OptLa::Pos(lits));
                }
            }
            OptLa::Neg(lits) => {
                if let Some(OptLa::Neg(cur)) = out.iter_mut().find(|e| matches!(e, OptLa::Neg(_)))
                    && cur.len() + lits.iter().filter(|l| !cur.contains(l)).count() <= 64
                {
                    lits.into_iter().for_each(|l| {
                        push_unique(cur, l);
                    });
                } else {
                    out.push(OptLa::Neg(lits));
                }
            }
            other => out.push(other),
        }
    }
    Some(out)
}
fn combine_la_suffix(
    pre: &str,
    las: &[OptLa],
    pre_defer: bool,
    sf: OptBranch,
) -> Option<Option<OptBranch>> {
    let (consume, mut defer, mut raw_las) = (
        format!("{pre}{}", sf.consume),
        pre_defer || sf.defer,
        Vec::new(),
    );
    if sf.consume.is_empty() {
        raw_las.extend(las.iter().cloned());
    } else {
        for g in las {
            match advance_la(g, &sf.consume) {
                AdvanceLa::Impossible => return Some(None),
                AdvanceLa::AlwaysTrue => {}
                AdvanceLa::Defer => defer = true,
                AdvanceLa::Rem(r) => raw_las.push(r),
            }
        }
    }
    raw_las.extend(sf.las);
    let Some(mut out_las) = fold_las(raw_las) else {
        return Some(None);
    };
    if out_las.len() > 256 {
        out_las.truncate(256);
        defer = true;
    }
    Some(Some(OptBranch::new(consume, out_las, defer)))
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BranchState {
    Match,
    Pending,
    Dead,
}
fn eval_lit(l: &LaLit, r: &str) -> BranchState {
    use {BranchState as B, PrefixMatch as P};
    let rem = match match_prefix(r, &l.0, l.2) {
        P::Full(rem) => rem,
        P::NeedMore(_) | P::Unknown => return B::Pending,
        P::Mismatch => return B::Dead,
    };
    if let Some(rep) = l.3.as_deref().filter(|r| !r.is_empty()) {
        return match consume_repeat(rem, rep, l.2) {
            P::Mismatch => B::Dead,
            _ => B::Pending,
        };
    }
    match (l.1, rem.is_empty()) {
        (true, true) => B::Pending,
        (true, false) => B::Dead,
        (false, _) => B::Match,
    }
}
fn eval_la(la: &OptLa, r: &str) -> BranchState {
    use BranchState::*;
    match la {
        OptLa::Pos(lits) | OptLa::Neg(lits) => {
            let (neg, mut pending) = (matches!(la, OptLa::Neg(_)), false);
            for l in lits {
                match eval_lit(l, r) {
                    Match => return if neg { Dead } else { Match },
                    Pending => pending = true,
                    Dead => {}
                }
            }
            match (pending, neg) {
                (true, _) => Pending,
                (false, true) => Match,
                (false, false) => Dead,
            }
        }
        OptLa::Atom(re, neg, _) => match r.chars().next() {
            None => Pending,
            Some(c) if re.0.is_match(c.encode_utf8(&mut [0; 4])).unwrap_or(false) != *neg => Match,
            Some(_) => Dead,
        },
    }
}
pub(super) fn eval_branches(branches: &[OptBranch], s: &str) -> BranchState {
    use BranchState::*;
    branches
        .iter()
        .map(|b| {
            let Some(r) = s.strip_prefix(b.consume.as_str()) else {
                return if b.consume.starts_with(s) {
                    Pending
                } else {
                    Dead
                };
            };
            let mut pending = b.defer;
            for g in &b.las {
                match eval_la(g, r) {
                    Dead => return Dead,
                    Pending => pending = true,
                    Match => {}
                }
            }
            if pending { Pending } else { Match }
        })
        .find(|&st| st != Dead)
        .unwrap_or(Dead)
}
fn eval_excl(after: &str, c: char, branches: &[OptBranch]) -> BranchState {
    let Some(i) = after.find(c) else {
        return BranchState::Pending;
    };
    let mut matched = false;
    for (p, _) in after[..i].char_indices().chain(std::iter::once((i, c))) {
        match eval_branches(branches, &after[p..]) {
            BranchState::Pending => return BranchState::Pending,
            BranchState::Match => matched = true,
            BranchState::Dead => {}
        }
    }
    if matched {
        BranchState::Match
    } else {
        BranchState::Dead
    }
}
pub(super) fn opt_lit_scan(
    buf: &str,
    opt: Option<&str>,
    excl: Option<char>,
    branches: &[OptBranch],
) -> (Option<usize>, Option<usize>) {
    if branches.is_empty() {
        return (None, None);
    }
    let opt_b0 = opt.map(|o| o.as_bytes()[0]);
    for (p, _) in buf.char_indices() {
        let b0 = buf.as_bytes()[p];
        if opt_b0 != Some(b0) && !branches.iter().any(|b| b.consume.as_bytes()[0] == b0) {
            continue;
        }
        let tail = &buf[p..];
        let opt_st = opt.map_or(BranchState::Dead, |o| match tail.strip_prefix(o) {
            Some(a) => {
                excl.map_or_else(|| eval_branches(branches, a), |c| eval_excl(a, c, branches))
            }
            None if o.starts_with(tail) => BranchState::Pending,
            None => BranchState::Dead,
        });
        for st in [opt_st, eval_branches(branches, tail)] {
            match st {
                BranchState::Match => return (Some(p), None),
                BranchState::Pending => return (None, Some(p)),
                BranchState::Dead => {}
            }
        }
    }
    (None, None)
}
