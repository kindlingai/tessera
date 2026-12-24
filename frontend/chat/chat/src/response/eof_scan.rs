//! Bounded EOF tool-start matching for deferred regex openers.
use super::call::MatchedOpen;
use super::class::{
    FlagHeader, esc_next, has_forward_assert, matching_paren_x, parse_brace_quant_x,
    parse_flag_header, skip_class, skip_quant_suffix, skip_trivia_pos, split_alt_checked,
    step_x_token,
};
use super::closer::Closers;
use super::formats::{find_call_body_in, reachable_stops};
use super::opener::{
    FallbackOpener, Opener, PatCheck, advance_chars, caps_map, next_char, scan_pat_syntax,
    scan_pat_syntax_x,
};
use super::opt_lit::{has_bare_flags, has_inline_flags, literal_prefix_x};
use super::pattern::{
    max_consume_chars, max_match_chars, max_match_chars_x, strip_zero_width, sup_exact_max,
    sup_floor,
};
use super::spec::{AttrScan, BlockSpec, Body, find_attr_closer};
use fancy_regex::{Regex, RegexBuilder};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::OnceLock;
fn anchor_g_to_start(pat: &str) -> Option<Regex> {
    let (bytes, mut stack, mut i) = (pat.as_bytes(), vec![(false, true)], 0);
    let mut out = String::with_capacity(pat.len());
    while i < bytes.len() {
        if bytes[i] == b'\\' && bytes.get(i + 1) == Some(&b'G') {
            out.push_str(r"\A");
            i += 2;
        } else {
            let next = step_x_token(pat, i, &mut stack).0;
            out.push_str(&pat[i..next]);
            i = next;
        }
    }
    Regex::new(&out).ok()
}
fn scan_start_lit(pat: &str) -> (&str, String, bool) {
    if split_alt_checked(pat, false).is_none_or(|v| v.len() != 1) {
        return ("", String::new(), false);
    }
    let (mut pos, mut ci, mut xm, mut has_a) = (0, false, false, false);
    while pos < pat.len() {
        let Some(next) = skip_trivia_pos(pat, pos, xm) else {
            return ("", String::new(), false);
        };
        pos = next;
        let r = &pat[pos..];
        if let Some(FlagHeader::Bare { end, delta, next_x }) = parse_flag_header(pat, pos, xm) {
            (ci, xm, pos) = (delta.ci.unwrap_or(ci), next_x, end + 1);
        } else if r.starts_with('^') || r.starts_with(r"\A") || r.starts_with(r"\G") {
            (has_a, pos) = (true, pos + 1 + usize::from(r.starts_with('\\')));
        } else if !xm
            && (r.starts_with("(?<=") || r.starts_with("(?<!"))
            && let Some(end) = matching_paren_x(r, 0, false)
            && !has_inline_flags(&r[4..end])
            && !has_forward_assert(&r[4..end])
        {
            (has_a, pos) = (true, pos + end + 1);
        } else {
            break;
        }
    }
    let lit = literal_prefix_x(&pat[pos..], xm);
    let ok = has_a && !lit.is_empty();
    (if ok { &pat[..pos] } else { "" }, lit, ci)
}
fn find_lit(buf: &str, scan: usize, lit: &str, ci: bool) -> Option<usize> {
    (!lit.is_empty() && scan < buf.len()).then_some(())?;
    if !ci {
        return buf[scan..].find(lit).map(|r| scan + r);
    }
    let (hb, nb) = (buf.as_bytes(), lit.as_bytes());
    let end = hb.len().checked_sub(nb.len())?;
    (scan..=end).find(|&i| hb[i..i + nb.len()].eq_ignore_ascii_case(nb))
}
/// Max negative-right-bound reach and tail lookahead width in chars.
pub(super) fn neg_bounds(pat: &str) -> (Option<usize>, Option<usize>) {
    neg_bounds_opt(pat).unwrap_or((None, None))
}
fn neg_bounds_opt(pat: &str) -> Option<(Option<usize>, Option<usize>)> {
    (split_alt_checked(pat, false)?.len() == 1).then_some(())?;
    let (bs, mut i, mut cut, mut tail_la) = (pat.as_bytes(), 0, 0, Some(0usize));
    let (mut cur_x, mut cut_x) = (false, false);
    while i < bs.len() {
        i = skip_trivia_pos(pat, i, cur_x)?;
        if i >= bs.len() {
            break;
        }
        let br = b"pPxuU".contains(bs.get(i + 1).unwrap_or(&0)) && bs.get(i + 2) == Some(&b'{');
        let mut end = match bs[i] {
            b'\\' if br => i + 4 + pat[i + 3..].find('}')?,
            b'\\' => esc_next(pat, i),
            b'[' => skip_class(bs, i)?,
            b'(' => match parse_flag_header(pat, i, cur_x) {
                Some(FlagHeader::Bare { end, next_x, .. }) => {
                    (cur_x, i) = (next_x, end + 1);
                    continue;
                }
                hdr => {
                    let e = matching_paren_x(pat, i, cur_x)?;
                    (hdr.is_some() || !has_bare_flags(&pat[i + 1..e], cur_x)).then_some(e + 1)?
                }
            },
            _ => next_char(pat, i),
        };
        let qpos = skip_trivia_pos(pat, end, cur_x)?;
        let q_after = match bs.get(qpos) {
            Some(b'*' | b'+' | b'?') => Some(qpos + 1),
            Some(b'{') => parse_brace_quant_x(pat, qpos, cur_x).map(|t| t.2),
            _ => None,
        };
        if let Some(after) = q_after {
            end = skip_quant_suffix(pat, after, cur_x)?;
        }
        let tok = &pat[i..end];
        if scan_pat_syntax_x(tok, PatCheck::NegRightBound, cur_x) {
            (cut, cut_x) = (end, cur_x);
            tail_la = if bs[i] == b'('
                && bs[end - 1] == b')'
                && let Some(p) = skip_trivia_pos(tok, 1, cur_x)
                && tok.as_bytes().get(p) == Some(&b'?')
                && let Some(q) = skip_trivia_pos(tok, p + 1, cur_x)
                && tok.as_bytes().get(q) == Some(&b'!')
            {
                tail_la
                    .zip(max_match_chars_x(&tok[q + 1..tok.len() - 1], cur_x))
                    .map(|(a, b)| a.max(b))
            } else {
                matches!(tok, r"\b" | r"\B" | r"\<" | r"\>")
                    .then(|| tail_la.map(|a| a.max(1)))
                    .flatten()
            };
        }
        i = end;
    }
    (cut > 0 && !scan_pat_syntax_x(&pat[cut..], PatCheck::NegRightBound, cut_x))
        .then(|| (max_match_chars(&pat[..cut]), tail_la))
}
fn find_nonempty_caps(regex: &Regex, text: &str, mut pos: usize) -> Option<(usize, MatchedOpen)> {
    while pos <= text.len() {
        let caps = regex.captures_from_pos(text, pos).ok().flatten()?;
        let m = caps.get(0)?;
        if m.end() > m.start() {
            let (s, len, end) = (m.start(), m.end() - m.start(), text.len() - m.start());
            return Some((
                s,
                MatchedOpen {
                    caps: caps_map(regex, &caps),
                    len,
                    end,
                },
            ));
        }
        (m.start() < text.len()).then_some(())?;
        pos = next_char(text, m.start());
    }
    None
}
type CacheCell = Cell<Option<(usize, Option<usize>)>>;
fn cached_find(c: &Closers, cache: &CacheCell, buf: &str, from: usize) -> Option<usize> {
    if let Some((qf, hit)) = cache.get()
        && from >= qf
        && hit.is_none_or(|h| from <= h)
    {
        return hit;
    }
    let hit = c.find_from_for(buf, from, true).map(|(a, _)| a);
    cache.set(Some((from, hit)));
    hit
}
fn next_merged(ends: &[usize], idx: &mut usize, extra: &mut BTreeSet<usize>) -> Option<usize> {
    match (ends.get(*idx).copied(), extra.first().copied()) {
        (Some(a), Some(b)) if b < a => extra.pop_first(),
        (Some(a), b) => {
            *idx += 1;
            let _ = (b == Some(a)).then(|| extra.pop_first());
            Some(a)
        }
        (None, _) => extra.pop_first(),
    }
}
fn plain_body(body: &Body) -> bool {
    matches!(body, Body::Text)
        || matches!(body, Body::Json(a) if a.string_delims.is_empty() && !a.unquoted_keys)
        || matches!(body, Body::Tags { delims, json_tag: None, .. }
            if delims.as_ref().is_none_or(|d| d.type_forbid.is_none()))
}
fn compile_nl(pre: &str, s: &str, suf: &str) -> Option<Regex> {
    Regex::new(&format!("{pre}{s}{suf}"))
        .ok()
        .or_else(|| Regex::new(&format!("{pre}{s}\n{suf}")).ok())
}
struct SupPlan {
    sup_re: Option<Regex>,
    sup_anc: Option<Regex>,
    sup_max: bool,
    pos_re: Option<Regex>,
    pos_anc: Option<Regex>,
}
/// Cached pattern-only state for bounded EOF tool-start matching.
pub(super) struct EofPlan {
    has_g: bool,
    has_k: bool,
    rbound: bool,
    no_neg: bool,
    neg_reach: Option<usize>,
    neg_la_max: Option<usize>,
    max_c: Option<usize>,
    g_re: Option<Regex>,
    anc_re: Option<Regex>,
    lit: String,
    scan_ci: bool,
    left_re: Option<Regex>,
    sup: OnceLock<Option<SupPlan>>,
}
impl EofPlan {
    fn build(regex: &Regex, opt_prefix: Option<&str>, prefix: &str) -> Self {
        use PatCheck::*;
        let pat = regex.as_str();
        let (has_g, has_k, rbound, no_neg) = (
            scan_pat_syntax(pat, SearchAnchor),
            scan_pat_syntax(pat, KeepOut),
            scan_pat_syntax(pat, RightBound),
            !scan_pat_syntax(pat, NegRightBound),
        );
        let g_re = has_g.then(|| anchor_g_to_start(pat)).flatten();
        let s = g_re.as_ref().unwrap_or(regex).as_str();
        let can_anc = !has_k && (!has_g || g_re.is_some());
        let anc_re = can_anc.then(|| compile_nl(r"\G(?:(?:", s, ")|)")).flatten();
        let (left_a, lit, scan_ci) = if prefix.is_empty() && opt_prefix.is_none() {
            scan_start_lit(s)
        } else {
            ("", String::new(), false)
        };
        let left_re = (can_anc && !left_a.is_empty())
            .then(|| Regex::new(&format!(r"\G(?:(?:{left_a})|())")).ok())
            .flatten();
        let (neg_reach, neg_la_max) = if no_neg { (None, None) } else { neg_bounds(s) };
        Self {
            has_g,
            has_k,
            rbound,
            no_neg,
            neg_reach,
            neg_la_max,
            max_c: max_consume_chars(s),
            g_re,
            anc_re,
            lit,
            scan_ci,
            left_re,
            sup: OnceLock::new(),
        }
    }
    fn sup(&self, rx_src: &str) -> Option<&SupPlan> {
        self.sup
            .get_or_init(|| {
                let (sup_src, pos_src) = strip_zero_width(rx_src)?;
                let anc = |s: &str| compile_nl(r"\A(?:", s, ")");
                let pos = |s: &str| RegexBuilder::new(s).backtrack_limit(16_384).build().ok();
                Some(SupPlan {
                    sup_re: Regex::new(&sup_src).ok(),
                    sup_anc: anc(&sup_src),
                    sup_max: sup_exact_max(&sup_src),
                    pos_re: pos_src.as_deref().and_then(pos),
                    pos_anc: pos_src.as_deref().and_then(anc),
                })
            })
            .as_ref()
    }
}
/// Finds a tool opener, bounding deferred regexes at EOF.
pub(super) fn find_tool_start(
    spec: &BlockSpec,
    stops: &Closers,
    outer_close: Option<&str>,
    buf: &str,
    eof: bool,
) -> Option<(usize, Option<MatchedOpen>)> {
    use FallbackOpener::{DeferEof, OptGeneral, OptLit};
    let Opener::Pattern {
        opt_prefix,
        prefix,
        lead_ws,
        fallback,
        regex,
        eof: ep,
        ..
    } = &spec.open
    else {
        return spec.open.find_for(buf, eof).map(|(at, _)| (at, None));
    };
    if !eof || !matches!(fallback, OptGeneral(..) | DeferEof | OptLit(..)) {
        return spec.open.find_for(buf, eof).map(|(at, _)| (at, None));
    }
    let first_stop = stops.find_for(buf, true).map(|(a, _)| a);
    let oc = outer_close.and_then(|c| buf.find(c)).unwrap_or(buf.len());
    let start_limit = first_stop.unwrap_or(buf.len()).min(oc);
    (start_limit > 0).then_some(())?;
    let plan = ep.get_or_init(|| Box::new(EofPlan::build(regex, opt_prefix.as_deref(), prefix)));
    let rx = plan.g_re.as_ref().unwrap_or(regex);
    let try_at = |end: usize, at: usize| -> Option<MatchedOpen> {
        let re = plan.anc_re.as_ref().unwrap_or(rx);
        let caps = (at < end).then(|| re.captures_from_pos(&buf[..end], at).ok().flatten())??;
        let m = caps.get(0).filter(|m| m.start() == at && m.end() > at)?;
        let (caps, len, end) = (caps_map(re, &caps), m.end() - at, end - at);
        Some(MatchedOpen { caps, len, end })
    };
    let (close_lc, mono_end) = (
        spec.close.needs_left_context(),
        !spec.xtml_attrs() && plain_body(&spec.body),
    );
    let fast_end = mono_end && !close_lc && !stops.needs_left_context();
    let (cc, sc) = (Cell::new(None), Cell::new(None));
    let scc = Cell::new(None::<(usize, usize, Option<usize>)>);
    let block_end = |at: usize, oe: usize| -> Option<usize> {
        if fast_end {
            let bad = !spec.close.is_extended()
                && cached_find(stops, &sc, buf, at).is_some_and(|s| s < oe);
            (!bad).then_some(())?;
            let (c, s) = (
                cached_find(&spec.close, &cc, buf, oe),
                cached_find(stops, &sc, buf, oe),
            );
            if let Some(s) = s.filter(|&s| c.is_none_or(|c| s <= c)) {
                let hit = match scc.get() {
                    Some((cs, qf, h)) if cs == s && oe >= qf && h.is_none_or(|x| oe <= x) => h,
                    _ => {
                        let h = spec
                            .close
                            .find_from_for(&buf[..s], oe, true)
                            .map(|(a, _)| a);
                        scc.set(Some((s, oe, h)));
                        h
                    }
                };
                return Some(hit.unwrap_or(s));
            }
            return Some(c.unwrap_or(buf.len()));
        }
        let (block, olen) = (&buf[at..], oe - at);
        let stop_hit = if spec.xtml_attrs() {
            find_attr_closer(&mut AttrScan::default(), stops, block, true)
        } else {
            (!spec.close.is_extended())
                .then(|| stops.find_for(block, true))
                .flatten()
        };
        (!stop_hit.is_some_and(|(s, _)| s < olen)).then_some(())?;
        let body = find_call_body_in(spec, stops, block, olen, &block[olen..]).0;
        Some(oe + body.len())
    };
    let verify = |at: usize, end: usize| {
        try_at(end, at)
            .filter(|m| block_end(at, at + m.len) == Some(end))
            .map(|m| (at, Some(m)))
    };
    let accept_full = |at: usize, min_off: usize, m: MatchedOpen| {
        let end = mono_end
            .then(|| block_end(at, at + m.len))
            .flatten()
            .filter(|&e| block_end(at, min_off) == Some(e))?;
        if end == buf.len() {
            Some((at, Some(m)))
        } else {
            verify(at, end)
        }
    };
    let raw_ends = || {
        let mut out = BTreeSet::new();
        let add = |out: &mut BTreeSet<usize>, c: &Closers, s: &str, off: usize| {
            let mut scan = 0;
            while let Some((a, _)) = c.find_from_for(s, scan, true).filter(|&(a, _)| a < s.len()) {
                let _ = (off + a > 0).then(|| out.insert(off + a));
                scan = next_char(s, a);
            }
        };
        add(&mut out, stops, buf, 0);
        let pat_s = spec.close.pattern_str();
        let nrb = pat_s.is_some_and(|p| scan_pat_syntax(p, PatCheck::NegRightBound));
        let neg_lc =
            close_lc && pat_s.is_some_and(|p| scan_pat_syntax(p, PatCheck::NegLeftContext));
        let stop_ends = first_stop
            .filter(|_| nrb)
            .map_or_else(Vec::new, |fs| reachable_stops(spec, stops, buf, fs));
        let lim = match &spec.body {
            _ if mono_end => start_limit,
            Body::Json(_) => first_stop.unwrap_or(buf.len()),
            _ => buf.len(),
        };
        for end in std::iter::once(buf.len()).chain(stop_ends) {
            if neg_lc {
                buf[..end.min(lim)]
                    .char_indices()
                    .for_each(|(p, _)| add(&mut out, &spec.close, &buf[p..end], p));
            } else {
                add(&mut out, &spec.close, &buf[..end], 0);
            }
        }
        out.insert(buf.len());
        out
    };
    if !plan.has_k && !plan.rbound {
        let (at, m) = find_nonempty_caps(rx, buf, 0).filter(|&(a, _)| a < start_limit)?;
        if let Some(hit) = accept_full(at, at + spec.open.min_close_offset(&buf[at..]), m) {
            return Some(hit);
        }
    }
    let fold_safe = buf.is_ascii() || !plan.lit.bytes().any(|b| b"kKsS".contains(&b));
    let (p0, ci) = if !prefix.is_empty() {
        (prefix.as_str(), false)
    } else if !plan.scan_ci || (plan.lit.is_ascii() && fold_safe) {
        (plan.lit.as_str(), plan.scan_ci)
    } else {
        ("", false)
    };
    let p1 = opt_prefix.as_deref().unwrap_or("");
    if !*lead_ws
        && !plan.has_k
        && (!plan.has_g || plan.g_re.is_some())
        && (!p0.is_empty() || !p1.is_empty())
    {
        let (max_c, no_neg) = (plan.max_c, plan.no_neg);
        let mono = mono_end && max_c.is_none() && no_neg;
        let sp = (!no_neg && (!mono_end || max_c.is_none()))
            .then(|| plan.sup(rx.as_str()))
            .flatten();
        let mut sup_re = sp.and_then(|s| s.sup_re.as_ref());
        let sup_anc = sp.and_then(|s| s.sup_anc.as_ref());
        let sup_max = sp.is_some_and(|s| s.sup_max);
        let mut pos_re = sp.and_then(|s| s.pos_re.as_ref());
        let pos_anc = sp.and_then(|s| s.pos_anc.as_ref());
        let skip_to = |re: &mut Option<&Regex>, from: usize| -> Option<usize> {
            let Some(r) = *re else { return Some(from) };
            match r.find_from_pos(buf, from) {
                Ok(m) => m.filter(|m| m.start() < start_limit).map(|m| m.start()),
                Err(_) => {
                    *re = None;
                    Some(from)
                }
            }
        };
        let check_end = |at: usize, end: usize| -> Option<(usize, Option<MatchedOpen>)> {
            let m = try_at(end, at)?;
            let act = block_end(at, at + m.len)?;
            if act == end {
                Some((at, Some(m)))
            } else {
                verify(at, act)
            }
        };
        enum RxScan {
            Init,
            Next(usize),
            Done,
            Off,
        }
        use RxScan::*;
        let scan_rx = no_neg
            || plan.neg_reach.is_some()
            || (sp.is_some() && sup_max && pos_anc.is_none() && plan.neg_la_max.is_some());
        let mut rx_scan = if scan_rx { Init } else { Off };
        let mut cands: Option<Vec<usize>> = None;
        let mut scan = 0;
        'cand: while let Some((at, plen)) = find_lit(buf, scan, p0, ci)
            .map(|a| (a, p0.len()))
            .into_iter()
            .chain(find_lit(buf, scan, p1, false).map(|a| (a, p1.len())))
            .min()
            .filter(|&(a, _)| a < start_limit)
        {
            scan = next_char(buf, at);
            if plan.left_re.as_ref().is_some_and(|r| {
                r.captures_from_pos(buf, at)
                    .ok()
                    .flatten()
                    .is_none_or(|c| c.get(r.captures_len() - 1).is_some())
            }) {
                continue;
            }
            if matches!(rx_scan, Next(h) if h < at) {
                rx_scan = Init;
            }
            let reach_end = plan.neg_reach.and_then(|r| advance_chars(buf, at, r));
            let mut full_none = matches!(rx_scan, Done) || matches!(rx_scan, Next(h) if h > at);
            let min_end = (at + plen).max(at + spec.open.min_close_offset(&buf[at..]));
            let mut probed = min_end;
            if mono_end && (sp.is_some() || mono) && !(full_none && reach_end.is_some()) {
                let lim = (buf.len() - at) / 4;
                for _ in 0..4 {
                    let Some(end) = block_end(at, probed) else {
                        continue 'cand;
                    };
                    if end.saturating_sub(at) > lim {
                        break;
                    }
                    if let Some(hit) = check_end(at, end) {
                        return Some(hit);
                    }
                    if end >= buf.len() {
                        continue 'cand;
                    }
                    probed = next_char(buf, end);
                }
            }
            let (min_e, sup_end) = match (full_none && reach_end.is_some(), sup_anc) {
                (false, Some(sa)) => match sa.find(&buf[at..]).ok() {
                    Some(None) => {
                        scan = skip_to(&mut sup_re, scan)?;
                        continue;
                    }
                    Some(Some(m)) => {
                        let hi = (m.end() > 0).then_some(at + m.end());
                        let Some(f) = sup_floor(sa, buf, at, min_end, hi) else {
                            continue;
                        };
                        (f, sup_max.then_some(at + m.end()))
                    }
                    None => (min_end, None),
                },
                _ => (min_end, None),
            };
            let freeze_end = pos_anc
                .is_none()
                .then(|| {
                    sup_end
                        .zip(plan.neg_la_max)
                        .and_then(|(s, w)| advance_chars(buf, s, w))
                })
                .flatten();
            let reach_end = reach_end.into_iter().chain(freeze_end).min();
            if !(full_none && reach_end.is_some())
                && pos_anc.is_some_and(|pa| !pa.is_match(&buf[at..]).unwrap_or(true))
            {
                scan = skip_to(&mut pos_re, scan)?;
                continue;
            }
            let cap = max_c
                .and_then(|n| advance_chars(buf, at, n))
                .unwrap_or(buf.len())
                .min(sup_end.unwrap_or(buf.len()));
            let need_rx = reach_end.is_some_and(|re| !mono_end || cap >= re);
            if matches!(rx_scan, Init) && (no_neg || need_rx) {
                rx_scan = match rx.find_from_pos(buf, at) {
                    Ok(Some(m)) if !no_neg || m.start() < start_limit => Next(m.start()),
                    Ok(_) if no_neg => return None,
                    Ok(_) => Done,
                    Err(_) => Off,
                };
                full_none = matches!(rx_scan, Done) || matches!(rx_scan, Next(h) if h > at);
            }
            if matches!(rx_scan, Off)
                && need_rx
                && let Some(anc) = &plan.anc_re
                && anc
                    .find_from_pos(buf, at)
                    .is_ok_and(|m| m.is_none_or(|m| m.end() == at))
            {
                full_none = true;
            }
            if no_neg
                && let Next(h) = rx_scan
                && h > at
            {
                scan = h.max(scan);
                continue;
            }
            let re_lim = full_none.then_some(reach_end).flatten();
            if mono {
                let Some(mf) = try_at(buf.len(), at) else {
                    continue;
                };
                if let Some(hit) = accept_full(at, min_end, mf) {
                    return Some(hit);
                }
            }
            if !mono_end {
                if no_neg && try_at(buf.len(), at).is_none() {
                    continue;
                }
                let ends = cands.get_or_insert_with(|| raw_ends().into_iter().collect());
                let lo = ends.partition_point(|&e| e < min_e);
                let (mut idx, mut extra, mut seen) = (lo, BTreeSet::new(), BTreeSet::new());
                while let Some(end) = next_merged(ends, &mut idx, &mut extra)
                    .filter(|&e| re_lim.is_none_or(|re| e < re))
                {
                    if let Some(m) = try_at(end, at)
                        && let Some(act) = block_end(at, at + m.len)
                    {
                        if act == end {
                            return Some((at, Some(m)));
                        }
                        if act > at && ends[lo..].binary_search(&act).is_err() && seen.insert(act) {
                            extra.insert(act);
                        }
                    }
                }
                continue;
            }
            let mut p = min_e.max(probed);
            while let Some(end) = (p <= cap)
                .then(|| block_end(at, p))
                .flatten()
                .filter(|&e| re_lim.is_none_or(|re| e < re))
            {
                if let Some(hit) = check_end(at, end) {
                    return Some(hit);
                }
                if end >= cap {
                    break;
                }
                p = next_char(buf, end);
            }
        }
        return None;
    }
    let (mut seen, mut best) = (raw_ends(), None::<(usize, usize, MatchedOpen)>);
    let (mut pend, no_g) = (seen.clone(), plan.has_g && plan.g_re.is_none());
    while let Some(end) = pend.pop_first() {
        let mut pos = 0;
        while pos < end
            && let Some((at, m)) = find_nonempty_caps(rx, &buf[..end], pos)
        {
            if at >= start_limit || best.as_ref().is_some_and(|&(a, e, _)| (at, end) >= (a, e)) {
                if !plan.has_k || no_g {
                    break;
                }
                pos = next_char(buf, pos);
                continue;
            }
            if let Some(act) = block_end(at, at + m.len) {
                if act == end {
                    best = Some((at, end, m));
                    break;
                }
                let _ = (act > 0 && seen.insert(act)).then(|| pend.insert(act));
            }
            if no_g {
                break;
            }
            pos = next_char(buf, if plan.has_k { pos } else { at });
        }
    }
    best.map(|(at, _, m)| (at, Some(m)))
}
