//! The router of experts: top-k ids and their gates.

use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, is_bf16, pick_cores};
use tessera_graph::{Act, Stage};
use tessera_kernels::route::{match_bias, route_head, route_take, whole_rows};
use tessera_lower::{Compute, Draft, T, Term, Tree, plan_target, sites};

static KERNEL: Axk = Axk::new(include_str!("route.axk"));
/// Bytes of one OCM beat.
const BEAT_BYTES: usize = 32;
/// Values in a beat of fp32.
const BEAT: usize = BEAT_BYTES / 4;
/// Maximum column width exact in fp32 id conversion.
const MAX_WIDTH: usize = 1 << 22;
/// Words per entry in `step_words`.
const STEP_WORDS: usize = 8;

tessera_lower::knob_table! {
    kernel "ax8860_route" as RouteTune;
    // Minimum rows to split across 4 cores.
    core_rows = 4, knob 1..=u32::MAX as u64;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
    // Split wide columns across parallel vector units.
    split_cols = 1, knob 0..=1;
    // Minimum columns to split across vector units.
    split_min_width = 128, knob 32..=u32::MAX as u64;
    // Split row groups across up to 4 vector units.
    split_rows = 1, knob 0..=1;
    // Chunk width for two-stage top-k. Zero disables it.
    chunk_cols = 16, knob 0..=u32::MAX as u64;
    // Target rows per core per pass in chunked mode.
    chunk_rows = 1024, knob 32..=u32::MAX as u64;
    // Minimum total rows to consider chunked top-k.
    chunk_min_rows = 384, knob 32..=u32::MAX as u64;
    // Minimum columns to consider chunked top-k.
    chunk_min_width = 128, knob 64..=u32::MAX as u64;
}

/// How gates come from the picked scores.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ids = 0,
    Shares = 1,
    Softmax = 2,
}

/// The kernel has no floor of 1e-6 under the root.
const MIN_UP: f32 = 1e30;

/// Optional activation fused before bias and top-k.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PreAct {
    None = 0,
    Sigmoid = 1,
    SqrtSoftplus = 2,
}

/// One router.
#[derive(Clone, Copy)]
struct Site {
    top: sites::Top,
    scores: T,
    /// The bias, and whether the sums are fp32.
    bias: Option<(T, bool)>,
    mode: Mode,
    act: PreAct,
    /// Scale applied to raw logits before `act`.
    inv_temp: f32,
    scale: f32,
    /// A pick of -inf has the score 0.
    empty_zero: bool,
}

fn bits(value: f32) -> i32 {
    value.to_bits().cast_signed()
}

/// Packed scalar and column constants for `width` scores.
fn consts(width: usize, scale: f32, inv_temp: f32, empty_zero: bool) -> Vec<(&'static str, Const)> {
    let columns = width.next_multiple_of(BEAT);
    let huge = 126f32.exp2();
    let least = if empty_zero { -huge } else { -125f32.exp2() };
    let scalars = vec![
        bits(1.0),
        bits(0.0),
        bits(-1.0),
        bits(0.5),
        bits(huge),
        bits(127f32.exp2()),
        bits(12_582_912.0),
        bits(width as f32),
        bits(scale),
        bits(inv_temp),
        bits(std::f32::consts::LOG2_E),
        bits(-std::f32::consts::LOG2_E),
        bits(-32_767.5),
        bits(1.0 / 65_536.0),
        bits(-65_536.0),
        bits(least),
    ];
    let mut falling = Vec::with_capacity(columns);
    for column in 0..columns {
        falling.push(bits(width.saturating_sub(column) as f32));
    }
    let mut out = vec![
        ("scalar_words", Const::Words(scalars)),
        ("falling_words", Const::Words(falling)),
    ];
    if width < columns {
        let mut limits = Vec::with_capacity(columns);
        for column in 0..columns {
            let sign = if column < width { 1.0 } else { -1.0 };
            limits.push(bits(sign * huge));
        }
        out.push(("limit_words", Const::Words(limits)));
    }
    out
}

/// Per-core pass table for looped multi-block execution.
fn build_steps(
    cores: usize,
    batch: usize,
    per_core: usize,
    strides: [usize; 3],
) -> Option<(Vec<i32>, usize)> {
    let (base, rem) = (batch / cores, batch % cores);
    if base < per_core {
        return None;
    }
    let mut core_starts = Vec::with_capacity(cores);
    let mut max_passes = 0usize;
    for c in 0..cores {
        let start = c * base + c.min(rem);
        let len = base + usize::from(c < rem);
        let n = len.div_ceil(per_core);
        max_passes = max_passes.max(n);
        let mut starts = Vec::with_capacity(n);
        for p in 0..n {
            starts.push(start + (p * per_core).min(len - per_core));
        }
        core_starts.push(starts);
    }
    let mut words = vec![0i32; cores * (max_passes + 1) * STEP_WORDS];
    for (c, starts) in core_starts.iter().enumerate() {
        let table = c * (max_passes + 1);
        for (p, &row) in starts.iter().enumerate() {
            let entry = [
                i32::try_from(row.checked_mul(strides[0])?).ok()?,
                i32::try_from(row.checked_mul(strides[1])?).ok()?,
                i32::try_from(row.checked_mul(strides[2])?).ok()?,
                i32::try_from((table + p + 1) * STEP_WORDS * 4).ok()?,
                0,
            ];
            let dst = (table + p) * STEP_WORDS;
            words[dst..dst + entry.len()].copy_from_slice(&entry);
        }
        words[(table + starts.len()) * STEP_WORDS + 4] = 1;
    }
    Some((words, max_passes))
}

/// Packed constants for two-stage chunked top-k.
fn chunk_consts(
    width: usize,
    chunk_c: usize,
    per_core: usize,
    picks: usize,
) -> Vec<(&'static str, Const)> {
    let n_chunks = width / chunk_c;
    let scalars = vec![
        bits(n_chunks as f32),
        bits(chunk_c as f32),
        bits(-127f32.exp2()),
        0,
        0,
        0,
        0,
        0,
    ];
    let mut left_g = Vec::with_capacity(n_chunks);
    for g in 0..n_chunks {
        left_g.push(bits((n_chunks - g) as f32));
    }
    let mut chunk_c_words = Vec::with_capacity(2 * chunk_c);
    for c in 0..chunk_c {
        chunk_c_words.push(bits((chunk_c - c) as f32));
    }
    for c in 0..chunk_c {
        chunk_c_words.push(bits(c as f32));
    }
    let mut row_base = Vec::with_capacity(per_core);
    for r in 0..per_core {
        row_base.push(bits((r * n_chunks) as f32));
    }
    let mut pick_words = vec![0i32; (picks + 1) * STEP_WORDS];
    for p in 0..picks {
        pick_words[p * STEP_WORDS] = ((p + 1) * STEP_WORDS * 4) as i32;
    }
    pick_words[picks * STEP_WORDS + 4] = 1;
    vec![
        ("chunk_scalar_words", Const::Words(scalars)),
        ("chunk_g_words", Const::Words(left_g)),
        ("chunk_c_words", Const::Words(chunk_c_words)),
        ("row_chunk_words", Const::Words(row_base)),
        ("pick_words", Const::Words(pick_words)),
    ]
}

/// Compiles one two-stage chunked variant for `site`.
fn build_chunked(
    tree: &Tree,
    base: &[(&'static str, usize)],
    base_consts: &[(&'static str, Const)],
    [rows, width, cores, picks]: [usize; 4],
    chunk_c: usize,
    target_rows: usize,
) -> Option<(&'static str, usize, usize)> {
    let n_chunks = width / chunk_c;
    let max_per_core = (rows / cores).min(target_rows.max(32));
    let mut per_core = (max_per_core / 32) * 32;
    while per_core >= 32 {
        let max_len = rows.div_ceil(cores);
        let chunk_passes = max_len.div_ceil(per_core);
        if per_core.saturating_mul(n_chunks) < 65_536 && chunk_passes <= 4 {
            let mut lconsts = base_consts.to_vec();
            lconsts.extend(chunk_consts(width, chunk_c, per_core, picks));
            let mut lparams = base.to_vec();
            lparams.extend([
                ("parts", 1),
                ("fold_row", 0),
                ("split_rows", 0),
                ("lean", 0),
                ("chunk_c", chunk_c),
                ("chunk_passes", chunk_passes),
                ("max_passes", picks),
                ("rows", per_core * cores),
            ]);
            if let Some(text) = KERNEL.exact_with(tree, &lparams, &lconsts) {
                return Some((text, per_core * cores, picks));
            }
        }
        per_core /= 2;
        per_core = (per_core / 32) * 32;
    }
    None
}

/// Per-core OCM tensor budget (`OCM_END - OCM_START`).
const CORE_OCM: usize = 0x70_0000 - 0x65c00;

/// Compiles one `(parts, fold_row, split_rows)` configuration for `site`.
fn build_variant(
    tree: &Tree,
    base: &[(&'static str, usize)],
    base_consts: &[(&'static str, Const)],
    [rows, columns, cores]: [usize; 3],
    biased: bool,
    strides: [usize; 3],
    cfg: [usize; 3],
) -> Option<(&'static str, usize, usize)> {
    let [parts, fold_row, split_rows] = cfg;
    let row_bytes = columns * 4;
    let lean_mult = 3 + usize::from(biased);
    let full_mult = 6 + usize::from(biased);
    let max_per_core = ((CORE_OCM / row_bytes.max(1)).saturating_sub(1) / lean_mult).clamp(1, 32);
    let try_pair = |params: &mut Vec<(&'static str, usize)>,
                    consts: &[(&'static str, Const)],
                    per_core: usize| {
        let full_bytes = (full_mult * per_core.max(2) + 1).saturating_mul(row_bytes);
        if full_bytes <= CORE_OCM {
            params.push(("lean", 0));
            let found = KERNEL.exact_with(tree, params, consts);
            params.pop();
            if found.is_some() {
                return found;
            }
        }
        params.push(("lean", 1));
        let found = KERNEL.exact_with(tree, params, consts);
        params.pop();
        found
    };
    let per_core_single = rows.div_ceil(cores);
    if per_core_single <= max_per_core {
        let mut params = base.to_vec();
        params.extend([
            ("parts", parts),
            ("fold_row", fold_row),
            ("split_rows", split_rows),
            ("max_passes", 1),
            ("rows", rows),
        ]);
        if let Some(text) = try_pair(&mut params, base_consts, per_core_single) {
            return Some((text, rows, 1));
        }
    }
    // Multi-pass loop with `segment until` for large batches.
    let mut per_core = (rows / cores).min(max_per_core);
    while per_core >= 1 {
        if let Some((step_words, passes)) = build_steps(cores, rows, per_core, strides) {
            let mut lconsts = base_consts.to_vec();
            lconsts.push(("step_words", Const::Words(step_words)));
            let mut lparams = base.to_vec();
            lparams.extend([
                ("parts", parts),
                ("fold_row", fold_row),
                ("split_rows", split_rows),
                ("max_passes", passes),
                ("rows", per_core * cores),
            ]);
            if let Some(text) = try_pair(&mut lparams, &lconsts, per_core) {
                return Some((text, per_core * cores, passes));
            }
        }
        per_core /= 2;
    }
    None
}

fn drafts_for(tree: &Tree, at: T, ids: T, site: Site, choice_base: usize) -> Vec<Draft> {
    let sites::Top { rows, width, k, .. } = site.top;
    // An id has 22 bits below 1.5 * 2^23.
    if tree.lanes != 16 || width >= MAX_WIDTH || tree.node(ids).form.name() != "u32" {
        return Vec::new();
    }
    let fp32 = |t: T| is_bf16(tree.node(t).form).map(|narrow| usize::from(!narrow));
    let Some(fp32_scores) = fp32(site.scores) else {
        return Vec::new();
    };
    let write_ids = site.mode == Mode::Ids || tree.root(ids);
    let tune = RouteTune::at(&tree.knobs, plan_target(tree, rows));
    if !matches!(tune.max_cores(), 1 | 4) {
        return Vec::new();
    }
    let cores = pick_cores(rows, tune.core_rows(), tune.max_cores());
    let scaled_raw = usize::from((site.inv_temp - 1.0).abs() > f32::EPSILON);
    let mut base = vec![
        ("n_cores", cores),
        ("batch", rows),
        ("width", width),
        ("picks", k),
        ("mode", site.mode as usize),
        ("act", site.act as usize),
        ("scaled_raw", scaled_raw),
        ("empty_zero", usize::from(site.empty_zero)),
        ("write_ids", usize::from(write_ids)),
        ("fp32_scores", fp32_scores),
    ];
    let mut from = vec![site.scores];
    if let Some((bias, fp32_sums)) = site.bias {
        let Some(fp32_bias) = fp32(bias) else {
            return Vec::new();
        };
        base.extend([
            ("biased", 1),
            ("fp32_bias", fp32_bias),
            ("fp32_sums", usize::from(fp32_sums)),
        ]);
        from.push(bias);
    }
    let fp32_gates = if site.mode != Mode::Ids {
        let Some(fg) = fp32(at) else {
            return Vec::new();
        };
        base.push(("fp32_gates", fg));
        fg
    } else {
        1
    };
    let strides = [
        width * if fp32_scores == 1 { 4 } else { 2 },
        k * if fp32_gates == 1 { 4 } else { 2 },
        k * 4,
    ];
    let base_consts = consts(width, site.scale, site.inv_temp, site.empty_zero);
    let columns = width.next_multiple_of(BEAT);
    let max_per_core = rows.div_ceil(cores);
    let single_group = max_per_core <= 8;
    let sr = tune.split_rows();
    let mut configs = vec![[1, 0, 0]];
    if sr > 0 && (4..=16).contains(&max_per_core) {
        configs.push([1, 0, 1]);
    }
    if tune.split_cols() > 0 && single_group && columns >= tune.split_min_width() {
        if rows <= cores && columns.is_multiple_of(2 * BEAT) {
            configs.push([1, 1, 0]);
            if width == columns && columns >= 1024 && columns.is_multiple_of(4 * BEAT) {
                configs.push([2, 1, 0]);
            }
        }
        if rows > cores && width == columns && columns.is_multiple_of(2 * BEAT) {
            configs.push([2, 0, 0]);
        }
    }
    let reads: Vec<_> = from.iter().map(|&t| tree.node(t).form).collect();
    let mut writes = vec![tree.node(at).form];
    if write_ids && site.mode != Mode::Ids {
        writes.push(tree.node(ids).form);
    }
    let two = writes.len() > 1;
    let mut out = Vec::new();
    let push_draft =
        |out: &mut Vec<Draft>, text: &'static str, rows_each: usize, passes: usize, idx: usize| {
            let kernel = KeptKernel {
                base: AxKernel {
                    name: "ax8860_route",
                    text,
                    sizes: vec![rows, width, k, rows_each],
                    work: rows * width * k,
                    reads: reads.clone(),
                    writes: writes.clone(),
                },
                kept_out: KeptOut::None,
                skip_tail: 0,
                passes: passes.into(),
                commit_text: None,
            };
            let draft = Draft::new(kernel, from.clone(), rows * k).choice(choice_base + idx);
            out.push(if two {
                draft.also(ids, rows * k)
            } else {
                draft
            });
        };
    let mut next_idx = 0;
    for cfg in configs {
        if let Some((text, rows_each, passes)) = build_variant(
            tree,
            &base,
            &base_consts,
            [rows, columns, cores],
            site.bias.is_some(),
            strides,
            cfg,
        ) {
            push_draft(&mut out, text, rows_each, passes, next_idx);
            next_idx += 1;
        }
    }
    let chunk_c = tune.chunk_cols();
    if chunk_c >= 16
        && chunk_c.is_multiple_of(16)
        && rows >= tune.chunk_min_rows()
        && width >= tune.chunk_min_width()
        && width >= 2 * chunk_c
        && width.is_multiple_of(chunk_c * BEAT)
        && rows / cores >= 32
        && let Some((text, rows_each, passes)) = build_chunked(
            tree,
            &base,
            &base_consts,
            [rows, width, cores, k],
            chunk_c,
            tune.chunk_rows(),
        )
    {
        push_draft(&mut out, text, rows_each, passes, next_idx);
    }
    out
}

/// Peels an optional finite non-root `Stage::Scale` off `t`.
fn peel_scale(tree: &Tree, t: T) -> (T, f32) {
    match tree.node(t).term {
        Term::Stage(Stage::Scale(v)) if !tree.root(t) && v.is_finite() => (tree.node(t).args[0], v),
        _ => (t, 1.0),
    }
}

/// Matches a sigmoid or sqrt-softplus chain at `scores`.
fn match_pre_act(tree: &Tree, site: &Site) -> Option<(PreAct, T, f32)> {
    let scores = site.scores;
    if tree.outputs.iter().any(|&(o, _)| o == scores) || tree.readers_of(scores).len() != 2 {
        return None;
    }
    let node = tree.node(scores);
    let (act, raw, inv_temp) = match node.term {
        Term::Stage(Stage::Act(Act::Sigmoid)) => {
            let (raw, inv_temp) = peel_scale(tree, node.args[0]);
            (PreAct::Sigmoid, raw, inv_temp)
        }
        Term::Stage(Stage::Scale(dn)) if dn.is_finite() && dn > 0.0 => {
            let &[s2] = tree.inner(node.args[0], &Term::Stage(Stage::Act(Act::SignedSqrt)))? else {
                return None;
            };
            let s2n = tree.node(s2);
            if tree.root(s2) {
                return None;
            }
            let Term::Stage(Stage::Scale(up)) = s2n.term else {
                return None;
            };
            let unit = f64::from(up) * f64::from(dn) * f64::from(dn);
            if !(up.is_finite() && up >= MIN_UP && (unit - 1.0).abs() < 1e-6) {
                return None;
            }
            let &[s4] = tree.inner(s2n.args[0], &Term::Stage(Stage::Act(Act::Softplus)))? else {
                return None;
            };
            let (raw, inv_temp) = peel_scale(tree, s4);
            (PreAct::SqrtSoftplus, raw, inv_temp)
        }
        _ => return None,
    };
    let ok = whole_rows(tree, &site.top, raw) && is_bf16(tree.node(raw).form).is_some();
    ok.then_some((act, raw, inv_temp))
}

/// The site of gates at `at`, and its ids.
fn gated(tree: &Tree, at: T) -> Option<(Site, T)> {
    let head = route_head(tree, at)?;
    let take = route_take(tree, head.take)?;
    let bias = match_bias(tree, take.top.x, take.scores, take.top.width)?;
    let mode = if head.post_softmax {
        Mode::Softmax
    } else {
        Mode::Shares
    };
    let site = Site {
        top: take.top,
        scores: take.scores,
        bias: bias.map(|(t, _, bf16_sums)| (t, !bf16_sums)),
        mode,
        act: PreAct::None,
        inv_temp: 1.0,
        scale: head.scale,
        empty_zero: true,
    };
    whole_rows(tree, &take.top, take.scores).then_some((site, take.ids))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((site, ids)) = gated(tree, at) {
        let mut drafts = drafts_for(tree, at, ids, site, 0);
        if drafts.is_empty() {
            return None;
        }
        let scores = tree.node(site.scores);
        let next = drafts.len();
        // The shares are a softmax of the picked logits.
        if site.mode == Mode::Shares
            && site.bias.is_none()
            && scores.term == Term::Stage(Stage::Softmax)
            && tree.compute_at(site.scores) != Compute::Exact
        {
            let logits = Site {
                scores: scores.args[0],
                mode: Mode::Softmax,
                empty_zero: false,
                ..site
            };
            drafts.extend(drafts_for(tree, at, ids, logits, next));
        } else if (tree.compute_at(site.scores) != Compute::Exact
            || is_bf16(tree.node(site.scores).form) == Some(false))
            && let Some((act, raw, inv_temp)) = match_pre_act(tree, &site)
        {
            let fused = Site {
                scores: raw,
                act,
                inv_temp,
                ..site
            };
            drafts.extend(drafts_for(tree, at, ids, fused, next));
        }
        return Some(drafts);
    }
    let top: sites::Top = tree.site(at)?;
    let biased = tree.node(top.x).args.iter().find_map(|&scores| {
        let (bias, _, bf16_sums) = match_bias(tree, top.x, scores, top.width)??;
        whole_rows(tree, &top, scores).then_some((scores, Some((bias, !bf16_sums))))
    });
    let (scores, bias) = biased.unwrap_or((top.x, None));
    let site = Site {
        top,
        scores,
        bias,
        mode: Mode::Ids,
        act: PreAct::None,
        inv_temp: 1.0,
        scale: 1.0,
        empty_zero: true,
    };
    if !whole_rows(tree, &top, scores) {
        return None;
    }
    let drafts = drafts_for(tree, at, at, site, 0);
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("ax8860_route", propose, lacks = LACKS);
