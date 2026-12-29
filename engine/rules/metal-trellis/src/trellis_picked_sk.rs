//! Picked trellis decode and split-K.

use crate::trellis_metal::{
    DEC_SMEM, GUESS, GroupMode, PickedTune, SK_SMEM, ScaleForm, book_slot, fixed, group_draft_for,
    indirect_meta_offset, lut_smem, picked_accepts, picked_scale_args,
};
use crate::trellis_tensor::{
    pg_sg_nblk, pg_sg_threads, pg_tx_entry, pg_tx_smem, pg_ws_name, pick_turn_pg_draft,
    source as tx_source,
};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree};
use tessera_mem::trellis::{MUL1_F16_BOOK, Q7X_BOOK, parse_form_any, parse_mix_half};

const REDUCE_THREADS: usize = 32;
/// Split-K decode entries, in `book_slot` order.
const SK_ENTRIES: [&str; 7] = book_row!("pick_sk");
/// Grouped split-K decode entries, in `book_slot` order.
const GRP_SK_ENTRIES: [&str; 7] = book_row!("pickgrp_sk");

/// Direct, split-K, grouped, grouped-2, and grouped split-K fixed-width entries.
macro_rules! fixed_row {
    ($book:literal, $bits:literal) => {
        [
            concat!("tm_pick_", $book, "_", $bits, "_t"),
            concat!("tm_pick_sk_", $book, "_", $bits, "_t"),
            concat!("tm_pickgrp_", $book, "_", $bits, "_t"),
            concat!("tm_pickgrp2_", $book, "_", $bits, "_t"),
            concat!("tm_pickgrp_sk_", $book, "_", $bits, "_t"),
        ]
    };
}

/// Fixed-width entry for direct, split-K, grouped, or grouped split-K decode.
pub(crate) fn fixed_pick(book: u32, bits: u32, kind: usize) -> Option<&'static str> {
    const SET: &[(u32, u32, [&str; 5])] = &[
        (1, 4, fixed_row!("mul1", "k2")),
        (1, 6, fixed_row!("mul1", "k3")),
        (1, 8, fixed_row!("mul1", "k4")),
        (2, 4, fixed_row!("pmcgx", "k2")),
        (2, 6, fixed_row!("pmcgx", "k3")),
        (2, 8, fixed_row!("pmcgx", "k4")),
        (3, 4, fixed_row!("pmul1xf16", "k2")),
        (3, 5, fixed_row!("pmul1xf16", "k2p5")),
        (3, 6, fixed_row!("pmul1xf16", "k3")),
        (3, 8, fixed_row!("pmul1xf16", "k4")),
        (MUL1_F16_BOOK, 12, fixed_row!("mul1f16", "k6")),
        (Q7X_BOOK, 4, fixed_row!("q7x", "k1")),
        (Q7X_BOOK, 5, fixed_row!("q7x", "k1p25")),
    ];
    SET.iter()
        .find(|&&(b, k, _)| b == book && k == bits)
        .map(|s| s.2[kind])
}

/// Explains why `picked_trellis_metal` declined a trellis site.
pub(crate) fn why_picked(tree: &Tree, at: T) -> Option<String> {
    let (s, _) = Coded::find_capped(tree, at, BLOCK)?;
    let name = s.form.name();
    name.starts_with("trellis").then_some(())?;
    if s.any_bf16() {
        Some("bf16 picked input or output".into())
    } else if s.post > 8 {
        Some(format!("unsupported picked post {}", s.post))
    } else if parse_form_any(name).is_none() && parse_mix_half(name).is_none() {
        Some(format!("unsupported trellis form {name}"))
    } else {
        None
    }
}

/// Chooses the K-split factor for picked expert decode.
pub(crate) fn split_k_picked(
    tune: PickedTune<'_>,
    tree: &Tree,
    rows: usize,
    n: usize,
    k: usize,
) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 {
        return 1;
    }
    if let Some(s) = tune.dec_splits() {
        return s.min(ibs);
    }
    if k < tune.dec_split_min_k() {
        return 1;
    }
    let goal = tune.dec_split_goal(|| crate::g17_goal(tree, 4, 128));
    let (base, cap) = ((n / BLOCK) * rows, tune.dec_split_cap());
    if base >= goal {
        return 1;
    }
    let want = goal.div_ceil(base.max(1)).clamp(1, cap).min(ibs);
    (2..=ibs.min(cap))
        .filter(|d| ibs.is_multiple_of(*d))
        .min_by_key(|d| (d.abs_diff(want), *d < want))
        .unwrap_or(want)
}

/// Chooses the K-split factor for grouped decode with grid multiplier.
pub(crate) fn split_k_width(
    tune: PickedTune<'_>,
    rows: usize,
    count: usize,
    n: usize,
    k: usize,
    width: usize,
) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 || k < tune.grp_split_min_k() || n > tune.grp_split_max_n() {
        return 1;
    }
    if let Some(s) = tune.grp_splits() {
        return s.clamp(1, ibs);
    }
    let goal = tune.grp_split_goal();
    if goal == 0 {
        return 1;
    }
    let c = count.max(1) as f64;
    let active = (c * (1.0 - (1.0 - 1.0 / c).powi(rows.min(i32::MAX as usize) as i32)))
        .ceil()
        .max(1.0) as usize;
    let base = (n / BLOCK) * width * active;
    if base >= goal {
        return 1;
    }
    let cap = tune.grp_split_cap().min(ibs);
    let want = goal.div_ceil(base.max(1)).clamp(1, cap);
    (2..=want)
        .rev()
        .find(|d| ibs.is_multiple_of(*d))
        .unwrap_or(want)
}

/// Chooses the K-split factor for grouped picked expert decode.
pub(crate) fn split_k_grouped(
    tune: PickedTune<'_>,
    rows: usize,
    count: usize,
    n: usize,
    k: usize,
) -> usize {
    split_k_width(tune, rows, count, n, k, 1)
}

/// Picked expert matmuls on Metal. Zero `bits` means mixed.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "picked_metal_t" } else { "picked_metal" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = picked_accepts(&self.site, self.scales, input, form),
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, DEC_SMEM + if self.site.turned { lut_smem(self.book) } else { 0 }),
    order = Order::PerConfig,
    source = fixed(picked_entry(self)),
    launches = picked_launches,
    load = picked_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.scales,
        self.site.form.name(),
        (self.site.x_bf16, self.site.y_bf16, self.site.o_bf16),
    )),
)]
pub(crate) struct PickedTrellisMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) scales: [ScaleForm; 2],
}

fn picked_load(p: &PickedTrellisMetal, _: usize) -> Option<Load> {
    let mut load = p.site.load(BLOCK, THREADS);
    if p.site.turned {
        load.reads[3] = p.scales[0].bytes(p.site.rows * p.site.k);
        load.reads[4] = p.scales[1].bytes(p.site.rows * p.site.n);
    }
    Some(load)
}

fn picked_entry(p: &PickedTrellisMetal) -> &'static str {
    if p.site.turned {
        fixed_pick(p.book, p.bits, 0).unwrap_or(book_row!("pickmix")[book_slot(p.book)])
    } else {
        "tm_picked_gen"
    }
}

fn picked_launches(p: &PickedTrellisMetal, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((p.site.n / BLOCK, p.site.rows), THREADS);
    let mut args = picked_scale_args(&p.site, p.scales, step, p.bits, p.book);
    if p.site.turned {
        args.push(Arg::value(&p.site.cap));
    }
    vec![Launch { args, shape }]
}

/// Split-K partial product for rotated picked experts on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.tensor {
        pg_ws_name(self.ws32, self.swiz4, 1)
    } else if self.grouped {
        "picked_metal_grp_sk_t"
    } else {
        "picked_metal_sk_t"
    }),
    sizes = [self.site.rows, self.site.n, self.site.k, self.splits],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = sk_accepts,
    emits = tessera_linear::f32_only,
    needs = sk_needs(self),
    order = Order::PerConfig,
    source = if self.tensor { tx_source(sk_entry(self)) } else { fixed(sk_entry(self)) },
    launches = sk_launches,
    load = sk_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.splits,
        self.book,
        self.su,
        self.grouped,
        self.bm,
        self.tensor,
        (self.s10, self.ws32, self.swiz4),
        self.site.form.name(),
    )),
)]
pub(crate) struct PickedTrellisSkMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) splits: usize,
    pub(crate) su: ScaleForm,
    pub(crate) grouped: bool,
    pub(crate) bm: usize,
    pub(crate) indirect: bool,
    pub(crate) tensor: bool,
    pub(crate) s10: u8,
    pub(crate) turned_at: Option<usize>,
    pub(crate) xh_off: usize,
    pub(crate) ind_slot: usize,
    pub(crate) ws32: u8,
    pub(crate) swiz4: bool,
}

fn sk_layout(k: &PickedTrellisSkMetal) -> (usize, usize) {
    if k.grouped && k.tensor && k.book == 3 && k.bits == 6 && k.s10 == 5 {
        (pg_sg_nblk(true, k.ws32), pg_sg_threads(k.bm, true, k.ws32))
    } else {
        (BLOCK, THREADS)
    }
}

fn sk_needs(k: &PickedTrellisSkMetal) -> Needs {
    if k.tensor {
        let (_, th) = sk_layout(k);
        return Needs {
            tensor_ops: true,
            ..Needs::metal(th, pg_tx_smem(k.bm, k.s10, k.ws32, true))
        };
    }
    Needs::metal(
        THREADS,
        SK_SMEM + if k.grouped { k.bm * 4 } else { 0 } + lut_smem(k.book),
    )
}

fn sk_entry(k: &PickedTrellisSkMetal) -> &'static str {
    if k.grouped && k.tensor && k.book == 3 {
        return pg_tx_entry(k.bm, k.bits, true, k.s10, k.ws32, k.swiz4);
    }
    if k.grouped && k.bm == 8 && k.book == 3 && k.bits == 6 {
        return "tm_pg8sk_k3_t";
    }
    let slot = book_slot(k.book);
    let (kind, fallback) = if k.grouped {
        (4, GRP_SK_ENTRIES[slot])
    } else {
        (1, SK_ENTRIES[slot])
    };
    fixed_pick(k.book, k.bits, kind).unwrap_or(fallback)
}

fn sk_accepts(k: &PickedTrellisSkMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.site.form.name(),
        2 => form.name() == if k.grouped { "f32" } else { "u32" },
        3 => k.su.matches(form),
        i if Some(i) == k.turned_at => form.name() == "f32",
        _ => false,
    }
}

fn sk_load(k: &PickedTrellisSkMetal, _: usize) -> Option<Load> {
    let s = k.site;
    let out = s.rows * s.n;
    let down = if k.grouped {
        max_tiles(s.rows, s.count, k.bm)
    } else {
        s.rows
    };
    let id_bytes = if k.grouped {
        4 * (1 + 3 * down + s.rows)
    } else {
        4 * s.rows
    };
    let scale = if k.turned_at.is_some() {
        0.5
    } else if k.tensor {
        0.75
    } else {
        1.0
    };
    let mut reads = vec![
        s.form.bytes(out * s.k) as f64 * scale,
        (4 * (s.rows / s.repeat) * s.k) as f64 * scale,
        id_bytes as f64 * scale,
        k.su.bytes(s.rows * s.k) * scale,
    ];
    if k.turned_at.is_some() {
        reads.push((2 * s.rows * s.k) as f64 * scale);
    }
    let (blk, th) = sk_layout(k);
    let mut load = Load {
        threads: (s.n / blk) * k.splits * down * th,
        group: th,
        trips: (s.k / BLOCK).div_ceil(k.splits) as f64,
        reads,
        written: (4 * k.splits * out) as f64 * scale,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn sk_launches(k: &PickedTrellisSkMetal, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let (blk, th) = sk_layout(k);
    let shape = if k.grouped && k.indirect {
        Shape::indirect(
            step.reads[2],
            indirect_meta_offset(s.rows, s.count, k.bm, k.ind_slot),
            th,
        )
    } else {
        let down = if k.grouped {
            max_tiles(s.rows, s.count, k.bm)
        } else {
            s.rows
        };
        Shape::grid(((s.n / blk) * k.splits, down), th)
    };
    let mut args = vec![step.read(0), step.read(1), step.read(2), s.su_arg(step, 3)];
    args.push(step.out());
    args.extend([s.rows, s.n, s.k, s.count, s.repeat, s.first].map(Arg::count));
    let su = k.su.code();
    args.extend([Arg::value(&k.bits), Arg::count(k.splits), Arg::value(&su)]);
    if let Some(at) = k.turned_at {
        args.push(Arg::at(step.reads[at], k.xh_off));
    }
    vec![Launch { args, shape }]
}

/// Deterministic split-K reduction, Hadamard rotation and post-op for picked experts.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_reduce",
    sizes = [self.site.rows, self.site.n, self.splits, self.site.post as usize + 1],
    work = self.site.rows * self.site.n * self.splits,
    guess = GUESS,
    accepts = red_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(REDUCE_THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_reduce"),
    launches = red_launches,
    load = red_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.splits,
        self.site.post,
        self.sv,
    )),
)]
pub(crate) struct MetalPickReduce {
    pub(crate) site: Coded,
    pub(crate) splits: usize,
    pub(crate) sv: ScaleForm,
}

fn red_accepts(r: &MetalPickReduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == "u32",
        2 => r.sv.matches(form),
        _ => form.name() == "f32",
    }
}

fn red_load(r: &MetalPickReduce, _: usize) -> Option<Load> {
    let s = r.site;
    let out = s.rows * s.n;
    let mut reads = vec![
        (4 * r.splits * out) as f64,
        (4 * s.rows) as f64,
        r.sv.bytes(out),
    ];
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 | 4 | 7 => reads.push((4 * out) as f64),
        _ => {}
    }
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * REDUCE_THREADS,
        group: REDUCE_THREADS,
        trips: r.splits as f64,
        reads,
        written: (4 * out) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn red_launches(r: &MetalPickReduce, step: &Step) -> Vec<Launch> {
    let s = r.site;
    let extra = step.read(if s.has_extra() { 3 } else { 0 });
    let mut args = vec![step.read(0), step.read(1), s.sv_arg(step, 2), extra];
    args.push(step.out());
    args.extend([s.rows, s.n, s.count, s.first, r.splits].map(Arg::count));
    args.push(Arg::value(&s.post));
    args.push(Arg::value(&s.cap));
    let sv = r.sv.code();
    args.push(Arg::value(&sv));
    let shape = Shape::grid((s.n / BLOCK, s.rows), REDUCE_THREADS);
    vec![Launch { args, shape }]
}

fn split_drafts(
    site: Coded,
    scales: [ScaleForm; 2],
    reads: &[T],
    (bits, book): (u32, u32),
    splits: usize,
    grouped: Option<(usize, GroupMode, bool, u8, u8, bool)>,
) -> Vec<Draft> {
    let off = GroupMode {
        indirect: false,
        order: 0,
    };
    let (is_grp, bm, mode, tensor, s10, ws32, swiz4) = grouped.map_or(
        (false, 1, off, false, 0, 0, false),
        |(bm, mode, tx, s10, ws32, swiz4)| (true, bm, mode, tx, s10, ws32, swiz4),
    );
    let pre_turn = is_grp && tensor && s10 == 5;
    let blk = if pre_turn && book == 3 && bits == 6 {
        pg_sg_nblk(true, ws32)
    } else {
        BLOCK
    };
    let mut drafts = Vec::with_capacity(if pre_turn {
        4
    } else if is_grp {
        3
    } else {
        2
    });
    if is_grp {
        let turn_x = if pre_turn { site.k / BLOCK } else { 0 };
        drafts.push(group_draft_for(
            site.rows,
            site.count,
            site.first,
            bm,
            Read::Node(reads[2]),
            mode.indirect
                .then_some(((site.n / blk) * splits, false, turn_x)),
            mode.order,
        ));
    }
    let turned_at = pre_turn.then(|| {
        let nr = [
            Read::Node(reads[0]),
            Read::Node(reads[1]),
            Read::Node(reads[2]),
            Read::Node(reads[3]),
        ];
        drafts.push(pick_turn_pg_draft(
            site,
            scales[0],
            &nr,
            bm,
            mode.indirect,
            swiz4,
        ));
        4usize
    });
    let sk = PickedTrellisSkMetal {
        site,
        bits,
        book,
        splits,
        su: scales[0],
        grouped: is_grp,
        bm,
        indirect: mode.indirect,
        tensor,
        s10,
        turned_at,
        xh_off: 0,
        ind_slot: 0,
        ws32,
        swiz4,
    };
    let ids = if is_grp {
        Read::Draft(0)
    } else {
        Read::Node(reads[2])
    };
    let mut sk_reads = vec![
        Read::Node(reads[0]),
        Read::Node(reads[1]),
        ids,
        Read::Node(reads[3]),
    ];
    if pre_turn {
        sk_reads.push(Read::Draft(1));
    }
    let sk_idx = drafts.len();
    drafts.push(Draft::new(sk, sk_reads, splits * site.rows * site.n));
    let mut red_reads = vec![
        Read::Draft(sk_idx),
        Read::Node(reads[2]),
        Read::Node(reads[4]),
    ];
    if site.has_extra() {
        red_reads.push(Read::Node(reads[5]));
    }
    let red = MetalPickReduce {
        site,
        splits,
        sv: scales[1],
    };
    drafts.push(Draft::new(red, red_reads, site.rows * site.n));
    drafts
}

/// Split-K picked decode drafts: partial matmul followed by rotated reduction.
pub(crate) fn split_way(
    site: Coded,
    scales: [ScaleForm; 2],
    reads: &[T],
    form: (u32, u32),
    splits: usize,
) -> Vec<Draft> {
    split_drafts(site, scales, reads, form, splits, None)
}

/// Grouped split-K decode drafts: group, partial matmul, rotated reduction.
pub(crate) fn grp_split_way(
    site: Coded,
    scales: [ScaleForm; 2],
    reads: &[T],
    form: (u32, u32),
    splits: usize,
    bm: usize,
    mode: GroupMode,
) -> Vec<Draft> {
    split_drafts(
        site,
        scales,
        reads,
        form,
        splits,
        Some((bm, mode, false, 0, 0, false)),
    )
}

/// Hybrid Metal 4 grouped split-K drafts.
pub(crate) fn grp_split_tx_way(
    site: Coded,
    scales: [ScaleForm; 2],
    reads: &[T],
    form: (u32, u32),
    splits: usize,
    (bm, s10, ws32, swiz4): (usize, u8, u8, bool),
    mode: GroupMode,
) -> Vec<Draft> {
    split_drafts(
        site,
        scales,
        reads,
        form,
        splits,
        Some((bm, mode, true, s10, ws32, swiz4)),
    )
}
