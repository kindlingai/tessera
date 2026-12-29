//! Metal tile-streaming trellis matmul for decode and prefill.

use crate::trellis_picked_sk::{
    PickedTrellisMetal, fixed_pick, grp_split_tx_way, grp_split_way, split_k_grouped,
    split_k_picked, split_way, why_picked,
};
use crate::trellis_tensor::{
    mma_flops, pg_rot_entry, pg_sg_threads, pg_swiz4_on, pg_tx_entry, pg_tx_mode, pg_tx_smem,
    pg_ws_name, pick_turn_draft, pick_turn_pg_draft, source as tx_source, tensor_way, tier_bm,
};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::{PickGroup, PickGroupBackend, max_tiles, meta_len};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, group_load};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{MUL1_F16_BOOK, Q7X_BOOK, parse_form_any, parse_mix_half};

pub(crate) const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("trellis_decode.metal"),
    "\n",
    include_str!("trellis_metal.metal"),
    "\n",
    include_str!("trellis_metal_picked.metal"),
    "\n",
    include_str!("trellis_aux.metal")
);
pub(crate) const SK_SMEM: usize = 8 * 128 * 2;
pub(crate) const DEC_SMEM: usize = SK_SMEM + 128 * 4;
pub(crate) const LUT_SMEM: usize = 1024 * 2;
pub(crate) fn lut_smem(book: u32) -> usize {
    if matches!(book, 1 | 4) { LUT_SMEM } else { 0 }
}
/// The `book_row!` column of a picked book.
pub(crate) fn book_slot(book: u32) -> usize {
    match book {
        0..=4 | MUL1_F16_BOOK | Q7X_BOOK => book as usize,
        _ => panic!("no picked entries for trellis book {book}"),
    }
}
/// Expert buckets that fit in threadgroup memory, as `TM_GROUP_BUCKETS`.
const GROUP_BUCKETS: usize = 1025;
const GROUP_SMEM: usize = (2 * GROUP_BUCKETS + 18) * 4;
const GRP_BM2: usize = 2;
const GRP_BM: usize = 4;
const GRP_BM8: usize = 8;
const GRP_SMEM2: usize = 8 * BLOCK * 2 + GRP_BM2 * BLOCK * 4 + GRP_BM2 * 4;
const GRP_SMEM: usize = 8 * BLOCK * 2 + GRP_BM * BLOCK * 4 + GRP_BM * 4;
const GRP_SMEM8: usize = 8 * BLOCK * 2 + GRP_BM8 * 4;
fn is_grp(bm: usize) -> bool {
    matches!(bm, GRP_BM2 | GRP_BM | GRP_BM8)
}
pub(crate) const GUESS: f64 = 2.0e-11;
pub(crate) const EPI_BIAS: u32 = 1;
pub(crate) const EPI_GELU: u32 = 2;
pub(crate) const EPI_GELU_TANH: u32 = 4;
pub(crate) const EPI_MUL: u32 = 8;
tessera_lower::knob_table! {
    kernel "picked_trellis_metal" as PickedTune;
    group_min_rows = 16, knob 1..=512;
    pf_min_rows = 64, knob 1..=2048;
    pf_density = 2, knob 1..=32;
    pf_bm32_per_expert = 16, knob 1..=1024;
    pf_bm64_per_expert = 32, knob 1..=1024;
    tx_bm32_per_expert = 16, knob 1..=1024;
    tx_bm64_per_expert = 32, knob 1..=1024;
    tx_bm64_per_expert = 24, chip "applegpu_g17d";
    tx_bm128_per_expert = 96, knob 0..=1024;
    tx_db32 = 0, knob 0..=4;
    tx_db32 = 3, chip "applegpu_g17d";
    dec_splits, knob 1..=16, unset;
    dec_split_goal, knob 1..=1024, dynamic;
    dec_split_min_k = 1024, knob 256..=8192;
    dec_split_cap = 8, knob 1..=16;
    grp_splits, knob 1..=8, unset;
    grp_split_goal = 0, knob 0..=16384;
    grp_split_goal = 4096, chip "applegpu_g17d";
    grp_split_cap = 4, knob 1..=8;
    grp_split_min_k = 4096, knob 256..=16384;
    grp_split_max_n = 2048, knob 128..=16384;
    grp_split_max_n = 2304, chip "applegpu_g17d";
    a8_scale = 0, knob 0..=1;
    grp_bm2 = 1, knob 0..=1;
    grp_bm2 = 0, chip "applegpu_g17d";
    grp_bm8 = 0, knob 0..=1;
    grp_bm8 = 1, chip "applegpu_g17d";
    pg_tx_bm = 0, knob 0..=64;
    pg_tx_bm = 32, rows 16..=u64::MAX;
    pg_tx_bm = 32, chip "applegpu_g17d";
    pg_tx_s10 = 0, knob 0..=5;
    pg_tx_s10 = 5, chip "applegpu_g17d";
    pg_chain = 1, knob 0..=1;
    pg_gu_fuse = 0, knob 0..=2;
    pg_gu_fuse = 2, chip "applegpu_g17d";
    pg_ws32, knob 0..=8, dynamic;
    pg_lpt = 1, knob 0..=3;
    pg_swiz4 = 0, knob 0..=1;
    dn_splits, knob 1..=8, unset;
    grp_split_gu = 0, knob 0..=1;
    a8_prep_fast = 0, knob 0..=1;
    a8_prep_fast = 1, chip "applegpu_g17d";
    group_heavy_first = 0, knob 0..=1;
    group_heavy_first = 1, chip "applegpu_g17d";
    indirect_dispatch = 0, knob 0..=1;
    indirect_dispatch = 1, chip "applegpu_g17d";
}

/// Row-aware `pg_ws32` default on `g17d` (`w40` < 240 slots, `s16` >= 240).
pub(crate) fn pg_ws32_for(tune: PickedTune<'_>, tree: &Tree, rows: usize) -> u8 {
    tune.pg_ws32(|| {
        if tree.chip == "applegpu_g17d" && rows < 240 {
            4
        } else {
            1
        }
    }) as u8
}

/// Storage form of routed Hadamard scales.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum ScaleForm {
    F32 = 0,
    F16 = 1,
    B128F16 = 2,
}

impl ScaleForm {
    pub(crate) fn of(form: &dyn Stored) -> Self {
        match form.name() {
            "f16" => Self::F16,
            "b128_f16" => Self::B128F16,
            _ => Self::F32,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::B128F16 => "b128_f16",
        }
    }

    pub(crate) fn matches(self, form: &dyn Stored) -> bool {
        form.name() == self.name()
    }

    pub(crate) fn bytes(self, elements: usize) -> f64 {
        let per = match self {
            Self::F32 => 4.0,
            Self::F16 => 2.0,
            Self::B128F16 => 2.0 / 128.0,
        };
        per * elements as f64
    }

    pub(crate) fn code(self) -> u32 {
        self as u32
    }
}

pub(crate) fn picked_accepts(
    site: &Coded,
    scales: [ScaleForm; 2],
    input: usize,
    form: &dyn Stored,
) -> bool {
    match input {
        3 if site.turned => scales[0].matches(form),
        4 if site.turned => scales[1].matches(form),
        _ => site.accepts(input, form),
    }
}

pub(crate) fn picked_scale_args(
    site: &Coded,
    scales: [ScaleForm; 2],
    step: &Step,
    bits: u32,
    book: u32,
) -> Vec<Arg> {
    let mut args = site.args(step, bits, book);
    if site.turned {
        let flags = 1 | ((scales[0].code() as usize) << 1) | ((scales[1].code() as usize) << 3);
        args[15] = Arg::count(flags);
    }
    args
}

pub(crate) fn fixed(entry: &'static str) -> Source {
    tessera_lower::Source::metal(SOURCE, entry)
}

/// Tile grouping dispatch options.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GroupMode {
    pub(crate) indirect: bool,
    pub(crate) order: u8,
}

#[derive(Clone, Copy, Debug)]
struct MetalGroup<const ORDER: u8>;

impl<const ORDER: u8> PickGroupBackend for MetalGroup<ORDER> {
    const NAME: &'static str = match ORDER {
        4 => "picked_metal_group_lpts",
        3 => "picked_metal_group_lpt4",
        2 => "picked_metal_group_lpt",
        1 => "picked_metal_group_hf",
        _ => "picked_metal_group",
    };
    const THREADS: usize = THREADS;
    const EMITS: &'static str = "f32";
    const GUESS: f64 = GUESS;
    const SHARED: bool = true;

    fn needs() -> Needs {
        Needs::metal(THREADS, GROUP_SMEM)
    }

    fn source() -> Source {
        let entry = match ORDER {
            4 => "tm_pick_group_lpts",
            3 => "tm_pick_group_lpt4",
            2 => "tm_pick_group_lpt",
            1 => "tm_pick_group_hf",
            _ => "tm_pick_group",
        };
        Source::metal(include_str!("group.metal"), entry)
    }

    fn load(rows: usize, count: usize, bm: usize) -> Option<Load> {
        let tiles = max_tiles(rows, count, bm);
        Some(group_load(rows, tiles, THREADS, GROUP_SMEM))
    }
}

/// Grouping draft over the routed ids at `ids`.
pub fn group_draft(rows: usize, count: usize, first: usize, bm: usize, ids: Read) -> Draft {
    let group = PickGroup::<MetalGroup<0>>::new(rows, count, first, bm);
    Draft::new(group, [ids], meta_len(rows, count, bm))
}

/// Byte offset of indirect descriptor `slot` in `tm_pick_group_ind`.
pub(crate) fn indirect_meta_offset(rows: usize, count: usize, bm: usize, slot: usize) -> usize {
    (meta_len(rows, count, bm) + slot * 3) * 4
}

fn group_ind_name(order: u8) -> &'static str {
    match order {
        4 => "picked_metal_group_ilpts",
        3 => "picked_metal_group_ilpt4",
        2 => "picked_metal_group_ilpt",
        1 => "picked_metal_group_ihf",
        _ => "picked_metal_group_ind",
    }
}

fn group_ind_entry(order: u8) -> &'static str {
    match order {
        4 => "tm_pick_group_ilpts",
        3 => "tm_pick_group_ilpt4",
        2 => "tm_pick_group_ilpt",
        1 => "tm_pick_group_ihf",
        _ => "tm_pick_group_ind",
    }
}

/// Groups routed rows and writes indirect grids past `meta_len`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = group_ind_name(self.order),
    sizes = [
        self.rows,
        self.count,
        self.bm,
        self.grid_x,
        usize::from(self.swap),
        self.turn_x
    ],
    work = self.rows + self.count,
    guess = GUESS,
    accepts = form.name() == "u32",
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, GROUP_SMEM),
    order = Order::PerConfig,
    source = Source::metal(include_str!("group.metal"), group_ind_entry(self.order)),
    launches = group_ind_launches,
    load = group_ind_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.count,
        self.first,
        self.bm,
        self.grid_x,
        self.swap,
        self.turn_x,
        self.grid_x2,
        self.grid_x3,
        self.order,
    )),
    shared,
)]
struct MetalGroupIndirect {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    grid_x: usize,
    swap: bool,
    turn_x: usize,
    grid_x2: usize,
    grid_x3: usize,
    order: u8,
}

fn group_ind_load(g: &MetalGroupIndirect, _: usize) -> Option<Load> {
    Some(group_load(
        g.rows,
        max_tiles(g.rows, g.count, g.bm),
        THREADS,
        GROUP_SMEM,
    ))
}

fn group_ind_launches(g: &MetalGroupIndirect, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(g.rows),
        Arg::count(g.count),
        Arg::count(g.first),
        Arg::count(g.bm),
        Arg::count(g.grid_x),
        Arg::count(usize::from(g.swap)),
        Arg::count(g.turn_x),
        Arg::count(g.grid_x2),
        Arg::count(g.grid_x3),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), THREADS),
    }]
}

fn group_draft_ind(
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    ids: Read,
    slots: Option<([usize; 4], bool)>,
    order: u8,
) -> Draft {
    let Some(([grid_x, turn_x, grid_x2, grid_x3], swap)) = slots else {
        return match order {
            4 => Draft::new(
                PickGroup::<MetalGroup<4>>::new(rows, count, first, bm),
                [ids],
                meta_len(rows, count, bm),
            ),
            3 => Draft::new(
                PickGroup::<MetalGroup<3>>::new(rows, count, first, bm),
                [ids],
                meta_len(rows, count, bm),
            ),
            2 => Draft::new(
                PickGroup::<MetalGroup<2>>::new(rows, count, first, bm),
                [ids],
                meta_len(rows, count, bm),
            ),
            1 => Draft::new(
                PickGroup::<MetalGroup<1>>::new(rows, count, first, bm),
                [ids],
                meta_len(rows, count, bm),
            ),
            _ => group_draft(rows, count, first, bm, ids),
        };
    };
    let extra = [grid_x3 > 0, grid_x2 > 0, turn_x > 0]
        .into_iter()
        .position(|on| on)
        .map_or(3, |i| 12 - i * 3);
    let group = MetalGroupIndirect {
        rows,
        count,
        first,
        bm,
        grid_x,
        swap,
        turn_x,
        grid_x2,
        grid_x3,
        order,
    };
    Draft::new(group, [ids], meta_len(rows, count, bm) + extra)
}

/// Grouping draft, optionally writing indirect grids for `(grid_x, swap, turn_x)`.
pub(crate) fn group_draft_for(
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    ids: Read,
    indirect: Option<(usize, bool, usize)>,
    order: u8,
) -> Draft {
    group_draft_ind(
        rows,
        count,
        first,
        bm,
        ids,
        indirect.map(|(g, s, t)| ([g, t, 0, 0], s)),
        order,
    )
}

/// Grouping draft with up to four indirect dispatch slots.
pub(crate) fn group_draft_chain(
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    ids: Read,
    slots: Option<[usize; 4]>,
    order: u8,
) -> Draft {
    group_draft_ind(
        rows,
        count,
        first,
        bm,
        ids,
        slots.map(|s| (s, false)),
        order,
    )
}

/// Grouped decode (`bm = 4`) and MMA prefill on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_grouped_name(self)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = picked_pf_accepts,
    emits = tessera_linear::f32_only,
    needs = picked_pf_needs(self),
    order = Order::PerConfig,
    source = if self.pg_tx { tx_source(picked_pf_entry(self)) } else { fixed(picked_pf_entry(self)) },
    launches = picked_pf_launches,
    load = picked_pf_load,
)]
pub(crate) struct PickedTrellisPfMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) bm: usize,
    pub(crate) scales: [ScaleForm; 2],
    pub(crate) turned_at: Option<usize>,
    pub(crate) indirect: bool,
    pub(crate) pg_tx: bool,
    pub(crate) s10: u8,
    pub(crate) xh_off: usize,
    pub(crate) ind_slot: usize,
    pub(crate) rot_out: Option<(usize, usize, ScaleForm)>,
    pub(crate) ws32: u8,
    pub(crate) swiz4: bool,
}

fn picked_pf_swap(bm: usize) -> bool {
    bm == 64
}

fn picked_pf_threads(p: &PickedTrellisPfMetal) -> usize {
    if p.pg_tx && p.s10 == 5 && p.book == 3 && p.bits == 6 {
        pg_sg_threads(p.bm, false, p.ws32)
    } else {
        THREADS
    }
}

fn picked_grouped_name(p: &PickedTrellisPfMetal) -> &'static str {
    if p.pg_tx {
        let kind = if p.rot_out.is_some() { 3 } else { 2 };
        return pg_ws_name(p.ws32, p.swiz4, kind);
    }
    match (is_grp(p.bm), p.site.turned) {
        (true, true) => "picked_metal_grp_t",
        (true, false) => "picked_metal_grp",
        (false, true) => "picked_metal_pf_t",
        (false, false) => "picked_metal_pf",
    }
}

/// Grouped picked inputs: ids and `turned_at` rows are f32.
pub(crate) fn grouped_accepts(
    site: &Coded,
    scales: [ScaleForm; 2],
    turned_at: Option<usize>,
    input: usize,
    form: &dyn Stored,
) -> bool {
    match input {
        2 => form.name() == "f32",
        i if Some(i) == turned_at => form.name() == "f32",
        _ => picked_accepts(site, scales, input, form),
    }
}

fn picked_pf_accepts(p: &PickedTrellisPfMetal, input: usize, form: &dyn Stored) -> bool {
    if let Some((at, _, su)) = p.rot_out
        && input == at
    {
        return su.matches(form);
    }
    grouped_accepts(&p.site, p.scales, p.turned_at, input, form)
}

fn picked_pf_entry(p: &PickedTrellisPfMetal) -> &'static str {
    const ROWS: [[&str; 7]; 5] = [
        book_row!("pickgrp2"),
        book_row!("pickgrp"),
        book_row!("pickmix_pf16"),
        book_row!("pickmix_pf32"),
        book_row!("pickmix_pf64"),
    ];
    if p.pg_tx && p.book == 3 {
        if p.rot_out.is_some() {
            return pg_rot_entry(p.bm, p.ws32, p.swiz4);
        }
        return pg_tx_entry(p.bm, p.bits, false, p.s10, p.ws32, p.swiz4);
    }
    if p.site.turned && p.book == 3 && p.bits == 6 && p.bm == GRP_BM8 {
        return "tm_pickgrp8_pmul1xf16_k3_t";
    }
    let tier = match p.bm {
        GRP_BM2 => 0,
        GRP_BM | GRP_BM8 => 1,
        16 => 2,
        64 => 4,
        _ => 3,
    };
    if p.site.turned {
        if tier <= 1
            && let Some(entry) = fixed_pick(p.book, p.bits, if tier == 0 { 3 } else { 2 })
        {
            return entry;
        }
        return ROWS[tier][book_slot(p.book)];
    }
    match p.bm {
        GRP_BM => "tm_pickgrp_gen",
        16 => "tm_pick_pf16_gen",
        _ => "tm_pick_pf32_gen",
    }
}

fn picked_pf_smem(p: &PickedTrellisPfMetal) -> usize {
    let lut = usize::from(p.site.turned) * lut_smem(p.book);
    if p.bm == GRP_BM2 {
        GRP_SMEM2 + lut
    } else if p.bm == GRP_BM {
        GRP_SMEM + lut
    } else if p.bm == GRP_BM8 {
        GRP_SMEM8 + lut
    } else if p.site.turned {
        (p.bm * 136 + 8 * 16 * 20) * 2 + p.bm * 4 + lut
    } else {
        (p.bm * 132 + 8 * 16 * 20) * 4 + p.bm * 4
    }
}

fn picked_pf_needs(p: &PickedTrellisPfMetal) -> Needs {
    if p.pg_tx {
        return Needs {
            tensor_ops: true,
            ..Needs::metal(picked_pf_threads(p), pg_tx_smem(p.bm, p.s10, p.ws32, false))
        };
    }
    Needs {
        tile: !is_grp(p.bm),
        ..Needs::metal(THREADS, picked_pf_smem(p))
    }
}

/// Grouped picked load over tiles of `bm` rows, without flops.
pub(crate) fn grouped_load(s: &Coded, scales: [ScaleForm; 2], bm: usize, turned_x: bool) -> Load {
    let tiles = max_tiles(s.rows, s.count, bm);
    let active = if is_grp(bm) {
        let c = s.count.max(1) as f64;
        (c * (1.0 - (1.0 - 1.0 / c).powi(s.rows as i32)))
            .ceil()
            .max(1.0) as usize
    } else {
        s.count * s.rows.div_ceil(s.count.max(1)).div_ceil(bm)
    };
    let groups = (s.n / BLOCK) * tiles;
    let out = s.rows * s.n;
    let x_bytes = if turned_x {
        2 * tiles * bm * s.k
    } else {
        4 * (s.rows / s.repeat) * s.k
    };
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        x_bytes as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
    ];
    if s.turned {
        if !turned_x {
            reads.push(scales[0].bytes(active * s.k));
        }
        reads.push(scales[1].bytes(active * s.n));
    }
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 | 4 | 7 => reads.push((4 * out) as f64),
        _ => {}
    }
    Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        reads,
        written: (4 * out) as f64,
        flight: if is_grp(bm) { 512.0 } else { 1024.0 },
        ..Load::default()
    }
}

fn picked_pf_load(p: &PickedTrellisPfMetal, _: usize) -> Option<Load> {
    if p.pg_tx {
        let mut load = grouped_load(&p.site, p.scales, GRP_BM8, false);
        let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
        let th = picked_pf_threads(p);
        load.threads = (p.site.n / BLOCK) * tiles * th;
        load.group = th;
        load.reads[2] = (4 * (1 + 3 * tiles + p.site.rows)) as f64;
        let scale = if p.turned_at.is_some() { 0.5 } else { 0.75 };
        for r in &mut load.reads {
            *r *= scale;
        }
        load.written *= scale;
        load.flight = 512.0;
        return Some(load);
    }
    let mut load = grouped_load(&p.site, p.scales, p.bm, p.turned_at.is_some());
    // Last tile rounds rows to 8 (16 for pf64).
    let step = match (p.site.turned, p.bm) {
        (true, 64) => 16,
        (true, _) => 8,
        (false, bm) => bm,
    };
    let flops = mma_flops(&p.site, p.bm, step, &load);
    match (is_grp(p.bm), p.site.turned) {
        (true, _) => {}
        (false, true) => load.trip.bf16_flops = flops,
        (false, false) => load.trip.tile_flops = flops,
    }
    Some(load)
}

fn picked_pf_launches(p: &PickedTrellisPfMetal, step: &Step) -> Vec<Launch> {
    let th = picked_pf_threads(p);
    let shape = if p.indirect {
        Shape::indirect(
            step.reads[2],
            indirect_meta_offset(p.site.rows, p.site.count, p.bm, p.ind_slot),
            th,
        )
    } else {
        let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
        let nblk = p.site.n / BLOCK;
        let swap = !p.pg_tx && picked_pf_swap(p.bm);
        let (across, down) = if swap { (tiles, nblk) } else { (nblk, tiles) };
        Shape::grid((across, down), th)
    };
    let mut args = picked_scale_args(&p.site, p.scales, step, p.bits, p.book);
    if p.site.turned {
        args.push(Arg::value(&p.site.cap));
    }
    if let Some(at) = p.turned_at {
        args.push(Arg::at(step.reads[at], p.xh_off));
    }
    if let Some((at, su_first, su)) = p.rot_out {
        args.push(Arg::at(step.reads[at], su_first * p.site.n));
        let mode = su.code();
        args.push(Arg::value(&mode));
    }
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis matmuls of either kind.
fn propose_picked(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() || site.post > 8 {
        return None;
    }
    let name = site.form.name();
    let mixed = parse_mix_half(name).map(|book| (0, book));
    let (bits, book) = parse_form_any(name)
        .filter(|&(_, b)| b != Q7X_BOOK || site.turned)
        .or(mixed)?;
    let scales = if site.turned {
        [
            ScaleForm::of(tree.node(reads[3]).form),
            ScaleForm::of(tree.node(reads[4]).form),
        ]
    } else {
        [ScaleForm::F32; 2]
    };
    let tune = PickedTune::at(&tree.knobs, tessera_lower::plan_target(tree, site.rows));
    let prefill = site.rows >= tune.pf_min_rows()
        && site.rows >= site.count.saturating_mul(tune.pf_density());
    let grouped = site.rows >= tune.group_min_rows();
    let order = if tune.group_heavy_first() == 0 {
        0
    } else {
        (tune.pg_lpt() as u8).min(3) + 1
    };
    let mode = GroupMode {
        indirect: tune.indirect_dispatch() != 0,
        order,
    };
    if grouped {
        let k3_bm8 = site.turned && book == 3 && bits == 6 && tune.grp_bm8() != 0;
        let pg_tx_bm =
            if !prefill && tree.tensor_ops && site.turned && book == 3 && matches!(bits, 6 | 8) {
                match tune.pg_tx_bm() {
                    8 => Some(8),
                    16 => Some(16),
                    32 => Some(32),
                    64 if bits == 6 && tune.pg_tx_s10() == 5 => Some(64),
                    64 => Some(32),
                    _ => None,
                }
            } else {
                None
            };
        let pg_s10 = pg_tx_bm.map_or(0, |bm| pg_tx_mode(bm, bits, tune.pg_tx_s10() as u8));
        let pg_ws32 =
            if matches!(pg_tx_bm, Some(16 | 32 | 64)) && pg_s10 == 5 && bits == 6 && book == 3 {
                pg_ws32_for(tune, tree, site.rows)
            } else {
                0
            };
        let pg_swiz4 =
            pg_tx_bm.is_some_and(|bm| pg_swiz4_on(bm, pg_s10, pg_ws32, tune.pg_swiz4() != 0));
        if !prefill
            && let Some(pg_bm @ (16 | 32 | 64)) = pg_tx_bm
            && pg_s10 == 5
            && tune.pg_chain() != 0
            && let Some(chained) =
                crate::chain::try_pg_chain(tree, at, site, scales, &reads, tune, (mode, pg_bm))
        {
            return Some(chained);
        }
        if !prefill && site.turned {
            let splits = split_k_grouped(tune, site.rows, site.count, site.n, site.k);
            if splits > 1 {
                if let Some(pg_bm) = pg_tx_bm {
                    return Some(grp_split_tx_way(
                        site,
                        scales,
                        &reads,
                        (bits, book),
                        splits,
                        (pg_bm, pg_s10, pg_ws32, pg_swiz4),
                        mode,
                    ));
                }
                let bm = if k3_bm8 { GRP_BM8 } else { GRP_BM };
                return Some(grp_split_way(
                    site,
                    scales,
                    &reads,
                    (bits, book),
                    splits,
                    bm,
                    mode,
                ));
            }
        }
        if let Some(pg_bm) = pg_tx_bm {
            let node_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
            let mut tx_reads = node_reads.clone();
            tx_reads[2] = Read::Draft(0);
            let pre_turn = pg_s10 == 5;
            let turn_x = if pre_turn { site.k / BLOCK } else { 0 };
            let tx_grp = group_draft_for(
                site.rows,
                site.count,
                site.first,
                pg_bm,
                node_reads[2],
                mode.indirect.then_some((site.n / BLOCK, false, turn_x)),
                mode.order,
            );
            let mut drafts = vec![tx_grp];
            let tx_turned = pre_turn.then(|| {
                drafts.push(pick_turn_pg_draft(
                    site,
                    scales[0],
                    &node_reads,
                    pg_bm,
                    mode.indirect,
                    pg_swiz4,
                ));
                tx_reads.push(Read::Draft(1));
                tx_reads.len() - 1
            });
            let pg_tx = PickedTrellisPfMetal {
                site,
                bits,
                book,
                bm: pg_bm,
                scales,
                turned_at: tx_turned,
                indirect: mode.indirect,
                pg_tx: true,
                s10: pg_s10,
                xh_off: 0,
                ind_slot: 0,
                rot_out: None,
                ws32: pg_ws32,
                swiz4: pg_swiz4,
            };
            drafts.push(Draft::new(pg_tx, tx_reads, site.rows * site.n));
            return Some(drafts);
        }
        let fast_pf = prefill && site.turned;
        let bm = if !prefill {
            if k3_bm8 {
                GRP_BM8
            } else if site.turned && tune.grp_bm2() != 0 && site.rows * 2 <= site.count {
                GRP_BM2
            } else {
                GRP_BM
            }
        } else {
            let t = tier_bm(
                site.rows,
                site.count,
                tune.pf_bm32_per_expert(),
                tune.pf_bm64_per_expert(),
                0,
            );
            if fast_pf { t } else { t.min(32) }
        };
        let mut grouped_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        let node_reads = grouped_reads.clone();
        grouped_reads[2] = Read::Draft(0);
        let swap = picked_pf_swap(bm);
        let turn_x = if fast_pf { site.k / BLOCK } else { 0 };
        let group = group_draft_for(
            site.rows,
            site.count,
            site.first,
            bm,
            node_reads[2],
            mode.indirect.then_some((site.n / BLOCK, swap, turn_x)),
            mode.order,
        );
        let mut drafts = vec![group];
        let turned_at = fast_pf.then(|| {
            drafts.push(pick_turn_draft(
                site,
                scales[0],
                &node_reads,
                bm,
                mode.indirect,
            ));
            grouped_reads.push(Read::Draft(1));
            grouped_reads.len() - 1
        });
        let grouped = PickedTrellisPfMetal {
            site,
            bits,
            book,
            bm,
            scales,
            turned_at,
            indirect: mode.indirect,
            pg_tx: false,
            s10: 0,
            xh_off: 0,
            ind_slot: 0,
            rot_out: None,
            ws32: 0,
            swiz4: false,
        };
        drafts.push(Draft::new(grouped, grouped_reads, site.rows * site.n));
        if fast_pf {
            let a8 = tessera_metal_trellis_a8::mode(
                [
                    usize::from(tree.act_dtypes.moe == tessera_lower::form::ActDtype::Int8),
                    tune.a8_scale(),
                ],
                [bits, book],
                site.turned,
                site.k,
            );
            let db32 = if a8 == 0 && book == 3 && bits == 6 {
                tune.tx_db32() as u8
            } else {
                0
            };
            let bm128 = if a8 == 1 {
                tune.tx_bm128_per_expert()
            } else {
                0
            };
            let mut tx_bm = tier_bm(
                site.rows,
                site.count,
                tune.tx_bm32_per_expert(),
                tune.tx_bm64_per_expert(),
                bm128,
            );
            if a8 != 0 {
                tx_bm = tx_bm.min(tessera_metal_trellis_a8::pick_max_bm(a8));
            }
            drafts.extend(tensor_way(
                site,
                scales,
                &node_reads,
                (bits, book),
                tx_bm,
                (a8, db32, tune.a8_prep_fast() != 0),
                mode,
            ));
        }
        return Some(drafts);
    }
    if site.turned {
        let splits = split_k_picked(tune, tree, site.rows, site.n, site.k);
        if splits > 1 {
            return Some(split_way(site, scales, &reads, (bits, book), splits));
        }
    }
    let kernel = PickedTrellisMetal {
        site,
        bits,
        book,
        scales,
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

tessera_lower::rule!(
    "picked_trellis_metal",
    propose_picked,
    why = why_picked,
    lacks = LACKS
);
