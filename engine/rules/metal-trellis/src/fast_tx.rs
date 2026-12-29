//! Fast dense k4 single-simdgroup and A8 prep helpers.

use crate::dense::TrellisTune;
use crate::trellis_metal::{GUESS, ScaleForm, fixed};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Step};

/// Whether single-simdgroup 16KB dense k4 tensor-op prefill applies.
pub(crate) fn use_k4_sg(
    m: usize,
    book: u32,
    bits: u32,
    tune: TrellisTune<'_>,
    a8: u32,
    deq: bool,
) -> bool {
    a8 == 0
        && !deq
        && book == 3
        && bits == 8
        && tune.k4_sg() != 0
        && m >= tune.tx_min_rows()
        && !(tune.tx_bm128() != 0 && m >= 1024)
}

/// Entry name for single-simdgroup 16KB dense k4 matmul.
pub(crate) fn k4_sg_entry(bm: usize, gu: bool) -> &'static str {
    match (bm, gu) {
        (8, false) => "tm_densetx8_sg_pmul1xf16_k4",
        (16, false) => "tm_densetx16_sg_pmul1xf16_k4",
        (32, false) => "tm_densetx32_sg_pmul1xf16_k4",
        (48, false) => "tm_densetx48_sg_pmul1xf16_k4",
        (64, false) => "tm_densetx64_sg_pmul1xf16_k4",
        (8, true) => "tm_densetx8_gu_sg_pmul1xf16_k4",
        (16, true) => "tm_densetx16_gu_sg_pmul1xf16_k4",
        (32, true) => "tm_densetx32_gu_sg_pmul1xf16_k4",
        (48, true) => "tm_densetx48_gu_sg_pmul1xf16_k4",
        (64, true) => "tm_densetx64_gu_sg_pmul1xf16_k4",
        _ => panic!("unsupported k4_sg bm {bm}"),
    }
}

/// Rows per threadgroup for fast picked A8 prep.
pub(crate) fn pick_prep_fast_rpt(bm: usize) -> usize {
    if bm >= 64 { 16 } else { (bm / 4).max(1) }
}

/// Fast row-scale A8 prep for picked tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_prep_a8_fast",
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm],
    work = self.rows * self.k,
    guess = GUESS,
    accepts = pick_prep_fast_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, 2 * (THREADS / 32) * 4),
    order = Order::PerConfig,
    source = fixed("tm_picka8_prep_fast"),
    launches = pick_prep_fast_launches,
    load = pick_prep_fast_load,
    shared,
    load_key = tessera_lower::load_key((
        self.rows,
        self.k,
        self.count,
        self.repeat,
        self.bm,
        self.su,
        self.indirect_offset.is_some(),
    )),
)]
pub(crate) struct PickA8PrepFast {
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) repeat: usize,
    pub(crate) bm: usize,
    pub(crate) tiles: usize,
    pub(crate) su_first: usize,
    pub(crate) su: ScaleForm,
    pub(crate) indirect_offset: Option<usize>,
}

impl PickA8PrepFast {
    pub(crate) fn new(
        site: tessera_lower::sites::Coded,
        bm: usize,
        tiles: usize,
        su: ScaleForm,
        indirect_offset: Option<usize>,
    ) -> Self {
        Self {
            rows: site.rows,
            k: site.k,
            count: site.count,
            repeat: site.repeat,
            bm,
            tiles,
            su_first: site.su_first,
            su,
            indirect_offset,
        }
    }

    fn across(self) -> usize {
        self.bm.div_ceil(pick_prep_fast_rpt(self.bm))
    }
}

fn pick_prep_fast_accepts(p: &PickA8PrepFast, input: usize, form: &dyn Stored) -> bool {
    if input == 2 {
        p.su.matches(form)
    } else {
        form.name() == "f32"
    }
}

fn pick_prep_fast_load(p: &PickA8PrepFast, _: usize) -> Option<Load> {
    let kb = p.k / BLOCK;
    let rpt = pick_prep_fast_rpt(p.bm);
    let mul = if kb > 48 { 2.0 } else { 1.0 };
    let out_words = tessera_metal_trellis_a8::pick_prep_words(p.tiles, p.bm, p.k, 1);
    Some(Load {
        threads: p.across() * p.tiles * THREADS,
        group: THREADS,
        trips: (kb.div_ceil(8) * rpt) as f64 * mul,
        reads: vec![
            (4 * (p.rows / p.repeat) * p.k) as f64 * mul,
            (4 * (1 + 3 * p.tiles + p.rows)) as f64,
            p.su.bytes(p.count * p.k) * mul,
        ],
        written: (4 * out_words) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn pick_prep_fast_launches(p: &PickA8PrepFast, step: &Step) -> Vec<Launch> {
    let su_code = p.su.code();
    let args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], p.su_first * p.k),
        step.out(),
        Arg::count(p.rows),
        Arg::count(p.k),
        Arg::count(p.count),
        Arg::count(p.repeat),
        Arg::count(p.bm),
        Arg::value(&su_code),
    ];
    let shape = p
        .indirect_offset
        .map_or(Shape::grid((p.across(), p.tiles), THREADS), |off| {
            Shape::indirect(step.reads[1], off, THREADS)
        });
    vec![Launch { args, shape }]
}
