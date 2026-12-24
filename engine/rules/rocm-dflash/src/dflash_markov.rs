//! Fused ROCm DSpark Markov and confidence head lowering rules.

use tessera_composites::dflash_bridge::{flag_bf16, flag_bytes, form_bf16};
use tessera_composites::dflash_markov::{
    AnchorMatch, ArgmaxMatch, ConfMatch, Kind, Matched, PackMatch, StepAdd, WinnerMatch,
    is_markov_root, match_markov,
};
use tessera_device::{ROCM_LACKS, cuda_prefixed, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Lanes, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key, plan_target,
};

/// Lowering rule name registered for ROCm DSpark Markov.
pub const MARKOV_RULE: &str = "rocm_dspark_markov";

const MAX_STEPS: usize = 16;
const TC_WAVES: usize = 4;
const TC_STATIC_SMEM: usize = TC_WAVES * 16 * 64 * 2;
const STEP_TC_ENTRY: &str = "rocm_dspark_step_tc";

/// Kernel names exposed by the ROCm DSpark Markov rule.
pub const MARKOV_ENTRIES: [&str; 10] = [
    "rocm_dspark_anchor",
    "rocm_dspark_argmax",
    "rocm_dspark_argmax_pair",
    "rocm_dspark_peaks",
    "rocm_dspark_reduce",
    "rocm_dspark_reduce_pair",
    "rocm_dspark_winner",
    "rocm_dspark_pack",
    "rocm_dspark_conf",
    "rocm_dspark_step_peaks",
];

tessera_device::device_module!(
    rocm_markov_text = Rocm(
        "rocm_dflash_markov.kernel",
        include_str!("dflash_markov.cu");
        lanes = Lanes::OneOf(&[32, 64])
    )
);

tessera_lower::knob_table! {
    kernel "rocm_dspark_markov" as MarkovTune;
    single_max = 16384, knob 1..=1_048_576;
    peaks_parts = 48, knob 1..=1024;
    step_parts = 256, knob 1..=1024;
    step_p_tile = 16, knob 1..=16;
    waves = 4, knob 1..=8;
    waves_per_eu, knob 1..=16, unset;
    step_tc = 1, knob 0..=1;
    step_fuse = 1, knob 0..=1;
    enabled = 1, knob 0..=1;
}

#[derive(Clone, Copy)]
struct PlanCtx {
    single_max: usize,
    peaks_parts: usize,
    step_parts: usize,
    step_p_tile: usize,
    waves: usize,
    waves_per_eu: Option<usize>,
    lanes: usize,
    group_bytes: usize,
    rdna_wmma: bool,
    step_tc: bool,
    step_fuse: bool,
}

impl PlanCtx {
    fn eff_waves(&self) -> usize {
        self.waves.min(1024 / self.lanes).max(1)
    }

    fn max_width(&self) -> usize {
        let max_th = self.eff_waves().max(TC_WAVES) * self.lanes;
        (u32::MAX as usize) - max_th * 8
    }

    fn kernel(&self, kind: Kind, dims: [usize; 4], tc: bool) -> RocmMarkov {
        RocmMarkov {
            kind,
            dims,
            first: 0,
            whole: 0,
            n_reads: 1,
            flags: 0,
            p_tile: 0,
            lanes: self.lanes,
            waves: if tc { TC_WAVES } else { self.eff_waves() },
            waves_per_eu: self.waves_per_eu,
            tc,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = MARKOV_ENTRIES[self.kind as usize],
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.dims[3]],
    work = self.work_elems(),
    guess = GUESS * if self.tc { 0.05 } else { 0.1 },
    order = Order::PerConfig,
    accepts = rdm_accepts,
    emits = rdm_emits,
    needs = rdm_needs(self),
    source = rdm_source(self),
    launches = rdm_launches,
    load = rdm_load,
    load_key = load_key((
        self.kind,
        self.dims,
        self.first,
        self.whole,
        self.n_reads,
        self.flags,
        self.p_tile,
        self.lanes,
        self.waves,
        self.waves_per_eu,
        self.tc,
    )),
)]
struct RocmMarkov {
    kind: Kind,
    dims: [usize; 4],
    first: usize,
    whole: usize,
    n_reads: u8,
    flags: u8,
    p_tile: u8,
    lanes: usize,
    waves: usize,
    waves_per_eu: Option<usize>,
    tc: bool,
}

impl RocmMarkov {
    fn eff_waves(&self) -> usize {
        if self.tc {
            TC_WAVES
        } else {
            self.waves.min(1024 / self.lanes).max(1)
        }
    }

    fn threads(&self) -> usize {
        self.eff_waves() * self.lanes
    }

    fn eff_p_tile(&self) -> usize {
        usize::from(self.p_tile.max(1)).min(self.dims[0].max(1))
    }

    fn static_smem(&self) -> usize {
        match self.kind {
            Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks | Kind::Reduce | Kind::ReducePair => {
                self.eff_waves() * 8
            }
            Kind::Conf => self.eff_waves() * 4,
            Kind::StepPeaks if self.tc => TC_STATIC_SMEM,
            Kind::StepPeaks => self.eff_waves() * 8,
            _ => 0,
        }
    }

    fn dyn_smem(&self) -> usize {
        if self.kind != Kind::StepPeaks {
            return 0;
        }
        if self.tc {
            step_tc_smem(self.dims[2])
        } else {
            step_wave_smem(self.eff_p_tile(), self.dims[2])
        }
    }

    fn work_elems(&self) -> usize {
        let [d0, d1, d2, d3] = self.dims;
        match self.kind {
            Kind::Anchor => d0 * d2,
            Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks => d0 * d1,
            Kind::Reduce | Kind::ReducePair => d0 * d2,
            Kind::Winner | Kind::Pack => d0 * d1,
            Kind::Conf => d0 * d1 * (d2 + d3),
            Kind::StepPeaks => d0 * d1 * d2,
        }
    }

    fn grid_x(&self) -> usize {
        let [d0, d1, d2, d3] = self.dims;
        let th = self.threads();
        match self.kind {
            Kind::Anchor => (d0 * (d2 / 4)).div_ceil(th),
            Kind::Argmax | Kind::ArgmaxPair | Kind::Reduce | Kind::ReducePair => d0,
            Kind::Peaks => d0 * d2,
            Kind::Winner => d0.div_ceil(th),
            Kind::Pack => (d0 * d1).div_ceil(th),
            Kind::Conf => d0 * d1,
            Kind::StepPeaks => d0.div_ceil(self.eff_p_tile()) * d3,
        }
    }
}

fn step_tc_smem(rank: usize) -> usize {
    16 * (rank.next_multiple_of(16) + 8) * 2
}

fn step_wave_smem(p_tile: usize, rank: usize) -> usize {
    (p_tile * rank * 2).next_multiple_of(16)
}

fn is_rdna_wmma(chip: &str) -> bool {
    chip.starts_with("gfx11") || chip.starts_with("gfx12")
}

fn check_grid(k: &RocmMarkov, counts: &[usize]) -> bool {
    let th = k.threads();
    let gx = k.grid_x();
    (k.lanes == 32 || k.lanes == 64)
        && (!k.tc || k.lanes == 32)
        && th > 0
        && th <= 1024
        && th.is_multiple_of(k.lanes)
        && gx > 0
        && gx
            .checked_mul(th)
            .and_then(|t| u32::try_from(t).ok())
            .is_some()
        && counts.iter().all(|&v| u32::try_from(v).is_ok())
}

fn rdm_needs(k: &RocmMarkov) -> Needs {
    Needs {
        lanes: Lanes::Exactly(k.lanes),
        group_bytes: k.static_smem(),
        dynamic_shared: k.dyn_smem(),
        group_threads: k.threads(),
        compiler: true,
        lacks: ROCM_LACKS,
        tile: k.tc,
        ..Needs::default()
    }
}

fn rdm_source(k: &RocmMarkov) -> Source {
    let entry = if k.tc {
        STEP_TC_ENTRY
    } else {
        MARKOV_ENTRIES[k.kind as usize]
    };
    let defs = [
        Some(("RDM_WAVES", k.eff_waves())),
        k.waves_per_eu.map(|v| ("RDM_WAVES_PER_EU", v)),
    ];
    Source::rocm(
        cuda_prefixed(rocm_markov_text(k.lanes), defs.into_iter().flatten()),
        entry,
    )
}

fn rdm_accepts(k: &RocmMarkov, i: usize, f: &dyn Stored) -> bool {
    let is_bf = |bit| form_bf16(f) == Some(flag_bf16(k.flags, bit));
    match k.kind {
        Kind::Anchor => (i == 0 && is_bf(0)) || (i == 1 && f.name() == "u32"),
        Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks => i == 0 && is_bf(0),
        Kind::Reduce | Kind::ReducePair | Kind::Winner => i == 0 && f.name() == "f32",
        Kind::Pack => i < usize::from(k.n_reads) && f.name() == "u32",
        Kind::Conf => match i {
            0 => is_bf(0),
            1 => is_bf(2),
            2 => is_bf(3),
            j if j < usize::from(k.n_reads) => is_bf(1),
            _ => false,
        },
        Kind::StepPeaks => {
            (i == 0 && is_bf(0)) || (i == 1 && f.name() == "bf16") || (i == 2 && is_bf(1))
        }
    }
}

fn rdm_emits(k: &RocmMarkov, f: &dyn Stored) -> bool {
    match k.kind {
        Kind::Anchor => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
        Kind::Argmax | Kind::Reduce | Kind::Winner | Kind::Pack => f.name() == "u32",
        Kind::ArgmaxPair | Kind::Peaks | Kind::ReducePair | Kind::StepPeaks => f.name() == "f32",
        Kind::Conf => form_bf16(f) == Some(flag_bf16(k.flags, 4)),
    }
}

fn push_counts(args: &mut Vec<Arg>, vals: &[usize]) {
    for &v in vals {
        args.push(Arg::count(v));
    }
}

fn rdm_launches(k: &RocmMarkov, step: &Step) -> Vec<Launch> {
    let [d0, d1, d2, d3] = k.dims;
    let fl = usize::from(k.flags);
    let mut args = Vec::new();
    match k.kind {
        Kind::Anchor => {
            args.extend([step.read(0), step.read(1), step.out()]);
            push_counts(&mut args, &[d0, d1, d2, k.whole, k.first, fl]);
        }
        Kind::Argmax | Kind::ArgmaxPair => {
            args.extend([step.read(0), step.out()]);
            push_counts(&mut args, &[d0, d1, k.first, k.whole, fl]);
        }
        Kind::Peaks => {
            args.extend([step.read(0), step.out()]);
            push_counts(&mut args, &[d0, d1, d2, fl]);
        }
        Kind::Reduce => {
            args.extend([step.read(0), step.out()]);
            push_counts(&mut args, &[d0, d1, d2, k.first, k.whole]);
        }
        Kind::ReducePair => {
            args.extend([step.read(0), step.out()]);
            push_counts(&mut args, &[d0, d1, d2, k.first, k.whole, fl]);
        }
        Kind::Winner => {
            args.extend([step.read(0), step.out()]);
            push_counts(&mut args, &[d0, d1, k.whole, fl]);
        }
        Kind::Pack => {
            let n = usize::from(k.n_reads);
            for i in 0..MAX_STEPS {
                args.push(step.read(if i < n { i } else { 0 }));
            }
            args.push(step.out());
            push_counts(&mut args, &[d0, d1]);
        }
        Kind::Conf => {
            args.extend([step.read(0), step.read(1), step.read(2)]);
            let n_emb = usize::from(k.n_reads).saturating_sub(3);
            for i in 0..MAX_STEPS {
                args.push(step.read(if i < n_emb { 3 + i } else { 0 }));
            }
            args.push(step.out());
            push_counts(&mut args, &[d0, d1, d2, d3, fl]);
        }
        Kind::StepPeaks => {
            args.extend([step.read(0), step.read(1), step.read(2), step.out()]);
            push_counts(
                &mut args,
                &[d0, d1, d2, k.whole, k.first, d3, k.eff_p_tile(), fl],
            );
        }
    }
    vec![Launch {
        args,
        shape: Shape::grid((k.grid_x(), 1), k.threads()),
    }]
}

fn scan_elems(flags: u8, width: usize) -> usize {
    if flag_bf16(flags, 0) && width.is_multiple_of(8) {
        8
    } else if width.is_multiple_of(4) {
        4
    } else {
        1
    }
}

fn rdm_load(k: &RocmMarkov, _: usize) -> Option<Load> {
    let [d0, d1, d2, d3] = k.dims;
    let th = k.threads();
    let fb = |bit, n| flag_bytes(k.flags, bit, n);
    let step_elems = th * scan_elems(k.flags, d1);
    let (reads, written, trips) = match k.kind {
        Kind::Anchor => (vec![fb(0, d0 * d2), (d0 * 4) as f64], fb(1, d0 * d2), 1.0),
        Kind::Argmax => (
            vec![fb(0, d0 * d1)],
            (d0 * 4) as f64,
            d1.div_ceil(step_elems) as f64,
        ),
        Kind::ArgmaxPair => (
            vec![fb(0, d0 * d1)],
            (d0 * 8) as f64,
            d1.div_ceil(step_elems) as f64,
        ),
        Kind::Peaks => (
            vec![fb(0, d0 * d1)],
            (d0 * d2 * 8) as f64,
            d1.div_ceil(d2.max(1) * step_elems) as f64,
        ),
        Kind::Reduce => (
            vec![(d0 * d2 * 8) as f64],
            (d0 * 4) as f64,
            d2.div_ceil(th) as f64,
        ),
        Kind::ReducePair => (
            vec![(d0 * d2 * 8) as f64],
            (d0 * 8) as f64,
            d2.div_ceil(th) as f64,
        ),
        Kind::Winner => (vec![(d0 * d1 * 8) as f64], (d0 * 4) as f64, d1 as f64),
        Kind::Pack => (vec![(d0 * d1 * 4) as f64], (d0 * d1 * 4) as f64, 1.0),
        Kind::Conf => (
            vec![
                fb(0, d0 * d1 * d2),
                fb(2, d2 + d3),
                fb(3, 1),
                fb(1, d0 * d1 * d3),
            ],
            fb(4, d0 * d1),
            (d2 + d3).div_ceil(th * 4) as f64,
        ),
        Kind::StepPeaks => {
            let pt = k.eff_p_tile();
            let p_blks = d0.div_ceil(pt);
            let strips = if k.tc || pt == 1 { 1 } else { pt.div_ceil(4) };
            let r = vec![
                fb(0, d0 * d2),
                (p_blks * strips * d1 * d2 * 2) as f64,
                fb(1, d0 * d1),
            ];
            let w = (d0 * d3 * 8) as f64;
            let tr = if k.tc {
                let v_tiles = d1.div_ceil(d3.max(1)).div_ceil(64).max(1);
                (v_tiles * d2.div_ceil(64)) as f64
            } else {
                let grp = (d2 / 8).next_power_of_two().clamp(1, k.lanes);
                let rows_cta = k.eff_waves() * (k.lanes / grp);
                let iters = d1.div_ceil(d3.max(1)).div_ceil(rows_cta).max(1);
                (strips * iters * d2.div_ceil(grp * 8)) as f64
            };
            (r, w, tr)
        }
    };
    let trip = if k.kind == Kind::StepPeaks {
        if k.tc {
            Ops {
                bf16_flops: (16 * d2.min(64)) as f64,
                loads: 4.0,
                fresh: 1.0,
                width: 16.0,
                ..Ops::default()
            }
        } else {
            Ops {
                float: 16.0,
                loads: 1.0,
                fresh: 1.0,
                width: 16.0,
                ..Ops::default()
            }
        }
    } else {
        Ops::default()
    };
    let flight = match k.kind {
        Kind::StepPeaks if k.tc => 1024.0,
        Kind::StepPeaks => (th * 4) as f64,
        Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks => (th * 4) as f64,
        _ => th as f64,
    };
    Some(Load {
        threads: k.grid_x() * th,
        group: th,
        group_bytes: (k.static_smem() + k.dyn_smem()) as f64,
        trips,
        trip,
        reads,
        written,
        flight,
    })
}

fn build_anchor(m: AnchorMatch, ctx: &PlanCtx) -> Option<Vec<Draft>> {
    if m.rank > ctx.max_width() {
        return None;
    }
    let mut k = ctx.kernel(Kind::Anchor, [m.picks, m.block, m.rank, 0], false);
    k.first = m.first;
    k.whole = m.vocab;
    k.n_reads = 2;
    k.flags = m.flags;
    check_grid(&k, &[m.picks, m.block, m.rank, m.vocab, m.first, m.pb])
        .then(|| vec![Draft::new(k, [m.table, m.ids], m.out_len)])
}

fn build_step_chain(
    m: &ArgmaxMatch,
    sa: &StepAdd,
    ctx: &PlanCtx,
    parts: usize,
    p_tile: usize,
    tc: bool,
) -> Option<[Draft; 2]> {
    let scratch_len = m.rows.checked_mul(parts)?.checked_mul(2)?;
    let reduce_kind = if m.pair {
        Kind::ReducePair
    } else {
        Kind::Reduce
    };
    let mut sp = ctx.kernel(Kind::StepPeaks, [m.rows, m.width, sa.rank, parts], tc);
    sp.first = sa.step_idx;
    sp.whole = sa.n_steps;
    sp.n_reads = 3;
    sp.flags = sa.flags;
    sp.p_tile = p_tile as u8;
    if sp.static_smem() + sp.dyn_smem() > ctx.group_bytes {
        return None;
    }
    let mut red = ctx.kernel(reduce_kind, [m.rows, m.width, parts, 0], false);
    red.first = m.first;
    red.whole = m.whole;
    red.flags = m.flags;
    let sp_counts = [
        m.rows,
        m.width,
        sa.rank,
        parts,
        sa.n_steps,
        sa.step_idx,
        scratch_len,
    ];
    let red_counts = [m.rows, m.width, parts, m.first, m.whole];
    if !check_grid(&sp, &sp_counts) || !check_grid(&red, &red_counts) {
        return None;
    }
    let reads = [
        Read::Node(sa.emb),
        Read::Node(sa.w2),
        Read::Node(sa.base_src),
    ];
    Some([
        Draft::new(sp, reads, scratch_len),
        Draft::new(red, [Read::Draft(0)], m.out_len),
    ])
}

fn fit_wave_tile(rows: usize, rank: usize, ctx: &PlanCtx) -> usize {
    let avail = ctx.group_bytes.saturating_sub(ctx.eff_waves() * 8);
    let mut pt = ctx.step_p_tile.clamp(1, 16).min(rows);
    while pt > 0 && step_wave_smem(pt, rank) > avail {
        pt -= 1;
    }
    pt
}

fn build_argmax(m: ArgmaxMatch, ctx: &PlanCtx) -> Option<Vec<Draft>> {
    if m.rows == 0 || m.width == 0 || m.width > ctx.max_width() {
        return None;
    }
    let reduce_kind = if m.pair {
        Kind::ReducePair
    } else {
        Kind::Reduce
    };
    if ctx.step_fuse
        && let Some(sa) = m.step_add
    {
        let parts = m.width.div_ceil(128).min(ctx.step_parts).clamp(1, m.width);
        let tc_ok = ctx.step_tc && ctx.lanes == 32 && ctx.rdna_wmma && m.rows >= 2 && sa.rank >= 16;
        let tc_tile = ctx.step_p_tile.clamp(1, 16).min(m.rows);
        let tc_pair = tc_ok
            .then(|| build_step_chain(&m, &sa, ctx, parts, tc_tile, true))
            .flatten();
        let wave_tile = fit_wave_tile(m.rows, sa.rank, ctx);
        let wave_pair = (wave_tile > 0)
            .then(|| build_step_chain(&m, &sa, ctx, parts, wave_tile, false))
            .flatten();
        match (tc_pair, wave_pair) {
            (Some([t0, t1]), Some([w0, w1])) => {
                return Some(vec![t0.choice(0), t1.choice(0), w0.choice(1), w1.choice(1)]);
            }
            (Some(pair), None) | (None, Some(pair)) => return Some(pair.into()),
            (None, None) => {}
        }
    }
    if !(m.pair || flag_bf16(m.flags, 0)) {
        return None;
    }
    if m.width <= ctx.single_max || (m.rows >= 32 && !m.pair) {
        let kind = if m.pair {
            Kind::ArgmaxPair
        } else {
            Kind::Argmax
        };
        let mut k = ctx.kernel(kind, [m.rows, m.width, 0, 0], false);
        k.first = m.first;
        k.whole = m.whole;
        k.flags = m.flags;
        return check_grid(&k, &[m.rows, m.width, m.first, m.whole])
            .then(|| vec![Draft::new(k, [m.x], m.out_len)]);
    }
    let unit = scan_elems(m.flags, m.width);
    let cta_elems = ctx.eff_waves() * ctx.lanes * unit;
    let max_parts = m.width.div_ceil(cta_elems).max(1);
    let parts = ctx.peaks_parts.min(max_parts).max(1);
    let scratch_len = m.rows.checked_mul(parts)?.checked_mul(2)?;
    let mut pk = ctx.kernel(Kind::Peaks, [m.rows, m.width, parts, 0], false);
    pk.flags = m.flags;
    let mut red = ctx.kernel(reduce_kind, [m.rows, m.width, parts, 0], false);
    red.first = m.first;
    red.whole = m.whole;
    red.flags = m.flags;
    let ok = check_grid(
        &pk,
        &[m.rows, m.width, parts, m.first, m.whole, scratch_len],
    ) && check_grid(&red, &[m.rows, m.width, parts]);
    ok.then(|| {
        vec![
            Draft::new(pk, [Read::Node(m.x)], scratch_len),
            Draft::new(red, [Read::Draft(0)], m.out_len),
        ]
    })
}

fn build_winner(m: WinnerMatch, ctx: &PlanCtx) -> Option<Vec<Draft>> {
    let mut k = ctx.kernel(Kind::Winner, [m.rows, m.ranks, 0, 0], false);
    k.whole = m.pad_bits;
    k.flags = m.flags;
    check_grid(&k, &[m.rows, m.ranks]).then(|| vec![Draft::new(k, [m.gathered], m.rows)])
}

fn build_pack(m: PackMatch, ctx: &PlanCtx) -> Option<Vec<Draft>> {
    let mut k = ctx.kernel(Kind::Pack, [m.picks, m.steps, 0, 0], false);
    k.n_reads = m.steps as u8;
    check_grid(&k, &[m.picks, m.steps, m.out_len]).then(|| vec![Draft::new(k, m.leaves, m.out_len)])
}

fn build_conf(m: ConfMatch, ctx: &PlanCtx) -> Option<Vec<Draft>> {
    let lim = ctx.max_width();
    if m.hidden > lim || m.rank > lim {
        return None;
    }
    let mut k = ctx.kernel(Kind::Conf, [m.picks, m.steps, m.hidden, m.rank], false);
    k.n_reads = m.reads.len() as u8;
    k.flags = m.flags;
    check_grid(&k, &[m.picks, m.steps, m.hidden, m.rank, m.rows])
        .then(|| vec![Draft::new(k, m.reads, m.rows)])
}

fn check_markov(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let lanes = tree.lanes;
    if (lanes != 32 && lanes != 64) || !is_markov_root(tree, at) {
        return None;
    }
    let rows_hint = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let target = plan_target(tree, rows_hint);
    let mt = MarkovTune::at(&tree.knobs, target);
    if mt.enabled() == 0 {
        return None;
    }
    let ctx = PlanCtx {
        single_max: mt.single_max(),
        peaks_parts: mt.peaks_parts(),
        step_parts: mt.step_parts(),
        step_p_tile: mt.step_p_tile(),
        waves: mt.waves(),
        waves_per_eu: mt.waves_per_eu(),
        lanes,
        group_bytes: tree.group_bytes,
        rdna_wmma: is_rdna_wmma(&tree.chip),
        step_tc: mt.step_tc() != 0,
        step_fuse: mt.step_fuse() != 0,
    };
    let drafts = match match_markov(tree, at, MAX_STEPS)? {
        Matched::Anchor(m) => build_anchor(m, &ctx),
        Matched::Argmax(m) => build_argmax(m, &ctx),
        Matched::Winner(m) => build_winner(m, &ctx),
        Matched::Pack(m) => build_pack(m, &ctx),
        Matched::Conf(m) => build_conf(m, &ctx),
    }?;
    Some(Ok(drafts))
}

rocm_rule!("rocm_dspark_markov", check = check_markov);
