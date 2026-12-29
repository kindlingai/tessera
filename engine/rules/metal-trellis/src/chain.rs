//! Fused MoE chain lowering for pre-turned grouped decode (`s10 = 5`).

use crate::trellis_metal::{
    GUESS, GroupMode, PickedTrellisPfMetal, PickedTune, ScaleForm, fixed, group_draft_chain,
    indirect_meta_offset, pg_ws32_for,
};
use crate::trellis_picked_sk::{
    MetalPickReduce, PickedTrellisSkMetal, split_k_grouped, split_k_width,
};
use crate::trellis_tensor::{
    pg_gusk_entry, pg_sg_nblk, pg_sg_threads, pg_swiz4_on, pg_tx_smem, pg_ws_name,
    source as tx_source,
};
use tessera_graph::Order;
use tessera_linear::io::BLOCK;
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree};
use tessera_mem::trellis::parse_form_any;

const PG_TURN_THREADS: usize = 128;

/// Dual compact Hadamard pre-turn for sibling gate and up projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.swiz4 { "picked_metal_turn_pg2_4" } else { "picked_metal_turn_pg2" },
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm],
    work = 2 * self.rows * self.k,
    guess = GUESS,
    accepts = turn2_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(PG_TURN_THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_turn_pg2"),
    launches = turn2_launches,
    load = turn2_load,
    shared,
)]
struct PickTurnPg2 {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
    su_firsts: [usize; 2],
    su: [ScaleForm; 2],
    indirect: bool,
    swiz4: bool,
}

fn pg_aux_load(
    [rows, cols, count, bm]: [usize; 4],
    trips: f64,
    reads: Vec<f64>,
    written: f64,
) -> Option<Load> {
    let tiles = max_tiles(rows, count, bm);
    Some(Load {
        threads: (cols / BLOCK) * tiles * PG_TURN_THREADS,
        group: PG_TURN_THREADS,
        trips,
        reads,
        written,
        flight: 512.0,
        ..Load::default()
    })
}

fn pg_aux_shape(
    meta: tessera_lower::Slot,
    [rows, cols, count, bm]: [usize; 4],
    slot: usize,
    indirect: bool,
) -> Shape {
    if indirect {
        Shape::indirect(
            meta,
            indirect_meta_offset(rows, count, bm, slot),
            PG_TURN_THREADS,
        )
    } else {
        Shape::grid((cols / BLOCK, max_tiles(rows, count, bm)), PG_TURN_THREADS)
    }
}

fn turn2_accepts(t: &PickTurnPg2, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => t.su[0].matches(form),
        3 => t.su[1].matches(form),
        _ => form.name() == "f32",
    }
}

fn turn2_load(t: &PickTurnPg2, _: usize) -> Option<Load> {
    let tiles = max_tiles(t.rows, t.count, t.bm);
    let reads = vec![
        (4 * (t.rows / t.repeat) * t.k) as f64 * 0.25,
        (4 * (1 + 3 * tiles + t.rows)) as f64 * 0.25,
        t.su[0].bytes(t.count * t.k) * 0.25,
        t.su[1].bytes(t.count * t.k) * 0.25,
    ];
    pg_aux_load(
        [t.rows, t.k, t.count, t.bm],
        1.0,
        reads,
        (2 * t.rows * t.k) as f64,
    )
}

fn turn2_launches(t: &PickTurnPg2, step: &Step) -> Vec<Launch> {
    let su_modes = t.su[0].code() | (t.su[1].code() << 2) | (u32::from(t.swiz4) << 4);
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], t.su_firsts[0] * t.k),
        Arg::at(step.reads[3], t.su_firsts[1] * t.k),
        step.out(),
    ];
    args.extend([t.rows, t.k, t.count, t.repeat, t.bm].map(Arg::count));
    args.push(Arg::value(&su_modes));
    let shape = pg_aux_shape(step.reads[1], [t.rows, t.k, t.count, t.bm], 1, t.indirect);
    vec![Launch { args, shape }]
}

/// Fused up + gate grouped split-K k3 decode (single indirect launch).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.up.form.suffixed(pg_ws_name(self.ws32, self.swiz4, 0)),
    sizes = [self.up.rows, self.up.n, self.up.k, self.splits],
    work = 2 * self.up.rows * self.up.n * self.up.k,
    guess = GUESS,
    accepts = gusk_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs {
        tensor_ops: true,
        ..Needs::metal(
            pg_sg_threads(self.bm, true, self.ws32),
            pg_tx_smem(self.bm, 5, self.ws32, true),
        )
    },
    order = Order::PerConfig,
    source = tx_source(pg_gusk_entry(self.bm, self.ws32, self.swiz4)),
    launches = gusk_launches,
    load = gusk_load,
    load_key = tessera_lower::load_key((
        self.up.rows,
        self.up.n,
        self.up.k,
        self.up.count,
        self.splits,
        self.bm,
        self.indirect,
        (self.ws32, self.swiz4),
        self.up.form.name(),
    )),
)]
struct PickGuSkMetal {
    up: Coded,
    gate: Coded,
    splits: usize,
    bm: usize,
    indirect: bool,
    ws32: u8,
    swiz4: bool,
}

fn gusk_accepts(k: &PickGuSkMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.up.form.name(),
        1 => form.name() == k.gate.form.name(),
        2 | 3 => form.name() == "f32",
        _ => false,
    }
}

fn gusk_load(k: &PickGuSkMetal, _: usize) -> Option<Load> {
    let s = k.up;
    let out = s.rows * s.n;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let (blk, th) = (pg_sg_nblk(true, k.ws32), pg_sg_threads(k.bm, true, k.ws32));
    let scale = 0.48;
    let mut load = Load {
        threads: 2 * (s.n / blk) * k.splits * tiles * th,
        group: th,
        trips: (s.k / BLOCK).div_ceil(k.splits) as f64,
        reads: vec![
            s.form.bytes(out * s.k) as f64 * scale,
            k.gate.form.bytes(out * s.k) as f64 * scale,
            (4 * (1 + 3 * tiles + s.rows)) as f64 * scale,
            (4 * s.rows * s.k) as f64 * scale,
        ],
        written: (4 * 2 * k.splits * out) as f64 * scale,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn gusk_launches(k: &PickGuSkMetal, step: &Step) -> Vec<Launch> {
    let s = k.up;
    let (blk, th) = (pg_sg_nblk(true, k.ws32), pg_sg_threads(k.bm, true, k.ws32));
    let shape = if k.indirect {
        Shape::indirect(
            step.reads[2],
            indirect_meta_offset(s.rows, s.count, k.bm, 0),
            th,
        )
    } else {
        Shape::grid(
            (2 * (s.n / blk) * k.splits, max_tiles(s.rows, s.count, k.bm)),
            th,
        )
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
    ];
    args.extend([s.rows, s.n, s.k, s.count, k.splits].map(Arg::count));
    vec![Launch { args, shape }]
}

/// Fused dual split-K reduce, gated post-op, and down compact pre-turn.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_redturn2",
    sizes = [self.up.rows, self.up.n, self.ks, self.gate.post as usize + 1],
    work = 2 * self.up.rows * self.up.n * self.ks,
    guess = GUESS,
    accepts = redturn2_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(PG_TURN_THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_redturn2"),
    launches = redturn2_launches,
    load = redturn2_load,
    load_key = tessera_lower::load_key((
        self.up.rows,
        self.up.n,
        self.up.count,
        self.bm,
        self.ks,
        self.up.post,
        self.gate.post,
        self.scales,
        self.indirect,
        self.single_part,
        self.swiz4,
    )),
)]
struct PickRedTurn2 {
    up: Coded,
    gate: Coded,
    down_su_first: usize,
    bm: usize,
    ks: usize,
    scales: [ScaleForm; 3],
    indirect: bool,
    single_part: bool,
    swiz4: bool,
}

fn redturn2_accepts(r: &PickRedTurn2, input: usize, form: &dyn Stored) -> bool {
    let base = if r.single_part { 2 } else { 3 };
    let slot = input.checked_sub(base);
    slot.and_then(|i| r.scales.get(i))
        .map_or(form.name() == "f32", |s| s.matches(form))
}

fn redturn2_load(r: &PickRedTurn2, _: usize) -> Option<Load> {
    let (rows, n, count) = (r.up.rows, r.up.n, r.up.count);
    let tiles = max_tiles(rows, count, r.bm);
    let part = (4 * r.ks * rows * n) as f64;
    let mut reads = if r.single_part {
        vec![2.0 * part]
    } else {
        vec![part, part]
    };
    reads.extend([
        (4 * (1 + 3 * tiles + rows)) as f64,
        r.scales[0].bytes(count * n),
        r.scales[1].bytes(count * n),
        r.scales[2].bytes(count * n),
    ]);
    pg_aux_load(
        [rows, n, count, r.bm],
        r.ks as f64,
        reads,
        (2 * rows * n) as f64,
    )
}

fn redturn2_launches(r: &PickRedTurn2, step: &Step) -> Vec<Launch> {
    let (rows, n, count) = (r.up.rows, r.up.n, r.up.count);
    let posts = r.up.post | (r.gate.post << 4);
    let modes = r.scales[0].code()
        | (r.scales[1].code() << 2)
        | (r.scales[2].code() << 4)
        | (u32::from(r.swiz4) << 6);
    let (up_part, gate_part, ids_i) = if r.single_part {
        (
            step.read(0),
            Arg::at(step.reads[0], r.ks * rows * n),
            1usize,
        )
    } else {
        (step.read(0), step.read(1), 2usize)
    };
    let mut args = vec![
        up_part,
        gate_part,
        step.read(ids_i),
        r.up.sv_arg(step, ids_i + 1),
        r.gate.sv_arg(step, ids_i + 2),
        Arg::at(step.reads[ids_i + 3], r.down_su_first * n),
        step.out(),
    ];
    args.extend([rows, n, count, r.bm, r.ks].map(Arg::count));
    args.extend([
        Arg::value(&posts),
        Arg::value(&r.up.cap),
        Arg::value(&r.gate.cap),
        Arg::value(&modes),
    ]);
    let shape = pg_aux_shape(step.reads[ids_i], [rows, n, count, r.bm], 3, r.indirect);
    vec![Launch { args, shape }]
}

struct PgChain {
    up: Coded,
    up_reads: Vec<T>,
    up_scales: [ScaleForm; 2],
    gate: Coded,
    gate_reads: Vec<T>,
    gate_scales: [ScaleForm; 2],
}

fn site_scales(tree: &Tree, reads: &[T]) -> [ScaleForm; 2] {
    [
        ScaleForm::of(tree.node(reads[3]).form),
        ScaleForm::of(tree.node(reads[4]).form),
    ]
}

fn walk_pg_chain(tree: &Tree, down_at: T, down: Coded, down_reads: &[T]) -> Option<PgChain> {
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 || down.any_bf16() {
        return None;
    }
    let gate_t = down_reads[0];
    if tree.root(gate_t) || tree.compute_at(gate_t) != tree.compute_at(down_at) {
        return None;
    }
    let (gate, gate_reads) = Coded::find_capped(tree, gate_t, BLOCK)?;
    if !gate.turned
        || gate.any_bf16()
        || !matches!(gate.post, 2 | 4 | 7)
        || parse_form_any(gate.form.name()) != Some((6, 3))
        || (gate.rows, gate.n, gate.count, gate.first, gate_reads[2])
            != (down.rows, down.k, down.count, down.first, down_reads[2])
    {
        return None;
    }
    let up_t = *gate_reads.get(5)?;
    if tree.root(up_t) || tree.compute_at(up_t) != tree.compute_at(down_at) {
        return None;
    }
    let (up, up_reads) = Coded::find_capped(tree, up_t, BLOCK)?;
    let key = |c: &Coded, r: &[T]| (c.rows, c.n, c.k, c.count, c.first, c.repeat, r[0], r[2]);
    if !up.turned
        || up.any_bf16()
        || !matches!(up.post, 0 | 3 | 6)
        || parse_form_any(up.form.name()) != Some((6, 3))
        || key(&up, &up_reads) != key(&gate, &gate_reads)
    {
        return None;
    }
    let up_scales = site_scales(tree, &up_reads);
    let gate_scales = site_scales(tree, &gate_reads);
    Some(PgChain {
        up,
        up_reads,
        up_scales,
        gate,
        gate_reads,
        gate_scales,
    })
}

/// Fuses `up`, `gate`, and `down` for `s10 = 5` decode.
pub(crate) fn try_pg_chain(
    tree: &Tree,
    down_at: T,
    down: Coded,
    down_scales: [ScaleForm; 2],
    down_reads: &[T],
    tune: PickedTune<'_>,
    (mode, bm): (GroupMode, usize),
) -> Option<Vec<Draft>> {
    let c = walk_pg_chain(tree, down_at, down, down_reads)?;
    let fuse_mode = tune.pg_gu_fuse();
    let gu_width = if fuse_mode == 2 && tune.grp_split_gu() != 0 {
        2
    } else {
        1
    };
    let ks_gu = split_k_width(
        tune,
        c.gate.rows,
        c.gate.count,
        c.gate.n,
        c.gate.k,
        gu_width,
    );
    let ks_dn = tune.dn_splits().map_or_else(
        || split_k_grouped(tune, down.rows, down.count, down.n, down.k),
        |s| s.clamp(1, (down.k / BLOCK).max(1)),
    );
    let use_gusk = fuse_mode == 2 || (fuse_mode == 1 && ks_gu > 1);
    let ws32 = pg_ws32_for(tune, tree, down.rows);
    let swiz4 = pg_swiz4_on(bm, 5, ws32, tune.pg_swiz4() != 0);
    let gu_blk = if use_gusk || ks_gu > 1 {
        pg_sg_nblk(true, ws32)
    } else {
        BLOCK
    };
    let dn_blk = if ks_dn > 1 {
        pg_sg_nblk(true, ws32)
    } else {
        BLOCK
    };
    let gu_grid_x = (c.gate.n / gu_blk) * ks_gu * if use_gusk { 2 } else { 1 };
    let slots = mode.indirect.then_some([
        gu_grid_x,
        c.gate.k / BLOCK,
        (down.n / dn_blk) * ks_dn,
        if use_gusk || ks_gu > 1 {
            c.gate.n / BLOCK
        } else {
            0
        },
    ]);
    let mut drafts = Vec::with_capacity(7);
    drafts.push(group_draft_chain(
        down.rows,
        down.count,
        down.first,
        bm,
        Read::Node(down_reads[2]),
        slots,
        mode.order,
    ));
    let turn2 = PickTurnPg2 {
        rows: c.gate.rows,
        k: c.gate.k,
        count: c.gate.count,
        repeat: c.gate.repeat,
        bm,
        su_firsts: [c.up.su_first, c.gate.su_first],
        su: [c.up_scales[0], c.gate_scales[0]],
        indirect: mode.indirect,
        swiz4,
    };
    drafts.push(Draft::new(
        turn2,
        [
            Read::Node(c.up_reads[0]),
            Read::Draft(0),
            Read::Node(c.up_reads[3]),
            Read::Node(c.gate_reads[3]),
        ],
        2 * c.gate.rows * c.gate.k,
    ));
    let gate_xh_off = c.gate.rows * c.gate.k;
    let mk_red2 = |single_part, parts: &[Read]| {
        let red2 = PickRedTurn2 {
            up: c.up,
            gate: c.gate,
            down_su_first: down.su_first,
            bm,
            ks: ks_gu,
            scales: [c.up_scales[1], c.gate_scales[1], down_scales[0]],
            indirect: mode.indirect,
            single_part,
            swiz4,
        };
        let mut r = parts.to_vec();
        r.extend([
            Read::Draft(0),
            Read::Node(c.up_reads[4]),
            Read::Node(c.gate_reads[4]),
            Read::Node(down_reads[3]),
        ]);
        Draft::new(red2, r, down.rows * down.k)
    };
    let down_xh_draft = if use_gusk {
        let gusk = PickGuSkMetal {
            up: c.up,
            gate: c.gate,
            splits: ks_gu,
            bm,
            indirect: mode.indirect,
            ws32,
            swiz4,
        };
        drafts.push(Draft::new(
            gusk,
            [
                Read::Node(c.up_reads[1]),
                Read::Node(c.gate_reads[1]),
                Read::Draft(0),
                Read::Draft(1),
            ],
            2 * ks_gu * c.up.rows * c.up.n,
        ));
        drafts.push(mk_red2(true, &[Read::Draft(2)]));
        3usize
    } else if ks_gu > 1 {
        let mk_sk = |site, su, xh_off| PickedTrellisSkMetal {
            site,
            bits: 6,
            book: 3,
            splits: ks_gu,
            su,
            grouped: true,
            bm,
            indirect: mode.indirect,
            tensor: true,
            s10: 5,
            turned_at: Some(4),
            xh_off,
            ind_slot: 0,
            ws32,
            swiz4,
        };
        drafts.push(Draft::new(
            mk_sk(c.up, c.up_scales[0], 0),
            [
                Read::Node(c.up_reads[0]),
                Read::Node(c.up_reads[1]),
                Read::Draft(0),
                Read::Node(c.up_reads[3]),
                Read::Draft(1),
            ],
            ks_gu * c.up.rows * c.up.n,
        ));
        drafts.push(Draft::new(
            mk_sk(c.gate, c.gate_scales[0], gate_xh_off),
            [
                Read::Node(c.gate_reads[0]),
                Read::Node(c.gate_reads[1]),
                Read::Draft(0),
                Read::Node(c.gate_reads[3]),
                Read::Draft(1),
            ],
            ks_gu * c.gate.rows * c.gate.n,
        ));
        drafts.push(mk_red2(false, &[Read::Draft(2), Read::Draft(3)]));
        4usize
    } else {
        let up_k = PickedTrellisPfMetal {
            site: c.up,
            bits: 6,
            book: 3,
            bm,
            scales: c.up_scales,
            turned_at: Some(5),
            indirect: mode.indirect,
            pg_tx: true,
            s10: 5,
            xh_off: 0,
            ind_slot: 0,
            rot_out: None,
            ws32,
            swiz4,
        };
        drafts.push(Draft::new(
            up_k,
            [
                Read::Node(c.up_reads[0]),
                Read::Node(c.up_reads[1]),
                Read::Draft(0),
                Read::Node(c.up_reads[3]),
                Read::Node(c.up_reads[4]),
                Read::Draft(1),
            ],
            c.up.rows * c.up.n,
        ));
        let gate_k = PickedTrellisPfMetal {
            site: c.gate,
            bits: 6,
            book: 3,
            bm,
            scales: c.gate_scales,
            turned_at: Some(6),
            indirect: mode.indirect,
            pg_tx: true,
            s10: 5,
            xh_off: gate_xh_off,
            ind_slot: 0,
            rot_out: Some((7, down.su_first, down_scales[0])),
            ws32,
            swiz4,
        };
        drafts.push(Draft::new(
            gate_k,
            [
                Read::Node(c.gate_reads[0]),
                Read::Node(c.gate_reads[1]),
                Read::Draft(0),
                Read::Node(c.gate_reads[3]),
                Read::Node(c.gate_reads[4]),
                Read::Draft(2),
                Read::Draft(1),
                Read::Node(down_reads[3]),
            ],
            down.rows * down.k,
        ));
        3usize
    };
    if ks_dn > 1 {
        let dn_sk = PickedTrellisSkMetal {
            site: down,
            bits: 6,
            book: 3,
            splits: ks_dn,
            su: down_scales[0],
            grouped: true,
            bm,
            indirect: mode.indirect,
            tensor: true,
            s10: 5,
            turned_at: Some(4),
            xh_off: 0,
            ind_slot: 2,
            ws32,
            swiz4,
        };
        let sk_idx = drafts.len();
        drafts.push(Draft::new(
            dn_sk,
            [
                Read::Draft(down_xh_draft),
                Read::Node(down_reads[1]),
                Read::Draft(0),
                Read::Node(down_reads[3]),
                Read::Draft(down_xh_draft),
            ],
            ks_dn * down.rows * down.n,
        ));
        let mut red_reads = vec![
            Read::Draft(sk_idx),
            Read::Node(down_reads[2]),
            Read::Node(down_reads[4]),
        ];
        if down.has_extra() {
            red_reads.push(Read::Node(down_reads[5]));
        }
        drafts.push(Draft::new(
            MetalPickReduce {
                site: down,
                splits: ks_dn,
                sv: down_scales[1],
            },
            red_reads,
            down.rows * down.n,
        ));
    } else {
        let mut dn_reads = vec![
            Read::Draft(down_xh_draft),
            Read::Node(down_reads[1]),
            Read::Draft(0),
            Read::Node(down_reads[3]),
            Read::Node(down_reads[4]),
        ];
        if down.has_extra() {
            dn_reads.push(Read::Node(down_reads[5]));
        }
        let turned_at = dn_reads.len();
        dn_reads.push(Read::Draft(down_xh_draft));
        let dn_k = PickedTrellisPfMetal {
            site: down,
            bits: 6,
            book: 3,
            bm,
            scales: down_scales,
            turned_at: Some(turned_at),
            indirect: mode.indirect,
            pg_tx: true,
            s10: 5,
            xh_off: 0,
            ind_slot: 2,
            rot_out: None,
            ws32,
            swiz4,
        };
        drafts.push(Draft::new(dn_k, dn_reads, down.rows * down.n));
    }
    Some(drafts)
}
