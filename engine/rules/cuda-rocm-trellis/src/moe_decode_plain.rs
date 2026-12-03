//! Fused CUDA decode rotated trellis MoE for non-gated ReLU^2 blocks.

use super::moe::{BLOCK, prefill_min_rows};
use super::moe_decode::{
    DEC_BM, DEC_DOWN_Y_BF16, DEC_GROUPED, DEC_HAS_SIGNS_IN, DEC_HAS_SIGNS_OUT, DEC_INNER_BF16,
    DEC_NO_MIX, DEC_OUT_BF16, DEC_PLAIN_RELU2, DEC_SIGNS_IN_BF16, DEC_SIGNS_OUT_BF16, DEC_X_BF16,
    DEC_X_ROUND_BF16, DecDown, DecFc1, DecodeMoeTune, MoeGroup, btab_chunk_words, coded_compute,
    match_signs_in, parse_trellis,
};
use super::{PtrCastBf16, max_tiles, meta_len};
use tessera_lower::sites::Coded;
use tessera_lower::{Compute, Draft, Read, T, Tree};

pub(crate) struct DecodeDrafts {
    pub(crate) fc1: DecFc1,
    pub(crate) fc1_reads: Vec<Read>,
    pub(crate) down: DecDown,
    pub(crate) down_reads: Vec<Read>,
    pub(crate) ids_node: T,
    pub(crate) grouped: bool,
    pub(crate) out_len: usize,
    pub(crate) cast_bf16: bool,
    pub(crate) sk_ways: Vec<usize>,
}

pub(crate) fn build_decode_drafts(cfg: DecodeDrafts) -> Vec<Draft> {
    let chunks = cfg.fc1.ffn / BLOCK;
    let btab_len = cfg.fc1.max_slots * chunks * btab_chunk_words(cfg.grouped);
    let mats = if (cfg.fc1.flags & DEC_PLAIN_RELU2) != 0 {
        1
    } else {
        2
    };
    let mut drafts = Vec::with_capacity(4 * cfg.sk_ways.len());
    for (way, &sk) in cfg.sk_ways.iter().enumerate() {
        let mut local = 0usize;
        let ids_read = if cfg.grouped {
            drafts.push(
                Draft::new(
                    MoeGroup {
                        total_rows: cfg.fc1.total_rows,
                        count: cfg.fc1.count,
                        first: cfg.fc1.first,
                        bm: DEC_BM,
                    },
                    [Read::Node(cfg.ids_node)],
                    meta_len(cfg.fc1.total_rows, cfg.fc1.count, DEC_BM),
                )
                .choice(way),
            );
            local += 1;
            Read::Draft(0)
        } else {
            Read::Node(cfg.ids_node)
        };

        let fc1_idx = local;
        let mut fc1_reads = cfg.fc1_reads.clone();
        fc1_reads[1] = ids_read;
        let mut fc1 = cfg.fc1;
        fc1.split_k = sk;
        drafts.push(
            Draft::new(fc1, fc1_reads, btab_len)
                .scratch(mats * sk * cfg.fc1.total_rows * cfg.fc1.ffn)
                .counters(cfg.fc1.max_slots * chunks)
                .choice(way),
        );
        local += 1;

        let down_idx = local;
        let mut down_reads = cfg.down_reads.clone();
        down_reads[0] = Read::Draft(fc1_idx);
        down_reads[1] = ids_read;
        drafts.push(Draft::new(cfg.down, down_reads, cfg.out_len).choice(way));

        if cfg.cast_bf16 {
            drafts.push(
                Draft::new(
                    PtrCastBf16 { len: cfg.out_len },
                    [Read::Draft(down_idx)],
                    cfg.out_len,
                )
                .choice(way),
            );
        }
    }
    drafts
}

fn pick_plain_split_k(hidden: usize, ffn: usize, max_slots: usize, knob_sk: usize) -> usize {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return 1;
    }
    if knob_sk > 0 {
        let k_per = blk_per.div_ceil(knob_sk.min(blk_per));
        return blk_per.div_ceil(k_per);
    }
    let base_ctas = (ffn / BLOCK) * max_slots;
    let target = if base_ctas <= 640 {
        8
    } else if base_ctas <= 1280 {
        4
    } else {
        2
    };
    let mut best = 1;
    for sk in [2usize, 4, 8] {
        if sk <= target && blk_per >= sk * 2 && blk_per.is_multiple_of(sk) {
            best = sk;
        }
    }
    best
}

/// Fuses non-gated decode rotated trellis `up(relu^2) -> down(+signs_out)`.
pub(crate) fn propose_plain_decode(
    tree: &Tree,
    at: T,
    tune: &DecodeMoeTune<'_>,
) -> Option<Vec<Draft>> {
    let (down, down_reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    let pre_min = prefill_min_rows(tree, down.count);
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 || down.rows >= pre_min {
        return None;
    }
    let up_t = down_reads[0];
    if tree.root(up_t) {
        return None;
    }
    let (up, up_reads) = Coded::find_capped(tree, up_t, BLOCK)?;
    let (uk2, ubook) = parse_trellis(&up)?;
    if !up.turned
        || up.post != 5
        || up.repeat <= 1
        || !up.rows.is_multiple_of(up.repeat)
        || (up.rows, up.n, up.count, up.first, up_reads[2])
            != (down.rows, down.k, down.count, down.first, down_reads[2])
    {
        return None;
    }
    let total_rows = down.rows;
    let k_top = up.repeat;
    let rows = total_rows / k_top;
    if rows == 0 || rows > tune.max_rows() {
        return None;
    }
    if coded_compute(tree, at, down_reads.get(5).copied()) != Some(Compute::Bf16)
        || coded_compute(tree, up_t, None) != Some(Compute::Bf16)
    {
        return None;
    }

    let (x_in, x_bf16, signs_in) = match match_signs_in(tree, up_reads[0], up.k) {
        Some((src, src_bf16, vec, vec_bf16)) => (src, src_bf16, Some((vec, vec_bf16))),
        None => (up_reads[0], up.x_bf16, None),
    };
    let grouped = rows >= tune.group_min_rows();
    let max_slots = if grouped {
        max_tiles(total_rows, down.count, DEC_BM)
    } else {
        total_rows
    };
    let split_k = pick_plain_split_k(up.k, up.n, max_slots, tune.fc1_split_k());

    let mut fc1_flags = DEC_PLAIN_RELU2;
    if grouped {
        fc1_flags |= DEC_GROUPED;
    }
    if x_bf16 {
        fc1_flags |= DEC_X_BF16;
    }
    if let Some((_, sg_bf16)) = signs_in {
        fc1_flags |= DEC_HAS_SIGNS_IN;
        if sg_bf16 {
            fc1_flags |= DEC_SIGNS_IN_BF16;
        }
        if up.x_bf16 {
            fc1_flags |= DEC_X_ROUND_BF16;
        }
    }
    if down.x_bf16 {
        fc1_flags |= DEC_INNER_BF16;
    }

    let mut down_flags = DEC_NO_MIX;
    if grouped {
        down_flags |= DEC_GROUPED;
    }
    if down.post == 1 {
        down_flags |= DEC_HAS_SIGNS_OUT;
        if down.o_bf16 {
            down_flags |= DEC_SIGNS_OUT_BF16;
        }
    }
    if down.y_bf16 {
        down_flags |= DEC_DOWN_Y_BF16 | DEC_OUT_BF16;
    }

    let sk_ways = vec![split_k];
    let mut fc1_reads = vec![
        Read::Node(x_in),
        Read::Node(down_reads[2]),
        Read::Node(up_reads[1]),
        Read::Node(up_reads[3]),
        Read::Node(up_reads[4]),
        Read::Node(up_reads[1]),
        Read::Node(up_reads[3]),
        Read::Node(up_reads[4]),
        Read::Node(down_reads[3]),
    ];
    if let Some((sg_t, _)) = signs_in {
        fc1_reads.push(Read::Node(sg_t));
    }
    let mut down_step_reads = vec![
        Read::Draft(0),
        Read::Node(down_reads[2]),
        Read::Node(down_reads[1]),
        Read::Node(down_reads[4]),
        Read::Node(down_reads[4]),
    ];
    if down.post == 1 {
        down_step_reads.push(Read::Node(down_reads[5]));
    }
    Some(build_decode_drafts(DecodeDrafts {
        fc1: DecFc1 {
            rows,
            total_rows,
            hidden: up.k,
            ffn: up.n,
            count: down.count,
            repeat: up.repeat,
            first: down.first,
            max_slots,
            split_k,
            gk2: uk2,
            gbook: ubook,
            uk2,
            ubook,
            flags: fc1_flags,
            up_cap: 0.0,
            gate_cap: 0.0,
            gate_form: up.form,
            up_form: up.form,
        },
        fc1_reads,
        down: DecDown {
            rows,
            total_rows,
            out_dim: down.n,
            ffn: down.k,
            count: down.count,
            k_top,
            first: down.first,
            max_slots,
            dk2,
            dbook,
            dual_ob: rows >= tune.dual_ob_min_rows(),
            flags: down_flags,
            down_form: down.form,
        },
        down_reads: down_step_reads,
        ids_node: down_reads[2],
        grouped,
        out_len: total_rows * down.n,
        cast_bf16: false,
        sk_ways,
    }))
}
