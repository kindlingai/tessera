//! Entry names and layouts for grouped Metal 4.

use crate::trellis_tensor::{
    DB32_SMEM, DENSE_FAST_SMEM, KC16_SMEM, PG8_S10_SMEM, PG16_S10_SMEM, PG16_TX_SMEM, PG32_DB_SMEM,
    PG32_S10_SMEM, PG32_TX_SMEM,
};
use tessera_linear::io::{BLOCK, THREADS};

/// Normalized `pg_tx_s10` mode for tile height `bm` and width `bits`.
pub(crate) fn pg_tx_mode(bm: usize, bits: u32, s10: u8) -> u8 {
    match (bm, bits, s10) {
        (32, 6, 4..=5) => s10,
        (16 | 64, 6, 5) => 5,
        (_, _, 4..) => 1,
        (8, ..) => s10.clamp(1, 3),
        _ => s10.min(1),
    }
}

/// Whether `nr == 4` scalar swiz applies for `(bm, s10, ws32)`.
pub(crate) fn pg_swiz4_on(bm: usize, s10: u8, ws32: u8, on: bool) -> bool {
    on && bm == 32 && s10 == 5 && matches!(ws32, 5 | 6)
}

/// Threadgroup width for `s10 = 5` grouped k3 decode.
pub(crate) fn pg_sg_threads(bm: usize, split: bool, ws32: u8) -> usize {
    if (split && matches!(ws32, 3 | 7)) || (!split && ws32 == 7 && bm <= 32) {
        128
    } else {
        THREADS
    }
}

/// Output columns per threadgroup for `s10 = 5` grouped k3 decode.
pub(crate) fn pg_sg_nblk(split: bool, ws32: u8) -> usize {
    if split && matches!(ws32, 3 | 7) {
        64
    } else {
        BLOCK
    }
}

fn pg_ws_row(ws32: u8, swiz4: bool) -> usize {
    match (ws32, swiz4) {
        (5, true) => 9,
        (6, true) => 10,
        (w, _) if w <= 8 => w as usize,
        _ => 4,
    }
}

/// Kernel name base for `s10 = 5` `ws32` variants.
pub(crate) fn pg_ws_name(ws32: u8, swiz4: bool, kind: u8) -> &'static str {
    #[rustfmt::skip]
    const TABLE: [[&str; 4]; 11] = [
        ["picked_metal_gusk_t", "picked_metal_pgtx_sk_t", "picked_metal_pgtx_t", "picked_metal_pgtx_rot_t"],
        ["picked_metal_gusk_s16_t", "picked_metal_pgtx_sk_s16_t", "picked_metal_pgtx_s16_t", "picked_metal_pgtx_rot_s16_t"],
        ["picked_metal_gusk_s10_t", "picked_metal_pgtx_sk_s10_t", "picked_metal_pgtx_s10_t", "picked_metal_pgtx_rot_s10_t"],
        ["picked_metal_gusk_bn64_t", "picked_metal_pgtx_sk_bn64_t", "picked_metal_pgtx_s10_t", "picked_metal_pgtx_rot_s10_t"],
        ["picked_metal_gusk_w40_t", "picked_metal_pgtx_sk_w40_t", "picked_metal_pgtx_w40_t", "picked_metal_pgtx_rot_w40_t"],
        ["picked_metal_gusk_s16p_t", "picked_metal_pgtx_sk_s16p_t", "picked_metal_pgtx_s16p_t", "picked_metal_pgtx_rot_s16p_t"],
        ["picked_metal_gusk_w40p_t", "picked_metal_pgtx_sk_w40p_t", "picked_metal_pgtx_w40p_t", "picked_metal_pgtx_rot_w40p_t"],
        ["picked_metal_gusk_bn64p_t", "picked_metal_pgtx_sk_bn64p_t", "picked_metal_pgtx_sg4w40_t", "picked_metal_pgtx_rot_sg4w40_t"],
        ["picked_metal_gusk_kc16_t", "picked_metal_pgtx_sk_kc16_t", "picked_metal_pgtx_kc16_t", "picked_metal_pgtx_rot_kc16_t"],
        ["picked_metal_gusk_s16p4_t", "picked_metal_pgtx_sk_s16p4_t", "picked_metal_pgtx_s16p4_t", "picked_metal_pgtx_rot_s16p4_t"],
        ["picked_metal_gusk_w40p4_t", "picked_metal_pgtx_sk_w40p4_t", "picked_metal_pgtx_w40p4_t", "picked_metal_pgtx_rot_w40p4_t"],
    ];
    TABLE[pg_ws_row(ws32, swiz4)][kind as usize]
}

/// Group memory for a normalized `pg_tx_mode`.
pub(crate) fn pg_tx_smem(bm: usize, s10: u8, ws32: u8, split: bool) -> usize {
    match (bm, s10) {
        (8, _) => PG8_S10_SMEM,
        (16, 0) => PG16_TX_SMEM,
        (32, 0) => PG32_TX_SMEM,
        (64, 5) => match ws32 {
            1 | 2 | 5 | 8 => DB32_SMEM,
            3 | 7 if split => DENSE_FAST_SMEM,
            3 | 7 => DB32_SMEM,
            _ => PG32_DB_SMEM,
        },
        (16 | 32, 5) => match ws32 {
            1 | 5 => DB32_SMEM,
            2 | 3 | 7 => DENSE_FAST_SMEM,
            8 => KC16_SMEM,
            _ => PG32_DB_SMEM,
        },
        (32, 4) => PG32_DB_SMEM,
        (16, _) => PG16_S10_SMEM,
        _ => PG32_S10_SMEM,
    }
}

// Per-variant `s10 = 5` entries: `[gusk, sksg, txsg, txrot]`.
#[rustfmt::skip]
const PG16_K3: [[&str; 4]; 9] = [
    ["tm_pg16gusk_k3_t", "tm_pg16sksg_k3_t", "tm_pg16txsg_k3_t", "tm_pg16txrot_k3_t"],
    ["tm_pg16gusk_s16_k3_t", "tm_pg16sksg_s16_k3_t", "tm_pg16txsg_s16_k3_t", "tm_pg16txrot_s16_k3_t"],
    ["tm_pg16gusk_s10_k3_t", "tm_pg16sksg_s10_k3_t", "tm_pg16txsg_s10_k3_t", "tm_pg16txrot_s10_k3_t"],
    ["tm_pg16gusk_bn64_k3_t", "tm_pg16sksg_bn64_k3_t", "tm_pg16txsg_s10_k3_t", "tm_pg16txrot_s10_k3_t"],
    ["tm_pg16gusk_w40_k3_t", "tm_pg16sksg_w40_k3_t", "tm_pg16txsg_w40_k3_t", "tm_pg16txrot_w40_k3_t"],
    ["tm_pg16gusk_s16p_k3_t", "tm_pg16sksg_s16p_k3_t", "tm_pg16txsg_s16p_k3_t", "tm_pg16txrot_s16p_k3_t"],
    ["tm_pg16gusk_w40p_k3_t", "tm_pg16sksg_w40p_k3_t", "tm_pg16txsg_w40p_k3_t", "tm_pg16txrot_w40p_k3_t"],
    ["tm_pg16gusk_bn64p_k3_t", "tm_pg16sksg_bn64p_k3_t", "tm_pg16txsg_sg4w40_k3_t", "tm_pg16txrot_sg4w40_k3_t"],
    ["tm_pg16gusk_kc16_k3_t", "tm_pg16sksg_kc16_k3_t", "tm_pg16txsg_kc16_k3_t", "tm_pg16txrot_kc16_k3_t"],
];

#[rustfmt::skip]
const PG32_K3: [[&str; 4]; 11] = [
    ["tm_pg32gusk_k3_t", "tm_pg32sksg_k3_t", "tm_pg32txsg_k3_t", "tm_pg32txrot_k3_t"],
    ["tm_pg32gusk_s16_k3_t", "tm_pg32sksg_s16_k3_t", "tm_pg32txsg_s16_k3_t", "tm_pg32txrot_s16_k3_t"],
    ["tm_pg32gusk_s10_k3_t", "tm_pg32sksg_s10_k3_t", "tm_pg32txsg_s10_k3_t", "tm_pg32txrot_s10_k3_t"],
    ["tm_pg32gusk_bn64_k3_t", "tm_pg32sksg_bn64_k3_t", "tm_pg32txsg_s10_k3_t", "tm_pg32txrot_s10_k3_t"],
    ["tm_pg32gusk_w40_k3_t", "tm_pg32sksg_w40_k3_t", "tm_pg32txsg_w40_k3_t", "tm_pg32txrot_w40_k3_t"],
    ["tm_pg32gusk_s16p_k3_t", "tm_pg32sksg_s16p_k3_t", "tm_pg32txsg_s16p_k3_t", "tm_pg32txrot_s16p_k3_t"],
    ["tm_pg32gusk_w40p_k3_t", "tm_pg32sksg_w40p_k3_t", "tm_pg32txsg_w40p_k3_t", "tm_pg32txrot_w40p_k3_t"],
    ["tm_pg32gusk_bn64p_k3_t", "tm_pg32sksg_bn64p_k3_t", "tm_pg32txsg_sg4w40_k3_t", "tm_pg32txrot_sg4w40_k3_t"],
    ["tm_pg32gusk_kc16_k3_t", "tm_pg32sksg_kc16_k3_t", "tm_pg32txsg_kc16_k3_t", "tm_pg32txrot_kc16_k3_t"],
    ["tm_pg32gusk_s16p4_k3_t", "tm_pg32sksg_s16p4_k3_t", "tm_pg32txsg_s16p4_k3_t", "tm_pg32txrot_s16p4_k3_t"],
    ["tm_pg32gusk_w40p4_k3_t", "tm_pg32sksg_w40p4_k3_t", "tm_pg32txsg_w40p4_k3_t", "tm_pg32txrot_w40p4_k3_t"],
];

fn pg_s10_k3(bm: usize, ws32: u8, swiz4: bool, kind: usize) -> &'static str {
    match bm {
        16 => PG16_K3[pg_ws_row(ws32, false)][kind],
        64 => {
            #[rustfmt::skip]
            const PG64: [[&str; 4]; 3] = [
                ["tm_pg64gusk_s16p_k3_t", "tm_pg64sksg_s16p_k3_t", "tm_pg64txsg_s16p_k3_t", "tm_pg64txrot_s16p_k3_t"],
                ["tm_pg64gusk_bn64p_k3_t", "tm_pg64sksg_bn64p_k3_t", "tm_pg64txsg_s16p_k3_t", "tm_pg64txrot_s16p_k3_t"],
                ["tm_pg64gusk_w40p_k3_t", "tm_pg64sksg_w40p_k3_t", "tm_pg64txsg_w40p_k3_t", "tm_pg64txrot_w40p_k3_t"],
            ];
            let r = match ws32 {
                1 | 2 | 5 | 8 => 0,
                3 | 7 => 1,
                _ => 2,
            };
            PG64[r][kind]
        }
        _ => PG32_K3[pg_ws_row(ws32, swiz4)][kind],
    }
}

/// Entry name for fused gate+up grouped split-K `s10 = 5` decode.
pub(crate) fn pg_gusk_entry(bm: usize, ws32: u8, swiz4: bool) -> &'static str {
    pg_s10_k3(bm, ws32, swiz4, 0)
}

/// Entry name for rotated-output `s10 = 5` decode (`gate` -> `down_xh`).
pub(crate) fn pg_rot_entry(bm: usize, ws32: u8, swiz4: bool) -> &'static str {
    pg_s10_k3(bm, ws32, swiz4, 3)
}

/// Entry name for hybrid grouped tensor-op decode.
pub(crate) fn pg_tx_entry(
    bm: usize,
    bits: u32,
    split: bool,
    s10: u8,
    ws32: u8,
    swiz4: bool,
) -> &'static str {
    match (bm, bits, split, pg_tx_mode(bm, bits, s10)) {
        (16, 6, false, 0) => "tm_pg16tx_k3_t",
        (32, 6, false, 0) => "tm_pg32tx_k3_t",
        (16, 6, true, 0) => "tm_pg16sk_k3_t",
        (32, 6, true, 0) => "tm_pg32sk_k3_t",
        (16, 8, false, 0) => "tm_pg16tx_k4_t",
        (32, 8, false, 0) => "tm_pg32tx_k4_t",
        (16, 8, true, 0) => "tm_pg16sk_k4_t",
        (32, 8, true, 0) => "tm_pg32sk_k4_t",
        (8, 6, false, 1) => "tm_pg8tx10_k3_t",
        (16, 6, false, 1) => "tm_pg16tx10_k3_t",
        (32, 6, false, 1) => "tm_pg32tx10_k3_t",
        (8, 6, true, 1) => "tm_pg8sk10_k3_t",
        (16, 6, true, 1) => "tm_pg16sk10_k3_t",
        (32, 6, true, 1) => "tm_pg32sk10_k3_t",
        (8, 8, false, 1) => "tm_pg8tx10_k4_t",
        (16, 8, false, 1) => "tm_pg16tx10_k4_t",
        (32, 8, false, 1) => "tm_pg32tx10_k4_t",
        (8, 8, true, 1) => "tm_pg8sk10_k4_t",
        (16, 8, true, 1) => "tm_pg16sk10_k4_t",
        (32, 8, true, 1) => "tm_pg32sk10_k4_t",
        (8, 6, false, 2) => "tm_pg8tx10_m2_k3_t",
        (8, 6, true, 2) => "tm_pg8sk10_m2_k3_t",
        (8, 8, false, 2 | 3) => "tm_pg8tx10_m2_k4_t",
        (8, 8, true, 2 | 3) => "tm_pg8sk10_m2_k4_t",
        (8, 6, false, 3) => "tm_pg8tx10_m2p4_k3_t",
        (8, 6, true, 3) => "tm_pg8sk10_m2p4_k3_t",
        (32, 6, false, 4) => "tm_pg32tx_db_k3_t",
        (32, 6, true, 4) => "tm_pg32sk_db_k3_t",
        (16 | 32 | 64, 6, sp, 5) => pg_s10_k3(bm, ws32, swiz4, if sp { 1 } else { 2 }),
        _ => panic!("unsupported pg_tx bm={bm} bits={bits} split={split} s10={s10}"),
    }
}
