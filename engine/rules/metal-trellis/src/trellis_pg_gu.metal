// Fused up + gate grouped split-K k3 decode bodies (`s10 = 5`).
template <uint BM, uint WS, bool PIPE4, bool BLOCK_MAJOR, bool S10_1BUF, bool BN64, uint EXT = 0u>
static inline void tm_pg_gusk_body(
    device const uchar *up_w, device const uchar *gate_w, device const uint *ids,
    device const half *xh, device float *partial, uint rows, uint n, uint k,
    uint count, uint ks, uint3 tg, uint tid, threadgroup half *ws, threadgroup float *os) {
    uint nblk = BN64 ? (n >> 6u) : (n >> 7u);
    uint half_x = nblk * ks, t = tg.y;
    if (tg.x >= 2u * half_x || t >= ids[0]) return;
    device const uint *meta = ids + 1u + 3u * t;
    uint b = meta[0], start = meta[1], nr = meta[2];
    if (b == count) return;
    uint proj = uint(tg.x >= half_x);
    uint lx = tg.x - proj * half_x;
    uint ob_raw = BLOCK_MAJOR ? (lx % nblk) : (lx / ks);
    uint p = BLOCK_MAJOR ? (lx / nblk) : (lx % ks);
    uint ob = BN64 ? (ob_raw >> 1u) : ob_raw;
    uint sg_off = BN64 ? ((ob_raw & 1u) << 2u) : 0u;
    uint max_tiles = min(rows, (rows / BM) + count + 1u);
    device const uint *row_ptr = ids + 1u + 3u * max_tiles + start;
    device const uchar *w_sel = proj ? gate_w : up_w;
    uint ek;
    device const uchar *mat = tm_picked_mat(w_sel, n, k, 6u, TM_BOOK_PMUL1X_F16, b, ek);
    device const half *xt = xh + (proj ? ulong(rows) * 2ull * ulong(k) : 0ull)
        + ulong(start) * 2ull * ulong(k);
    device float *out_sel = partial + (proj ? ulong(ks) * ulong(rows) * ulong(n) : 0ull);
    if constexpr (EXT == 1u) {
        tm_pg_ext_run<BM, 32u, WS, true, false, false>(
            xt, w_sel, mat, nullptr, nullptr, out_sel, n, k, 0u, 0.0f, 0u, b, ob, nr,
            tid, ws, os, row_ptr, rows, ks, p, nullptr, 0u, 0u, sg_off);
    } else if constexpr (EXT == 2u) {
        tm_pg_ext_run<BM, 32u, WS, true, false, true>(
            xt, w_sel, mat, nullptr, nullptr, out_sel, n, k, 0u, 0.0f, 0u, b, ob, nr,
            tid, ws, os, row_ptr, rows, ks, p, nullptr, 0u, 0u, sg_off);
    } else if constexpr (EXT == 3u) {
        tm_pg_ext_run<BM, 16u, 24u, true, false, false>(
            xt, w_sel, mat, nullptr, nullptr, out_sel, n, k, 0u, 0.0f, 0u, b, ob, nr,
            tid, ws, os, row_ptr, rows, ks, p, nullptr, 0u, 0u);
    } else {
        tm_pgtx_sg_run<BM, WS, S10_1BUF, PIPE4, true, false>(
            xt, w_sel, mat, nullptr, nullptr, out_sel, n, k, 0u, 0.0f, 0u, b, ob, nr,
            tid, ws, os, row_ptr, rows, ks, p, nullptr, 0u, 0u, sg_off);
    }
}

#define TM_PG_GUSK_ARGS                                                                          \
    device const uchar *up_w [[buffer(0)]], device const uchar *gate_w [[buffer(1)]],            \
    device const uint *ids [[buffer(2)]], device const half *xh [[buffer(3)]],                   \
    device float *partial [[buffer(4)]], constant uint &rows [[buffer(5)]],                      \
    constant uint &n [[buffer(6)]], constant uint &k [[buffer(7)]],                              \
    constant uint &count [[buffer(8)]], constant uint &ks [[buffer(9)]],                         \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define TM_PG_GUSK_KERNEL(NAME, BM_VAL, WS_VAL, PIPE4, BMAJ)                                     \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        threadgroup union { half ws[2u * 128u * WS_VAL]; float os[BM_VAL * 128u]; } scratch;     \
        tm_pg_gusk_body<BM_VAL, WS_VAL, PIPE4, BMAJ, false, false>(                              \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid,                      \
            scratch.ws, scratch.os);                                                             \
    }

#define TM_PG_GUSK_S10_KERNEL(NAME, BM_VAL)                                                      \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        threadgroup union { half ws[128u * 40u]; float os[16u * 128u]; } scratch;                \
        tm_pg_gusk_body<BM_VAL, 40u, true, true, true, false>(                                   \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid,                      \
            scratch.ws, scratch.os);                                                             \
    }

#define TM_PG_GUSK_BN64_KERNEL(NAME, BM_VAL)                                                     \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        threadgroup union { half ws[2u * 64u * 40u]; float os[BM_VAL * 64u]; } scratch;          \
        tm_pg_gusk_body<BM_VAL, 40u, true, true, false, true>(                                   \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid,                      \
            scratch.ws, scratch.os);                                                             \
    }

#define TM_PG_GUSK_PF4(NAME, BM_VAL, WS_VAL, EXT_V)                                              \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        threadgroup union {                                                                      \
            half ws[2u * 128u * WS_VAL];                                                         \
            float os[((BM_VAL > 32u) ? 32u : BM_VAL) * 128u];                                    \
        } scratch;                                                                               \
        tm_pg_gusk_body<BM_VAL, WS_VAL, true, true, false, false, EXT_V>(                        \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid,                      \
            scratch.ws, scratch.os);                                                             \
    }

#define TM_PG_GUSK_BN64P(NAME, BM_VAL)                                                           \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        threadgroup union { half ws[2u * 64u * 40u]; float os[16u * 64u]; } scratch;             \
        tm_pg_gusk_body<BM_VAL, 40u, true, true, false, true, 1u>(                               \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid,                      \
            scratch.ws, scratch.os);                                                             \
    }

#define TM_PG_GUSK_KC16(NAME, BM_VAL)                                                            \
    kernel void NAME(TM_PG_GUSK_ARGS) {                                                          \
        threadgroup union { half ws[2u * 128u * 24u]; float os[16u * 128u]; } scratch;           \
        tm_pg_gusk_body<BM_VAL, 24u, true, true, false, false, 3u>(                              \
            up_w, gate_w, ids, xh, partial, rows, n, k, count, ks, tg, tid,                      \
            scratch.ws, scratch.os);                                                             \
    }

// Fused gate+up k3 kernels for BM=32, BM=16, and BM=64.
TM_PG_GUSK_KERNEL(tm_pg32gusk_k3_t, 32u, 40u, false, false)
TM_PG_GUSK_KERNEL(tm_pg32gusk_s16_k3_t, 32u, 32u, true, true)
TM_PG_GUSK_S10_KERNEL(tm_pg32gusk_s10_k3_t, 32u)
TM_PG_GUSK_BN64_KERNEL(tm_pg32gusk_bn64_k3_t, 32u)
TM_PG_GUSK_KERNEL(tm_pg32gusk_w40_k3_t, 32u, 40u, true, true)
TM_PG_GUSK_PF4(tm_pg32gusk_s16p_k3_t, 32u, 32u, 1u)
TM_PG_GUSK_PF4(tm_pg32gusk_w40p_k3_t, 32u, 40u, 1u)
TM_PG_GUSK_PF4(tm_pg32gusk_s16p4_k3_t, 32u, 32u, 2u)
TM_PG_GUSK_PF4(tm_pg32gusk_w40p4_k3_t, 32u, 40u, 2u)
TM_PG_GUSK_BN64P(tm_pg32gusk_bn64p_k3_t, 32u)
TM_PG_GUSK_KC16(tm_pg32gusk_kc16_k3_t, 32u)

TM_PG_GUSK_KERNEL(tm_pg16gusk_k3_t, 16u, 40u, false, false)
TM_PG_GUSK_KERNEL(tm_pg16gusk_s16_k3_t, 16u, 32u, true, true)
TM_PG_GUSK_S10_KERNEL(tm_pg16gusk_s10_k3_t, 16u)
TM_PG_GUSK_BN64_KERNEL(tm_pg16gusk_bn64_k3_t, 16u)
TM_PG_GUSK_KERNEL(tm_pg16gusk_w40_k3_t, 16u, 40u, true, true)
TM_PG_GUSK_PF4(tm_pg16gusk_s16p_k3_t, 16u, 32u, 1u)
TM_PG_GUSK_PF4(tm_pg16gusk_w40p_k3_t, 16u, 40u, 1u)
TM_PG_GUSK_BN64P(tm_pg16gusk_bn64p_k3_t, 16u)
TM_PG_GUSK_KC16(tm_pg16gusk_kc16_k3_t, 16u)

TM_PG_GUSK_PF4(tm_pg64gusk_s16p_k3_t, 64u, 32u, 1u)
TM_PG_GUSK_PF4(tm_pg64gusk_w40p_k3_t, 64u, 40u, 1u)
TM_PG_GUSK_BN64P(tm_pg64gusk_bn64p_k3_t, 64u)
