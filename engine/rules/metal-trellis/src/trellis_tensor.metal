// tessera:metal4
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// Tensor-op picked trellis prefill: 64 rows, 128 outputs.
constant constexpr uint TM_TX_ROWS = 64u;
constant constexpr uint TM_TX_KC = 64u;
constant constexpr uint TM_TX_WS = TM_TX_KC + 8u;
constant constexpr uint TM_TX_OUT_ROWS = 32u;

using TmTxDev = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TmTxGroup = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

template <bool STATIC, uint KC, uint BM> struct TmTxA { using Type = TmTxDev; };
template <uint KC, uint BM> struct TmTxA<true, KC, BM> {
    using Type = tensor<device half, extents<int32_t, int32_t(KC), int32_t(BM)>, tensor_inline>;
};
template <bool STATIC, uint KC> struct TmTxB { using Type = TmTxGroup; };
template <uint KC> struct TmTxB<true, KC> {
    using Type = tensor<threadgroup half, extents<int32_t, int32_t(KC), 128>, tensor_inline>;
};

// Fetches one KC=32 k3 chunk from pre-offset pointers.
static inline void tm_tx_k3_fetch(
    device const uint *p0, device const uint *p1, uint off, thread uint *ra, thread uint *rb) {
    ra[0] = p0[off];
    rb[0] = p1[off];
    ra[1] = p0[off + 192u];
    rb[1] = p1[off + 192u];
}

// Stores two decoded quads into stride-WS scratch.
template <typename E, uint WS = TM_TX_WS>
static inline void tm_tx_put(threadgroup E *d, vec<E, 4> wa, vec<E, 4> wb) {
    *(threadgroup vec<E, 2> *)(d) = wa.xy;
    *(threadgroup vec<E, 2> *)(d + 8u) = wa.zw;
    *(threadgroup vec<E, 2> *)(d + 8u * WS) = wb.xy;
    *(threadgroup vec<E, 2> *)(d + 8u * WS + 8u) = wb.zw;
}

template <uint WS, typename E>
static inline void tm_tx_put_s(threadgroup E *d, vec<E, 4> wa, vec<E, 4> wb) {
    tm_tx_put<E, WS>(d, wa, wb);
}

// Fetches one KC-column chunk of packed tiles into registers.
template <uint K2, uint BOOK, uint KC = TM_TX_KC, bool SHUF = false>
static inline void tm_tx_fetch_chunk(
    device const uint *tiles, uint c, uint cg, uint lane, TmWordMap wm,
    thread uint *ra, thread uint *rb, thread uint *rc) {
    constexpr uint tw = tm_tile_words<K2, BOOK>();
    constexpr uint steps = KC / 16u;
    if constexpr (SHUF && K2 == 6u) {
        #pragma unroll
        for (uint s = 0u; s < steps; s++) {
            uint at = ((c * steps + s) * 8u + cg) * tw;
            ra[s] = (lane < tw) ? tiles[at + lane] : 0u;
        }
    } else {
        #pragma unroll
        for (uint s = 0u; s < steps; s++) {
            uint at = ((c * steps + s) * 8u + cg) * tw;
            tm_fetch_tile<K2>(tiles, at, lane, wm, ra[s], rb[s], rc[K2 > 8u ? s : 0u]);
        }
    }
}

// Decodes fetched tile registers into shared weights with stride WS.
template <uint K2, uint BOOK, typename E, uint KC = TM_TX_KC, uint WS = TM_TX_WS, bool SHUF = false>
static inline void tm_tx_decode_chunk(
    thread const uint *ra, thread const uint *rb, thread const uint *rc,
    TmWordMap wm, uint sh, uint rsh, uint rsh3, threadgroup E *ws, uint wrt0,
    threadgroup const ushort *lut = nullptr) {
    constexpr uint steps = KC / 16u;
    #pragma unroll
    for (uint s = 0u; s < steps; s++) {
        vec<E, 4> wa, wb;
        if constexpr (SHUF && K2 == 6u) {
            tm_decode_tile<6u, BOOK>(ra[s], wm, wa, wb, lut);
        } else {
            tm_decode_fetched<K2, BOOK>(
                ra[s], rb[s], rc[K2 > 8u ? s : 0u], wm, sh, rsh, rsh3, wa, wb, lut);
        }
        tm_tx_put<E, WS>(ws + s * 16u + wrt0, wa, wb);
    }
}

// Decodes one KC-column chunk into shared weights.
template <uint K2, uint BOOK, typename E, uint KC = TM_TX_KC, uint WS = TM_TX_WS, bool SHUF = false>
static inline void tm_tx_decode(
    device const uint *tiles, uint c, uint cg, uint lane, threadgroup E *ws, uint wrt0,
    TmWordMap wm, uint sh, uint rsh, uint rsh3, threadgroup const ushort *lut = nullptr) {
    constexpr uint steps = KC / 16u;
    uint ra[steps], rb[SHUF && K2 == 6u ? 1u : steps];
    uint rc[K2 > 8u ? steps : 1u];
    tm_tx_fetch_chunk<K2, BOOK, KC, SHUF>(tiles, c, cg, lane, wm, ra, rb, rc);
    tm_tx_decode_chunk<K2, BOOK, E, KC, WS, SHUF>(ra, rb, rc, wm, sh, rsh, rsh3, ws, wrt0, lut);
}

// Decodes one chunk of `KC` columns into stride-`WS` shared weights.
template <uint K2, uint BOOK, uint KC, uint WS, typename E>
static inline void tm_tx_decode_ex(
    device const uint *tiles, uint c, uint cg, uint lane, threadgroup E *ws, uint wrt0,
    TmWordMap wm, uint sh, uint rsh, uint rsh3, threadgroup const ushort *lut = nullptr) {
    tm_tx_decode<K2, BOOK, E, KC, WS, false>(tiles, c, cg, lane, ws, wrt0, wm, sh, rsh, rsh3, lut);
}

// Scatters one `OUT_ROWS` slice of `vals` into `os`.
template <uint OUT_ROWS, typename A, typename V>
static inline void tm_tx_slice(thread A &acc, thread V &vals, uint r_off, threadgroup float *os) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto at = acc.get_multidimensional_index(i);
            uint col = uint(at[0]), row = uint(at[1]);
            if (row >= r_off && row < r_off + OUT_ROWS) {
                os[(row - r_off) * 128u + col] = vals[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Emits one slice of staged output rows.
template <bool PICKED, uint NSG = 8u>
static inline void tm_tx_emit(
    threadgroup const float *os, float scale, float4 sv_sc, bool turn_out,
    device const float *extra, device float *out, uint n, uint post, float cap,
    uint ob, uint r0, uint r_off, uint r_end, uint simd, uint lane, uint base,
    threadgroup const uint *row_ids, device const uint *row_ids_dev,
    uint m, uint ks, uint p) {
    for (uint r = simd; r < r_end; r += NSG) {
        uint rr_idx = PICKED ? (row_ids ? row_ids[r_off + r] : row_ids_dev[r_off + r])
                             : (r0 + r_off + r);
        ulong off = (!PICKED && ks > 1u)
            ? ((ulong(ob) * ks + p) * m + ulong(rr_idx)) * 128ull + (lane << 2u)
            : ulong(rr_idx) * n + base;
        float4 y = tm_get4(os + r * 128u + (lane << 2u)) * scale;
        if (turn_out) y = tm_turn_out(y, sv_sc, lane);
        if constexpr (PICKED) y = tm_pick_post_cap(y, post, cap, extra, base, off);
        *(device float4 *)(out + off) = y;
    }
}

// Writes `vals` in `OUT_ROWS`-row slices with per-SG row/col offsets.
template <bool PICKED, uint OUT_ROWS, uint NSG, typename A, typename V>
static inline void tm_tx_store_ex(
    thread A &acc, thread V &vals, float scale, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, uint row_off, uint col_off, threadgroup float *os,
    threadgroup const uint *row_ids, uint m = 0u, uint ks = 1u, uint p = 0u) {
    uint simd = tid >> 5u, lane = tid & 31u;
    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = PICKED || ((turned & 2u) != 0u);
    uint sv_mode = PICKED ? ((turned >> 3u) & 3u) : 0u;
    float4 sv_sc = (PICKED || ((turned & 4u) != 0u))
        ? tm_load_scale4(sv, sv_off + base, sv_mode)
        : float4(1.0f);
    for (uint r_off = 0u; r_off < nr; r_off += OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = col_off + uint(at[0]), row = row_off + uint(at[1]);
                if (row >= r_off && row < r_off + OUT_ROWS) {
                    os[(row - r_off) * 128u + col] = vals[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(OUT_ROWS, nr - r_off);
        tm_tx_emit<PICKED, NSG>(
            os, scale, sv_sc, turn_out, extra, out, n, post, cap, ob, r0, r_off, r_end,
            simd, lane, base, row_ids, nullptr, m, ks, p);
    }
}

// Writes `vals` in `OUT_ROWS` slices across 8 simdgroups.
template <bool PICKED, uint OUT_ROWS, typename A, typename V>
static inline void tm_tx_store_ex(
    thread A &acc, thread V &vals, float scale, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, uint col_off, threadgroup float *os,
    threadgroup const uint *row_ids, uint m = 0u, uint ks = 1u, uint p = 0u) {
    tm_tx_store_ex<PICKED, OUT_ROWS, 8u>(
        acc, vals, scale, sv, sv_off, extra, out, n, post, cap, turned,
        ob, r0, nr, tid, 0u, col_off, os, row_ids, m, ks, p);
}

// Writes `vals` in OUT_ROWS-row slices, scaled and rotated.
template <bool PICKED, uint OUT_ROWS = TM_TX_OUT_ROWS, bool DIRECT = false,
    uint STORE_ROWS = OUT_ROWS, typename A, typename V>
static inline void tm_tx_store(
    thread A &acc, thread V &vals, float scale, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, threadgroup float *os, threadgroup const uint *row_ids,
    uint m = 0u, uint ks = 1u, uint p = 0u, device const uint *row_ids_dev = nullptr) {
    uint simd = tid >> 5u, lane = tid & 31u;
    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = PICKED || ((turned & 2u) != 0u);
    uint sv_mode = PICKED ? ((turned >> 3u) & 3u) : 0u;
    float4 sv_sc = (PICKED || ((turned & 4u) != 0u))
        ? tm_load_scale4(sv, sv_off + base, sv_mode)
        : float4(1.0f);
    if constexpr (DIRECT && STORE_ROWS <= OUT_ROWS) {
        using TgF = tensor<threadgroup float, extents<int32_t, 128, int32_t(STORE_ROWS)>,
                           tensor_inline>;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TgF to(os, extents<int32_t, 128, int32_t(STORE_ROWS)>(), array<int32_t, 2>({1, 128}));
        acc.store(to);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tm_tx_emit<PICKED>(os, scale, sv_sc, turn_out, extra, out, n, post, cap, ob, r0, 0u, nr,
                           simd, lane, base, row_ids, row_ids_dev, m, ks, p);
        return;
    }
    for (uint r_off = 0u; r_off < nr; r_off += OUT_ROWS) {
        tm_tx_slice<OUT_ROWS>(acc, vals, r_off, os);
        uint r_end = min(OUT_ROWS, nr - r_off);
        tm_tx_emit<PICKED>(os, scale, sv_sc, turn_out, extra, out, n, post, cap, ob, r0, r_off,
                           r_end, simd, lane, base, row_ids, row_ids_dev, m, ks, p);
    }
}

// Fetches chunk `g` of `walk` into registers.
template <uint K2, uint BOOK, uint KC = TM_TX_KC, bool SHUF = false>
static inline void tm_tx_fetch_at(
    TmWalk walk, uint g, uint cg, uint lane, TmWordMap wm,
    thread uint *ra, thread uint *rb, thread uint *rc) {
    constexpr uint cpb = 128u / KC;
    uint b = g / cpb, c = g % cpb;
    tm_tx_fetch_chunk<K2, BOOK, KC, SHUF>(
        (device const uint *)(walk.at + ulong(b) * walk.stride), c, cg, lane, wm, ra, rb, rc);
}

// Builds input tensor view for chunk `g`.
template <uint BM, uint KC>
static inline TmTxDev tm_tx_ta(device const half *xt, uint first, uint g, uint k) {
    constexpr uint cpb = 128u / KC;
    uint b = g / cpb, c = g % cpb;
    return TmTxDev(
        (device half *)(xt + ((first + b) << 7u) + c * KC),
        dextents<int32_t, 2>(KC, BM), array<int32_t, 2>({1, int(k)}));
}

// Runs one half-stage of the double-buffered tensor-op loop.
template <
    uint K2, uint BOOK, uint BM, uint KC, uint WS, bool SHUF,
    typename Op, typename Acc>
static inline void tm_tx_db_stage(
    device const half *xt, TmWalk walk, uint g, uint k,
    bool do_decode, bool do_fetch, uint fetch_g,
    uint simd, uint lane, TmWordMap wm, uint sh, uint rsh, uint rsh3,
    thread uint *ra, thread uint *rb, thread uint *rc,
    threadgroup half *dst_ws, uint wrt0, threadgroup const ushort *lut,
    thread Op &op, thread TmTxGroup &tb, thread Acc &acc) {
    if (do_decode) {
        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, SHUF>(
            ra, rb, rc, wm, sh, rsh, rsh3, dst_ws, wrt0, lut);
    }
    if (do_fetch) {
        tm_tx_fetch_at<K2, BOOK, KC, SHUF>(walk, fetch_g, simd, lane, wm, ra, rb, rc);
    }
    auto ta = tm_tx_ta<BM, KC>(xt, walk.first, g, k);
    op.run(ta, tb, acc);
}

// Multiplies one chunk into the H2 rows after BM.
template <uint BM, uint H2, uint KC, typename Tb, typename Op, typename Acc>
static inline void tm_tx_k3_rest(
    device const half *xp, uint k, thread Tb &tb, thread Op &op, thread Acc &acc) {
    typename TmTxA<true, KC, H2>::Type ta(
        (device half *)(xp + BM * k), extents<int32_t, int32_t(KC), int32_t(H2)>(),
        array<int32_t, 2>({1, int(k)}));
    op.run(ta, tb, acc);
}

#define TM_TX_K3_REST(OFF, TB)                                                                   \
    if constexpr (H2 > 0u) tm_tx_k3_rest<BM, H2, KC>(xp + OFF, k, TB, op2, acc2);

// Runs hoisted static-extent double-buffered loop for KC=32 k3.
template <
    uint K2, uint BOOK, uint BM, uint KC, uint WS, uint H2,
    typename Op, typename Acc, typename Op2, typename Acc2>
static inline void tm_tx_k3_loop(
    device const half *xt, TmWalk walk, uint k, uint simd, TmWordMap wm,
    uint sh, uint rsh, uint rsh3, threadgroup half *ws, uint wrt0,
    threadgroup const ushort *lut, thread Op &op, thread Acc &acc,
    thread Op2 &op2, thread Acc2 &acc2) {
    if (walk.blocks == 0u) return;
    constexpr uint buf_elems = 128u * WS;
    using TaS = typename TmTxA<true, KC, BM>::Type;
    using TbS = typename TmTxB<true, KC>::Type;
    auto tb_e = extents<int32_t, int32_t(KC), 128>();
    auto ta_e = extents<int32_t, int32_t(KC), int32_t(BM)>();
    TbS tb0(ws, tb_e, array<int32_t, 2>({1, int(WS)}));
    TbS tb1(ws + buf_elems, tb_e, array<int32_t, 2>({1, int(WS)}));
    uint ra[2], rb[2];
    ulong wstride = walk.stride >> 2u;
    device const uint *p0 = (device const uint *)walk.at + simd * 24u + uint(wm.i0);
    device const uint *p1 = (device const uint *)walk.at + simd * 24u + uint(wm.i1);
    device const half *xp = xt + (ulong(walk.first) << 7u);
    tm_tx_k3_fetch(p0, p1, 0u, ra, rb);
    tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra, rb, ra, wm, sh, rsh, rsh3, ws, wrt0, lut);
    tm_tx_k3_fetch(p0, p1, 384u, ra, rb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < walk.blocks; b++) {
        bool has_nxt = (b + 1u) < walk.blocks;
        TaS ta0((device half *)(xp), ta_e, array<int32_t, 2>({1, int(k)}));
        op.run(ta0, tb0, acc);
        TM_TX_K3_REST(0u, tb0)
        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(
            ra, rb, ra, wm, sh, rsh, rsh3, ws + buf_elems, wrt0, lut);
        tm_tx_k3_fetch(p0, p1, 768u, ra, rb);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TaS ta1((device half *)(xp + 32u), ta_e, array<int32_t, 2>({1, int(k)}));
        op.run(ta1, tb1, acc);
        TM_TX_K3_REST(32u, tb1)
        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(
            ra, rb, ra, wm, sh, rsh, rsh3, ws, wrt0, lut);
        tm_tx_k3_fetch(p0, p1, 1152u, ra, rb);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TaS ta2((device half *)(xp + 64u), ta_e, array<int32_t, 2>({1, int(k)}));
        op.run(ta2, tb0, acc);
        TM_TX_K3_REST(64u, tb0)
        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(
            ra, rb, ra, wm, sh, rsh, rsh3, ws + buf_elems, wrt0, lut);
        if (has_nxt) {
            p0 += wstride;
            p1 += wstride;
            tm_tx_k3_fetch(p0, p1, 0u, ra, rb);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TaS ta3((device half *)(xp + 96u), ta_e, array<int32_t, 2>({1, int(k)}));
        op.run(ta3, tb1, acc);
        TM_TX_K3_REST(96u, tb1)
        if (has_nxt) {
            tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(
                ra, rb, ra, wm, sh, rsh, rsh3, ws, wrt0, lut);
            tm_tx_k3_fetch(p0, p1, 384u, ra, rb);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        xp += 128u;
    }
}
#undef TM_TX_K3_REST

// Eight groups decode KC columns, then run matmul2d.
template <
    uint K2, uint BOOK, bool PICKED, uint BM = TM_TX_ROWS,
    uint KC = TM_TX_KC, uint WS = TM_TX_WS, uint OUT_ROWS = TM_TX_OUT_ROWS,
    bool PIPE = false, bool DB = false, bool SHUF = false, uint DB_SCHED = 0u>
static inline void tm_tx_body(
    device const half *xt, TmWalk walk, device const float *sv, ulong sv_off,
    device const float *extra, device float *out, uint n, uint k, uint post, float cap, uint turned,
    uint ob, uint r0, uint nr, uint tid, threadgroup half *ws, threadgroup float *os,
    threadgroup const uint *row_ids, threadgroup const ushort *lut = nullptr,
    uint m = 0u, uint ks = 1u, uint p = 0u, device const uint *row_ids_dev = nullptr) {
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (simd * 16u + cc) * WS + (rr << 1u);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    uint rsh = 32u - sh, rsh3 = 26u - sh;

    constexpr bool FAST_K3 = (DB && DB_SCHED >= 2u);
    // At schedule 3, 48 rows run as 32 plus 16.
    constexpr uint H2 = (DB_SCHED == 3u && BM == 48u) ? 16u : 0u, H1 = BM - H2;
    using TaType = typename TmTxA<FAST_K3, KC, H1>::Type;
    using TbType = typename TmTxB<FAST_K3, KC>::Type;
    constexpr auto desc = matmul2d_descriptor(
        H1, 128, KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<TaType, TbType, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    constexpr uint chunks_per_blk = 128u / KC;
    constexpr uint steps = KC / 16u;
    if constexpr (H2 > 0u) {
        constexpr auto desc2 = matmul2d_descriptor(
            H2, 128, KC, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc2, execution_simdgroups<8>> op2;
        using TcType = typename TmTxA<FAST_K3, KC, H2>::Type;
        auto acc2 = op2.template get_destination_cooperative_tensor<TcType, TbType, float>();
        #pragma unroll
        for (uint16_t i = 0; i < acc2.get_capacity(); ++i) {
            if (acc2.is_valid_element(i)) acc2[i] = 0.0f;
        }
        tm_tx_k3_loop<K2, BOOK, H1, KC, WS, H2>(
            xt, walk, k, simd, wm, sh, rsh, rsh3, ws, wrt0, lut, op, acc, op2, acc2);
        tm_tx_store<PICKED, OUT_ROWS, true, H2>(acc2, acc2, tm_book_scale<BOOK>(), sv, sv_off,
            extra, out, n, post, cap, turned, ob, r0 + H1, nr - H1, tid, os, nullptr, m, ks, p,
            row_ids_dev + H1);
    } else if constexpr (FAST_K3) {
        tm_tx_k3_loop<K2, BOOK, BM, KC, WS, 0u>(
            xt, walk, k, simd, wm, sh, rsh, rsh3, ws, wrt0, lut, op, acc, op, acc);
    } else if constexpr (DB && DB_SCHED == 1u) {
        constexpr uint buf_elems = 128u * WS;
        if (walk.blocks > 0u) {
            TmTxGroup tb0(ws, dextents<int32_t, 2>(KC, 128), array<int32_t, 2>({1, int(WS)}));
            TmTxGroup tb1(
                ws + buf_elems, dextents<int32_t, 2>(KC, 128), array<int32_t, 2>({1, int(WS)}));
            uint ra0[steps], rb0[SHUF && K2 == 6u ? 1u : steps], rc0[K2 > 8u ? steps : 1u];
            device const uchar *gb = walk.at;
            device const half *xp = xt + (ulong(walk.first) << 7u);
            device const uint *t0 = (device const uint *)gb;
            tm_tx_fetch_chunk<K2, BOOK, KC, SHUF>(t0, 0u, simd, lane, wm, ra0, rb0, rc0);
            tm_tx_decode_chunk<K2, BOOK, half, KC, WS, SHUF>(
                ra0, rb0, rc0, wm, sh, rsh, rsh3, ws, wrt0, lut);
            tm_tx_fetch_chunk<K2, BOOK, KC, SHUF>(t0, 1u, simd, lane, wm, ra0, rb0, rc0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = 0u; b < walk.blocks; b++) {
                device const uint *cur = (device const uint *)gb;
                device const uint *nxt = (device const uint *)(gb + walk.stride);
                bool has_nxt = (b + 1u) < walk.blocks;
                #pragma unroll
                for (uint c = 0u; c < chunks_per_blk; c += 2u) {
                    bool in_blk = (c + 2u) < chunks_per_blk;
                    bool do_next = in_blk || has_nxt;
                    device const uint *fsrc = in_blk ? cur : nxt;
                    uint f0 = in_blk ? (c + 2u) : 0u;
                    uint f1 = in_blk ? (c + 3u) : 1u;

                    TmTxDev ta0(
                        (device half *)(xp + c * KC),
                        dextents<int32_t, 2>(KC, int(BM)), array<int32_t, 2>({1, int(k)}));
                    op.run(ta0, tb0, acc);
                    tm_tx_decode_chunk<K2, BOOK, half, KC, WS, SHUF>(
                        ra0, rb0, rc0, wm, sh, rsh, rsh3, ws + buf_elems, wrt0, lut);
                    if (do_next) {
                        tm_tx_fetch_chunk<K2, BOOK, KC, SHUF>(fsrc, f0, simd, lane, wm, ra0, rb0, rc0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    TmTxDev ta1(
                        (device half *)(xp + (c + 1u) * KC),
                        dextents<int32_t, 2>(KC, int(BM)), array<int32_t, 2>({1, int(k)}));
                    op.run(ta1, tb1, acc);
                    if (do_next) {
                        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, SHUF>(
                            ra0, rb0, rc0, wm, sh, rsh, rsh3, ws, wrt0, lut);
                        tm_tx_fetch_chunk<K2, BOOK, KC, SHUF>(fsrc, f1, simd, lane, wm, ra0, rb0, rc0);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                gb += walk.stride;
                xp += 128u;
            }
        }
    } else if constexpr (DB) {
        constexpr uint buf_elems = 128u * WS;
        constexpr bool even_chunks = (chunks_per_blk & 1u) == 0u;
        uint total_chunks = walk.blocks * chunks_per_blk;
        if (total_chunks > 0u) {
            TmTxGroup tb0(ws, dextents<int32_t, 2>(KC, 128), array<int32_t, 2>({1, int(WS)}));
            TmTxGroup tb1(
                ws + buf_elems, dextents<int32_t, 2>(KC, 128), array<int32_t, 2>({1, int(WS)}));
            uint ra[steps], rb[SHUF && K2 == 6u ? 1u : steps];
            uint rc[K2 > 8u ? steps : 1u];
            // Overlap decode(g+1) and fetch(g+2) with op.run(g).
            tm_tx_fetch_at<K2, BOOK, KC, SHUF>(walk, 0u, simd, lane, wm, ra, rb, rc);
            tm_tx_decode_chunk<K2, BOOK, half, KC, WS, SHUF>(
                ra, rb, rc, wm, sh, rsh, rsh3, ws, wrt0, lut);
            if (even_chunks || total_chunks > 1u) {
                tm_tx_fetch_at<K2, BOOK, KC, SHUF>(walk, 1u, simd, lane, wm, ra, rb, rc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint g = 0u; g < total_chunks; g += 2u) {
                bool has_g1 = even_chunks || ((g + 1u) < total_chunks);
                bool has_g2 = (g + 2u) < total_chunks;
                bool has_g3 = (g + 3u) < total_chunks;
                tm_tx_db_stage<K2, BOOK, BM, KC, WS, SHUF>(
                    xt, walk, g, k, has_g1, has_g2, g + 2u,
                    simd, lane, wm, sh, rsh, rsh3, ra, rb, rc,
                    ws + buf_elems, wrt0, lut, op, tb0, acc);
                if (!has_g1) break;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tm_tx_db_stage<K2, BOOK, BM, KC, WS, SHUF>(
                    xt, walk, g + 1u, k, has_g2, has_g3, g + 3u,
                    simd, lane, wm, sh, rsh, rsh3, ra, rb, rc,
                    ws, wrt0, lut, op, tb1, acc);
                if (has_g2) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if constexpr (PIPE) {
        TmTxGroup tb(ws, dextents<int32_t, 2>(KC, 128), array<int32_t, 2>({1, int(WS)}));
        uint total_chunks = walk.blocks * chunks_per_blk;
        if (total_chunks > 0u) {
            uint ra[steps], rb[SHUF && K2 == 6u ? 1u : steps];
            uint rc[K2 > 8u ? steps : 1u];
            tm_tx_fetch_at<K2, BOOK, KC, SHUF>(walk, 0u, simd, lane, wm, ra, rb, rc);
            for (uint g = 0u; g < total_chunks; g++) {
                tm_tx_decode_chunk<K2, BOOK, half, KC, WS, SHUF>(
                    ra, rb, rc, wm, sh, rsh, rsh3, ws, wrt0, lut);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (g + 1u < total_chunks) {
                    tm_tx_fetch_at<K2, BOOK, KC, SHUF>(walk, g + 1u, simd, lane, wm, ra, rb, rc);
                }
                auto ta = tm_tx_ta<BM, KC>(xt, walk.first, g, k);
                op.run(ta, tb, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        TmTxGroup tb(ws, dextents<int32_t, 2>(KC, 128), array<int32_t, 2>({1, int(WS)}));
        device const uchar *gb = walk.at;
        for (uint b = 0u; b < walk.blocks; b++) {
            for (uint c = 0u; c < chunks_per_blk; c++) {
                tm_tx_decode<K2, BOOK, half, KC, WS, SHUF>(
                    (device const uint *)gb, c, simd, lane, ws, wrt0, wm, sh, rsh, rsh3, lut);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TmTxDev ta((device half *)(xt + ((walk.first + b) << 7u) + c * KC),
                           dextents<int32_t, 2>(KC, BM), array<int32_t, 2>({1, int(k)}));
                op.run(ta, tb, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            gb += walk.stride;
        }
    }

    tm_tx_store<PICKED, OUT_ROWS, FAST_K3, H1>(acc, acc, tm_book_scale<BOOK>(), sv, sv_off, extra,
        out, n, post, cap, turned, ob, r0, H2 > 0u ? H1 : nr, tid, os, row_ids, m, ks, p,
        row_ids_dev);
}

#define TM_PICKTX_CALL(K2, BOOK, BM, H, LUT)                                                     \
    tm_tx_body<K2, BOOK, true, H>(                                                               \
        xh + ulong(t) * uint(BM) * k, tm_picked_walk<K2, BOOK>(w, mat, n, k, ob),                \
        sv, ulong(e) * n, extra, out, n, k, post, cap, turned, ob, 0u, nr, tid,                  \
        scratch.ws, scratch.os, row_ids, LUT)

#define TM_PICKTX_KERNEL(NAME, BOOK, BM, BODY)                                                   \
    kernel void NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {                  \
        (void)x; (void)su; (void)repeat; (void)book;                                             \
        threadgroup union {                                                                      \
            half ws[128u * TM_TX_WS];                                                            \
            float os[TM_TX_OUT_ROWS * 128u];                                                     \
        } scratch;                                                                               \
        threadgroup ushort mul1_lut[tm_uses_lut(BOOK) ? 1024u : 1u];                             \
        TM_PICK_TILE_START(BM)                                                                   \
        if constexpr (tm_uses_lut(BOOK)) {                                                       \
            tm_load_mul1_lut(mul1_lut, tid);                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        }                                                                                        \
        threadgroup const ushort *lut_p = tm_uses_lut(BOOK) ? mul1_lut : nullptr;                \
        BODY                                                                                     \
    }

#define TM_PICKTX_LADDER(CALL, A, B, BM, LUT)                                                    \
    if constexpr ((BM) >= 64u) {                                                                 \
        if (nr > 48u) { CALL(A, B, BM, 64u, LUT); }                                              \
        else if (nr > 32u) { CALL(A, B, BM, 48u, LUT); }                                         \
        else if (nr > 16u) { CALL(A, B, BM, 32u, LUT); }                                         \
        else { CALL(A, B, BM, 16u, LUT); }                                                       \
    } else if constexpr ((BM) >= 32u) {                                                          \
        if (nr > 16u) { CALL(A, B, BM, 32u, LUT); }                                              \
        else { CALL(A, B, BM, 16u, LUT); }                                                       \
    } else {                                                                                     \
        CALL(A, B, BM, 16u, LUT);                                                                \
    }

#define TM_PICKTX_DYN_CALL(BOOK, ek, BM, H, LUT)                                                 \
    TM_DISPATCH_K2(BOOK, ek, TM_PICKTX_CALL, BM, H, LUT)

#define TM_PICKTX_FIXED_BODY(K2, BOOK, BM, LUT)                                                  \
    TM_PICKTX_LADDER(TM_PICKTX_CALL, K2, BOOK, BM, LUT)

#define TM_PICKTX_FIXED(NAME, K2, BOOK, BM)                                                      \
    TM_PICKTX_KERNEL(NAME, BOOK, BM, TM_PICKTX_FIXED_BODY(K2, BOOK, BM, lut_p))

TM_PICKTX_FIXED(tm_picktx_mul1_k2_t, 4u, TM_BOOK_MUL1, 64u)
TM_PICKTX_FIXED(tm_picktx_mul1_k3_t, 6u, TM_BOOK_MUL1, 64u)
TM_PICKTX_FIXED(tm_picktx_mul1_k4_t, 8u, TM_BOOK_MUL1, 64u)

#define TM_DENSETX_CALL(K2, BOOK, BM)                                                            \
    tm_tx_body<K2, BOOK, false, BM>(                                                             \
        (device const half *)x + ulong(r0) * k, tm_walk<K2, BOOK>(w, n, k, ks, ob, p), svh, 0ull, \
        nullptr, out, n, k, 0u, 0.0f, turned, ob, r0, min(uint(BM), m - r0), tid,                \
        scratch.ws, scratch.os, nullptr, nullptr, m, ks, p)

#define TM_DENSETX_ONE(NAME, BOOK, BM)                                                           \
    kernel void NAME(TM_ARGS) {                                                                  \
        (void)suh; (void)book; (void)bias;                                                       \
        uint nblk = n >> 7u, ob = tg.x % nblk, p = tg.x / nblk, r0 = tg.y * uint(BM);            \
        if (ob >= nblk || p >= ks || r0 >= m) return;                                            \
        threadgroup union { half ws[128u * TM_TX_WS]; float os[TM_TX_OUT_ROWS * 128u]; } scratch;\
        TM_DISPATCH_K2(BOOK, bits, TM_DENSETX_CALL, BM)                                          \
    }

#define TM_DENSETX_SET(TAG, BOOK)                                                                \
    TM_DENSETX_ONE(tm_densetx16_##TAG, BOOK, 16u)                                                \
    TM_DENSETX_ONE(tm_densetx32_##TAG, BOOK, 32u)                                                \
    TM_DENSETX_ONE(tm_densetx_##TAG, BOOK, 64u)

TM_EACH_BOOK(TM_DENSETX_SET)
TM_DENSETX_SET(mul1f16, TM_BOOK_MUL1_F16)

#define TM_PICKTX_BODY(BOOK, BM, LUT)                                                            \
    TM_PICKTX_LADDER(TM_PICKTX_DYN_CALL, BOOK, ek, BM, LUT)

#define TM_PICKTX_ONE(NAME, BOOK, BM)                                                            \
    TM_PICKTX_KERNEL(NAME, BOOK, BM, TM_PICKTX_BODY(BOOK, BM, lut_p))

#define TM_PICKTX_SET(TAG, BOOK)                                                                 \
    TM_PICKTX_ONE(tm_picktx16_##TAG##_t, BOOK, 16u)                                              \
    TM_PICKTX_ONE(tm_picktx32_##TAG##_t, BOOK, 32u)                                              \
    TM_PICKTX_ONE(tm_picktx_##TAG##_t, BOOK, 64u)

TM_EACH_PICKED_BOOK(TM_PICKTX_SET)

// Direct tile metadata without threadgroup row_ids cache.
struct TmTxTile {
    uint t;
    uint ob;
    uint e;
    uint nr;
    device const uchar *mat;
    device const uint *row_ids_dev;
    bool active;
};

template <uint BM_ROWS, bool SWAP>
static inline TmTxTile tm_picktx_load_tile(
    device const uchar *w, device const uint *ids, device float *out,
    uint rows, uint n, uint k, uint count, uint bits, uint book, uint3 tg, uint tid) {
    uint tile_idx = SWAP ? tg.x : tg.y;
    uint out_blk = SWAP ? tg.y : tg.x;
    if (out_blk >= (n >> 7u) || tile_idx >= ids[0]) return {0u, 0u, 0u, 0u, nullptr, nullptr, false};
    device const uint *meta = ids + 1u + 3u * tile_idx;
    uint bucket = meta[0], off = meta[1], n_rows = meta[2];
    device const uint *row_ptr = ids + 1u + 3u * min(rows, rows / BM_ROWS + count + 1u) + off;
    if (bucket == count) {
        if (tid < 128u) {
            for (uint i = 0u; i < n_rows; i++) out[ulong(row_ptr[i]) * n + (out_blk << 7u) + tid] = 0.0f;
        }
        return {0u, 0u, 0u, 0u, nullptr, nullptr, false};
    }
    uint ek;
    device const uchar *mat = tm_picked_mat(w, n, k, bits, book, bucket, ek);
    return {tile_idx, out_blk, bucket, n_rows, mat, row_ptr, true};
}

// Dispatches picked k3 prefill across active row height tiers.
template <
    uint K2, uint BOOK, uint BM, uint KC, uint WS, uint OUT_ROWS,
    bool PIPE, bool DB, bool SHUF, bool H8, uint SCHED>
static inline void tm_picktx_run(
    TmTxTile tile, device const uchar *w, device const half *xh, device const float *sv,
    device const float *extra, device float *out, uint n, uint k, uint post, float cap,
    uint turned, uint tid, threadgroup half *ws, threadgroup float *os) {
    device const half *xp = xh + ulong(tile.t) * uint(BM) * k;
    TmWalk walk = tm_picked_walk<K2, BOOK>(w, tile.mat, n, k, tile.ob);
    ulong sv_off = ulong(tile.e) * n;
    uint nr = tile.nr;
    #define TM_TX_RUN(H) tm_tx_body<K2, BOOK, true, H, KC, WS, OUT_ROWS, PIPE, DB, SHUF, SCHED>( \
        xp, walk, sv, sv_off, extra, out, n, k, post, cap, turned, tile.ob, 0u, nr, tid,         \
        ws, os, nullptr, nullptr, 0u, 1u, 0u, tile.row_ids_dev)
    if constexpr (BM >= 64u) {
        if (nr > 48u) { TM_TX_RUN(64u); return; }
        if (nr > 32u) { TM_TX_RUN(48u); return; }
    }
    if (nr > 16u) { TM_TX_RUN(32u); }
    else if (H8 && nr <= 8u) { TM_TX_RUN(8u); }
    else { TM_TX_RUN(16u); }
    #undef TM_TX_RUN
}

#define TM_PICKTX_OPT(NAME, K2, BOOK, BM, KC, WS, OUT_ROWS, PIPE, DB, SHUF, SWAP, H8, SCHED)    \
    kernel void NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {                  \
        (void)x; (void)su; (void)repeat; (void)book; (void)first;                                \
        threadgroup union {                                                                      \
            half ws[(DB ? 2u : 1u) * 128u * WS];                                                 \
            float os[OUT_ROWS * 128u];                                                           \
        } scratch;                                                                               \
        TmTxTile tile = tm_picktx_load_tile<BM, SWAP>(w, ids, out, rows, n, k, count, bits, BOOK, tg, tid); \
        if (!tile.active) return;                                                                \
        tm_picktx_run<K2, BOOK, BM, KC, WS, OUT_ROWS, PIPE, DB, SHUF, H8, SCHED>(                \
            tile, w, xh, sv, extra, out, n, k, post, cap, turned, tid, scratch.ws, scratch.os);  \
    }

#define TM_PICKTX_OPT_PAIR(TAG, KC, WS, OUT_ROWS, PIPE, DB, SHUF, SWAP, H8, SCHED)              \
    TM_PICKTX_OPT(tm_picktx32_##TAG##_pmul1xf16_k3_t, 6u, TM_BOOK_PMUL1X_F16, 32u,               \
        KC, WS, OUT_ROWS, PIPE, DB, SHUF, SWAP, H8, SCHED)                                       \
    TM_PICKTX_OPT(tm_picktx_##TAG##_pmul1xf16_k3_t, 6u, TM_BOOK_PMUL1X_F16, 64u,                 \
        KC, WS, OUT_ROWS, PIPE, DB, SHUF, SWAP, H8, SCHED)

// Picked k3 double-buffered prefill kernels.
TM_PICKTX_OPT_PAIR(db32_s32, 32u, 32u, 32u, false, true, false, false, false, 0u)
TM_PICKTX_OPT_PAIR(db32_opfirst, 32u, 32u, 32u, false, true, false, false, false, 1u)
TM_PICKTX_OPT_PAIR(db32_fast, 32u, 32u, 32u, false, true, false, false, false, 2u)
TM_PICKTX_OPT(tm_picktx_db32_split_pmul1xf16_k3_t, 6u, TM_BOOK_PMUL1X_F16, 64u,
    32u, 32u, 32u, false, true, false, false, false, 3u)

// Decodes one 64x128 pmul1xf16 trellis block to half.
template <uint K2>
static inline void tm_deq_body(
    device const uchar *w, device half *out, uint n, uint k, uint2 tg, uint tid,
    threadgroup half *sw_base) {
    uint ob = tg.x >> 1u, half_ob = tg.x & 1u, kb = tg.y;
    if (ob >= (n >> 7u) || kb >= (k >> 7u)) return;
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    uint cg = (half_ob << 2u) + simd;
    uint side = *(device const uint *)(w + 8u);
    device const uchar *base =
        (side & TM_PAGED) ? (w + *(device const ulong *)(w + TM_TABLE)) : (w + TM_HEAD);
    bool input_side = (side & TM_SIDE_MASK) == TM_INPUT_SIDE;
    ulong local = input_side ? (ulong(kb) * (n >> 1u) + ulong(ob) * 64u)
                             : (ulong(ob) * (k >> 1u) + ulong(kb) * 64u);
    device const uint *tiles = (device const uint *)(base + local * ulong(16u * K2));
    TmWordMap wm = tm_word_map<K2, TM_BOOK_PMUL1X_F16>(lane);
    uint sh = (K2 == 8u) ? 20u : wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    uint wrt0 = cc * 72u + (rr << 1u);
    uint r_base = (ob << 7u) + (cg << 4u);
    uint r_off = lane >> 3u, c_off = (lane & 7u) << 3u;
    uint ra[4], rb[4], rc[1];
    tm_tx_fetch_chunk<K2, TM_BOOK_PMUL1X_F16, 64u, false>(tiles, 0u, cg, lane, wm, ra, rb, rc);
    for (uint c = 0u; c < 2u; c++) {
        tm_tx_decode_chunk<K2, TM_BOOK_PMUL1X_F16, half, 64u, 72u, false>(
            ra, rb, rc, wm, sh, rsh, rsh3, sw_base, wrt0);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (c == 0u) {
            tm_tx_fetch_chunk<K2, TM_BOOK_PMUL1X_F16, 64u, false>(tiles, 1u, cg, lane, wm, ra, rb, rc);
        }
        uint c_base = (kb << 7u) + (c << 6u);
        #pragma unroll
        for (uint ri = 0u; ri < 16u; ri += 4u) {
            uint r = ri + r_off;
            *(device uint4 *)(out + ulong(r_base + r) * k + c_base + c_off) =
                *(threadgroup const uint4 *)(sw_base + r * 72u + c_off);
        }
        if (c == 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Coalesced k4/k3 pmul1xf16 weight dequantizer to half.
kernel void tm_dequant_f16(
    device const uchar *w [[buffer(0)]], device half *out [[buffer(1)]],
    constant uint &n [[buffer(2)]], constant uint &k [[buffer(3)]],
    constant uint &bits [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half sw[4][16u * 72u];
    threadgroup half *sw_base = sw[tid >> 5u];
    if (bits == 8u) {
        tm_deq_body<8u>(w, out, n, k, tg, tid, sw_base);
    } else {
        tm_deq_body<6u>(w, out, n, k, tg, tid, sw_base);
    }
}

// Barrier-free Metal 4 matmul2d over dequantized half weights.
kernel void tm_densetx_deq128(TM_ARGS) {
    (void)suh; (void)book; (void)bias; (void)bits;
    uint tiles_m = (m + 127u) >> 7u;
    uint nblk = n >> 7u;
    uint p = tg.y;
    if (tg.x >= tiles_m * nblk || p >= ks) return;
    threadgroup float os[16u * 128u];
    uint band = min((n >= 2u * m) ? tiles_m : 8u, tiles_m);
    uint per_band = band * nblk;
    uint first_m = (tg.x / per_band) * band;
    uint height = min(band, tiles_m - first_m);
    uint in_band = tg.x % per_band;
    uint r0 = (first_m + (in_band % height)) << 7u;
    uint ob = in_band / height;
    uint total = k >> 7u;
    uint base_b = total / ks;
    uint rem_b = total % ks;
    uint blocks = base_b + (p < rem_b ? 1u : 0u);
    uint first_b = p * base_b + min(p, rem_b);
    uint k0 = first_b << 7u;
    uint rem_k = blocks << 7u;

    constexpr auto desc = matmul2d_descriptor(
        128, 128, dynamic_length_v<int>, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto acc = op.get_destination_cooperative_tensor<TmTxDev, TmTxDev, float>();
    TmTxDev ta(
        (device half *)x + ulong(r0) * k + k0,
        dextents<int32_t, 2>(int(rem_k), 128),
        array<int32_t, 2>({1, int(k)}));
    TmTxDev tb(
        (device half *)w + ulong(ob) * 128ull * k + k0,
        dextents<int32_t, 2>(int(rem_k), 128),
        array<int32_t, 2>({1, int(k)}));
    op.run(ta, tb, acc);

    tm_tx_store<false, 16u>(
        acc, acc, tm_book_scale<TM_BOOK_PMUL1X_F16>(), svh, 0ull, nullptr, out,
        n, 0u, 0.0f, turned, ob, r0, min(128u, m - r0), tid, os, nullptr, m, ks, p);
}
