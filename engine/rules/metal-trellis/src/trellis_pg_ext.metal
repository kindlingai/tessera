// Extended single-simdgroup, 4-SG 10 KB, and KC=16 k3 kernels.

// Runs one KC-wide slice across one or two row halves.
template <uint H1, uint H2, uint KC, typename Tb, typename Op1, typename Acc1, typename Op2, typename Acc2>
static inline void tm_pg_run2(
    device const half *xp, uint k, thread Tb &tb,
    thread Op1 &op1, thread Acc1 &acc1, thread Op2 &op2, thread Acc2 &acc2) {
    using Ta1 = tensor<device half, extents<int32_t, int32_t(KC), int32_t(H1)>, tensor_inline>;
    Ta1 ta1((device half *)(xp), extents<int32_t, int32_t(KC), int32_t(H1)>(), array<int32_t, 2>({1, int(k)}));
    op1.run(ta1, tb, acc1);
    if constexpr (H2 > 0u) {
        using Ta2 = tensor<device half, extents<int32_t, int32_t(KC), int32_t(H2)>, tensor_inline>;
        Ta2 ta2((device half *)(xp + ulong(H1) * k), extents<int32_t, int32_t(KC), int32_t(H2)>(),
                array<int32_t, 2>({1, int(k)}));
        op2.run(ta2, tb, acc2);
    }
}

// Dispatches pipelined scalar k3 decode for nr < (SWIZ4 ? 5 : 4).
template <bool SPLIT, bool ROT_OUT, bool SWIZ4>
static inline void tm_pg_swiz_disp(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint nr, uint tid, threadgroup float *os,
    device const uint *row_ids_dev, uint rows, uint ks, uint p,
    device const float *down_su, uint down_su_mode, uint tile_start, uint sg_off) {
    #define TM_SWIZ_P(M_V, PU)                                                                   \
        tm_pg_swiz_pipe<M_V, SPLIT, ROT_OUT, PU>(xt, w, mat, sv, extra, out, n, k, post, cap,    \
            sv_mode, e, ob, tid, os, row_ids_dev, rows, ks, p, down_su, down_su_mode, tile_start, sg_off)
    if (nr == 1u) { TM_SWIZ_P(1u, 4u); }
    else if (nr == 2u) { TM_SWIZ_P(2u, 4u); }
    else if (nr == 3u) { TM_SWIZ_P(3u, 4u); }
    else if constexpr (SWIZ4) { TM_SWIZ_P(4u, 2u); }
    #undef TM_SWIZ_P
}

// Double-buffered 4-tile-prefetch KC=32 K-loop for k3.
template <uint H1, uint H2, uint WS, typename Op1, typename Acc1, typename Op2, typename Acc2>
static inline void tm_pg_pf4_kloop(
    device const half *xt, TmWalk walk, uint k, uint cg, uint lane,
    threadgroup half *ws_sg, thread Op1 &op1, thread Acc1 &acc1, thread Op2 &op2, thread Acc2 &acc2) {
    if (walk.blocks == 0u) return;
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16, KC = 32u;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (lane >> 2u) * WS + ((lane & 3u) << 1u);
    uint sh = wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    threadgroup half *ws0 = ws_sg, *ws1 = ws_sg + (16u * WS);
    auto tb_e = extents<int32_t, 32, 16>();
    TbS tb0(ws0, tb_e, array<int32_t, 2>({1, int(WS)}));
    TbS tb1(ws1, tb_e, array<int32_t, 2>({1, int(WS)}));
    TmPgK3Ptrs kp = tm_pg_k3_ptrs(walk, cg, wm);
    device const uint *p0 = kp.p0, *p1 = kp.p1;
    ulong wstride = kp.stride;
    device const half *xp = xt + (ulong(walk.first) << 7u);
    uint ra0[2], rb0[2], ra1[2], rb1[2];
    tm_tx_k3_fetch(p0, p1, 0u, ra0, rb0);
    tm_tx_k3_fetch(p0, p1, 384u, ra1, rb1);
    tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra0, rb0, ra0, wm, sh, rsh, rsh3, ws0, wrt0);
    tm_tx_k3_fetch(p0, p1, 768u, ra0, rb0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < walk.blocks; b++) {
        bool has_nxt = (b + 1u) < walk.blocks;
        tm_pg_run2<H1, H2, KC>(xp, k, tb0, op1, acc1, op2, acc2);
        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra1, rb1, ra1, wm, sh, rsh, rsh3, ws1, wrt0);
        tm_tx_k3_fetch(p0, p1, 1152u, ra1, rb1);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        tm_pg_run2<H1, H2, KC>(xp + 32u, k, tb1, op1, acc1, op2, acc2);
        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra0, rb0, ra0, wm, sh, rsh, rsh3, ws0, wrt0);
        if (has_nxt) { p0 += wstride; p1 += wstride; tm_tx_k3_fetch(p0, p1, 0u, ra0, rb0); }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        tm_pg_run2<H1, H2, KC>(xp + 64u, k, tb0, op1, acc1, op2, acc2);
        tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra1, rb1, ra1, wm, sh, rsh, rsh3, ws1, wrt0);
        if (has_nxt) { tm_tx_k3_fetch(p0, p1, 384u, ra1, rb1); }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        tm_pg_run2<H1, H2, KC>(xp + 96u, k, tb1, op1, acc1, op2, acc2);
        if (has_nxt) {
            tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra0, rb0, ra0, wm, sh, rsh, rsh3, ws0, wrt0);
            tm_tx_k3_fetch(p0, p1, 768u, ra0, rb0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        xp += 128u;
    }
}

// Double-buffered 12 KB KC=16 WS=24 K-loop for k3.
template <uint H1, uint H2, typename Op1, typename Acc1, typename Op2, typename Acc2>
static inline void tm_pg_kc16_kloop(
    device const half *xt, TmWalk walk, uint k, uint cg, uint lane,
    threadgroup half *ws_sg, thread Op1 &op1, thread Acc1 &acc1, thread Op2 &op2, thread Acc2 &acc2) {
    if (walk.blocks == 0u) return;
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16, KC = 16u, WS = 24u;
    using TbS = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (lane >> 2u) * WS + ((lane & 3u) << 1u);
    uint sh = wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    threadgroup half *ws0 = ws_sg, *ws1 = ws_sg + (16u * WS);
    auto tb_e = extents<int32_t, 16, 16>();
    TbS tb0(ws0, tb_e, array<int32_t, 2>({1, int(WS)}));
    TbS tb1(ws1, tb_e, array<int32_t, 2>({1, int(WS)}));
    TmPgK3Ptrs kp = tm_pg_k3_ptrs(walk, cg, wm);
    device const uint *p0 = kp.p0, *p1 = kp.p1;
    ulong wstride = kp.stride;
    device const half *xp = xt + (ulong(walk.first) << 7u);
    uint ra0 = p0[0u], rb0 = p1[0u], ra1 = p0[192u], rb1 = p1[192u];
    tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(&ra0, &rb0, &ra0, wm, sh, rsh, rsh3, ws0, wrt0);
    ra0 = p0[384u]; rb0 = p1[384u];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < walk.blocks; b++) {
        bool has_nxt = (b + 1u) < walk.blocks;
        #pragma unroll
        for (uint c = 0u; c < 8u; c++) {
            if ((c & 1u) == 0u) {
                tm_pg_run2<H1, H2, KC>(xp + c * 16u, k, tb0, op1, acc1, op2, acc2);
                tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(&ra1, &rb1, &ra1, wm, sh, rsh, rsh3, ws1, wrt0);
                if (c < 6u) { uint noff = (c + 3u) * 192u; ra1 = p0[noff]; rb1 = p1[noff]; }
                else if (has_nxt) { ra1 = p0[192u]; rb1 = p1[192u]; }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                tm_pg_run2<H1, H2, KC>(xp + c * 16u, k, tb1, op1, acc1, op2, acc2);
                if (c < 7u || has_nxt) {
                    tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(&ra0, &rb0, &ra0, wm, sh, rsh, rsh3, ws0, wrt0);
                    if (c < 5u) { uint noff = (c + 3u) * 192u; ra0 = p0[noff]; rb0 = p1[noff]; }
                    else if (c == 5u) { if (has_nxt) { p0 += wstride; p1 += wstride; ra0 = p0[0u]; rb0 = p1[0u]; } }
                    else { ra0 = p0[384u]; rb0 = p1[384u]; }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        xp += 128u;
    }
}

// Single-simdgroup extended body for KC=32 PF4 or KC=16.
template <uint H, uint KC, uint WS, bool SPLIT, bool ROT_OUT>
static inline void tm_pg_ext_core(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os,
    device const uint *row_ids_dev, uint rows, uint ks, uint p,
    device const float *down_su, uint down_su_mode, uint tile_start,
    uint sg_off) {
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16;
    constexpr uint LIM = (KC == 16u) ? 16u : 32u;
    constexpr uint H1 = (H > LIM) ? LIM : H;
    constexpr uint H2 = (H > LIM) ? (H - LIM) : 0u;
    using Ta1 = tensor<device half, extents<int32_t, int32_t(KC), int32_t(H1)>, tensor_inline>;
    using TbS = tensor<threadgroup half, extents<int32_t, int32_t(KC), 16>, tensor_inline>;
    uint simd = tid >> 5u, cg = sg_off + simd, lane = tid & 31u;
    TmWalk walk = tm_walk_at<K2, BOOK>(w, mat, n, k, ks, ob, p);
    threadgroup half *ws_sg = ws + simd * (2u * 16u * WS);
    constexpr auto d1 = matmul2d_descriptor(
        H1, 16, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroup> op1;
    auto acc1 = tm_pg_acc<Ta1, TbS>(op1);
    if constexpr (H2 > 0u) {
        using Ta2 = tensor<device half, extents<int32_t, int32_t(KC), int32_t(H2)>, tensor_inline>;
        constexpr auto d2 = matmul2d_descriptor(
            H2, 16, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<d2, execution_simdgroup> op2;
        auto acc2 = tm_pg_acc<Ta2, TbS>(op2);
        if constexpr (KC == 16u) {
            tm_pg_kc16_kloop<H1, H2>(xt, walk, k, cg, lane, ws_sg, op1, acc1, op2, acc2);
        } else {
            tm_pg_pf4_kloop<H1, H2, WS>(xt, walk, k, cg, lane, ws_sg, op1, acc1, op2, acc2);
        }
        tm_pg_sg_emit_slice<H1, SPLIT, ROT_OUT>(
            acc1, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, 0u,
            simd, cg, lane, (threadgroup float *)ws_sg, os, row_ids_dev, rows, p,
            down_su, down_su_mode, tile_start);
        tm_pg_sg_emit_slice<H2, SPLIT, ROT_OUT>(
            acc2, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, H1,
            simd, cg, lane, (threadgroup float *)ws_sg, os, row_ids_dev, rows, p,
            down_su, down_su_mode, tile_start);
    } else {
        if constexpr (KC == 16u) {
            tm_pg_kc16_kloop<H1, 0u>(xt, walk, k, cg, lane, ws_sg, op1, acc1, op1, acc1);
        } else {
            tm_pg_pf4_kloop<H1, 0u, WS>(xt, walk, k, cg, lane, ws_sg, op1, acc1, op1, acc1);
        }
        tm_pg_sg_emit_slice<H1, SPLIT, ROT_OUT>(
            acc1, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, 0u,
            simd, cg, lane, (threadgroup float *)ws_sg, os, row_ids_dev, rows, p,
            down_su, down_su_mode, tile_start);
    }
}

// Dispatches scalar or extended single-simdgroup matmul2d by nr.
template <uint BM, uint KC, uint WS, bool SPLIT, bool ROT_OUT, bool SWIZ4 = false>
static inline void tm_pg_ext_run(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os,
    device const uint *row_ids_dev, uint rows, uint ks, uint p,
    device const float *down_su, uint down_su_mode, uint tile_start,
    uint sg_off = 0u) {
    if (nr < (SWIZ4 ? 5u : 4u)) {
        tm_pg_swiz_disp<SPLIT, ROT_OUT, SWIZ4>(xt, w, mat, sv, extra, out, n, k, post, cap,
            sv_mode, e, ob, nr, tid, os, row_ids_dev, rows, ks, p, down_su, down_su_mode, tile_start, sg_off);
        return;
    }
    #define TM_EXT_C(H_V)                                                                        \
        tm_pg_ext_core<H_V, KC, WS, SPLIT, ROT_OUT>(xt, w, mat, sv, extra, out, n, k, post, cap, \
            sv_mode, e, ob, nr, tid, ws, os, row_ids_dev, rows, ks, p, down_su, down_su_mode, tile_start, sg_off)
    if (nr <= 8u) { TM_EXT_C(8u); }
    else if constexpr (BM <= 16u) { TM_EXT_C(16u); }
    else if (nr <= 16u) { TM_EXT_C(16u); }
    else if (nr <= 24u) { TM_EXT_C(24u); }
    else if constexpr (BM <= 32u || KC == 16u) { TM_EXT_C(32u); }
    else if (nr <= 32u) { TM_EXT_C(32u); }
    else if (nr <= 48u) { TM_EXT_C(48u); }
    else { TM_EXT_C(64u); }
    #undef TM_EXT_C
}

// 4-simdgroup BN=128 barrier-free scalar k3 decode for nr < 4.
template <uint M, bool ROT_OUT>
static inline void tm_pg_swiz_sg4(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint tid, threadgroup float *os,
    device const uint *row_ids_dev,
    device const float *down_su, uint down_su_mode, uint tile_start) {
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16;
    uint simd = tid >> 5u, cg0 = simd << 1u, cg1 = cg0 + 1u;
    uint lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_picked_walk<K2, BOOK>(w, mat, n, k, ob);
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint sh = wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    float a0a[M], a1a[M], a0b[M], a1b[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        a0a[r] = 0.0f; a1a[r] = 0.0f; a0b[r] = 0.0f; a1b[r] = 0.0f;
    }
    if (walk.blocks > 0u) {
        TmPgK3Ptrs kp = tm_pg_k3_ptrs(walk, cg0, wm);
        device const uint *p0 = kp.p0, *p1 = kp.p1;
        ulong wstride = kp.stride;
        device const half4 *xh4 = (device const half4 *)xt + rr;
        uint w0a[2], w1a[2], w0b[2], w1b[2];
        tm_pg_k3_load<2u>(p0, p1, 0u, w0a, w1a);
        tm_pg_k3_load<2u>(p0, p1, 24u, w0b, w1b);
        for (uint b = 0u; b < walk.blocks; b++) {
            bool has_nxt = (b + 1u) < walk.blocks;
            half2 h0a[M], h1a[M], h0b[M], h1b[M];
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                h0a[r] = half2(0.0h); h1a[r] = half2(0.0h);
                h0b[r] = half2(0.0h); h1b[r] = half2(0.0h);
            }
            #pragma unroll
            for (uint st = 0u; st < 4u; st++) {
                uint u0 = st * 2u;
                bool last = (st == 3u);
                tm_pg_k3_step<M, 2u>(w0a, w1a, sh, rsh, rsh3, xh4, u0, h0a, h1a);
                if (!last) {
                    tm_pg_k3_load<2u>(p0, p1, (u0 + 2u) * 192u, w0a, w1a);
                } else if (has_nxt) {
                    p0 += wstride; p1 += wstride;
                    tm_pg_k3_load<2u>(p0, p1, 0u, w0a, w1a);
                }
                tm_pg_k3_step<M, 2u>(w0b, w1b, sh, rsh, rsh3, xh4, u0, h0b, h1b);
                if (!last) {
                    tm_pg_k3_load<2u>(p0, p1, (u0 + 2u) * 192u + 24u, w0b, w1b);
                } else if (has_nxt) {
                    tm_pg_k3_load<2u>(p0, p1, 24u, w0b, w1b);
                }
            }
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                a0a[r] += float(h0a[r].x) + float(h0a[r].y);
                a1a[r] += float(h1a[r].x) + float(h1a[r].y);
                a0b[r] += float(h0b[r].x) + float(h0b[r].y);
                a1b[r] += float(h1b[r].x) + float(h1b[r].y);
            }
            xh4 += M * 32u;
        }
    }
    float bscale = tm_book_scale<BOOK>();
    uint c0 = (cg0 << 4u) + cc, c1 = (cg1 << 4u) + cc;
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        a0a[r] += simd_shuffle_xor(a0a[r], ushort(1u)); a0a[r] += simd_shuffle_xor(a0a[r], ushort(2u));
        a1a[r] += simd_shuffle_xor(a1a[r], ushort(1u)); a1a[r] += simd_shuffle_xor(a1a[r], ushort(2u));
        a0b[r] += simd_shuffle_xor(a0b[r], ushort(1u)); a0b[r] += simd_shuffle_xor(a0b[r], ushort(2u));
        a1b[r] += simd_shuffle_xor(a1b[r], ushort(1u)); a1b[r] += simd_shuffle_xor(a1b[r], ushort(2u));
        if (rr == 0u) {
            os[r * 128u + c0] = a0a[r] * bscale; os[r * 128u + c0 + 8u] = a1a[r] * bscale;
            os[r * 128u + c1] = a0b[r] * bscale; os[r * 128u + c1 + 8u] = a1b[r] * bscale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd < M) {
        uint base = (ob << 7u) + (lane << 2u);
        float4 sc = tm_load_scale4(sv, ulong(e) * n + base, sv_mode);
        ulong off = ulong(row_ids_dev[simd]) * n + base;
        float4 y = tm_turn_out(tm_get4(os + simd * 128u + (lane << 2u)), sc, lane);
        y = tm_pick_post_cap(y, post, cap, extra, base, off);
        if constexpr (ROT_OUT) {
            float4 dsu = tm_load_scale4(down_su, ulong(e) * n + base, down_su_mode);
            device half *xt_out = (device half *)out + ulong(tile_start) * 2ull * ulong(n);
            ((device half4 *)xt_out)[ulong(ob * M + simd) * 32ull + tm_swiz_off(lane)] =
                tm_swiz_half4(tm_turn_in(y, dsu, lane), lane);
        } else {
            *(device float4 *)(out + off) = y;
        }
    }
}

// Emits one H1-row slice from 4-simdgroup dual-column accumulators.
template <uint H1, bool ROT_OUT, typename Acc>
static inline void tm_pg_sg4_emit(
    thread Acc &acc_a, thread Acc &acc_b, device const float *sv, device const float *extra,
    device float *out, uint n, uint post, float cap, uint sv_mode, uint e, uint ob, uint nr,
    uint r_base, uint simd, uint lane, threadgroup float *os, device const uint *row_ids_dev,
    device const float *down_su, uint down_su_mode, uint tile_start) {
    using TgF = tensor<threadgroup float, extents<int32_t, 16, int32_t(H1)>, tensor_inline>;
    float bscale = tm_book_scale<TM_BOOK_PMUL1X_F16>();
    uint base = (ob << 7u) + (lane << 2u);
    float4 sv_sc = tm_load_scale4(sv, ulong(e) * n + base, sv_mode);
    float4 dsu = float4(1.0f);
    if constexpr (ROT_OUT) dsu = tm_load_scale4(down_su, ulong(e) * n + base, down_su_mode);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TgF to0(os + simd * 32u, extents<int32_t, 16, int32_t(H1)>(), array<int32_t, 2>({1, 128}));
    TgF to1(os + simd * 32u + 16u, extents<int32_t, 16, int32_t(H1)>(), array<int32_t, 2>({1, 128}));
    acc_a.store(to0);
    acc_b.store(to1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint ri = 0u; ri < H1 / 4u; ri++) {
        uint r = simd + ri * 4u, gr = r_base + r;
        if constexpr (ROT_OUT) {
            float4 v = float4(0.0f);
            if (gr < nr) {
                float4 y = float4(*(threadgroup const packed_float4 *)(os + r * 128u + (lane << 2u))) * bscale;
                ulong off = ulong(row_ids_dev[gr]) * n + base;
                y = tm_pick_post_cap(tm_turn_out(y, sv_sc, lane), post, cap, extra, base, off);
                v = tm_turn_in(y, dsu, lane);
            }
            device half *xt = (device half *)out + ulong(tile_start) * 2ull * ulong(n);
            *(device half4 *)(xt + ulong(gr) * n + base) = half4(v);
        } else {
            if (gr >= nr) continue;
            float4 y = float4(*(threadgroup const packed_float4 *)(os + r * 128u + (lane << 2u))) * bscale;
            ulong off = ulong(row_ids_dev[gr]) * n + base;
            y = tm_pick_post_cap(tm_turn_out(y, sv_sc, lane), post, cap, extra, base, off);
            *(device float4 *)(out + off) = y;
        }
    }
}

// 4-simdgroup 10 KB WS=40 ping-pong KC=32 K-loop.
template <uint H1, uint H2, typename Op1, typename Acc1, typename Op2, typename Acc2>
static inline void tm_pg_sg4_kloop(
    device const half *xt, TmWalk walk, uint k, uint cg0, uint lane,
    threadgroup half *ws_sg, thread Op1 &op1, thread Acc1 &aa1, thread Acc1 &ab1,
    thread Op2 &op2, thread Acc2 &aa2, thread Acc2 &ab2) {
    if (walk.blocks == 0u) return;
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16, KC = 32u, WS = 40u;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint wrt0 = (lane >> 2u) * WS + ((lane & 3u) << 1u);
    uint sh = wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    threadgroup half *ws0 = ws_sg, *ws1 = ws_sg + (16u * WS);
    auto tb_e = extents<int32_t, 32, 16>();
    TbS tb0(ws0, tb_e, array<int32_t, 2>({1, int(WS)}));
    TbS tb1(ws1, tb_e, array<int32_t, 2>({1, int(WS)}));
    TmPgK3Ptrs kp = tm_pg_k3_ptrs(walk, cg0, wm);
    device const uint *p0 = kp.p0, *p1 = kp.p1;
    ulong wstride = kp.stride;
    device const half *xp = xt;
    uint ra0[2], rb0[2], ra1[2], rb1[2];
    tm_tx_k3_fetch(p0, p1, 0u, ra0, rb0);
    tm_tx_k3_fetch(p0, p1, 24u, ra1, rb1);
    tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra0, rb0, ra0, wm, sh, rsh, rsh3, ws0, wrt0);
    tm_tx_k3_fetch(p0, p1, 384u, ra0, rb0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < walk.blocks; b++) {
        bool has_nxt = (b + 1u) < walk.blocks;
        #pragma unroll
        for (uint c = 0u; c < 4u; c++) {
            bool more = (c < 3u) || has_nxt;
            device const half *xpc = xp + c * 32u;
            tm_pg_run2<H1, H2, KC>(xpc, k, tb0, op1, aa1, op2, aa2);
            tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra1, rb1, ra1, wm, sh, rsh, rsh3, ws1, wrt0);
            if (c < 3u) {
                uint nco = (c == 0u) ? 384u : ((c == 1u) ? 768u : 1152u);
                tm_tx_k3_fetch(p0, p1, nco + 24u, ra1, rb1);
            } else if (has_nxt) {
                tm_tx_k3_fetch(p0, p1, 24u, ra1, rb1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tm_pg_run2<H1, H2, KC>(xpc, k, tb1, op1, ab1, op2, ab2);
            if (more) {
                tm_tx_decode_chunk<K2, BOOK, half, KC, WS, false>(ra0, rb0, ra0, wm, sh, rsh, rsh3, ws0, wrt0);
                if (c == 0u) {
                    tm_tx_k3_fetch(p0, p1, 768u, ra0, rb0);
                } else if (c == 1u) {
                    tm_tx_k3_fetch(p0, p1, 1152u, ra0, rb0);
                } else if (c == 2u) {
                    if (has_nxt) { p0 += wstride; p1 += wstride; tm_tx_k3_fetch(p0, p1, 0u, ra0, rb0); }
                } else {
                    tm_tx_k3_fetch(p0, p1, 384u, ra0, rb0);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        xp += 128u;
    }
}

// 4-simdgroup 10 KB WS=40 BN=128 ping-pong matmul2d body.
template <uint H, bool ROT_OUT>
static inline void tm_pg_sg4_core(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os, device const uint *row_ids_dev,
    device const float *down_su, uint down_su_mode, uint tile_start) {
    constexpr uint K2 = 6u, BOOK = TM_BOOK_PMUL1X_F16, KC = 32u, WS = 40u;
    constexpr uint H1 = (H > 16u) ? 16u : H;
    constexpr uint H2 = (H > 16u) ? (H - 16u) : 0u;
    using Ta1 = tensor<device half, extents<int32_t, 32, int32_t(H1)>, tensor_inline>;
    using TbS = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    uint simd = tid >> 5u, cg0 = simd << 1u, lane = tid & 31u;
    TmWalk walk = tm_picked_walk<K2, BOOK>(w, mat, n, k, ob);
    threadgroup half *ws_sg = ws + simd * (2u * 16u * WS);
    constexpr auto d1 = matmul2d_descriptor(
        H1, 16, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroup> op1;
    auto aa1 = tm_pg_acc<Ta1, TbS>(op1), ab1 = tm_pg_acc<Ta1, TbS>(op1);
    if constexpr (H2 > 0u) {
        using Ta2 = tensor<device half, extents<int32_t, 32, int32_t(H2)>, tensor_inline>;
        constexpr auto d2 = matmul2d_descriptor(
            H2, 16, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<d2, execution_simdgroup> op2;
        auto aa2 = tm_pg_acc<Ta2, TbS>(op2), ab2 = tm_pg_acc<Ta2, TbS>(op2);
        tm_pg_sg4_kloop<H1, H2>(xt, walk, k, cg0, lane, ws_sg, op1, aa1, ab1, op2, aa2, ab2);
        tm_pg_sg4_emit<H1, ROT_OUT>(
            aa1, ab1, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, 0u,
            simd, lane, os, row_ids_dev, down_su, down_su_mode, tile_start);
        tm_pg_sg4_emit<H2, ROT_OUT>(
            aa2, ab2, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, H1,
            simd, lane, os, row_ids_dev, down_su, down_su_mode, tile_start);
    } else {
        tm_pg_sg4_kloop<H1, 0u>(xt, walk, k, cg0, lane, ws_sg, op1, aa1, ab1, op1, aa1, ab1);
        tm_pg_sg4_emit<H1, ROT_OUT>(
            aa1, ab1, sv, extra, out, n, post, cap, sv_mode, e, ob, nr, 0u,
            simd, lane, os, row_ids_dev, down_su, down_su_mode, tile_start);
    }
}

// Dispatches 4-simdgroup 10 KB WS=40 scalar or matmul2d path.
template <uint BM, bool ROT_OUT>
static inline void tm_pg_sg4_run(
    device const half *xt, device const uchar *w, device const uchar *mat,
    device const float *sv, device const float *extra, device float *out,
    uint n, uint k, uint post, float cap, uint sv_mode,
    uint e, uint ob, uint nr, uint tid,
    threadgroup half *ws, threadgroup float *os, device const uint *row_ids_dev,
    device const float *down_su, uint down_su_mode, uint tile_start) {
    #define TM_SG4_SW(M_V)                                                                       \
        tm_pg_swiz_sg4<M_V, ROT_OUT>(xt, w, mat, sv, extra, out, n, k, post, cap,                \
            sv_mode, e, ob, tid, os, row_ids_dev, down_su, down_su_mode, tile_start)
    #define TM_SG4_C(H_V)                                                                        \
        tm_pg_sg4_core<H_V, ROT_OUT>(xt, w, mat, sv, extra, out, n, k, post, cap,                \
            sv_mode, e, ob, nr, tid, ws, os, row_ids_dev, down_su, down_su_mode, tile_start)
    if (nr < 4u) {
        if (nr == 1u) { TM_SG4_SW(1u); } else if (nr == 2u) { TM_SG4_SW(2u); } else { TM_SG4_SW(3u); }
        return;
    }
    if (nr <= 8u) { TM_SG4_C(8u); }
    else if constexpr (BM <= 16u) { TM_SG4_C(16u); }
    else if (nr <= 16u) { TM_SG4_C(16u); }
    else if (nr <= 24u) { TM_SG4_C(24u); }
    else { TM_SG4_C(32u); }
    #undef TM_SG4_SW
    #undef TM_SG4_C
}

// 4-simdgroup BN=64 4-tile-prefetch 10 KB split-K body.
template <uint BM>
static inline void tm_pg_bn64_body(
    device const uchar *w, device const uint *ids, device const half *xh, device float *partial,
    uint rows, uint n, uint k, uint count, uint ks, uint3 tg, uint tid,
    threadgroup half *ws, threadgroup float *os) {
    uint nblk64 = n >> 6u, t = tg.y;
    uint ob64 = tg.x % nblk64, p = tg.x / nblk64;
    if (ob64 >= nblk64 || p >= ks || t >= ids[0]) return;
    device const uint *meta = ids + 1u + 3u * t;
    uint b = meta[0], start = meta[1], nr = meta[2];
    if (b == count) return;
    uint ob = ob64 >> 1u, sg_off = (ob64 & 1u) << 2u;
    uint max_tiles = min(rows, (rows / BM) + count + 1u);
    device const uint *row_ptr = ids + 1u + 3u * max_tiles + start;
    uint ek;
    device const uchar *mat = tm_picked_mat(w, n, k, 6u, TM_BOOK_PMUL1X_F16, b, ek);
    device const half *xt = xh + ulong(start) * 2ull * ulong(k);
    tm_pg_ext_run<BM, 32u, 40u, true, false, false>(
        xt, w, mat, nullptr, nullptr, partial, n, k, 0u, 0.0f, 0u, b, ob, nr, tid, ws, os,
        row_ptr, rows, ks, p, nullptr, 0u, 0u, sg_off);
}

#define TM_PG_EXT_SET(BM_VAL, TX_NAME, ROT_NAME, SK_NAME, KC_V, WS_V, OS_R, SWIZ4)               \
    kernel void TX_NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {               \
        (void)x; (void)su; (void)repeat; (void)book; (void)bits; (void)first;                    \
        threadgroup union { half ws[2u * 128u * WS_V]; float os[(OS_R) * 128u]; } scratch;       \
        TmPgTile tile = tm_pg_tile<6u, BM_VAL, false, false, false>(                             \
            w, ids, out, rows, n, k, count, 1u, tg, tid);                                        \
        if (!tile.active) return;                                                                \
        device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);                        \
        tm_pg_ext_run<BM_VAL, KC_V, WS_V, false, false, SWIZ4>(                                  \
            xt, w, tile.mat, sv, extra, out, n, k, post, cap, (turned >> 3u) & 3u, tile.e,       \
            tile.ob, tile.nr, tid, scratch.ws, scratch.os, tile.row_ids_dev, 0u, 1u, 0u,         \
            nullptr, 0u, 0u);                                                                    \
    }                                                                                            \
    kernel void ROT_NAME(                                                                        \
        TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]],                                 \
        device const float *down_su [[buffer(19)]], constant uint &down_su_mode [[buffer(20)]]) {\
        (void)x; (void)su; (void)repeat; (void)book; (void)bits; (void)first;                    \
        threadgroup union { half ws[2u * 128u * WS_V]; float os[(OS_R) * 128u]; } scratch;       \
        TmPgTile tile = tm_pg_tile<6u, BM_VAL, false, true, false>(                              \
            w, ids, out, rows, n, k, count, 1u, tg, tid);                                        \
        if (!tile.active) return;                                                                \
        device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);                        \
        tm_pg_ext_run<BM_VAL, KC_V, WS_V, false, true, SWIZ4>(                                   \
            xt, w, tile.mat, sv, extra, out, n, k, post, cap, (turned >> 3u) & 3u, tile.e,       \
            tile.ob, tile.nr, tid, scratch.ws, scratch.os, tile.row_ids_dev, 0u, 1u, 0u,         \
            down_su, down_su_mode, tile.start);                                                  \
    }                                                                                            \
    kernel void SK_NAME(TM_PICK_SK_ARGS, device const half *xh [[buffer(14)]]) {                 \
        (void)x; (void)su; (void)repeat; (void)bits; (void)first; (void)su_mode;                 \
        threadgroup union { half ws[2u * 128u * WS_V]; float os[(OS_R) * 128u]; } scratch;       \
        TmPgTile tile = tm_pg_tile<6u, BM_VAL, true, false, true>(                               \
            w, ids, partial, rows, n, k, count, ks, tg, tid);                                    \
        if (!tile.active) return;                                                                \
        device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);                        \
        tm_pg_ext_run<BM_VAL, KC_V, WS_V, true, false, SWIZ4>(                                   \
            xt, w, tile.mat, nullptr, nullptr, partial, n, k, 0u, 0.0f, 0u, tile.e, tile.ob,     \
            tile.nr, tid, scratch.ws, scratch.os, tile.row_ids_dev, rows, ks, tile.p,            \
            nullptr, 0u, 0u);                                                                    \
    }

#define TM_PG_SG4_SET(BM_VAL, TX_NAME, ROT_NAME)                                                 \
    kernel void TX_NAME(TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]]) {               \
        (void)x; (void)su; (void)repeat; (void)book; (void)bits; (void)first;                    \
        threadgroup union { half ws[2u * 64u * 40u]; float os[16u * 128u]; } scratch;            \
        TmPgTile tile = tm_pg_tile<6u, BM_VAL, false, false, false>(                             \
            w, ids, out, rows, n, k, count, 1u, tg, tid);                                        \
        if (!tile.active) return;                                                                \
        device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);                        \
        tm_pg_sg4_run<BM_VAL, false>(                                                            \
            xt, w, tile.mat, sv, extra, out, n, k, post, cap, (turned >> 3u) & 3u, tile.e,       \
            tile.ob, tile.nr, tid, scratch.ws, scratch.os, tile.row_ids_dev, nullptr, 0u, 0u);   \
    }                                                                                            \
    kernel void ROT_NAME(                                                                        \
        TM_PICKED_PF_ARGS, device const half *xh [[buffer(18)]],                                 \
        device const float *down_su [[buffer(19)]], constant uint &down_su_mode [[buffer(20)]]) {\
        (void)x; (void)su; (void)repeat; (void)book; (void)bits; (void)first;                    \
        threadgroup union { half ws[2u * 64u * 40u]; float os[16u * 128u]; } scratch;            \
        TmPgTile tile = tm_pg_tile<6u, BM_VAL, false, true, false>(                              \
            w, ids, out, rows, n, k, count, 1u, tg, tid);                                        \
        if (!tile.active) return;                                                                \
        device const half *xt = xh + ulong(tile.start) * 2ull * ulong(k);                        \
        tm_pg_sg4_run<BM_VAL, true>(                                                             \
            xt, w, tile.mat, sv, extra, out, n, k, post, cap, (turned >> 3u) & 3u, tile.e,       \
            tile.ob, tile.nr, tid, scratch.ws, scratch.os, tile.row_ids_dev,                     \
            down_su, down_su_mode, tile.start);                                                  \
    }

#define TM_PGSK_BN64P(NAME, BM_VAL)                                                              \
    kernel void NAME(TM_PICK_SK_ARGS, device const half *xh [[buffer(14)]]) {                    \
        (void)x; (void)su; (void)repeat; (void)bits; (void)first; (void)su_mode;                 \
        threadgroup union { half ws[2u * 64u * 40u]; float os[16u * 64u]; } scratch;             \
        tm_pg_bn64_body<BM_VAL>(                                                                 \
            w, ids, xh, partial, rows, n, k, count, ks, tg, tid, scratch.ws, scratch.os);        \
    }

TM_PG_EXT_SET(32u, tm_pg32txsg_s16p_k3_t, tm_pg32txrot_s16p_k3_t, tm_pg32sksg_s16p_k3_t, 32u, 32u, 32u, false)
TM_PG_EXT_SET(32u, tm_pg32txsg_w40p_k3_t, tm_pg32txrot_w40p_k3_t, tm_pg32sksg_w40p_k3_t, 32u, 40u, 32u, false)
TM_PG_EXT_SET(32u, tm_pg32txsg_s16p4_k3_t, tm_pg32txrot_s16p4_k3_t, tm_pg32sksg_s16p4_k3_t, 32u, 32u, 32u, true)
TM_PG_EXT_SET(32u, tm_pg32txsg_w40p4_k3_t, tm_pg32txrot_w40p4_k3_t, tm_pg32sksg_w40p4_k3_t, 32u, 40u, 32u, true)
TM_PG_EXT_SET(32u, tm_pg32txsg_kc16_k3_t, tm_pg32txrot_kc16_k3_t, tm_pg32sksg_kc16_k3_t, 16u, 24u, 16u, false)
TM_PG_SG4_SET(32u, tm_pg32txsg_sg4w40_k3_t, tm_pg32txrot_sg4w40_k3_t)
TM_PGSK_BN64P(tm_pg32sksg_bn64p_k3_t, 32u)

TM_PG_EXT_SET(16u, tm_pg16txsg_s16p_k3_t, tm_pg16txrot_s16p_k3_t, tm_pg16sksg_s16p_k3_t, 32u, 32u, 16u, false)
TM_PG_EXT_SET(16u, tm_pg16txsg_w40p_k3_t, tm_pg16txrot_w40p_k3_t, tm_pg16sksg_w40p_k3_t, 32u, 40u, 16u, false)
TM_PG_EXT_SET(16u, tm_pg16txsg_kc16_k3_t, tm_pg16txrot_kc16_k3_t, tm_pg16sksg_kc16_k3_t, 16u, 24u, 16u, false)
TM_PG_SG4_SET(16u, tm_pg16txsg_sg4w40_k3_t, tm_pg16txrot_sg4w40_k3_t)
TM_PGSK_BN64P(tm_pg16sksg_bn64p_k3_t, 16u)

TM_PG_EXT_SET(64u, tm_pg64txsg_s16p_k3_t, tm_pg64txrot_s16p_k3_t, tm_pg64sksg_s16p_k3_t, 32u, 32u, 32u, false)
TM_PG_EXT_SET(64u, tm_pg64txsg_w40p_k3_t, tm_pg64txrot_w40p_k3_t, tm_pg64sksg_w40p_k3_t, 32u, 40u, 32u, false)
TM_PGSK_BN64P(tm_pg64sksg_bn64p_k3_t, 64u)
