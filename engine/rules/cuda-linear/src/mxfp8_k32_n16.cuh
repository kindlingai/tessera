// Coalesced K256 narrow-N HyperConn-4 MXFP8 TC tile helpers.

#if defined(TESSERA_CUDA)

namespace {

#if MK_BLACKWELL

template <u32 BM>
union alignas(16) MkN16Smem {
    struct {
        u32 sx[BM][64];
        u32 sxs[BM][2];
        u32 sw[4][8][76];
        u8 w_ph[4][8];
    } k;
    float out[BM][68];
};

template <u32 BM>
TESSERA_FN void mk_quant_k256(u32 (&sx)[BM][64], u32 (&sxs)[BM][2], const u8* x, u32 m, u32 r0,
                              u32 k, u32 b0, u32 nb, bool x_bf16, u32 tid) {
    u32 r_base = tid >> 4u, bk = (tid >> 1u) & 7u, sub = tid & 1u;
    bool k_ok = bk < nb;
    u32 col = ((b0 + bk) << 5u) + (sub << 4u);
#pragma unroll
    for (u32 it = 0u; it < (BM >> 3u); it++) {
        u32 r = (it << 3u) + r_base;
        bool ok = (r0 + r < m) && k_ok;
        u64 off = u64(r0 + r) * u64(k) + u64(col);
        uint4 q;
        u32 sc;
        if (x_bf16) {
            uint4 h0, h1;
            mk_ld_bf16_16(x, off, ok, h0, h1);
            sc = mk_pack_bf16_16(h0, h1, ok, q);
        } else {
            sc = mk_quant_f32_16(x, off, ok, q);
        }
        *reinterpret_cast<uint4*>(&sx[r][(((bk << 1u) | sub) ^ (r & 7u)) << 2u]) = q;
        u32 s1 = __shfl_xor_sync(0xffffffffu, sc, 2);
        u32 pair = (sc & 0xFFu) | ((s1 & 0xFFu) << 8u);
        u32 pair_hi = __shfl_xor_sync(0xffffffffu, pair, 4);
        if ((tid & 7u) == 0u) sxs[r][bk >> 2u] = pair | (pair_hi << 16u);
    }
}

TESSERA_FN void mk_ld_w8_k256(const u8* w, u32 row0, u32 n0_half, u32 out_cols, u64 row_bytes,
                              u64 w_total, u32 b0, u32 nb, u32 lane, u64 pol, uint4 (&buf)[5],
                              u8& ph_out) {
    u32 bytes = nb * 33u, rg = lane >> 4u, c = lane & 15u;
    u64 b_off = u64(b0) * 33ull;
    auto ld_one = [&](u32 r, u32 ci) -> uint4 {
        u32 gc = n0_half + r;
        if (gc >= out_cols) return make_uint4(0u, 0u, 0u, 0u);
        u64 base = u64(row0 + gc) * row_bytes + b_off;
        u32 ph = u32(base & 15ull);
        if (ci >= ((ph + bytes + 15u) >> 4u)) return make_uint4(0u, 0u, 0u, 0u);
        return mk_ld_evict4_safe(w, (base & ~15ull) + (u64(ci) << 4u), w_total, pol);
    };
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) buf[p] = ld_one((p << 1u) | rg, c);
    if (lane < 16u) buf[4] = ld_one(lane >> 1u, 16u + (lane & 1u));
    if (lane < 8u) {
        u32 gc = n0_half + lane;
        ph_out = (gc < out_cols) ? u8((u64(row0 + gc) * row_bytes + b_off) & 15ull) : 0u;
    }
}

TESSERA_FN void mk_st_w8_k256(u32 (&sw)[8][76], u8 (&w_ph)[8], const uint4 (&buf)[5], u8 ph_val,
                              u32 lane) {
    u32 rg = lane >> 4u, c = lane & 15u;
#pragma unroll
    for (u32 p = 0u; p < 4u; p++) *reinterpret_cast<uint4*>(&sw[(p << 1u) | rg][c << 2u]) = buf[p];
    if (lane < 16u) *reinterpret_cast<uint4*>(&sw[lane >> 1u][(16u + (lane & 1u)) << 2u]) = buf[4];
    if (lane < 8u) w_ph[lane] = ph_val;
}

template <u32 BM, u32 WM, u32 NI>
TESSERA_FN void mk_mma_mx8_k256_half(const u32 (&sx)[BM][64], const u32 (&sxs)[BM][2],
                                     const u32 (&sw)[8][76], const u8 (&w_ph)[8], u32 nb, u32 lane,
                                     float (&acc)[WM][2][4]) {
    u32 g = lane >> 2u, t = lane & 3u, la_row = lane & 15u, la_half = lane >> 4u;
    u32 ph = u32(w_ph[g]), sa_off = g + ((t & 1u) << 3u);
#pragma unroll
    for (u32 bk = 0u; bk < 8u; bk++) {
        if (bk >= nb) break;
        u32 bo = ph + bk * 33u, sb = u32(reinterpret_cast<const u8*>(sw[g])[bo]);
        u32 q = bo + 1u, w = (q >> 2u) + t, sh = (q & 3u) << 3u;
        u32 b[2] = {
            sh ? __funnelshift_r(sw[g][w], sw[g][w + 1u], sh) : sw[g][w],
            sh ? __funnelshift_r(sw[g][w + 4u], sw[g][w + 5u], sh) : sw[g][w + 4u],
        };
        u32 a_buf[2][4], k_col = (bk << 1u) | la_half;
        lu_ldm4(a_buf[0], &sx[la_row][(k_col ^ (la_row & 7u)) << 2u]);
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            if (mi + 1u < WM) {
                u32 mr_n = ((mi + 1u) << 4u) + la_row;
                lu_ldm4(a_buf[(mi + 1u) & 1u], &sx[mr_n][(k_col ^ (mr_n & 7u)) << 2u]);
            }
            u32 sp = sxs[(mi << 4u) + sa_off][bk >> 2u];
            mma::mma_mx8(acc[mi][NI], a_buf[mi & 1u], b, (sp >> ((bk & 3u) << 3u)) & 0xFFu, sb);
        }
    }
}

#else

TESSERA_FN void mk_stage_fast_n16(u32 (&sw)[64][24], u8 (&w_ph)[64], const u8* w, u32 n0,
                                  u32 out_cols, u64 row_bytes, u64 w_total, u32 b0, u32 nb,
                                  u32 tid) {
    u32 bytes = nb * 33u;
    u64 b_off = u64(b0) * 33ull;
    auto load_vec = [&](u32 r, u32 c) {
        u32 gc = n0 + (r & 15u), gr = (r >> 4u) * out_cols + gc;
        mk_cp_w_vec(sw[r], w_ph[r], w, gr, gc < out_cols, row_bytes, b_off, w_total, bytes, c);
    };
    u32 r2 = tid >> 1u, c2 = tid & 1u;
    load_vec(r2, c2);
    if (nb == 2u || c2 == 0u) load_vec(r2, c2 + 2u);
    if (nb == 2u) load_vec(r2, c2 + 4u);
    matmul::cp_commit();
}

#endif

// 4-warp narrow-N (16-col) HyperConn-4 Tensor-Core tile for M <= 64.
template <u32 BM>
TESSERA_FN void mk_tc_fast_n16(const u8* __restrict__ x, const u8* __restrict__ w,
                               const u8* __restrict__ hn, u8* __restrict__ out, u32 m,
                               u32 out_cols, u32 k, u32 flags) {
    constexpr u32 WM = BM >> 4u, N_TILE = 16u;
    u32 nb_tiles = (out_cols + N_TILE - 1u) / N_TILE, mb_tiles = (m + BM - 1u) / BM;
    if (blockIdx.x >= nb_tiles || blockIdx.y >= mb_tiles) return;
    u32 bx, by;
    matmul::swizzle(nb_tiles, mb_tiles, blockIdx.x, blockIdx.y, bx, by);
    u32 n0 = bx * N_TILE, r0 = by * BM;
    if (n0 >= out_cols || r0 >= m) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 n_base = warp << 4u, nblk = k >> 5u;
    u64 row_bytes = u64(nblk) * 33ull, w_total = u64(4u * out_cols) * row_bytes;
    bool x_bf16 = (flags & MK_X_BF16) != 0u, hn_bf16 = (flags & MK_HN_BF16) != 0u,
         y_bf16 = (flags & MK_Y_BF16) != 0u;
    float acc[WM][2][4];
#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++)
#pragma unroll
        for (u32 ni = 0u; ni < 2u; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

#if MK_BLACKWELL
    __shared__ MkN16Smem<BM> sm;
    u32 nchunks = (nblk + 7u) >> 3u, row0 = warp * out_cols;
    u64 pol = lu_evict_pol();
    for (u32 ch = 0u; ch < nchunks; ch++) {
        u32 b0 = ch << 3u, nb = min(8u, nblk - b0);
        uint4 cur[5], nxt[5];
        u8 cur_ph = 0u, nxt_ph = 0u;
        if (ch == 0u && (flags & MK_EARLY) == 0u) TESSERA_PDL();
        mk_ld_w8_k256(w, row0, n0, out_cols, row_bytes, w_total, b0, nb, lane, pol, cur, cur_ph);
        if (ch == 0u && (flags & MK_EARLY) != 0u) TESSERA_PDL();
        mk_quant_k256<BM>(sm.k.sx, sm.k.sxs, x, m, r0, k, b0, nb, x_bf16, tid);
        mk_st_w8_k256(sm.k.sw[warp], sm.k.w_ph[warp], cur, cur_ph, lane);
        prim::block_sync();
        mk_ld_w8_k256(w, row0, n0 + 8u, out_cols, row_bytes, w_total, b0, nb, lane, pol, nxt,
                      nxt_ph);
        mk_mma_mx8_k256_half<BM, WM, 0u>(sm.k.sx, sm.k.sxs, sm.k.sw[warp], sm.k.w_ph[warp], nb,
                                         lane, acc);
        __syncwarp();
        mk_st_w8_k256(sm.k.sw[warp], sm.k.w_ph[warp], nxt, nxt_ph, lane);
        __syncwarp();
        mk_mma_mx8_k256_half<BM, WM, 1u>(sm.k.sx, sm.k.sxs, sm.k.sw[warp], sm.k.w_ph[warp], nb,
                                         lane, acc);
        if (ch + 1u < nchunks) prim::block_sync();
    }
#else
    __shared__ MkFastSmem<BM, 64u, 24u, BM> sm;
    u32 nchunks = (nblk + 1u) >> 1u, st = 0u;
    if ((flags & MK_EARLY) == 0u) TESSERA_PDL();
    mk_stage_fast_n16(sm.k.sw[0], sm.k.w_ph[0], w, n0, out_cols, row_bytes, w_total, 0u,
                      min(2u, nblk), tid);
    if ((flags & MK_EARLY) != 0u) TESSERA_PDL();
    for (u32 ch = 0u; ch < nchunks; ch++) {
        u32 b0 = ch << 1u, nb = min(2u, nblk - b0);
        bool has_next = (ch + 1u) < nchunks;
        if (has_next) {
            mk_stage_fast_n16(sm.k.sw[st ^ 1u], sm.k.w_ph[st ^ 1u], w, n0, out_cols, row_bytes,
                              w_total, b0 + 2u, min(2u, nblk - (b0 + 2u)), tid);
        }
        mk_quant_tile<BM, 34u, 2u, 128u>(sm.k.sx, sm.k.sxs, x, m, r0, k, b0, 0u, nb, x_bf16, tid);
        if (has_next) matmul::cp_wait1();
        else matmul::cp_wait0();
        prim::block_sync();
        mk_mma_f16_fast<BM, WM, 64u, 24u>(sm.k.sx, sm.k.sxs, sm.k.sw[st], sm.k.w_ph[st], nb,
                                          n_base, g, t, acc);
        st ^= 1u;
        if (has_next) prim::block_sync();
    }
#endif

    prim::block_sync();
    mk_scatter_acc<WM, WM>(sm.out, acc, 0u, n_base, g, t);
    prim::block_sync();

    if constexpr (BM == 64u) {
        u32 sr = tid >> 1u, sc = (tid & 1u) << 3u;
        mk_hc4_reduce8<4u>(sm.out, sr, sc, r0 + sr, n0 + sc,
                           m, out_cols, hn, hn_bf16, flags, out, y_bf16);
    } else {
        u32 sr = tid >> 2u, sc = (tid & 3u) << 2u, col = n0 + sc, row = r0 + sr;
        if (sr < BM && row < m && col < out_cols) {
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            u64 hn_row = u64(row) * 4ull * u64(out_cols) + u64(col);
#pragma unroll
            for (u32 h = 0u; h < 4u; h++) {
                float4 lg = *reinterpret_cast<const float4*>(&sm.out[sr][(h << 4u) + sc]);
                float4 hv = mk_ld_cs4(hn, hn_row + u64(h) * u64(out_cols), hn_bf16);
                mk_hc4_add4(s0, lg, hv, flags);
            }
            mk_st_cs4(out, u64(row) * u64(out_cols) + u64(col), y_bf16, mk_scale4(s0, 0.25f));
        }
    }
}

}  // namespace

#endif
