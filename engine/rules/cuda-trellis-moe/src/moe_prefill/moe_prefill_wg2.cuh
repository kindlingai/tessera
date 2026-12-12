#pragma once
// 512-thread BM=128 Blackwell MXFP8 MoE prefill kernels.
#if defined(TESSERA_CUDA) && PF_WG2

static __device__ __forceinline__ void pf_wg_sync(u32 wg) {
    u32 bar = wg + 1u;
    asm volatile("bar.sync %0, 256;" :: "r"(bar) : "memory");
}

static __device__ __forceinline__ void pf_cp_btab_512(u32* dst, const u32* src, u32 tid, u32 active_ti) {
    u32 n_v4 = active_ti * (PF_TILE >> 2u);
    if (active_ti == PF_NT) {
        constexpr u32 FULL_V4 = PF_NT * (PF_TILE >> 2u);
#pragma unroll
        for (u32 i = tid; i < FULL_V4; i += 512u) pf_cp16(dst + (i << 2u), src + (i << 2u), true);
        matmul::cp_commit();
        return;
    }
    u32 tot_ti = (active_ti + 3u) & ~3u;
    for (u32 i = tid; i < tot_ti * (PF_TILE >> 2u); i += 512u) pf_cp16(dst + (i << 2u), src + (i << 2u), i < n_v4);
    matmul::cp_commit();
}

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 2

template <u32 WW> union alignas(16) pf_fc1_wg2_smem {
    struct { u32 btab[2][2][PF_STRIDE]; u32 wtiles[2][WW]; } k;
    struct { u32 prep_out[PF_STRIDE]; float g[16][132], u[16][132]; } ep;
};

// One warp-group runs gate or up with independent barriers.
template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_fc1_wg2_half(
    const pf_fc1_tile& pt, const u8* w, const u8* mat, u32 hidden, u32 ffn, u32 wg,
    u32 wtid, u32 j, u32 lane, pf_fc1_wg2_smem<WW>& sm, float acc[PF_NT][4]) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    u32 nblk = hidden >> 7u;
    bool in_side = (trellis::word(w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
    bool aln = (reinterpret_cast<u64>(mat) & 15ull) == 0ull;
    u64 stride = (in_side ? u64(ffn >> 1u) : 64ull) * u64(TB);
    const u8* base = mat + (in_side ? (u64(pt.c) * 64u) : (u64(pt.c) * (hidden >> 1u))) * TB;
    trellis::word_map wm = trellis::book_map_b<K2, BOOK, true>(lane);
    u32 pref[trellis::blk_regs_b<K2, BOOK>];
    u64 wpol = pf_wpol(pt.keep_l2);
    u32* wt = sm.k.wtiles[wg];
    pf_cp_btab(sm.k.btab[wg][0], pt.xslot + u64(wg) * PF_STRIDE, wtid, pt.active_ti);
    pf_ld_w<K2, BOOK>(base, wtid, aln, pt.keep_l2, wpol, pref);
    trellis::blk_store_b<K2, BOOK>(pref, wtid, wt);
    matmul::cp_wait0();
    pf_wg_sync(wg);
    for (u32 blk = 0u; blk < nblk; blk++) {
        u32 cur = blk & 1u, nxt = cur ^ 1u;
        bool more = blk + 1u < nblk;
        if (more) {
            pf_cp_btab(sm.k.btab[wg][nxt], pt.xslot + (u64(blk + 1u) * 2ull + wg) * PF_STRIDE, wtid, pt.active_ti);
            base += stride;
            pf_ld_w<K2, BOOK>(base, wtid, aln, pt.keep_l2, wpol, pref);
        }
        pf_run_mma<K2, BOOK>(wt, sm.k.btab[wg][cur], j, lane, pt.active_ti, wm, acc);
        if (more) {
            pf_wg_sync(wg);
            trellis::blk_store_b<K2, BOOK>(pref, wtid, wt);
            matmul::cp_wait0();
            pf_wg_sync(wg);
        }
    }
    trellis::scale_acc<BOOK, PF_NT>(acc);
}

#define PF_WG2_HP const pf_fc1_tile& pt, const u8* w, const u8* mat, u32 hidden, u32 ffn, u32 wg, u32 wtid, u32 j, u32 lane, pf_fc1_wg2_smem<trellis::runtime_words>& sm, float acc[PF_NT][4]
#define PF_WG2_HA pt, w, mat, hidden, ffn, wg, wtid, j, lane, sm, acc

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ void pf_fc1_wg2_run(PF_WG2_HP) {
    pf_fc1_wg2_half<K2, BOOK, trellis::runtime_words>(PF_WG2_HA);
}

template <u32 BOOK>
static __device__ __forceinline__ void pf_fc1_wg2_bits(u32 ek, PF_WG2_HP) {
    if constexpr (BOOK == trellis::BOOK_Q7X) {
        if (ek == 3u) pf_fc1_wg2_run<3u, BOOK>(PF_WG2_HA);
        else if (ek == 4u) pf_fc1_wg2_run<4u, BOOK>(PF_WG2_HA);
        else if (ek == 5u) pf_fc1_wg2_run<5u, BOOK>(PF_WG2_HA);
        else __trap();
        return;
    }
    if (ek == 4u) pf_fc1_wg2_run<4u, BOOK>(PF_WG2_HA);
    else if (ek == 6u) pf_fc1_wg2_run<6u, BOOK>(PF_WG2_HA);
    else if (ek == 8u) pf_fc1_wg2_run<8u, BOOK>(PF_WG2_HA);
    else __trap();
}

template <u32 WW>
static __device__ __forceinline__ void pf_fc1_wg2_epilogue(
    const float acc[PF_NT][4], const float* gate_sv, const float* up_sv, const float* down_su,
    float* down_pre, const pf_fc1_tile& pt, u32 c, u32 ffn, u32 flags, float up_cap,
    float gate_cap, u32 tid, u32 wg, u32 j, u32 lane, pf_fc1_wg2_smem<WW>& sm) {
    prim::block_sync();
    u32 chunks = ffn >> 7u, off_c = (c << 7u) + (lane << 2u);
    u64 ev_off = u64(pt.raw) * ffn + off_c;
    float gsv[4], usv[4], dsu[4];
    trellis::load4(gate_sv + ev_off, gsv);
    trellis::load4(up_sv + ev_off, usv);
    trellis::load4(down_su + ev_off, dsu);
    bool up_soft = (flags & PF_UP_SOFTCAP) != 0u, up_clamp = (flags & PF_UP_CLAMP) != 0u, up_bf16 = (flags & PF_UP_Y_BF16) != 0u;
    bool gate_soft = (flags & PF_GATE_SOFTCAP) != 0u, gate_clamp = (flags & PF_GATE_CLAMP) != 0u, inner_bf16 = (flags & PF_INNER_BF16) != 0u;
    float inv_ucap = up_soft ? (1.0f / up_cap) : 0.0f, inv_gcap = gate_soft ? (1.0f / gate_cap) : 0.0f;
    u32 col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u, warp = tid >> 5u;
    float (*dst_ep)[132] = (wg == 0u) ? sm.ep.g : sm.ep.u;
#pragma unroll
    for (u32 ti0 = 0u; ti0 < PF_NT; ti0 += 2u) {
        if (ti0 >= pt.active_ti) break;
        if (ti0 > 0u) prim::block_sync();
#pragma unroll
        for (u32 dt = 0u; dt < 2u; dt++) {
            u32 ti = ti0 + dt, lr = (dt << 3u) + rc;
            if (ti < pt.active_ti) {
                dst_ep[lr][col] = acc[ti][0];
                dst_ep[lr][col + 8u] = acc[ti][2];
                dst_ep[lr + 1u][col] = acc[ti][1];
                dst_ep[lr + 1u][col + 8u] = acc[ti][3];
            }
        }
        prim::block_sync();
        u32 ti = ti0 + (warp >> 3u);
        if (ti < pt.active_ti) {
            u32 r = (ti0 << 3u) + warp;
            float a[4] = {};
            if (r < pt.nr) {
                float gv[4], uv[4];
                trellis::load4(&sm.ep.g[warp][lane << 2u], gv);
                trellis::load4(&sm.ep.u[warp][lane << 2u], uv);
                trellis::wht128(gv, trellis::INV_SQRT128);
                trellis::wht128(uv, trellis::INV_SQRT128);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    float gs = gv[i] * gsv[i], us = uv[i] * usv[i];
                    if (up_soft) us = up_cap * pf_tanh(us * inv_ucap);
                    else if (up_clamp) us = fminf(fmaxf(us, -up_cap), up_cap);
                    if (up_bf16) us = prim::round_bf16(us);
                    float act;
                    if (gate_soft) {
                        float half = (gate_cap * pf_tanh(gs * inv_gcap)) * 0.5f;
                        act = (half + half * pf_tanh(0.5f * gs)) * us;
                    } else if (gate_clamp) act = pf_silu(fminf(gs, gate_cap)) * us;
                    else act = pf_silu(gs) * us;
                    if (inner_bf16) act = prim::round_bf16(act);
                    a[i] = act * dsu[i];
                }
                trellis::wht128(a, trellis::INV_SQRT128);
            }
            pf_store_frag(sm.ep.prep_out + ti * PF_TILE, warp & 7u, lane, r < pt.nr, a);
        }
    }
    prim::block_sync();
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<u32*>(down_pre) + (u64(pt.t) * chunks + c) * PF_STRIDE);
    const uint4* src = reinterpret_cast<const uint4*>(sm.ep.prep_out);
    for (u32 i = tid; i < pt.active_ti * (PF_TILE >> 2u); i += 512u) dst[i] = src[i];
}

template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_fc1_wg2_fast(
    const u8* gate_w, const u8* up_w, const float* gate_sv, const float* up_sv,
    const float* down_su, float* down_pre, u32 hidden, u32 ffn, u32 flags, float up_cap,
    float gate_cap, const pf_fc1_tile& pt, pf_fc1_wg2_smem<WW>& sm) {
    u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
    float acc[PF_NT][4] = {};
    const u8* w = (wg == 0u) ? gate_w : up_w;
    const u8* mat = (wg == 0u) ? pt.g_mat : pt.u_mat;
    pf_fc1_wg2_half<K2, BOOK, WW>(pt, w, mat, hidden, ffn, wg, wtid, j, lane, sm, acc);
    pf_fc1_wg2_epilogue(acc, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, wg, j, lane, sm);
}

template <u32 BOOK>
static __device__ __forceinline__ void pf_fc1_wg2_same_book(
    const u8* gate_w, const u8* up_w, const float* gate_sv, const float* up_sv,
    const float* down_su, float* down_pre, u32 hidden, u32 ffn, u32 flags, float up_cap,
    float gate_cap, const pf_fc1_tile& pt, pf_fc1_wg2_smem<trellis::runtime_words>& sm) {
    u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
    float acc[PF_NT][4] = {};
    const u8* w = (wg == 0u) ? gate_w : up_w;
    const u8* mat = (wg == 0u) ? pt.g_mat : pt.u_mat;
    u32 ek = (wg == 0u) ? pt.g_ek : pt.u_ek;
    pf_fc1_wg2_bits<BOOK>(ek, pt, w, mat, hidden, ffn, wg, wtid, j, lane, sm, acc);
    pf_fc1_wg2_epilogue(acc, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, wg, j, lane, sm);
}

static __device__ __forceinline__ void pf_fc1_wg2_gen(
    const u8* gate_w, const u8* up_w, const float* gate_sv, const float* up_sv,
    const float* down_su, float* down_pre, u32 hidden, u32 ffn, u32 gbook, u32 ubook,
    u32 flags, float up_cap, float gate_cap, const pf_fc1_tile& pt,
    pf_fc1_wg2_smem<trellis::runtime_words>& sm) {
    u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
    float acc[PF_NT][4] = {};
    const u8* w = (wg == 0u) ? gate_w : up_w;
    const u8* mat = (wg == 0u) ? pt.g_mat : pt.u_mat;
    u32 ek = (wg == 0u) ? pt.g_ek : pt.u_ek, book = (wg == 0u) ? gbook : ubook;
#define PF_WG2_GB(B) pf_fc1_wg2_bits<B>(ek, pt, w, mat, hidden, ffn, wg, wtid, j, lane, sm, acc)
    PF_W4_BOOKS(book, PF_WG2_GB);
#undef PF_WG2_GB
    pf_fc1_wg2_epilogue(acc, gate_sv, up_sv, down_su, down_pre, pt, pt.c, ffn, flags, up_cap, gate_cap, tid, wg, j, lane, sm);
}

#endif

#if !defined(PF_ONLY_KIND) || PF_ONLY_KIND == 4

template <u32 WW> union alignas(16) pf_down_wg2_smem {
    struct { u32 btab[2][PF_STRIDE]; u32 wtiles[2][2][WW]; } k;
    struct { float out[2][64][132]; u32 rids[PF_BM]; float wts[PF_BM]; } e;
};

template <u32 K2, u32 BOOK, u32 WW>
static __device__ __forceinline__ void pf_down_wg2_body(
    const float* down_pre_f, const u8* down_w, const float* down_sv, const void* wts,
    const void* signs_out, float* out, u32 n, u32 ffn, u32 k_top, u32 flags,
    const pf_down_tile& pt, pf_down_wg2_smem<WW>& sm, const pf_order& o) {
    constexpr u32 TB = trellis::tile_bytes_b<K2, BOOK>;
    float acc[PF_NT][4] = {};
    {
        u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
        u32 chunks = ffn >> 7u;
        bool active_wg = (wg == 0u) || pt.has1;
        const u32* dslot = reinterpret_cast<const u32*>(down_pre_f) + u64(pt.t) * chunks * PF_STRIDE;
        bool in_side = (trellis::word(down_w, 8u) & trellis::SIDE_MASK) == trellis::INPUT_SIDE;
        u32 stride = (in_side ? (n >> 1u) : 64u) * TB;
        u64 ob_step = (in_side ? 64ull : u64(ffn >> 1u)) * u64(TB);
        const u8* base = pt.mat + u64(pt.ob0 + wg) * ob_step;
        bool aln = (reinterpret_cast<u64>(pt.mat) & 15ull) == 0ull;
        trellis::word_map wm = trellis::book_map_b<K2, BOOK, true>(lane);

        u32 pref[trellis::blk_regs_b<K2, BOOK>];
        u64 wpol = pf_wpol(pt.keep_l2);
        pf_cp_btab_512(sm.k.btab[0], dslot, tid, pt.active_ti);
        if (active_wg) {
            pf_ld_w<K2, BOOK>(base, wtid, aln, pt.keep_l2, wpol, pref);
            trellis::blk_store_b<K2, BOOK>(pref, wtid, sm.k.wtiles[wg][0]);
        }
        matmul::cp_wait0();
        prim::block_sync();
        for (u32 c = 0u; c < chunks; c++) {
            u32 cur = c & 1u, nxt = cur ^ 1u;
            bool more = c + 1u < chunks;
            if (more) {
                pf_cp_btab_512(sm.k.btab[nxt], dslot + u64(c + 1u) * PF_STRIDE, tid, pt.active_ti);
                if (active_wg) {
                    base += stride;
                    pf_ld_w<K2, BOOK>(base, wtid, aln, pt.keep_l2, wpol, pref);
                }
            }
            if (active_wg) pf_run_mma<K2, BOOK>(sm.k.wtiles[wg][cur], sm.k.btab[cur], j, lane, pt.active_ti, wm, acc);
            if (more) {
                if (active_wg) trellis::blk_store_b<K2, BOOK>(pref, wtid, sm.k.wtiles[wg][nxt]);
                matmul::cp_wait0();
                prim::block_sync();
            }
        }
        if (active_wg) trellis::scale_acc<BOOK, PF_NT>(acc);
    }

    u32 tid = threadIdx.x, wg = tid >> 8u, wtid = tid & 255u, j = wtid >> 5u, lane = wtid & 31u;
    bool active_wg = (wg == 0u) || pt.has1;
    u32 ob = pt.ob0 + wg;
    bool order = (flags & PF_ORDER) != 0u, down_bf16 = (flags & PF_DOWN_Y_BF16) != 0u;
    bool fcast = !order && (flags & PF_FCAST) != 0u;
    prim::block_sync();
    if (tid < pt.nr) {
        u32 rid = pt.rids[tid];
        sm.e.rids[tid] = order ? rid : rid / k_top;
        sm.e.wts[tid] = ((flags & PF_W_BF16) != 0u)
            ? prim::from_bf16(reinterpret_cast<const u16*>(wts)[rid])
            : reinterpret_cast<const float*>(wts)[rid];
    }
    if (fcast) {
        pf_cast_wait(o, pt.ob0, n);
        if (pt.has1) pf_cast_wait(o, pt.ob0 + 1u, n);
    } else {
        prim::block_sync();
    }
    u32 base_col = (ob << 7u) + (lane << 2u), col = (j << 4u) + (lane >> 2u), rc = (lane & 3u) << 1u;
    u64 fcast_off = fcast ? (u64(ob) * (o.rows / o.k_top) * 128ull + (lane << 2u)) : 0ull;
    float sc[4] = {};
    if (active_wg) {
        trellis::load4(down_sv + u64(pt.raw) * n + base_col, sc);
        if ((flags & PF_HAS_SIGNS_OUT) != 0u) {
            float sg[4];
            trellis::load_e4_as(signs_out, base_col, (flags & PF_SIGNS_OUT_BF16) != 0u, sg);
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) sc[i] *= sg[i];
        }
    }
    for (u32 half = 0u; half < 2u; half++) {
        u32 r_off = half << 6u;
        if (r_off >= pt.nr) break;
        u32 cnt = min(64u, pt.nr - r_off);
        if (half > 0u) pf_wg_sync(wg);
        if (active_wg) {
#pragma unroll
            for (u32 ti = 0u; ti < 8u; ti++) {
                u32 lr = (ti << 3u) + rc;
                sm.e.out[wg][lr][col] = acc[(half << 3u) + ti][0];
                sm.e.out[wg][lr][col + 8u] = acc[(half << 3u) + ti][2];
                sm.e.out[wg][lr + 1u][col] = acc[(half << 3u) + ti][1];
                sm.e.out[wg][lr + 1u][col + 8u] = acc[(half << 3u) + ti][3];
            }
        }
        pf_wg_sync(wg);
        if (active_wg) {
            for (u32 r = j; r < cnt; r += 8u) {
                u32 sr = r_off + r, tok = sm.e.rids[sr];
                float wt = sm.e.wts[sr], v[4];
                trellis::load4(&sm.e.out[wg][r][lane << 2u], v);
                trellis::wht128(v, trellis::INV_SQRT128);
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    v[i] *= sc[i];
                    if (down_bf16) v[i] = prim::round_bf16(v[i]);
                }
                float r0 = v[0] * wt, r1 = v[1] * wt, r2 = v[2] * wt, r3 = v[3] * wt;
                if (order) {
                    pf_order_st(o.pick + (u64(ob) * o.rows + tok) * 128u + (lane << 2u), make_float4(r0, r1, r2, r3));
                    continue;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                if ((flags & PF_F16_PICK) != 0u) {
                    u32 h0 = prim::to_fp16x2(r0, r1), h1 = prim::to_fp16x2(r2, r3);
                    u16* hdst = reinterpret_cast<u16*>(o.pick) + fcast_off + u64(tok) * 128ull;
                    asm volatile("red.relaxed.gpu.global.add.noftz.v2.f16x2 [%0], {%1,%2};" :: "l"(hdst), "r"(h0), "r"(h1) : "memory");
                } else if ((flags & PF_BF16_DIRECT) != 0u) {
                    u32 b0 = prim::to_bf16x2(r0, r1), b1 = prim::to_bf16x2(r2, r3);
                    u16* bdst = reinterpret_cast<u16*>(out) + u64(tok) * n + base_col;
                    asm volatile("red.relaxed.gpu.global.add.noftz.v2.bf16x2 [%0], {%1,%2};" :: "l"(bdst), "r"(b0), "r"(b1) : "memory");
                } else {
                    float* dst = fcast ? (o.pick + fcast_off + u64(tok) * 128ull) : (out + u64(tok) * n + base_col);
                    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(r0), "f"(r1), "f"(r2), "f"(r3) : "memory");
                }
#else
                float* dst = fcast ? (o.pick + fcast_off + u64(tok) * 128ull) : (out + u64(tok) * n + base_col);
                atomicAdd(dst + 0u, r0); atomicAdd(dst + 1u, r1); atomicAdd(dst + 2u, r2); atomicAdd(dst + 3u, r3);
#endif
            }
        }
    }
    if (order) {
        prim::block_sync();
        pf_order_finish(o, pt.ob0, sm.e.rids, pt.nr, out, n, (flags & PF_OUT_BF16) != 0u);
        if (pt.has1) {
            prim::block_sync();
            pf_order_finish(o, pt.ob0 + 1u, sm.e.rids, pt.nr, out, n, (flags & PF_OUT_BF16) != 0u);
        }
    } else if (fcast) {
        prim::block_sync();
    }
}

#define PF_DN_WG2_P const float* down_pre_f, const u8* down_w, const float* down_sv, const void* wts, const void* signs_out, float* out, u32 n, u32 ffn, u32 k_top, u32 flags, const pf_down_tile& pt, pf_down_wg2_smem<2048u>& sm, const pf_order& o
#define PF_DN_WG2_A down_pre_f, down_w, down_sv, wts, signs_out, out, n, ffn, k_top, flags, pt, sm, o

template <u32 K2, u32 BOOK>
static __device__ __noinline__ void pf_down_wg2_run(PF_DN_WG2_P) {
    pf_down_wg2_body<K2, BOOK, 2048u>(PF_DN_WG2_A);
}

template <u32 BOOK>
static __device__ __forceinline__ void pf_down_wg2_bits(PF_DN_WG2_P) {
    if constexpr (BOOK == trellis::BOOK_Q7X) {
        if (pt.ek == 3u) pf_down_wg2_run<3u, BOOK>(PF_DN_WG2_A);
        else if (pt.ek == 4u) pf_down_wg2_run<4u, BOOK>(PF_DN_WG2_A);
        else if (pt.ek == 5u) pf_down_wg2_run<5u, BOOK>(PF_DN_WG2_A);
        else __trap();
        return;
    }
    if (pt.ek == 4u) pf_down_wg2_run<4u, BOOK>(PF_DN_WG2_A);
    else if (pt.ek == 6u) pf_down_wg2_run<6u, BOOK>(PF_DN_WG2_A);
    else if (pt.ek == 8u) pf_down_wg2_run<8u, BOOK>(PF_DN_WG2_A);
    else __trap();
}

#endif

#endif  // TESSERA_CUDA && PF_WG2
