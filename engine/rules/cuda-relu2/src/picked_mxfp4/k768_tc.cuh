// Pre-scaled BF16 TC and TMA helpers for K=768 grouped MXFP4.

#if defined(TESSERA_CUDA) && defined(MX4_K768) && MX4_K768 == 1 && \
    defined(MX4_K768_TC) && MX4_K768_TC == 1 && \
    (!defined(MX4_ONLY_KIND) || MX4_ONLY_KIND == 5)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

namespace {

template <u32 X_ROWS>
struct alignas(16) K768TcSmem {
    u32 w[2][1636];
    u16 x[X_ROWS][768];
    float red[4][8][16];
    u64 xoff[32];
    u32 rid[32];
    u64 mbar[2];
};

static_assert(sizeof(K768TcSmem<8u>) == 27824u, "k768 tc8 smem");
static_assert(sizeof(K768TcSmem<16u>) == 40112u, "k768 tc16 smem");

TESSERA_FN bool k768_fast_eb(u32 eb) {
    return eb == 0u || (eb >= 2u && eb <= 142u);
}

// Loads and transposes one 17-byte block for m16n8k16.
TESSERA_FN void k768_load_blk(
    const u32* sm_w, const u8* sm_w8, u32 r, u32 rem_rows, u32 blk, u32 g, u32 t,
    u32& q_out, u32& eb_out) {
    bool ok = (r < rem_rows);
    u32 bo = r * 408u + blk * 17u;
    u32 q_off = bo + 1u;
    u32 wb = q_off >> 2u;
    u32 sh = (q_off & 3u) << 3u;
    u32 cur = ok ? sm_w[wb + t] : 0u;
    u32 tail = (ok && sh != 0u && t == 3u) ? sm_w[wb + 4u] : 0u;
    u32 eb_t0 = (ok && t == 0u) ? (sh ? ((cur >> (sh - 8u)) & 0xFFu) : u32(sm_w8[bo])) : 0u;
    eb_out = __shfl_sync(0xFFFFFFFFu, eb_t0, g << 2u);
    u32 nxt = __shfl_down_sync(0xFFFFFFFFu, cur, 1u);
    if (t == 3u) nxt = tail;
    u32 v = sh ? __funnelshift_r(cur, nxt, sh) : cur;
    u32 p1 = __shfl_xor_sync(0xFFFFFFFFu, v, 1u);
    u32 u = (t & 1u) ? __byte_perm(p1, v, 0x7351u) : __byte_perm(v, p1, 0x6240u);
    u32 p2 = __shfl_xor_sync(0xFFFFFFFFu, u, 2u);
    q_out = (t & 2u) ? __byte_perm(p2, u, 0x7632u) : __byte_perm(u, p2, 0x5410u);
}

// Decodes eight E2M1 nibbles to optionally pre-scaled BF16x2.
TESSERA_FN void k768_e2m1_bf16(
    u32 q, u32 eb, bool pre_scale, u32& b0, u32& b1, u32& b2, u32& b3) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200) && !defined(MX4_FORCE_ALU)
    u32 s = pre_scale ? ((eb == 0u) ? 0u : (((eb + 112u) << 7u) * 0x00010001u)) : 0x77807780u;
    auto cvt = [s](u32 h) -> u32 {
        u32 t = (h & 0x80008000u) | ((h >> 3u) & 0x0FFF0FFFu), r;
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(t), "r"(s));
        return r;
    };
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 x0, x1, x2, x3; mov.b32 {x0, x1, x2, x3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, x0; cvt.rn.f16x2.e2m1x2 %1, x1; "
        "cvt.rn.f16x2.e2m1x2 %2, x2; cvt.rn.f16x2.e2m1x2 %3, x3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    b0 = cvt(h0);
    b1 = cvt(h1);
    b2 = cvt(h2);
    b3 = cvt(h3);
#else
    float sc = pre_scale ? mx4_e8m0(eb) : 1.0f;
    auto cvt2 = [sc](u32 byte) -> u32 {
        return mma::f32x2_to_bf16x2(prim::from_e2m1(byte & 0xFu) * sc,
                                    prim::from_e2m1((byte >> 4u) & 0xFu) * sc);
    };
    b0 = cvt2(q & 0xFFu);
    b1 = cvt2((q >> 8u) & 0xFFu);
    b2 = cvt2((q >> 16u) & 0xFFu);
    b3 = cvt2(q >> 24u);
#endif
}

template <u32 X_ROWS>
TESSERA_FN void k768_load_x(
    u16 (&sm_x)[X_ROWS][768], const mma::x_t* __restrict__ x, const u64* sm_xoff,
    u32 row_base, u32 slab_nr, u32 tid) {
    u32 total = slab_nr * 96u;
    for (u32 idx = tid; idx < total; idx += MX4_GRP_THREADS) {
        u32 r = idx / 96u;
        u32 c8 = idx - r * 96u;
        u32 sw_col = (c8 ^ (r & 7u)) << 3u;
        const mma::x_t* src = x + sm_xoff[row_base + r] + (u64(c8) << 3u);
#if defined(X_BF16)
        *reinterpret_cast<uint4*>(&sm_x[r][sw_col]) = __ldg(reinterpret_cast<const uint4*>(src));
#else
        float4 a = __ldg(reinterpret_cast<const float4*>(src));
        float4 b = __ldg(reinterpret_cast<const float4*>(src + 4u));
        *reinterpret_cast<uint4*>(&sm_x[r][sw_col]) = make_uint4(
            mma::f32x2_to_bf16x2(a.x, a.y), mma::f32x2_to_bf16x2(a.z, a.w),
            mma::f32x2_to_bf16x2(b.x, b.y), mma::f32x2_to_bf16x2(b.z, b.w));
#endif
    }
}

template <u32 NT, u32 X_ROWS>
TESSERA_FN void k768_tc_step(
    const u32* sm_w, const u16 (&sm_x)[X_ROWS][768], u32 rem_rows, u32 slab_nr,
    u32 warp, u32 lane, float acc[NT][4]) {
    const u8* sm_w8 = reinterpret_cast<const u8*>(sm_w);
    u32 g = lane >> 2u, t = lane & 3u, lr = lane & 7u, lq = lane & 24u;
    u32 blk0 = warp * 6u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        acc[ti][0] = 0.0f;
        acc[ti][1] = 0.0f;
        acc[ti][2] = 0.0f;
        acc[ti][3] = 0.0f;
    }
#pragma unroll 1
    for (u32 bi = 0u; bi < 6u; bi++) {
        u32 blk = blk0 + bi, q0, q8, eb0, eb8;
        k768_load_blk(sm_w, sm_w8, g, rem_rows, blk, g, t, q0, eb0);
        k768_load_blk(sm_w, sm_w8, g + 8u, rem_rows, blk, g, t, q8, eb8);
        bool f0 = k768_fast_eb(eb0), f8 = k768_fast_eb(eb8);
        bool all_fast = (__all_sync(0xFFFFFFFFu, f0 && f8) != 0);
        u32 a0[4], a1[4];
        k768_e2m1_bf16(q0, eb0, f0, a0[0], a0[2], a1[0], a1[2]);
        k768_e2m1_bf16(q8, eb8, f8, a0[1], a0[3], a1[1], a1[3]);
        u32 k0 = blk << 5u;
        if (all_fast) {
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                u32 tr = (ti << 3u) + lr;
                if (tr >= slab_nr) tr = 0u;
                u32 bx[4];
                mma::ldmatrix_x4(bx, &sm_x[tr][(k0 + lq) ^ ((tr & 7u) << 3u)]);
                mma::mma_bf16_m16n8k16(acc[ti], a0, bx);
                mma::mma_bf16_m16n8k16(acc[ti], a1, bx + 2u);
            }
        } else {
            float sc0 = f0 ? 1.0f : mx4_e8m0(eb0);
            float sc8 = f8 ? 1.0f : mx4_e8m0(eb8);
#pragma unroll
            for (u32 ti = 0u; ti < NT; ti++) {
                u32 tr = (ti << 3u) + lr;
                if (tr >= slab_nr) tr = 0u;
                u32 bx[4];
                mma::ldmatrix_x4(bx, &sm_x[tr][(k0 + lq) ^ ((tr & 7u) << 3u)]);
                float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma::mma_bf16_m16n8k16(p, a0, bx);
                mma::mma_bf16_m16n8k16(p, a1, bx + 2u);
                acc[ti][0] = fmaf(sc0, p[0], acc[ti][0]);
                acc[ti][1] = fmaf(sc0, p[1], acc[ti][1]);
                acc[ti][2] = fmaf(sc8, p[2], acc[ti][2]);
                acc[ti][3] = fmaf(sc8, p[3], acc[ti][3]);
            }
        }
    }
}

template <u32 NT>
TESSERA_FN void k768_tc_emit(
    float (&sm_red)[4][8][16], const u32* sm_rid, mma::y_t* __restrict__ out,
    const float acc[NT][4], u32 row_base, u32 slab_nr, u32 burst_col0, u32 rem_rows,
    u32 n, u32 tid, u32 warp, u32 lane) {
    u32 g = lane >> 2u, t = lane & 3u, t0 = t << 1u;
    u32 rr = tid >> 4u, cc = tid & 15u;
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 base_r = ti << 3u;
        u32 r_end = (slab_nr > base_r) ? min(8u, slab_nr - base_r) : 0u;
        if (r_end == 0u) break;
        sm_red[warp][t0][g] = acc[ti][0];
        sm_red[warp][t0 + 1u][g] = acc[ti][1];
        sm_red[warp][t0][g + 8u] = acc[ti][2];
        sm_red[warp][t0 + 1u][g + 8u] = acc[ti][3];
        prim::block_sync();
        float y = 0.0f;
        if (rr < r_end && cc < rem_rows) {
            float s = (sm_red[0][rr][cc] + sm_red[1][rr][cc]) +
                      (sm_red[2][rr][cc] + sm_red[3][rr][cc]);
            y = mx4_finish(s);
        }
        float y1 = __shfl_down_sync(0xFFFFFFFFu, y, 1u);
        if (rr < r_end && (cc & 1u) == 0u && cc < rem_rows) {
            u64 out_off = u64(sm_rid[row_base + base_r + rr]) * u64(n) + u64(burst_col0 + cc);
            if (cc + 1u < rem_rows) {
                mx4_store_pair(out, out_off, y, y1);
            } else {
                mma::store_y(out, out_off, y);
            }
        }
        if (ti + 1u < NT && base_r + 8u < slab_nr) prim::block_sync();
    }
}

template <u32 X_ROWS>
TESSERA_FN void k768_tc_slab(
    K768TcSmem<X_ROWS>& sm, mma::y_t* __restrict__ out, const u32* sm_w, u32 row_base,
    u32 slab_nr, u32 burst_col0, u32 rem_rows, u32 n, u32 tid, u32 warp, u32 lane) {
    if (slab_nr <= 8u) {
        float acc[1][4];
        k768_tc_step<1u, X_ROWS>(sm_w, sm.x, rem_rows, slab_nr, warp, lane, acc);
        k768_tc_emit<1u>(sm.red, sm.rid, out, acc, row_base, slab_nr, burst_col0, rem_rows, n, tid,
                         warp, lane);
    } else {
        float acc[2][4];
        k768_tc_step<2u, X_ROWS>(sm_w, sm.x, rem_rows, slab_nr, warp, lane, acc);
        k768_tc_emit<2u>(sm.red, sm.rid, out, acc, row_base, slab_nr, burst_col0, rem_rows, n, tid,
                         warp, lane);
    }
}

// Fast FMA for nr=1 avoiding F2F on sm_120+.
TESSERA_FN float k768_nr1_fma(u32 q, u32 eb, float4 xa, float4 xb, float acc) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200) && !defined(MX4_FORCE_ALU)
    if (k768_fast_eb(eb)) {
        u32 b0, b1, b2, b3;
        k768_e2m1_bf16(q, eb, true, b0, b1, b2, b3);
        float4 wa = make_float4(__uint_as_float(b0 << 16u), __uint_as_float(b0 & 0xFFFF0000u),
                                __uint_as_float(b1 << 16u), __uint_as_float(b1 & 0xFFFF0000u));
        float4 wb = make_float4(__uint_as_float(b2 << 16u), __uint_as_float(b2 & 0xFFFF0000u),
                                __uint_as_float(b3 << 16u), __uint_as_float(b3 & 0xFFFF0000u));
        acc = mx4_fma_w4_x4(wa, xa, acc);
        return mx4_fma_w4_x4(wb, xb, acc);
    }
#endif
    return mx4_fma_q8(q, mx4_e8m0(eb), xa, xb, acc);
}

// Double-buffered 1D TMA or sync burst driver for K=768.
template <u32 X_ROWS, typename Prep, typename Body>
TESSERA_FN void k768_burst_loop(
    K768TcSmem<X_ROWS>& sm, const u8* __restrict__ cta_wp, u32 n_bursts, u32 n, u32 cta_col0,
    u32 tid, u64 pol, Prep&& prep, Body&& body) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    bool use_tma = ((reinterpret_cast<u64>(cta_wp) & 15ull) == 0ull) && ((n & 1u) == 0u);
    u64 tma_pol = use_tma ? matmul::tma_pol(MX4_EVICT == 0) : 0ull;
    if (use_tma && tid == 0u) {
        matmul::tma_init2(sm.mbar);
        matmul::tma_issue(sm.w[0], cta_wp, min(16u, n - cta_col0) * 408u, &sm.mbar[0], tma_pol);
    }
#else
    constexpr bool use_tma = false;
#endif
    prep(use_tma);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    u32 ph0 = 0u, ph1 = 0u;
#endif
#pragma unroll 1
    for (u32 b = 0u; b < n_bursts; b++) {
        u32 burst_col0 = cta_col0 + (b << 4u);
        u32 rem_rows = min(16u, n - burst_col0);
        u32 st = use_tma ? (b & 1u) : 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (use_tma) {
            matmul::mbar_wait(&sm.mbar[st], (st == 0u) ? ph0 : ph1);
            if (st == 0u) ph0 ^= 1u; else ph1 ^= 1u;
            prim::block_sync();
            if (b + 1u < n_bursts && tid == 0u) {
                u32 nb_col0 = cta_col0 + ((b + 1u) << 4u);
                matmul::tma_issue(sm.w[st ^ 1u], cta_wp + u64(b + 1u) * (16ull * 408ull),
                                  min(16u, n - nb_col0) * 408u, &sm.mbar[st ^ 1u], tma_pol);
            }
        } else
#endif
        {
            mx4_cta_load_burst16(sm.w[0], cta_wp + u64(b) * (16ull * 408ull), rem_rows, tid, pol);
            prim::block_sync();
        }
        body(b, sm.w[st], burst_col0, rem_rows);
        if (!use_tma && b + 1u < n_bursts) prim::block_sync();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (use_tma) {
        prim::block_sync();
        if (tid == 0u) matmul::tma_inval2(sm.mbar);
    }
#endif
}

template <u32 X_ROWS>
TESSERA_FN void k768_tc_nr1(
    K768TcSmem<X_ROWS>& sm, const mma::x_t* __restrict__ x, const u8* __restrict__ cta_wp,
    mma::y_t* __restrict__ out, u32 row, u64 xoff, u32 n_bursts, u32 n, u32 cta_col0, u32 tid,
    u32 warp, u32 lane, u64 pol) {
    u32 lb = lane >> 2u, sub_off = 1u + ((lane & 3u) << 2u), sh = ((lb + 1u) & 3u) << 3u;
#if defined(X_BF16)
    uint4 xr[3];
#else
    float4 xa_reg[3], xb_reg[3];
#endif
    u64 out_row_base = u64(row) * u64(n);
    auto prep = [&](bool use_tma) {
#if defined(X_BF16)
#pragma unroll
        for (u32 step = 0u; step < 3u; step++) {
            xr[step] =
                __ldg(reinterpret_cast<const uint4*>(x + xoff + (u64(step) << 8u) + u64(lane << 3u)));
        }
#else
#pragma unroll
        for (u32 step = 0u; step < 3u; step++) {
            const mma::x_t* xp = x + xoff + (u64(step) << 8u) + u64(lane << 3u);
            xa_reg[step] = __ldg(reinterpret_cast<const float4*>(xp));
            xb_reg[step] = __ldg(reinterpret_cast<const float4*>(xp + 4u));
        }
#endif
        if (use_tma) prim::block_sync();
    };
    auto body = [&](u32, const u32* sm_w, u32 burst_col0, u32) {
#pragma unroll 1
        for (u32 p = 0u; p < 2u; p++) {
            u32 local_row0 = (warp << 2u) + (p << 1u);
            u32 col = burst_col0 + local_row0;
            if (col < n) {
                const u32* sm_p = sm_w + local_row0 * 102u;
                const u8* s8 = reinterpret_cast<const u8*>(sm_p);
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (u32 step = 0u; step < 3u; step++) {
                    u32 bo0 = ((step << 3u) + lb) * 17u, wi0 = (bo0 + sub_off) >> 2u;
#if defined(X_BF16)
                    uint4 h = xr[step];
                    float4 xa = make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                                            __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
                    float4 xb = make_float4(__uint_as_float(h.z << 16u), __uint_as_float(h.z & 0xFFFF0000u),
                                            __uint_as_float(h.w << 16u), __uint_as_float(h.w & 0xFFFF0000u));
#else
                    float4 xa = xa_reg[step], xb = xb_reg[step];
#endif
                    acc0 = k768_nr1_fma(mx4_ld_sm1(sm_p, wi0, sh), s8[bo0], xa, xb, acc0);
                    acc1 = k768_nr1_fma(mx4_ld_sm1(sm_p, wi0 + 102u, sh), s8[bo0 + 408u], xa, xb, acc1);
                }
                float s0 = lu_warp_sum(acc0), s1 = lu_warp_sum(acc1);
                if (lane == 0u) {
                    u64 out_base = out_row_base + u64(col);
                    if (col + 1u < n) mx4_store_pair(out, out_base, mx4_finish(s0), mx4_finish(s1));
                    else mma::store_y(out, out_base, mx4_finish(s0));
                }
            }
        }
    };
    k768_burst_loop<X_ROWS>(sm, cta_wp, n_bursts, n, cta_col0, tid, pol, prep, body);
}

// Runs 1D TMA double-buffered K=768 grouped matmul on BF16 TC.
template <u32 X_ROWS>
TESSERA_FN void k768_tc_run(
    K768TcSmem<X_ROWS>& sm, const mma::x_t* __restrict__ x, const u8* __restrict__ cta_wp,
    const u32* __restrict__ order, mma::y_t* __restrict__ out, u32 start, u32 nr, u32 n_bursts,
    u32 n, u32 repeat, u32 cta_col0, u32 tid, u32 warp, u32 lane, u64 pol) {
    if (nr == 1u) {
        u32 row = __ldg(order + start);
        k768_tc_nr1<X_ROWS>(sm, x, cta_wp, out, row, u64(row / repeat) * 768ull, n_bursts, n,
                            cta_col0, tid, warp, lane, pol);
        return;
    }
    auto prep = [&](bool) {
        if (tid < nr) {
            u32 row = __ldg(order + start + tid);
            sm.rid[tid] = row;
            sm.xoff[tid] = u64(row / repeat) * 768ull;
        }
        prim::block_sync();
        k768_load_x<X_ROWS>(sm.x, x, sm.xoff, 0u, min(nr, X_ROWS), tid);
        prim::block_sync();
    };
    auto body = [&](u32 b, const u32* sm_w, u32 burst_col0, u32 rem_rows) {
        if (nr <= X_ROWS) {
            k768_tc_slab<X_ROWS>(sm, out, sm_w, 0u, nr, burst_col0, rem_rows, n, tid, warp, lane);
        } else {
            u32 first = b & 1u;
            u32 r_a = first ? X_ROWS : 0u;
            u32 nr_a = first ? (nr - X_ROWS) : X_ROWS;
            u32 r_b = first ? 0u : X_ROWS;
            u32 nr_b = first ? X_ROWS : (nr - X_ROWS);
            k768_tc_slab<X_ROWS>(sm, out, sm_w, r_a, nr_a, burst_col0, rem_rows, n, tid, warp, lane);
            prim::block_sync();
            k768_load_x<X_ROWS>(sm.x, x, sm.xoff, r_b, nr_b, tid);
            prim::block_sync();
            k768_tc_slab<X_ROWS>(sm, out, sm_w, r_b, nr_b, burst_col0, rem_rows, n, tid, warp, lane);
        }
    };
    k768_burst_loop<X_ROWS>(sm, cta_wp, n_bursts, n, cta_col0, tid, pol, prep, body);
}

}  // namespace

// Expert-grouped K=768 BF16 TC and TMA MXFP4 matmul.
extern "C" __global__ __launch_bounds__(MX4_GRP_THREADS, MX4_GRP_BLK) void
cuda_picked_mxfp4_grp4_k768(const mma::x_t* __restrict__ x, const u8* __restrict__ w,
                            const u32* __restrict__ meta, mma::y_t* __restrict__ out, u32 n, u32 k,
                            u32 count, u32 stride, u32 offset, u32 repeat, u32 max_tiles) {
    TESSERA_PDL();
    (void)k;
#if defined(MX4_K768_XROWS) && MX4_K768_XROWS <= 8
    constexpr u32 TC_XROWS = 8u;
#else
    constexpr u32 TC_XROWS = 16u;
#endif
    __shared__ K768TcSmem<TC_XROWS> sm_tc;
    u32 tile_idx = blockIdx.y;
    if (tile_idx >= meta[0]) return;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 cta_col0 = blockIdx.x * MX4_K768_GRP_COLS;
    u32 e = meta[1u + 3u * tile_idx];
    u32 start = meta[2u + 3u * tile_idx];
    u32 nr = meta[3u + 3u * tile_idx];
    const u32* order = meta + 1u + 3u * max_tiles;
    if (e == count) {
        if (cta_col0 < n) {
            u32 cta_cols = min(MX4_K768_GRP_COLS, n - cta_col0);
            for (u32 r = 0u; r < nr; r++) {
                u32 row = __ldg(order + start + r);
                if (tid < cta_cols) {
                    mma::store_y(out, u64(row) * u64(n) + u64(cta_col0 + tid), 0.0f);
                }
            }
        }
        return;
    }
    if (cta_col0 >= n) return;
    u32 cta_cols = min(MX4_K768_GRP_COLS, n - cta_col0);
    u32 n_bursts = (cta_cols + 15u) >> 4u;
    u64 w_row0 = u64(e) * u64(stride) + u64(offset) + u64(cta_col0);
    const u8* cta_wp = w + w_row0 * 408ull;
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && MX4_EVICT >= 1) || MX4_EVICT == 1
    u64 pol = lu_evict_pol();
#else
    u64 pol = 0ull;
#endif
    k768_tc_run<TC_XROWS>(sm_tc, x, cta_wp, order, out, start, nr, n_bursts, n, repeat, cta_col0,
                          tid, warp, lane, pol);
}

#endif
#endif
