// Streaming flush-and-zero epilogue, M-chunking, and F32 W2 epilogue.
#if defined(TESSERA_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

static __device__ __forceinline__ uint4 mx4_ld_cs4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint2 mx4_ld_cs2(const void* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
static __device__ __forceinline__ void mx4_st_cs4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
static __device__ __forceinline__ u32 mx4_add_bf2(u32 a, u32 b) {
    return mma::f32x2_to_bf16x2(__uint_as_float(a << 16u) + __uint_as_float(b << 16u),
                                __uint_as_float(a & 0xFFFF0000u) + __uint_as_float(b & 0xFFFF0000u));
}
static __device__ __forceinline__ u32 mx4_add_bf2_f2(u32 s, u32 b0, u32 b1) {
    return mma::f32x2_to_bf16x2(__uint_as_float(s << 16u) + __uint_as_float(b0),
                                __uint_as_float(s & 0xFFFF0000u) + __uint_as_float(b1));
}

// Reads threadIdx.x without hoisting across register-heavy loops.
static __device__ __forceinline__ u32 mx4_fresh_tid() {
    u32 t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

// Finds sorted expert picks in `[tok_lo, tok_hi)`.
static __device__ __forceinline__ u32 mx4_lower_bound(
    const u32* perm, u32 start0, u32 l, u32 r, u64 target) {
    while (l < r) {
        u32 mid = (l + r) >> 1u;
        if (u64(__ldg(perm + start0 + mid)) < target) l = mid + 1u;
        else r = mid;
    }
    return l;
}

static __device__ __forceinline__ void mx4_perm_range(
    const u32* perm, u32 start0, u32 e_tok, u32 tok_lo, u32 tok_hi, u32 out_rows, u32 top_k,
    u32& lo, u32& hi) {
    lo = 0u;
    hi = e_tok;
    if (tok_hi == 0u || (tok_lo == 0u && tok_hi >= out_rows)) return;
    if (tok_lo > 0u) lo = mx4_lower_bound(perm, start0, 0u, e_tok, u64(tok_lo) * u64(top_k));
    if (tok_hi < out_rows) hi = mx4_lower_bound(perm, start0, lo, e_tok, u64(tok_hi) * u64(top_k));
}

// Writes scaled F32 epilogue tiles with coalesced v4.f32 reductions.
template <u32 BN, u32 BM, u32 MI>
static __device__ __forceinline__ void mx4_dmr_emit_ep_f32(
    float (&ep_f32)[16][BN + 4u], const u32 (&rows)[BM], const float (&ep_g)[BM],
    const float acc[MI][4][4], float* out_ptr, u32 m0, u32 n0, u32 n, u32 n_tok,
    u32 m_mask, bool more_iters) {
    constexpr u32 WN_SH = (BN == 256u) ? 3u : 2u, WN_MSK = (1u << WN_SH) - 1u;
    constexpr u32 V4_SH = (BN == 256u) ? 6u : 5u, V4_MSK = (1u << V4_SH) - 1u;
    u32 te = mx4_fresh_tid(), warp = te >> 5u, lane = te & 31u;
    u32 wm_e = warp >> WN_SH, wn = warp & WN_MSK, g = lane >> 2u, t4 = lane & 3u;
    bool v4_ok = (reinterpret_cast<u64>(out_ptr) & 15ull) == 0ull;
    u32 r0 = te >> V4_SH, c4 = (te & V4_MSK) << 2u;
#pragma unroll
    for (u32 mi = 0u; mi < MI; mi++) {
        if (m0 + (mi << 4u) >= n_tok) break;
#pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            if ((m_mask >> mi) & 1u) {
                u32 lr = (wm_e << 3u) + g, lm = (((wm_e * MI) + mi) << 4u) + (half << 3u) + g;
                if (m0 + lm < n_tok) {
                    float gv = ep_g[lm];
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ni++) {
                        u32 c = (wn << 5u) + (ni << 3u) + (t4 << 1u);
                        *reinterpret_cast<float2*>(&ep_f32[lr][c]) = make_float2(
                            acc[mi][ni][half << 1u] * gv, acc[mi][ni][(half << 1u) | 1u] * gv);
                    }
                }
            }
            prim::block_sync();
#pragma unroll
            for (u32 p = 0u; p < 2u; p++) {
                u32 lm = (((p * MI) + mi) << 4u) + (half << 3u) + r0;
                if (m0 + lm < n_tok) {
                    u64 rbo = u64(rows[lm]) * u64(n) + u64(n0) + u64(c4);
                    float4 v = *reinterpret_cast<const float4*>(&ep_f32[(p << 3u) + r0][c4]);
                    if (v4_ok) {
                        asm volatile("red.global.v4.f32.add [%0], {%1,%2,%3,%4};"
                                     :: "l"(out_ptr + rbo), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                                     : "memory");
                    } else {
                        atomicAdd(out_ptr + rbo, v.x); atomicAdd(out_ptr + rbo + 1u, v.y);
                        atomicAdd(out_ptr + rbo + 2u, v.z); atomicAdd(out_ptr + rbo + 3u, v.w);
                    }
                }
            }
            if (half == 0u || mi + 1u < MI || more_iters) prim::block_sync();
        }
    }
}

// Flushes one `(M_chunk, N_slab)` tile with streaming stores.
template <bool OUT_F32>
static __device__ __forceinline__ void mx4_flush_slab(
    void* slab_ptr, void* out_ptr, const void* bias, u32 bias_mode,
    u32 rows, u32 cur_n, u32 full_n, u32 n_off, u32 tok_lo, u32 slab_v4_total, bool zero_slab) {
    u32 v4_row = cur_n >> (OUT_F32 ? 2u : 3u);
    u64 idx = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 active_v4 = u64(rows) * v4_row;
    if (idx < active_v4) {
        u32 r, c4;
        if (active_v4 <= 0xFFFFFFFFull) {
            u32 idx32 = static_cast<u32>(idx);
            r = idx32 / v4_row;
            c4 = idx32 - r * v4_row;
        } else {
            r = static_cast<u32>(idx / v4_row);
            c4 = static_cast<u32>(idx - u64(r) * v4_row);
        }
        uint4 sv = zero_slab ? reinterpret_cast<const uint4*>(slab_ptr)[idx]
                             : mx4_ld_cs4(reinterpret_cast<const uint4*>(slab_ptr) + idx);
        if (zero_slab) reinterpret_cast<uint4*>(slab_ptr)[idx] = make_uint4(0u, 0u, 0u, 0u);
        u64 dst_i = ((u64(tok_lo + r) * full_n + n_off) >> (OUT_F32 ? 2u : 3u)) + c4;
        uint4 res = sv;
        if (bias_mode != 0u) {
            if constexpr (OUT_F32) {
                if (bias_mode == 1u) {
                    uint4 bv = mx4_ld_cs4(reinterpret_cast<const uint4*>(bias) + dst_i);
                    res = make_uint4(
                        __float_as_uint(__uint_as_float(sv.x) + __uint_as_float(bv.x)),
                        __float_as_uint(__uint_as_float(sv.y) + __uint_as_float(bv.y)),
                        __float_as_uint(__uint_as_float(sv.z) + __uint_as_float(bv.z)),
                        __float_as_uint(__uint_as_float(sv.w) + __uint_as_float(bv.w)));
                } else {
                    uint2 h = mx4_ld_cs2(reinterpret_cast<const uint2*>(bias) + dst_i);
                    res = make_uint4(
                        __float_as_uint(__uint_as_float(sv.x) + __uint_as_float(h.x << 16u)),
                        __float_as_uint(__uint_as_float(sv.y) + __uint_as_float(h.x & 0xFFFF0000u)),
                        __float_as_uint(__uint_as_float(sv.z) + __uint_as_float(h.y << 16u)),
                        __float_as_uint(__uint_as_float(sv.w) + __uint_as_float(h.y & 0xFFFF0000u)));
                }
            } else if (bias_mode == 2u) {
                uint4 bv = mx4_ld_cs4(reinterpret_cast<const uint4*>(bias) + dst_i);
                res = make_uint4(mx4_add_bf2(sv.x, bv.x), mx4_add_bf2(sv.y, bv.y),
                                 mx4_add_bf2(sv.z, bv.z), mx4_add_bf2(sv.w, bv.w));
            } else {
                const uint4* bp = reinterpret_cast<const uint4*>(bias) + (dst_i << 1u);
                uint4 ba = mx4_ld_cs4(bp), bb = mx4_ld_cs4(bp + 1ull);
                res = make_uint4(mx4_add_bf2_f2(sv.x, ba.x, ba.y), mx4_add_bf2_f2(sv.y, ba.z, ba.w),
                                 mx4_add_bf2_f2(sv.z, bb.x, bb.y), mx4_add_bf2_f2(sv.w, bb.z, bb.w));
            }
        }
        mx4_st_cs4(reinterpret_cast<uint4*>(out_ptr) + dst_i, res);
    } else if (!zero_slab && idx < u64(slab_v4_total)) {
        (void)mx4_ld_cs4(reinterpret_cast<const uint4*>(slab_ptr) + idx);
    }
}

#endif
