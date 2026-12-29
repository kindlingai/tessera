// Native Metal decode and MMA kernels for stacked matmuls.

static inline float st_bf16_to_f32(ushort u) { return as_type<float>(uint(u) << 16u); }

static inline ushort st_f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
    return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static inline float st_load1_dyn(const device uchar* p, ulong idx, uint fmt) {
    if (fmt == 0u) return reinterpret_cast<const device float*>(p)[idx];
    if (fmt == 1u) return st_bf16_to_f32(reinterpret_cast<const device ushort*>(p)[idx]);
    return float(reinterpret_cast<const device half*>(p)[idx]);
}

static inline float4 st_load4_dyn(const device uchar* p, ulong idx, uint fmt) {
    if (fmt == 0u) return float4(*reinterpret_cast<const device packed_float4*>(reinterpret_cast<const device float*>(p) + idx));
    if (fmt == 1u) {
        ushort4 v = ushort4(*reinterpret_cast<const device packed_ushort4*>(reinterpret_cast<const device ushort*>(p) + idx));
        return float4(st_bf16_to_f32(v.x), st_bf16_to_f32(v.y), st_bf16_to_f32(v.z), st_bf16_to_f32(v.w));
    }
    return float4(half4(*reinterpret_cast<const device packed_half4*>(reinterpret_cast<const device half*>(p) + idx)));
}

static inline void st_store1_dyn(device uchar* p, ulong idx, float v, uint fmt) {
    if (fmt == 0u) reinterpret_cast<device float*>(p)[idx] = v;
    else if (fmt == 1u) reinterpret_cast<device ushort*>(p)[idx] = st_f32_to_bf16(v);
    else reinterpret_cast<device half*>(p)[idx] = half(v);
}

static inline void st_store2_dyn(device uchar* p, ulong idx, float2 v, uint fmt) {
    if (fmt == 0u) *reinterpret_cast<device packed_float2*>(reinterpret_cast<device float*>(p) + idx) = packed_float2(v);
    else if (fmt == 1u) *reinterpret_cast<device packed_ushort2*>(reinterpret_cast<device ushort*>(p) + idx) = packed_ushort2(st_f32_to_bf16(v.x), st_f32_to_bf16(v.y));
    else *reinterpret_cast<device packed_half2*>(reinterpret_cast<device half*>(p) + idx) = packed_half2(half2(v));
}

static inline void st_store4_dyn(device uchar* p, ulong idx, float4 v, uint fmt) {
    if (fmt == 0u) *reinterpret_cast<device packed_float4*>(reinterpret_cast<device float*>(p) + idx) = packed_float4(v);
    else if (fmt == 1u) *reinterpret_cast<device packed_ushort4*>(reinterpret_cast<device ushort*>(p) + idx) = packed_ushort4(st_f32_to_bf16(v.x), st_f32_to_bf16(v.y), st_f32_to_bf16(v.z), st_f32_to_bf16(v.w));
    else *reinterpret_cast<device packed_half4*>(reinterpret_cast<device half*>(p) + idx) = packed_half4(half4(v));
}

template <uint FMT>
static inline float st_w_load1(const device uchar* p, ulong idx) {
    if constexpr (FMT == 0u) return reinterpret_cast<const device float*>(p)[idx];
    else if constexpr (FMT == 1u) return st_bf16_to_f32(reinterpret_cast<const device ushort*>(p)[idx]);
    else if constexpr (FMT == 2u) return float(reinterpret_cast<const device half*>(p)[idx]);
    else return FP8_LUT[p[idx]];
}

template <uint FMT>
static inline float2 st_w_load2(const device uchar* p, ulong idx) {
    if constexpr (FMT == 0u) return float2(*reinterpret_cast<const device packed_float2*>(reinterpret_cast<const device float*>(p) + idx));
    else if constexpr (FMT == 1u) { ushort2 v = ushort2(*reinterpret_cast<const device packed_ushort2*>(reinterpret_cast<const device ushort*>(p) + idx)); return float2(st_bf16_to_f32(v.x), st_bf16_to_f32(v.y)); }
    else if constexpr (FMT == 2u) return float2(half2(*reinterpret_cast<const device packed_half2*>(reinterpret_cast<const device half*>(p) + idx)));
    else { uchar2 v = uchar2(*reinterpret_cast<const device packed_uchar2*>(p + idx)); return float2(FP8_LUT[v.x], FP8_LUT[v.y]); }
}

template <uint FMT>
static inline float4 st_w_load4(const device uchar* p, ulong idx) {
    if constexpr (FMT == 0u) return float4(*reinterpret_cast<const device packed_float4*>(reinterpret_cast<const device float*>(p) + idx));
    else if constexpr (FMT == 1u) { ushort4 v = ushort4(*reinterpret_cast<const device packed_ushort4*>(reinterpret_cast<const device ushort*>(p) + idx)); return float4(st_bf16_to_f32(v.x), st_bf16_to_f32(v.y), st_bf16_to_f32(v.z), st_bf16_to_f32(v.w)); }
    else if constexpr (FMT == 2u) return float4(half4(*reinterpret_cast<const device packed_half4*>(reinterpret_cast<const device half*>(p) + idx)));
    else { uchar4 v = uchar4(*reinterpret_cast<const device packed_uchar4*>(p + idx)); return float4(FP8_LUT[v.x], FP8_LUT[v.y], FP8_LUT[v.z], FP8_LUT[v.w]); }
}

// Decode non-transposed stacked weights with 2 columns per warp.
template <uint W_FMT>
static inline void st_dec_nt_body(
    const device uchar* x, const device uchar* w, device uchar* out,
    uint batches, uint rows, uint n, uint k,
    uint block, uint first, uint col_step, uint flags,
    uint x_b_stride, uint x_r_stride, uint o_b_stride, uint o_r_stride,
    uint2 tgid, uint tid) {
    uint batch = tgid.y;
    if (batch >= batches) return;
    uint wid = tid >> 5u, lane = tid & 31u, c0 = tgid.x * 8u + wid * 2u, c1 = c0 + 1u;
    if (c0 >= n) return;
    bool has1 = c1 < n;
    uint x_fmt = flags & 3u, o_fmt = (flags >> 2u) & 3u, k4 = k & ~3u;
    ulong w_base = ulong(batch) * ulong(block) + ulong(first);
    ulong wb0 = w_base + ulong(c0) * ulong(col_step), wb1 = w_base + ulong(c1) * ulong(col_step);
    ulong x_base = ulong(batch) * ulong(x_b_stride), o_base = ulong(batch) * ulong(o_b_stride);
    ulong xrs = ulong(x_r_stride), ors = ulong(o_r_stride);

    if (rows == 1u) {
        float a0 = 0.0f, a1 = 0.0f;
        for (uint i = lane * 4u; i < k4; i += 128u) {
            float4 xv = st_load4_dyn(x, x_base + i, x_fmt);
            a0 += dot(xv, st_w_load4<W_FMT>(w, wb0 + i));
            if (has1) a1 += dot(xv, st_w_load4<W_FMT>(w, wb1 + i));
        }
        if (lane == 0u) for (uint i = k4; i < k; ++i) {
            float xv = st_load1_dyn(x, x_base + i, x_fmt);
            a0 += xv * st_w_load1<W_FMT>(w, wb0 + i);
            if (has1) a1 += xv * st_w_load1<W_FMT>(w, wb1 + i);
        }
        a0 = simd_sum(a0); if (has1) a1 = simd_sum(a1);
        if (lane == 0u) { st_store1_dyn(out, o_base + c0, a0, o_fmt); if (has1) st_store1_dyn(out, o_base + c1, a1, o_fmt); }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f, a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
    bool r2 = rows > 2u, r3 = rows > 3u;
    for (uint i = lane * 4u; i < k4; i += 128u) {
        float4 w0 = st_w_load4<W_FMT>(w, wb0 + i), w1 = has1 ? st_w_load4<W_FMT>(w, wb1 + i) : float4(0.0f);
        float4 x0 = st_load4_dyn(x, x_base + i, x_fmt), x1 = st_load4_dyn(x, x_base + xrs + i, x_fmt);
        a00 += dot(x0, w0); a10 += dot(x1, w0);
        if (has1) { a01 += dot(x0, w1); a11 += dot(x1, w1); }
        if (r2) { float4 x2 = st_load4_dyn(x, x_base + 2ul * xrs + i, x_fmt); a20 += dot(x2, w0); if (has1) a21 += dot(x2, w1); }
        if (r3) { float4 x3 = st_load4_dyn(x, x_base + 3ul * xrs + i, x_fmt); a30 += dot(x3, w0); if (has1) a31 += dot(x3, w1); }
    }
    if (lane == 0u && k4 < k) {
        float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = k4; i < k; ++i) {
            float w0 = st_w_load1<W_FMT>(w, wb0 + i), w1 = has1 ? st_w_load1<W_FMT>(w, wb1 + i) : 0.0f;
            for (uint r = 0u; r < rows; ++r) {
                float xv = st_load1_dyn(x, x_base + ulong(r) * xrs + i, x_fmt);
                t0[r] += xv * w0; t1[r] += xv * w1;
            }
        }
        a00 += t0[0]; a01 += t1[0]; a10 += t0[1]; a11 += t1[1];
        a20 += t0[2]; a21 += t1[2]; a30 += t0[3]; a31 += t1[3];
    }
    a00 = simd_sum(a00); a10 = simd_sum(a10);
    if (has1) { a01 = simd_sum(a01); a11 = simd_sum(a11); }
    if (lane == 0u) {
        st_store1_dyn(out, o_base + c0, a00, o_fmt); st_store1_dyn(out, o_base + ors + c0, a10, o_fmt);
        if (has1) { st_store1_dyn(out, o_base + c1, a01, o_fmt); st_store1_dyn(out, o_base + ors + c1, a11, o_fmt); }
    }
    if (r2) {
        a20 = simd_sum(a20); if (has1) a21 = simd_sum(a21);
        if (lane == 0u) { st_store1_dyn(out, o_base + 2ul * ors + c0, a20, o_fmt); if (has1) st_store1_dyn(out, o_base + 2ul * ors + c1, a21, o_fmt); }
    }
    if (r3) {
        a30 = simd_sum(a30); if (has1) a31 = simd_sum(a31);
        if (lane == 0u) { st_store1_dyn(out, o_base + 3ul * ors + c0, a30, o_fmt); if (has1) st_store1_dyn(out, o_base + 3ul * ors + c1, a31, o_fmt); }
    }
}

struct StDecTSmem { float x[4][128]; };

// Decode transposed stacked weights with 256 columns per group.
template <uint W_FMT>
static inline void st_dec_t_body(
    threadgroup StDecTSmem& sm,
    const device uchar* x, const device uchar* w, device uchar* out,
    uint batches, uint rows, uint n, uint k,
    uint block, uint first, uint k_step, uint flags,
    uint x_b_stride, uint x_r_stride, uint o_b_stride, uint o_r_stride,
    uint2 tgid, uint tid) {
    uint batch = tgid.y;
    if (batch >= batches) return;
    uint col = tgid.x * 256u + tid * 2u, x_fmt = flags & 3u, o_fmt = (flags >> 2u) & 3u;
    bool full2 = col + 2u <= n, r1 = rows > 1u, r2 = rows > 2u, r3 = rows > 3u;
    ulong w_base = ulong(batch) * ulong(block) + ulong(first);
    ulong x_base = ulong(batch) * ulong(x_b_stride), o_base = ulong(batch) * ulong(o_b_stride);
    ulong xrs = ulong(x_r_stride), ors = ulong(o_r_stride), ks = ulong(k_step);
    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);

    for (uint k0 = 0u; k0 < k; k0 += 128u) {
        uint k_len = min(128u, k - k0);
        if (tid < k_len) {
            sm.x[0][tid] = st_load1_dyn(x, x_base + k0 + tid, x_fmt);
            if (r1) sm.x[1][tid] = st_load1_dyn(x, x_base + xrs + k0 + tid, x_fmt);
            if (r2) sm.x[2][tid] = st_load1_dyn(x, x_base + 2ul * xrs + k0 + tid, x_fmt);
            if (r3) sm.x[3][tid] = st_load1_dyn(x, x_base + 3ul * xrs + k0 + tid, x_fmt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full2) {
            ulong wrow = w_base + ulong(k0) * ks + col;
            uint ki = 0u;
            if (rows == 1u) {
                for (; ki + 4u <= k_len; ki += 4u, wrow += 4u * ks) {
                    a0 = fma(float2(sm.x[0][ki]), st_w_load2<W_FMT>(w, wrow), a0);
                    a0 = fma(float2(sm.x[0][ki + 1u]), st_w_load2<W_FMT>(w, wrow + ks), a0);
                    a0 = fma(float2(sm.x[0][ki + 2u]), st_w_load2<W_FMT>(w, wrow + 2u * ks), a0);
                    a0 = fma(float2(sm.x[0][ki + 3u]), st_w_load2<W_FMT>(w, wrow + 3u * ks), a0);
                }
                for (; ki < k_len; ++ki, wrow += ks) a0 = fma(float2(sm.x[0][ki]), st_w_load2<W_FMT>(w, wrow), a0);
            } else if (rows == 4u) {
                for (; ki + 2u <= k_len; ki += 2u, wrow += 2u * ks) {
                    float2 w0 = st_w_load2<W_FMT>(w, wrow), w1 = st_w_load2<W_FMT>(w, wrow + ks);
                    a0 = fma(float2(sm.x[0][ki]), w0, a0); a1 = fma(float2(sm.x[1][ki]), w0, a1);
                    a2 = fma(float2(sm.x[2][ki]), w0, a2); a3 = fma(float2(sm.x[3][ki]), w0, a3);
                    a0 = fma(float2(sm.x[0][ki + 1u]), w1, a0); a1 = fma(float2(sm.x[1][ki + 1u]), w1, a1);
                    a2 = fma(float2(sm.x[2][ki + 1u]), w1, a2); a3 = fma(float2(sm.x[3][ki + 1u]), w1, a3);
                }
                for (; ki < k_len; ++ki, wrow += ks) {
                    float2 w0 = st_w_load2<W_FMT>(w, wrow);
                    a0 = fma(float2(sm.x[0][ki]), w0, a0); a1 = fma(float2(sm.x[1][ki]), w0, a1);
                    a2 = fma(float2(sm.x[2][ki]), w0, a2); a3 = fma(float2(sm.x[3][ki]), w0, a3);
                }
            } else for (; ki < k_len; ++ki, wrow += ks) {
                float2 w0 = st_w_load2<W_FMT>(w, wrow);
                a0 = fma(float2(sm.x[0][ki]), w0, a0);
                if (r1) a1 = fma(float2(sm.x[1][ki]), w0, a1);
                if (r2) a2 = fma(float2(sm.x[2][ki]), w0, a2);
            }
        } else if (col < n) {
            ulong wrow = w_base + ulong(k0) * ks + col;
            for (uint ki = 0u; ki < k_len; ++ki, wrow += ks) {
                float w0 = st_w_load1<W_FMT>(w, wrow);
                a0.x = fma(sm.x[0][ki], w0, a0.x);
                if (r1) a1.x = fma(sm.x[1][ki], w0, a1.x);
                if (r2) a2.x = fma(sm.x[2][ki], w0, a2.x);
                if (r3) a3.x = fma(sm.x[3][ki], w0, a3.x);
            }
        }
        if (k0 + 128u < k) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (full2) {
        st_store2_dyn(out, o_base + col, a0, o_fmt);
        if (r1) st_store2_dyn(out, o_base + ors + col, a1, o_fmt);
        if (r2) st_store2_dyn(out, o_base + 2ul * ors + col, a2, o_fmt);
        if (r3) st_store2_dyn(out, o_base + 3ul * ors + col, a3, o_fmt);
    } else if (col < n) {
        st_store1_dyn(out, o_base + col, a0.x, o_fmt);
        if (r1) st_store1_dyn(out, o_base + ors + col, a1.x, o_fmt);
        if (r2) st_store1_dyn(out, o_base + 2ul * ors + col, a2.x, o_fmt);
        if (r3) st_store1_dyn(out, o_base + 3ul * ors + col, a3.x, o_fmt);
    }
}

template <bool SWAPPED, uint BM, uint BN>
union StMmaSmem {
    struct { float x[BM][36]; float w[SWAPPED ? 32 : BN][SWAPPED ? (BN + 4) : 36]; } tile;
    float out[BM][BN + 4];
};

// Prefill simdgroup_float8x8 MMA kernel for stacked block weights.
template <bool SWAPPED, uint W_FMT, uint BM, uint BN, uint WM, uint WN>
static inline void st_mma_body(
    threadgroup StMmaSmem<SWAPPED, BM, BN>& sm,
    const device uchar* x, const device uchar* w, device uchar* out,
    uint batches, uint rows, uint n, uint k,
    uint block, uint first, uint step, uint flags,
    uint x_b_stride, uint x_r_stride, uint o_b_stride, uint o_r_stride,
    uint2 tgid, uint tid) {
    constexpr uint THREADS = WM * WN * 32u, RM = BM / (WM * 8u), RN = BN / (WN * 8u);
    constexpr uint W_STRIDE = SWAPPED ? (BN + 4u) : 36u, COLS4 = BN >> 2u;
    uint r_tiles = (rows + BM - 1u) / BM, batch = tgid.y / r_tiles;
    if (batch >= batches) return;
    uint r0 = (tgid.y - batch * r_tiles) * BM, n0 = tgid.x * BN, wid = tid >> 5u;
    uint m_base = (wid / WN) * (RM * 8u), n_base = (wid % WN) * (RN * 8u);
    uint x_fmt = flags & 3u, o_fmt = (flags >> 2u) & 3u;
    ulong w_base = ulong(batch) * ulong(block) + ulong(first);
    ulong x_base = ulong(batch) * ulong(x_b_stride), o_base = ulong(batch) * ulong(o_b_stride);
    ulong xrs = ulong(x_r_stride), ors = ulong(o_r_stride);
    simdgroup_float8x8 acc[RM][RN];
    for (uint mi = 0u; mi < RM; ++mi) for (uint ni = 0u; ni < RN; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint xr = tid >> 3u, xc = (tid & 7u) << 2u;

    for (uint k0 = 0u; k0 < k; k0 += 32u) {
        float4 xv = float4(0.0f);
        if (r0 + xr < rows) {
            ulong xoff = x_base + ulong(r0 + xr) * xrs + k0 + xc;
            xv = (k0 + xc + 4u <= k) ? st_load4_dyn(x, xoff, x_fmt) : float4(
                k0 + xc < k ? st_load1_dyn(x, xoff, x_fmt) : 0.0f,
                k0 + xc + 1u < k ? st_load1_dyn(x, xoff + 1u, x_fmt) : 0.0f,
                k0 + xc + 2u < k ? st_load1_dyn(x, xoff + 2u, x_fmt) : 0.0f,
                k0 + xc + 3u < k ? st_load1_dyn(x, xoff + 3u, x_fmt) : 0.0f);
        }
        *reinterpret_cast<threadgroup float4*>(&sm.tile.x[xr][xc]) = xv;
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint idx = tid + pass * THREADS;
            float4 wv = float4(0.0f);
            if constexpr (!SWAPPED) {
                uint wr = idx >> 3u, wc = (idx & 7u) << 2u;
                if (n0 + wr < n) {
                    ulong woff = w_base + ulong(n0 + wr) * ulong(step) + k0 + wc;
                    wv = (k0 + wc + 4u <= k) ? st_w_load4<W_FMT>(w, woff) : float4(
                        k0 + wc < k ? st_w_load1<W_FMT>(w, woff) : 0.0f,
                        k0 + wc + 1u < k ? st_w_load1<W_FMT>(w, woff + 1u) : 0.0f,
                        k0 + wc + 2u < k ? st_w_load1<W_FMT>(w, woff + 2u) : 0.0f,
                        k0 + wc + 3u < k ? st_w_load1<W_FMT>(w, woff + 3u) : 0.0f);
                }
                *reinterpret_cast<threadgroup float4*>(&sm.tile.w[wr][wc]) = wv;
            } else {
                uint wk = idx / COLS4, wc = (idx % COLS4) << 2u;
                if (k0 + wk < k) {
                    ulong woff = w_base + ulong(k0 + wk) * ulong(step) + n0 + wc;
                    wv = (n0 + wc + 4u <= n) ? st_w_load4<W_FMT>(w, woff) : float4(
                        n0 + wc < n ? st_w_load1<W_FMT>(w, woff) : 0.0f,
                        n0 + wc + 1u < n ? st_w_load1<W_FMT>(w, woff + 1u) : 0.0f,
                        n0 + wc + 2u < n ? st_w_load1<W_FMT>(w, woff + 2u) : 0.0f,
                        n0 + wc + 3u < n ? st_w_load1<W_FMT>(w, woff + 3u) : 0.0f);
                }
                *reinterpret_cast<threadgroup float4*>(&sm.tile.w[wk][wc]) = wv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *wb = SWAPPED ? &sm.tile.w[0][n_base] : &sm.tile.w[n_base][0];
        ml_mma_kblock<simdgroup_float8x8, RM, RN, 32u, 36u, W_STRIDE, !SWAPPED>(&sm.tile.x[m_base][0], wb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint mi = 0u; mi < RM; ++mi) for (uint ni = 0u; ni < RN; ++ni)
        simdgroup_store(acc[mi][ni], &sm.out[m_base + mi * 8u][n_base + ni * 8u], BN + 4u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BM * COLS4; i += THREADS) {
        uint lr = i / COLS4, lc = (i % COLS4) << 2u;
        if (r0 + lr < rows && n0 + lc < n) {
            float4 v = *reinterpret_cast<const threadgroup float4*>(&sm.out[lr][lc]);
            ulong dst = o_base + ulong(r0 + lr) * ors + n0 + lc;
            if (n0 + lc + 4u <= n) st_store4_dyn(out, dst, v, o_fmt);
            else {
                st_store1_dyn(out, dst, v.x, o_fmt);
                if (n0 + lc + 1u < n) st_store1_dyn(out, dst + 1u, v.y, o_fmt);
                if (n0 + lc + 2u < n) st_store1_dyn(out, dst + 2u, v.z, o_fmt);
                if (n0 + lc + 3u < n) st_store1_dyn(out, dst + 3u, v.w, o_fmt);
            }
        }
    }
}

#define ST_KERNEL_PARAMS                                            \
    const device uchar* x [[buffer(0)]],                            \
        const device uchar* w [[buffer(1)]],                        \
        device uchar* out [[buffer(2)]],                            \
        constant uint& batches [[buffer(3)]],                       \
        constant uint& rows [[buffer(4)]],                          \
        constant uint& n [[buffer(5)]],                             \
        constant uint& k [[buffer(6)]],                             \
        constant uint& block [[buffer(7)]],                         \
        constant uint& first [[buffer(8)]],                         \
        constant uint& step [[buffer(9)]],                          \
        constant uint& flags [[buffer(10)]],                        \
        constant uint& x_b_stride [[buffer(11)]],                   \
        constant uint& x_r_stride [[buffer(12)]],                   \
        constant uint& o_b_stride [[buffer(13)]],                   \
        constant uint& o_r_stride [[buffer(14)]],                   \
        uint2 tgid [[threadgroup_position_in_grid]],                \
        uint tid [[thread_index_in_threadgroup]]

#define ST_CALL_ARGS                                                \
    x, w, out, batches, rows, n, k, block, first, step, flags,      \
        x_b_stride, x_r_stride, o_b_stride, o_r_stride, tgid, tid

#define DEFINE_ST_DEC_NT(NAME, FMT) \
    kernel void NAME(ST_KERNEL_PARAMS) { st_dec_nt_body<FMT>(ST_CALL_ARGS); }
#define DEFINE_ST_DEC_T(NAME, FMT) \
    kernel void NAME(ST_KERNEL_PARAMS) { threadgroup StDecTSmem sm; st_dec_t_body<FMT>(sm, ST_CALL_ARGS); }
#define DEFINE_ST_MMA(NAME, SWAPPED, FMT, BM, BN, WM, WN) \
    kernel void NAME(ST_KERNEL_PARAMS) { threadgroup StMmaSmem<SWAPPED, BM, BN> sm; st_mma_body<SWAPPED, FMT, BM, BN, WM, WN>(sm, ST_CALL_ARGS); }

#define DEFINE_ST_FORM(S, FMT) \
    DEFINE_ST_DEC_NT(st_dec_nt_##S, FMT) DEFINE_ST_DEC_T(st_dec_t_##S, FMT) \
    DEFINE_ST_MMA(st_pf16_nt_##S, false, FMT, 16u, 32u, 1u, 4u) \
    DEFINE_ST_MMA(st_pf16_t_##S, true, FMT, 16u, 32u, 1u, 4u) \
    DEFINE_ST_MMA(st_pf32_nt_##S, false, FMT, 32u, 64u, 2u, 4u) \
    DEFINE_ST_MMA(st_pf32_t_##S, true, FMT, 32u, 64u, 2u, 4u)

DEFINE_ST_FORM(f32, 0u)
DEFINE_ST_FORM(bf16, 1u)
DEFINE_ST_FORM(f16, 2u)
DEFINE_ST_FORM(fp8, 3u)

// Batched mxfp8 stacked decode over shared block_metal helpers.
template <uint MT, uint NC>
static inline void st_mx_body(
    const device uchar* x, const device uchar* w, device uchar* out,
    uint batches, uint rows, uint n, uint k,
    uint block, uint first, uint step, uint flags,
    uint x_b_stride, uint x_r_stride, uint o_b_stride, uint o_r_stride,
    uint2 tgid, uint tid) {
    (void)batches;
    (void)flags;
    uint r_tiles = (rows + MT - 1u) / MT;
    uint batch = tgid.y / r_tiles;
    uint r0 = (tgid.y - batch * r_tiles) * MT;
    ulong w_row_base = ulong(batch) * ulong(block / step) + ulong(first / step);
    bm_mx_body<BM_MXFP8, MT, NC, false>(
        reinterpret_cast<const device float*>(x) + ulong(batch) * ulong(x_b_stride),
        w,
        reinterpret_cast<device float*>(out) + ulong(batch) * ulong(o_b_stride),
        rows, n, k, 1u, tgid, tid,
        w_row_base, ulong(x_r_stride), ulong(o_r_stride), r0);
}

#define DEFINE_ST_MX(NAME, MT, NC) \
    kernel void NAME(ST_KERNEL_PARAMS) { st_mx_body<MT, NC>(ST_CALL_ARGS); }
DEFINE_ST_MX(st_mx_m1_c1, 1u, 1u) DEFINE_ST_MX(st_mx_m1_c2, 1u, 2u) DEFINE_ST_MX(st_mx_m2_c2, 2u, 2u)
DEFINE_ST_MX(st_mx_m3_c2, 3u, 2u) DEFINE_ST_MX(st_mx_m4_c2, 4u, 2u) DEFINE_ST_MX(st_mx_m5_c2, 5u, 2u)
DEFINE_ST_MX(st_mx_m6_c2, 6u, 2u) DEFINE_ST_MX(st_mx_m7_c2, 7u, 2u) DEFINE_ST_MX(st_mx_m8_c2, 8u, 2u)

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using StDevF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
using StDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using StGrpB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

template <bool SWAPPED, uint BM, uint BN, uint NSG, typename Ta>
static inline void st_tx_run(
    thread Ta& ta, const device bfloat* wb, thread StDevF& tc,
    uint k, uint rem_n, uint col0, uint step) {
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, !SWAPPED, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    if constexpr (SWAPPED) {
        StDevB tb((device bfloat*)(wb + col0), dextents<int32_t, 2>(int(rem_n), int(k)), array<int32_t, 2>({1, int(step)}));
        op.run(ta, tb, tc);
    } else {
        StDevB tb((device bfloat*)(wb + ulong(col0) * step), dextents<int32_t, 2>(int(k), int(rem_n)), array<int32_t, 2>({1, int(step)}));
        op.run(ta, tb, tc);
    }
}

template <bool SWAPPED, bool X_BF16_ONLY, uint BM, uint BN, uint NSG>
static inline void st_tx_body(ST_KERNEL_PARAMS) {
    (void)flags; (void)tid;
    uint r_tiles = (rows + BM - 1u) / BM, b = tgid.y / r_tiles;
    uint row0 = (tgid.y - b * r_tiles) * BM, col0 = tgid.x * BN;
    if (b >= batches || row0 >= rows || col0 >= n) return;
    uint rem_m = min(BM, rows - row0), rem_n = min(BN, n - col0);
    const device bfloat* wb = reinterpret_cast<const device bfloat*>(w) + ulong(b) * block + first;
    StDevF tc(
        reinterpret_cast<device float*>(out) + ulong(b) * o_b_stride + ulong(row0) * o_r_stride + col0,
        dextents<int32_t, 2>(int(rem_n), int(rem_m)), array<int32_t, 2>({1, int(o_r_stride)}));
    ulong x_off = ulong(b) * x_b_stride + ulong(row0) * x_r_stride;
    if constexpr (X_BF16_ONLY) {
        StDevB ta(
            (device bfloat*)(reinterpret_cast<const device bfloat*>(x) + x_off),
            dextents<int32_t, 2>(int(k), int(rem_m)), array<int32_t, 2>({1, int(x_r_stride)}));
        st_tx_run<SWAPPED, BM, BN, NSG>(ta, wb, tc, k, rem_n, col0, step);
    } else if ((flags & 3u) == 1u) {
        StDevB ta(
            (device bfloat*)(reinterpret_cast<const device bfloat*>(x) + x_off),
            dextents<int32_t, 2>(int(k), int(rem_m)), array<int32_t, 2>({1, int(x_r_stride)}));
        st_tx_run<SWAPPED, BM, BN, NSG>(ta, wb, tc, k, rem_n, col0, step);
    } else {
        StDevF ta(
            (device float*)(reinterpret_cast<const device float*>(x) + x_off),
            dextents<int32_t, 2>(int(k), int(rem_m)), array<int32_t, 2>({1, int(x_r_stride)}));
        st_tx_run<SWAPPED, BM, BN, NSG>(ta, wb, tc, k, rem_n, col0, step);
    }
}

#define DEFINE_ST_TX(NAME, SW, BF_ONLY, BM, BN, NSG) \
    kernel void NAME(ST_KERNEL_PARAMS) { st_tx_body<SW, BF_ONLY, BM, BN, NSG>(ST_CALL_ARGS); }
DEFINE_ST_TX(st_tx_nt_bf16_32x64, false, false, 32u, 64u, 4u)
DEFINE_ST_TX(st_tx_t_bf16_32x64, true, false, 32u, 64u, 4u)
DEFINE_ST_TX(st_tx_nt_bf16, false, false, 64u, 64u, 4u)
DEFINE_ST_TX(st_tx_t_bf16, true, false, 64u, 64u, 4u)
DEFINE_ST_TX(st_tx_nt_bf16_64x128, false, true, 64u, 128u, 4u)
DEFINE_ST_TX(st_tx_t_bf16_64x128, true, true, 64u, 128u, 4u)
DEFINE_ST_TX(st_tx_nt_bf16_128x128_8sg, false, true, 128u, 128u, 8u)
DEFINE_ST_TX(st_tx_t_bf16_128x128_8sg, true, true, 128u, 128u, 8u)

// Builds one stacked MXFP8 tile descriptor for `tgid`.
template <uint BM, uint BN, uint BK, uint KS, typename Xa>
static inline bool st_mx8_init(ST_KERNEL_PARAMS, uint2 ntg, thread BmTxTile &t) {
    (void)flags;
    uint r_tiles = (rows + BM - 1u) / BM, per_split = batches * r_tiles;
    uint ks = KS ? KS : (ntg.y / per_split);
    uint split = tgid.y / per_split, by = tgid.y - split * per_split;
    uint b = by / r_tiles, row0 = (by - b * r_tiles) * BM, col0 = tgid.x * BN;
    if (split >= ks || b >= batches || row0 >= rows || col0 >= n) return false;
    uint nsteps = k / BK, chunk = (nsteps + ks - 1u) / ks;
    ulong w_row = ulong(b) * (block / step) + first / step + col0;
    t = {(device float*)(reinterpret_cast<const device Xa*>(x) + ulong(b) * x_b_stride + ulong(row0) * x_r_stride),
         w + w_row * (step >> 5u) * 33ull,
         reinterpret_cast<device float*>(out) + ulong(split) * batches * rows * n
             + ulong(b) * o_b_stride + ulong(row0) * o_r_stride + col0,
         x_r_stride, step >> 5u, o_r_stride, min(BM, rows - row0), min(BN, n - col0),
         split * chunk, min(nsteps, (split + 1u) * chunk), tid};
    return true;
}

template <
    uint BM, uint BN, uint BK, uint STRIDE, uint KS,
    typename Xa = float, bool PAD_M = false, bool STAGE_A = false, uint NBUF = 2u>
static inline void st_mx8_se(
    ST_KERNEL_PARAMS, uint2 ntg, threadgroup bfloat sb[NBUF][BN][STRIDE],
    threadgroup bfloat *sa = nullptr) {
    BmTxTile t;
    if (st_mx8_init<BM, BN, BK, KS, Xa>(ST_CALL_ARGS, ntg, t))
        bm_tx_tile<BM, BN, BK, STRIDE, 4u, NBUF, Xa, PAD_M, STAGE_A>(t, sb, sa);
}

#define DEFINE_ST_MX8_SE(NAME, BM, BN, KS) \
    kernel void NAME(ST_KERNEL_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sb[2][BN][64]; \
        st_mx8_se<BM, BN, 64u, 64u, KS>(ST_CALL_ARGS, ntg, sb); \
    }
DEFINE_ST_MX8_SE(st_tx_nt_mx8_32x64, 32u, 64u, 1u)
DEFINE_ST_MX8_SE(st_tx_nt_mx8_64x64, 64u, 64u, 1u)
DEFINE_ST_MX8_SE(st_tx_nt_mx8_32x64_ks2, 32u, 64u, 2u)
DEFINE_ST_MX8_SE(st_tx_nt_mx8_48x64_ks2_se, 48u, 64u, 2u)
DEFINE_ST_MX8_SE(st_tx_nt_mx8_64x64_ks2, 64u, 64u, 2u)

// Casts strided F32 stacked rows to padded contiguous BF16.
kernel void st_cast_bf16_pad(
    const device float* x [[buffer(0)]], device bfloat* y [[buffer(1)]],
    constant uint& batches [[buffer(2)]], constant uint& rows [[buffer(3)]],
    constant uint& pad_m [[buffer(4)]], constant uint& k [[buffer(5)]],
    constant uint& x_b_stride [[buffer(6)]], constant uint& x_r_stride [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint b = tg.y / pad_m, r = tg.y - b * pad_m;
    if (b >= batches) return;
    device bfloat* yd = y + ulong(tg.y) * k;
    const device float* xs = x + ulong(b) * x_b_stride + ulong(r) * x_r_stride;
    uint base = tg.x * 1024u;
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        uint c = base + (p * 128u + tid) * 4u;
        if (c + 4u <= k) {
            *reinterpret_cast<device bfloat4*>(yd + c) = (r < rows)
                ? bfloat4(float4(*reinterpret_cast<const device packed_float4*>(xs + c)))
                : bfloat4(0.0bf);
        }
    }
}

#define DEFINE_ST_MX8_BF(NAME, BM) \
    kernel void NAME(ST_KERNEL_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sb[2][64][40]; \
        st_mx8_se<BM, 64u, 32u, 40u, 0u, bfloat, true>(ST_CALL_ARGS, ntg, sb); \
    }
#define DEFINE_ST_MX8_SG(NAME, BM) \
    kernel void NAME(ST_KERNEL_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sb[4][2][16][32]; BmTxTile t; \
        if (st_mx8_init<BM, 64u, 32u, 0u, bfloat>(ST_CALL_ARGS, ntg, t)) \
            bm_tx_sg_tile<BM>(t, sb[tid >> 5u]); \
    }
DEFINE_ST_MX8_BF(st_tx_nt_mx8_32x64_b32, 32u)
DEFINE_ST_MX8_SG(st_tx_nt_mx8_40x64_b32, 40u) DEFINE_ST_MX8_BF(st_tx_nt_mx8_40x64_b32_4sg, 40u)
DEFINE_ST_MX8_SG(st_tx_nt_mx8_48x64_b32, 48u) DEFINE_ST_MX8_BF(st_tx_nt_mx8_48x64_b32_4sg, 48u)
DEFINE_ST_MX8_BF(st_tx_nt_mx8_64x64_b32, 64u) DEFINE_ST_MX8_BF(st_tx_nt_mx8_72x64_b32, 72u)
DEFINE_ST_MX8_BF(st_tx_nt_mx8_80x64_b32, 80u) DEFINE_ST_MX8_BF(st_tx_nt_mx8_96x64_b32, 96u)

#define DEFINE_ST_MX8_F32S(NAME, BM, BN, BK, ST) \
    kernel void NAME(ST_KERNEL_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sa[2][BM][ST], sb[2][BN][ST]; \
        st_mx8_se<BM, BN, BK, ST, 0u, float, false, true>(ST_CALL_ARGS, ntg, sb, &sa[0][0][0]); \
    }
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_8x64_b32s, 8u, 64u, 32u, 40u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_16x64_b32s, 16u, 64u, 32u, 32u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_24x64_b32s, 24u, 64u, 32u, 32u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_8x32_b64s, 8u, 32u, 64u, 64u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_16x32_b64s, 16u, 32u, 64u, 64u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_24x32_b64s, 24u, 32u, 64u, 64u)
DEFINE_ST_MX8_F32S(st_tx_nt_mx8_32x32_b64s, 32u, 32u, 64u, 64u)

#define DEFINE_ST_MX8_SG2_B64(NAME, BM) \
    kernel void NAME(ST_KERNEL_PARAMS, uint2 ntg [[threadgroups_per_grid]]) { \
        threadgroup bfloat sb[2][2][16][64]; BmTxTile t; \
        if (st_mx8_init<BM, 32u, 64u, 0u, bfloat>(ST_CALL_ARGS, ntg, t)) \
            bm_tx_sg_tile_b64<BM>(t, sb[tid >> 5u]); \
    }
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_40x32_b64, 40u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_48x32_b64, 48u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_64x32_b64, 64u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_72x32_b64, 72u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_80x32_b64, 80u)
DEFINE_ST_MX8_SG2_B64(st_tx_nt_mx8_96x32_b64, 96u)

// Full F32-input tiles with static extents.
template <uint BM, uint BN, uint NSG>
static inline void st_tx_full(ST_KERNEL_PARAMS) {
    (void)flags; (void)tid;
    uint r_tiles = rows / BM, b = tgid.y / r_tiles;
    uint row0 = (tgid.y - b * r_tiles) * BM, col0 = tgid.x * BN;
    if (b >= batches || row0 + BM > rows || col0 + BN > n) return;
    using Ea = extents<int32_t, dynamic_extent, int32_t(BM)>;
    using Eb = extents<int32_t, dynamic_extent, int32_t(BN)>;
    using Ec = extents<int32_t, int32_t(BN), int32_t(BM)>;
    tensor<device float, Ea, tensor_inline> ta(
        (device float*)(reinterpret_cast<const device float*>(x) + ulong(b) * x_b_stride + ulong(row0) * x_r_stride),
        Ea(int(k)), array<int32_t, 2>({1, int(x_r_stride)}));
    tensor<device bfloat, Eb, tensor_inline> tb(
        (device bfloat*)(reinterpret_cast<const device bfloat*>(w) + ulong(b) * block + first + ulong(col0) * step),
        Eb(int(k)), array<int32_t, 2>({1, int(step)}));
    tensor<device float, Ec, tensor_inline> tc(
        reinterpret_cast<device float*>(out) + ulong(b) * o_b_stride + ulong(row0) * o_r_stride + col0,
        Ec(), array<int32_t, 2>({1, int(o_r_stride)}));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    op.run(ta, tb, tc);
}

#define DEFINE_ST_TX_FULL(NAME, BM, BN, NSG) \
    kernel void NAME(ST_KERNEL_PARAMS) { st_tx_full<BM, BN, NSG>(ST_CALL_ARGS); }
DEFINE_ST_TX_FULL(st_tx_nt_f32x_128x256, 128u, 256u, 16u)
#endif
