#include <metal_stdlib>

using namespace metal;

static inline ushort mhc_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    uint rnd = 0x7FFFu + ((u >> 16u) & 1u);
    return ushort((u + rnd) >> 16u);
}

static inline float mhc_load1(device const uchar *p, ulong off, uint bf16) {
    if (bf16 != 0u) {
        ushort bits = *(device const ushort *)(p + (off << 1u));
        return as_type<float>(uint(bits) << 16u);
    }
    return *(device const float *)(p + (off << 2u));
}

static inline void mhc_store1(device uchar *p, ulong off, float v, uint bf16) {
    if (bf16 != 0u) {
        *(device ushort *)(p + (off << 1u)) = mhc_f32_to_bf16(v);
    } else {
        *(device float *)(p + (off << 2u)) = v;
    }
}

static inline float4 mhc_load4(device const uchar *p, ulong off, uint bf16) {
    if (bf16 != 0u) {
        ushort4 raw = *(device const ushort4 *)(p + (off << 1u));
        return as_type<float4>(uint4(raw) << 16u);
    }
    return *(device const float4 *)(p + (off << 2u));
}

static inline void mhc_store4(device uchar *p, ulong off, float4 v, uint bf16) {
    if (bf16 != 0u) {
        *(device ushort4 *)(p + (off << 1u)) = ushort4(
            mhc_f32_to_bf16(v.x), mhc_f32_to_bf16(v.y),
            mhc_f32_to_bf16(v.z), mhc_f32_to_bf16(v.w));
    } else {
        *(device float4 *)(p + (off << 2u)) = v;
    }
}

// 16 lanes per row, 8 rows per threadgroup.
kernel void metal_mhc_sinkhorn(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &iters [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    constant uint &in_bf16 [[buffer(5)]],
    constant uint &out_bf16 [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id * 8u + (tid >> 4u);
    uint local = tid & 15u;
    uint r = local >> 2u;
    uint c = local & 3u;
    ulong base = ulong(row) * 16ul;

    float v = (row < rows) ? mhc_load1(src, base + ulong(local), in_bf16) : 0.0f;

    // Row-wise softmax across c = 0..3.
    float mx = max(v, simd_shuffle_xor(v, 1u));
    mx = max(mx, simd_shuffle_xor(mx, 2u));
    float e = exp(v - mx);
    float s = e + simd_shuffle_xor(e, 1u);
    s += simd_shuffle_xor(s, 2u);
    v = (e / s) + eps;

    // Initial column normalization across four streams.
    float cs = v + simd_shuffle_xor(v, 4u);
    cs += simd_shuffle_xor(cs, 8u);
    v /= (cs + eps);

    // Remaining Sinkhorn row and column normalizations.
    for (uint it = 1u; it < iters; it++) {
        float rs = v + simd_shuffle_xor(v, 1u);
        rs += simd_shuffle_xor(rs, 2u);
        v /= (rs + eps);

        float cs2 = v + simd_shuffle_xor(v, 4u);
        cs2 += simd_shuffle_xor(cs2, 8u);
        v /= (cs2 + eps);
    }

    // Store transposed comb^T for downstream matmul.
    if (row < rows) {
        mhc_store1(dst, base + ulong(c * 4u + r), v, out_bf16);
    }
}

// Vectorized over four channels across four streams.
kernel void metal_mhc_post_mix(
    device const uchar *hyper [[buffer(0)]],
    device const uchar *y [[buffer(1)]],
    device const uchar *post [[buffer(2)]],
    device const uchar *comb_t [[buffer(3)]],
    device uchar *out [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &dim [[buffer(6)]],
    constant uint &bf16_mask [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint d4_count = dim >> 2u;
    ulong total = ulong(rows) * ulong(d4_count);
    ulong idx = ulong(tg) * ulong(MHC_THREADS) + ulong(tid);
    if (idx >= total) return;

    uint row = uint(idx / ulong(d4_count));
    uint d4 = uint(idx - ulong(row) * ulong(d4_count)) << 2u;
    uint h_bf16 = (bf16_mask >> 0u) & 1u;
    uint y_bf16 = (bf16_mask >> 1u) & 1u;
    uint p_bf16 = (bf16_mask >> 2u) & 1u;
    uint c_bf16 = (bf16_mask >> 3u) & 1u;
    uint o_bf16 = (bf16_mask >> 4u) & 1u;

    float4 yv = mhc_load4(y, ulong(row) * ulong(dim) + ulong(d4), y_bf16);
    ulong h_base = ulong(row) * 4ul * ulong(dim) + ulong(d4);
    float4 h0 = mhc_load4(hyper, h_base + 0ul * ulong(dim), h_bf16);
    float4 h1 = mhc_load4(hyper, h_base + 1ul * ulong(dim), h_bf16);
    float4 h2 = mhc_load4(hyper, h_base + 2ul * ulong(dim), h_bf16);
    float4 h3 = mhc_load4(hyper, h_base + 3ul * ulong(dim), h_bf16);
    ulong p_base = ulong(row) * 4ul;
    ulong c_base = ulong(row) * 16ul;

    for (uint i = 0u; i < 4u; i++) {
        float pi = mhc_load1(post, p_base + ulong(i), p_bf16);
        float c0 = mhc_load1(comb_t, c_base + ulong(i * 4u + 0u), c_bf16);
        float c1 = mhc_load1(comb_t, c_base + ulong(i * 4u + 1u), c_bf16);
        float c2 = mhc_load1(comb_t, c_base + ulong(i * 4u + 2u), c_bf16);
        float c3 = mhc_load1(comb_t, c_base + ulong(i * 4u + 3u), c_bf16);
        float4 o = fma(float4(pi), yv,
            fma(float4(c0), h0, fma(float4(c1), h1, fma(float4(c2), h2, float4(c3) * h3))));
        mhc_store4(out, h_base + ulong(i) * ulong(dim), o, o_bf16);
    }
}

// Fused mHC 24-column projection scale and bias.
kernel void metal_mhc_scale_bias(
    device const uchar *proj [[buffer(0)]],
    device const uchar *scale [[buffer(1)]],
    device const uchar *base [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &bf16_mask [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    ulong idx = ulong(tg) * ulong(MHC_THREADS) + ulong(tid);
    ulong total = ulong(rows) * 24ul;
    if (idx >= total) return;
    uint col = uint(idx % 24ul);
    uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
    float pv = mhc_load1(proj, idx, (bf16_mask >> 0u) & 1u);
    float sv = mhc_load1(scale, ulong(si), (bf16_mask >> 1u) & 1u);
    float bv = mhc_load1(base, ulong(col), (bf16_mask >> 2u) & 1u);
    mhc_store1(out, idx, fma(pv, sv, bv), (bf16_mask >> 3u) & 1u);
}
