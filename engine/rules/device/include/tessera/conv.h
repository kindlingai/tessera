// Causal conv rows: f32/BF16 IO, four-tap sums, SiLU and RMS.

#ifndef TESSERA_CAP_CONV
#error "import <tessera/1/conv>"
#endif

#ifndef TESSERA_CONV_H
#define TESSERA_CONV_H

namespace tessera {

#if defined(TESSERA_CUDA) || defined(TESSERA_HIP)

TESSERA_FN float4 conv_zero4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
TESSERA_FN float4 conv_ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN void conv_st4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

template <bool IO_BF16>
TESSERA_FN float4 conv_ld_io4(const void* p, u64 off) {
    if constexpr (!IO_BF16) return conv_ld4(static_cast<const float*>(p) + off);
    uint2 r = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off);
    return make_float4(
        __uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xffff0000u),
        __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xffff0000u));
}

template <bool IO_BF16>
TESSERA_FN void conv_st_io4(void* p, u64 off, float4 v) {
    if constexpr (!IO_BF16) {
        conv_st4(static_cast<float*>(p) + off, v);
    } else {
        *reinterpret_cast<uint2*>(static_cast<u16*>(p) + off) =
            make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    }
}

// Taps 0..3 of one channel, as two BF16 pairs.
TESSERA_FN float conv_dot4_bf16(u32 lo, u32 hi, float h0, float h1, float h2, float cur) {
    float t0 = __uint_as_float(lo << 16u), t1 = __uint_as_float(lo & 0xffff0000u);
    float t2 = __uint_as_float(hi << 16u), t3 = __uint_as_float(hi & 0xffff0000u);
    return fmaf(cur, t3, fmaf(h2, t2, fmaf(h1, t1, h0 * t0)));
}

TESSERA_FN float conv_dot4_f32(float4 t, float h0, float h1, float h2, float cur) {
    return fmaf(cur, t.w, fmaf(h2, t.z, fmaf(h1, t.y, h0 * t.x)));
}

// Four taps of channels c..c+3.
template <bool W_BF16>
struct ConvTap4;

template <>
struct ConvTap4<true> {
    uint4 q0, q1;
    TESSERA_FN void load(const u8* w, u64 c) {
        const uint4* wp = reinterpret_cast<const uint4*>(w + (c << 3u));
        q0 = wp[0];
        q1 = wp[1];
    }
    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const {
        return make_float4(
            conv_dot4_bf16(q0.x, q0.y, h0.x, h1.x, h2.x, cur.x),
            conv_dot4_bf16(q0.z, q0.w, h0.y, h1.y, h2.y, cur.y),
            conv_dot4_bf16(q1.x, q1.y, h0.z, h1.z, h2.z, cur.z),
            conv_dot4_bf16(q1.z, q1.w, h0.w, h1.w, h2.w, cur.w));
    }
};

template <>
struct ConvTap4<false> {
    float4 t0, t1, t2, t3;
    TESSERA_FN void load(const u8* w, u64 c) {
        const float4* wp = reinterpret_cast<const float4*>(w) + c;
        t0 = wp[0];
        t1 = wp[1];
        t2 = wp[2];
        t3 = wp[3];
    }
    TESSERA_FN float4 sum(float4 h0, float4 h1, float4 h2, float4 cur) const {
        return make_float4(
            conv_dot4_f32(t0, h0.x, h1.x, h2.x, cur.x),
            conv_dot4_f32(t1, h0.y, h1.y, h2.y, cur.y),
            conv_dot4_f32(t2, h0.z, h1.z, h2.z, cur.z),
            conv_dot4_f32(t3, h0.w, h1.w, h2.w, cur.w));
    }
};

TESSERA_FN float conv_silu(float v) { return v / (1.0f + expf(-v)); }

// SiLU, then RMS over `rms_dim` lanes when `POST_RMS`.
template <bool POST_RMS>
TESSERA_FN float4 conv_post(float4 s, float eps, float scale, u32 rms_dim) {
    float4 y = make_float4(conv_silu(s.x), conv_silu(s.y), conv_silu(s.z), conv_silu(s.w));
    if constexpr (!POST_RMS) return y;
    float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    for (u32 off = rms_dim >> 3u; off > 0u; off >>= 1u) {
#if defined(TESSERA_CUDA)
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, int(off));
#else
        ss += prim::wave_xor_f32(ss, off);
#endif
    }
    float inv = rsqrtf(ss / float(rms_dim) + eps);
    return make_float4(
        __fmul_rn(__fmul_rn(y.x, inv), scale), __fmul_rn(__fmul_rn(y.y, inv), scale),
        __fmul_rn(__fmul_rn(y.z, inv), scale), __fmul_rn(__fmul_rn(y.w, inv), scale));
}

#endif

}  // namespace tessera

#endif
