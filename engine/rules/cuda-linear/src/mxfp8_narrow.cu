// Narrow MXFP8 decode GEMV, one block per output row.

#include <tessera/1/core>
#include <tessera/1/mma>
#include "linear_util.cuh"

#ifndef MN_WARPS
#define MN_WARPS 8u
#endif
#ifndef MN_BLK
#define MN_BLK 2u
#endif
#ifndef MN_LOAD
#define MN_LOAD 0u
#endif
#ifndef MN_UNROLL
#define MN_UNROLL 8u
#endif
#ifndef MN_EPI
#define MN_EPI 0u
#endif
#ifndef MM_WARPS
#define MM_WARPS 8u
#endif
#ifndef MM_BLK
#define MM_BLK 2u
#endif
#ifndef MM_UNROLL
#define MM_UNROLL 4u
#endif

namespace mn {

using namespace tessera;

TESSERA_FN uint4 ld_evict4(const void* p, u64 pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return lu_ld_nc4(p);
#endif
}

TESSERA_FN uint4 ld4(const void* p, u64 pol) {
#if MN_LOAD == 1
    (void)pol;
    return lu_ld_cs4(p);
#elif MN_LOAD == 2
    return ld_evict4(p, pol);
#else
    (void)pol;
    return lu_ld_nc4(p);
#endif
}

TESSERA_FN u32 ld1(const void* p, u64 pol) {
    u32 v;
#if MN_LOAD == 1
    (void)pol;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
#elif MN_LOAD == 2 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
#else
    (void)pol;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
#endif
    return v;
}

TESSERA_FN u32 unaligned_u32(const u32* s, u32 byte_off) {
    u32 w = byte_off >> 2u;
    u32 sh = (byte_off & 3u) << 3u;
    if (sh == 0u) return s[w];
    u32 out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(s[w]), "r"(s[w + 1u]), "r"(sh));
    return out;
}

TESSERA_FN float e8m0(u32 eb) {
    return __uint_as_float(eb == 0u ? 0x00400000u : (eb << 23u));
}

// Four codes `qw` under scale `sc`, against `xv`.
TESSERA_FN float mxfp8_dot4(float acc, float sc, u32 qw, float4 xv) {
    u32 h0 = mma::e4m3x2_to_f16x2(static_cast<u16>(qw));
    u32 h1 = mma::e4m3x2_to_f16x2(static_cast<u16>(qw >> 16u));
    float d = fmaf(mma::f16_to_f32(h0 & 0xFFFFu), xv.x,
                   fmaf(mma::f16_to_f32(h0 >> 16u), xv.y,
                        fmaf(mma::f16_to_f32(h1 & 0xFFFFu), xv.z,
                             mma::f16_to_f32(h1 >> 16u) * xv.w)));
    return fmaf(sc, d, acc);
}

TESSERA_FN float mxfp8_dot(float acc, const u32* sm_u32, const u8* sm_u8, float4 xv, u32 step,
                           u32 lane) {
    u32 b_off = ((step << 2u) + (lane >> 3u)) * 33u;
    float sc = e8m0(sm_u8[b_off]);
    u32 qw = unaligned_u32(sm_u32, b_off + 1u + ((lane & 7u) << 2u));
    return mxfp8_dot4(acc, sc, qw, xv);
}

#if defined(MN_PLANAR)
// A lane's planar MXFP8 code words and scales per chunk.
struct Planar {
    const u8* cp;
    const u8* sp;
    TESSERA_FN Planar(const u8* w, u32 row, u32 k, u32 lane)
        : cp(w + 128u + u64(row) * u64(k) + (lane << 2u)),
          sp(mma::mxfp8p_scales(w) + u64(row) * u64(k >> 5u) + (lane >> 3u)) {}
    TESSERA_FN void load(u32 ch, u64 pol, u32 q[8], u32 e[8]) const {
#pragma unroll
        for (u32 s = 0u; s < 8u; s++) {
            q[s] = ld1(cp + (u64(ch) << 10u) + (s << 7u), pol);
            e[s] = __ldg(sp + (u64(ch) << 5u) + (s << 2u));
        }
    }
};
#endif

template <u32 WARPS>
TESSERA_FN void stage_x(u32* x_h, const mma::x_t* x, u32 base) {
    constexpr u32 THREADS = WARPS * 32u;
    for (u32 t = threadIdx.x; t < 256u; t += THREADS) {
        *reinterpret_cast<float4*>(x_h + (t << 2u)) = mma::load_x4(x + base + (t << 2u));
    }
    if constexpr (THREADS > 32u) prim::block_sync();
    else __syncwarp();
}

template <u32 WARPS>
TESSERA_FN void multi_run(const mma::x_t* x, const u8* w, mma::y_t* out, u32 row, u32 n, u32 k) {
    __shared__ __align__(16) u32 x_h[1024];
    u32 lane = threadIdx.x & 31u;
    u32 chunks = k >> 10u;
    bool live = row < n;
    u64 pol = (MN_LOAD == 2u) ? lu_evict_pol() : 0ull;
    float acc = 0.0f;
    const float* x_f = reinterpret_cast<const float*>(x_h);
#if defined(MN_PLANAR)
    Planar pw(w, row, k, lane);
    u32 q[8], e[8];
    if (live && chunks > 0u) pw.load(0u, pol, q, e);
    for (u32 ch = 0u; ch < chunks; ch++) {
        stage_x<WARPS>(x_h, x, ch << 10u);
        if (live) {
            u32 cq[8], ce[8];
#pragma unroll
            for (u32 s = 0u; s < 8u; s++) cq[s] = q[s], ce[s] = e[s];
            if (ch + 1u < chunks) pw.load(ch + 1u, pol, q, e);
#pragma unroll MM_UNROLL
            for (u32 step = 0u; step < 8u; step++) {
                float4 xv = *reinterpret_cast<const float4*>(x_f + (step << 7u) + (lane << 2u));
                acc = mxfp8_dot4(acc, e8m0(ce[step]), cq[step], xv);
            }
        }
        if constexpr (WARPS > 1u) prim::block_sync();
    }
#else
    __shared__ __align__(16) u32 sm_buf[WARPS][268];
    u32 warp = threadIdx.x >> 5u;
    const u8* w0 = w + u64(row) * u64(k >> 5u) * 33ull;
    u32* sm_u32 = sm_buf[warp];
    u8* sm_u8 = reinterpret_cast<u8*>(sm_u32);
    uint4 cur0, cur1, cur2;
    auto prefetch = [&](u32 ch) {
        const u8* p = w0 + u64(ch) * 1056ull;
        cur0 = ld4(p + (lane << 4u), pol);
        cur1 = ld4(p + 512u + (lane << 4u), pol);
        if (lane < 2u) cur2 = ld4(p + 1024u + (lane << 4u), pol);
    };
    if (live && chunks > 0u) prefetch(0u);
    for (u32 ch = 0u; ch < chunks; ch++) {
        stage_x<WARPS>(x_h, x, ch << 10u);
        if (live) {
            *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = cur0;
            *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) = cur1;
            if (lane < 2u) *reinterpret_cast<uint4*>(sm_u32 + 256u + (lane << 2u)) = cur2;
            __syncwarp();
            if (ch + 1u < chunks) prefetch(ch + 1u);
#pragma unroll MM_UNROLL
            for (u32 step = 0u; step < 8u; step++) {
                float4 xv = *reinterpret_cast<const float4*>(x_f + (step << 7u) + (lane << 2u));
                acc = mxfp8_dot(acc, sm_u32, sm_u8, xv, step, lane);
            }
        }
        if constexpr (WARPS > 1u) prim::block_sync();
    }
#endif
    if (live) {
        float s = lu_warp_sum(acc);
        if (lane == 0u) mma::store_y(out, row, s);
    }
}

}  // namespace mn

using namespace tessera;

#if defined(MN_PLANAR)
#define MN_NARROW_ENTRY tessera_mxfp8p_narrow
#define MN_MULTI2_ENTRY tessera_mxfp8p_multi2
#define MN_MULTI3_ENTRY tessera_mxfp8p_multi3
#else
#define MN_NARROW_ENTRY tessera_mxfp8_narrow
#define MN_MULTI2_ENTRY tessera_mxfp8_multi2
#define MN_MULTI3_ENTRY tessera_mxfp8_multi3
#endif

extern "C" __global__ __launch_bounds__(MN_WARPS * 32u, MN_BLK) void MN_NARROW_ENTRY(
    const mma::x_t* x, const u8* w, mma::y_t* out, u32 n, u32 k
#if MN_EPI != 0
    , float ep_a, float ep_b
#endif
) {
    __shared__ float part[MN_WARPS];
    u32 row = blockIdx.x;
    if (row >= n) return;
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 chunks = k >> 10u;
    u64 pol = (MN_LOAD == 2u) ? lu_evict_pol() : 0ull;
    float acc = 0.0f;
#if defined(MN_PLANAR)
    mn::Planar pw(w, row, k, lane);
    for (u32 ch = warp; ch < chunks; ch += MN_WARPS) {
        u32 q[8], e[8];
        pw.load(ch, pol, q, e);
#pragma unroll MN_UNROLL
        for (u32 step = 0u; step < 8u; step++) {
            float4 xv = mma::load_x4(x + (ch << 10u) + (step << 7u) + (lane << 2u));
            acc = mn::mxfp8_dot4(acc, mn::e8m0(e[step]), q[step], xv);
        }
    }
#else
    __shared__ __align__(16) u32 sm_buf[MN_WARPS][268];
    const u8* w0 = w + u64(row) * u64(k >> 5u) * 33ull;
    u32* sm_u32 = sm_buf[warp];
    u8* sm_u8 = reinterpret_cast<u8*>(sm_u32);
    for (u32 ch = warp; ch < chunks; ch += MN_WARPS) {
        if (ch >= MN_WARPS) __syncwarp();
        const u8* p = w0 + u64(ch) * 1056ull;
        *reinterpret_cast<uint4*>(sm_u32 + (lane << 2u)) = mn::ld4(p + (lane << 4u), pol);
        *reinterpret_cast<uint4*>(sm_u32 + 128u + (lane << 2u)) =
            mn::ld4(p + 512u + (lane << 4u), pol);
        if (lane < 2u) {
            *reinterpret_cast<uint4*>(sm_u32 + 256u + (lane << 2u)) =
                mn::ld4(p + 1024u + (lane << 4u), pol);
        }
        __syncwarp();
        u32 x_base = ch << 10u;
#pragma unroll MN_UNROLL
        for (u32 step = 0u; step < 8u; step++) {
            float4 xv = mma::load_x4(x + x_base + (step << 7u) + (lane << 2u));
            acc = mn::mxfp8_dot(acc, sm_u32, sm_u8, xv, step, lane);
        }
    }
#endif
    float ws = lu_warp_sum(acc);
    if (lane == 0u) part[warp] = ws;
    prim::block_sync();
    if (threadIdx.x == 0u) {
        float s = 0.0f;
#pragma unroll
        for (u32 wi = 0u; wi < MN_WARPS; wi++) s += part[wi];
#if MN_EPI == 1
        float v = ep_a * s;
        s = v / (1.0f + expf(-v));
#elif MN_EPI == 2
        s = ep_b / (1.0f + expf(-(ep_a * s)));
#endif
        mma::store_y(out, row, s);
    }
}

// Multi-output streaming MXFP8 decode GEMV for 2 sibling projections.
extern "C" __global__ __launch_bounds__(MM_WARPS * 32u, MM_BLK) void MN_MULTI2_ENTRY(
    const mma::x_t* x, const u8* w0, const u8* w1, mma::y_t* y0, mma::y_t* y1, u32 n0, u32 n1,
    u32 k) {
    u32 row0 = blockIdx.x * MM_WARPS;
    u32 warp = threadIdx.x >> 5u;
    bool first = row0 < n0;
    mn::multi_run<MM_WARPS>(x, first ? w0 : w1, first ? y0 : y1,
                            (first ? row0 : row0 - n0) + warp, first ? n0 : n1, k);
}

// Multi-output streaming MXFP8 decode GEMV for 3 sibling projections.
extern "C" __global__ __launch_bounds__(MM_WARPS * 32u, MM_BLK) void MN_MULTI3_ENTRY(
    const mma::x_t* x, const u8* w0, const u8* w1, const u8* w2, mma::y_t* y0, mma::y_t* y1,
    mma::y_t* y2, u32 n0, u32 n1, u32 n2, u32 k) {
    u32 row0 = blockIdx.x * MM_WARPS;
    u32 warp = threadIdx.x >> 5u;
    const u8* w = w2;
    mma::y_t* y = y2;
    u32 n = n2;
    u32 base = row0 - n0 - n1;
    if (row0 < n0) {
        w = w0;
        y = y0;
        n = n0;
        base = row0;
    } else if (row0 < n0 + n1) {
        w = w1;
        y = y1;
        n = n1;
        base = row0 - n0;
    }
    mn::multi_run<MM_WARPS>(x, w, y, base + warp, n, k);
}
