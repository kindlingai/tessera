// RDNA 4 (gfx12) zero-LDS direct-register BF16 GEMV for small-M (5..8) decode/verify.
// Replaces LDS-bound 16x64 WMMA (which wastes half the M-tile and starves CUs at n<=4096)
// with 2-col-per-warp direct FMA + 2x K-prefetch + 6-insn DPP wave reduction.

#include <tessera/1/core>
#include "common.cuh"
#include <tessera/1/epilogue>
#include "mm_common.cuh"

using namespace tessera;

#if defined(TESSERA_HIP)

namespace {

TESSERA_FN float bf16_dot4(float acc, u32 h0, u32 h1, float4 x) {
    return fmaf(__uint_as_float(h0 << 16u), x.x,
                fmaf(__uint_as_float(h0 & 0xFFFF0000u), x.y,
                     fmaf(__uint_as_float(h1 << 16u), x.z,
                          fmaf(__uint_as_float(h1 & 0xFFFF0000u), x.w, acc))));
}

TESSERA_FN void bf16_load_x8(const mm_x_t* __restrict__ xp, float4& x0, float4& x1) {
#if ROCM_MM_X_BF16
    uint4 u = *reinterpret_cast<const uint4*>(xp);
    x0 = make_float4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                     __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u));
    x1 = make_float4(__uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
                     __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u));
#else
    x0 = *reinterpret_cast<const float4*>(xp);
    x1 = *reinterpret_cast<const float4*>(xp + 4u);
#endif
}

template <bool FULL_M>
TESSERA_FN void mv8_accum2(const mm_x_t* __restrict__ x, u32 m, u32 k, u32 kk, uint4 w0, uint4 w1,
                           float (&acc0)[8], float (&acc1)[8]) {
#pragma unroll
    for (u32 r = 0u; r < 8u; r++) {
        if (FULL_M || r < m) {
            float4 x0, x1;
            bf16_load_x8(x + u64(r) * k + kk, x0, x1);
            acc0[r] = bf16_dot4(acc0[r], w0.x, w0.y, x0);
            acc0[r] = bf16_dot4(acc0[r], w0.z, w0.w, x1);
            acc1[r] = bf16_dot4(acc1[r], w1.x, w1.y, x0);
            acc1[r] = bf16_dot4(acc1[r], w1.z, w1.w, x1);
        }
    }
}

template <bool FULL_M>
TESSERA_FN void mv8_loop(const mm_x_t* __restrict__ x, const u16* __restrict__ wp0,
                         const u16* __restrict__ wp1, u32 m, u32 k, u32 lane, float (&acc0)[8],
                         float (&acc1)[8]) {
    u32 kk = lane << 3u;
    for (; kk + 256u < k; kk += 512u) {
        uint4 w0a = *reinterpret_cast<const uint4*>(wp0 + kk);
        uint4 w1a = *reinterpret_cast<const uint4*>(wp1 + kk);
        uint4 w0b = *reinterpret_cast<const uint4*>(wp0 + kk + 256u);
        uint4 w1b = *reinterpret_cast<const uint4*>(wp1 + kk + 256u);
        mv8_accum2<FULL_M>(x, m, k, kk, w0a, w1a, acc0, acc1);
        mv8_accum2<FULL_M>(x, m, k, kk + 256u, w0b, w1b, acc0, acc1);
    }
    if (kk < k) {
        uint4 w0 = *reinterpret_cast<const uint4*>(wp0 + kk);
        uint4 w1 = *reinterpret_cast<const uint4*>(wp1 + kk);
        mv8_accum2<FULL_M>(x, m, k, kk, w0, w1, acc0, acc1);
    }
}

}  // namespace

#define ROCM_MM_MV8_THREADS 64
#define ROCM_MM_MV8_W8_THREADS 256
#ifdef ROCM_MM_WAVES
#define ROCM_MM_MV8_BOUNDS(NT) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(ROCM_MM_WAVES, 16)))
#else
#define ROCM_MM_MV8_BOUNDS(NT) __launch_bounds__(NT)
#endif

extern "C" __global__ ROCM_MM_MV8_BOUNDS(ROCM_MM_MV8_THREADS) void rocm_mm_bf16_mv8(
    const mm_x_t* __restrict__ x, const u16* __restrict__ w, const mm_o_t* __restrict__ other,
    const u8* __restrict__ bias_p, mm_y_t* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, u32) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 c0 = (blockIdx.x * 2u + warp) * 2u;
    if (c0 >= n) return;
    bool has1 = (c0 + 1u < n);
    const u16* wp0 = w + u64(c0) * k;
    const u16* wp1 = has1 ? (wp0 + k) : wp0;

    float acc0[8] = {}, acc1[8] = {};
    if (m == 8u) {
        mv8_loop<true>(x, wp0, wp1, 8u, k, lane, acc0, acc1);
    } else {
        mv8_loop<false>(x, wp0, wp1, m, k, lane, acc0, acc1);
    }

    float my_v = 0.0f;
#pragma unroll
    for (u32 r = 0u; r < 8u; r++) {
        if (r < m) {
            float v0 = wave_sum(acc0[r]);
            if (lane == r) my_v = v0;
            if (has1) {
                float v1 = wave_sum(acc1[r]);
                if (lane == 8u + r) my_v = v1;
            }
        }
    }
    if (lane < 16u) {
        u32 r = lane & 7u;
        u32 col = c0 + (lane >> 3u);
        if (r < m && col < n) {
            u64 out_i = u64(r) * n + col;
            if (mode == 0u) {
                store_y_elem(y, out_i, my_v);
            } else {
                float bv = load_mm_bias(mode, other, bias_p, col);
                store_y_elem(y, out_i, mm_act_val(my_v, epi::code(mode), bv, other, out_i));
            }
        }
    }
}

// 1-col/warp (8 warps/WG, 0 LDS) high-occupancy BF16 GEMV for large m=5..8 projections.
extern "C" __global__ ROCM_MM_MV8_BOUNDS(ROCM_MM_MV8_W8_THREADS) void rocm_mm_bf16_mv8_w8(
    const mm_x_t* __restrict__ x, const u16* __restrict__ w, const mm_o_t* __restrict__ other,
    const u8* __restrict__ bias_p, mm_y_t* __restrict__ y, u32 m, u32 n, u32 k, u32 mode, u32) {
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 col = blockIdx.x * 8u + warp;
    if (col >= n) return;
    const u16* wp = w + u64(col) * k;

    float acc[8] = {};
    if (m == 8u) {
        for (u32 kk = lane << 3u; kk < k; kk += 256u) {
            uint4 h = *reinterpret_cast<const uint4*>(wp + kk);
#pragma unroll
            for (u32 r = 0u; r < 8u; r++) {
                float4 x0, x1;
                bf16_load_x8(x + u64(r) * k + kk, x0, x1);
                acc[r] = bf16_dot4(acc[r], h.x, h.y, x0);
                acc[r] = bf16_dot4(acc[r], h.z, h.w, x1);
            }
        }
    } else {
        for (u32 kk = lane << 3u; kk < k; kk += 256u) {
            uint4 h = *reinterpret_cast<const uint4*>(wp + kk);
#pragma unroll
            for (u32 r = 0u; r < 8u; r++) {
                if (r < m) {
                    float4 x0, x1;
                    bf16_load_x8(x + u64(r) * k + kk, x0, x1);
                    acc[r] = bf16_dot4(acc[r], h.x, h.y, x0);
                    acc[r] = bf16_dot4(acc[r], h.z, h.w, x1);
                }
            }
        }
    }

    float my_v = 0.0f;
#pragma unroll
    for (u32 r = 0u; r < 8u; r++) {
        if (r < m) {
            float v = wave_sum(acc[r]);
            if (lane == r) my_v = v;
        }
    }
    if (lane < m) {
        u64 out_i = u64(lane) * n + col;
        if (mode == 0u) {
            store_y_elem(y, out_i, my_v);
        } else {
            float bv = load_mm_bias(mode, other, bias_p, col);
            store_y_elem(y, out_i, mm_act_val(my_v, epi::code(mode), bv, other, out_i));
        }
    }
}

#undef ROCM_MM_MV8_BOUNDS
#undef ROCM_MM_MV8_W8_THREADS
#undef ROCM_MM_MV8_THREADS

#endif
