// Merge ordered keys and local column indices.
#include <tessera/1/core>

#if defined(TESSERA_CUDA)
using namespace tessera;

#ifndef ROUTE_ARGMAX_WARPS
#define ROUTE_ARGMAX_WARPS 4u
#endif
#define ROUTE_ARGMAX_THREADS (ROUTE_ARGMAX_WARPS * 32u)

namespace {
struct Peak {
    u32 key = 0, col = ~0u;

    TESSERA_FN void consider(u32 bits, u32 i) {
        // radix::float_key: exclude NaNs and -inf. Zeros tie.
        u32 mag = bits & 0x7fffffffu;
        u32 ord = mag == 0 ? 0x80000000u : (bits >> 31) ? ~bits : bits ^ 0x80000000u;
        if (mag <= 0x7f800000u && bits != 0xff800000u && ord > key) {
            key = ord;
            col = i;
        }
    }

    TESSERA_FN void warp_best() {
#if __CUDA_ARCH__ >= 800
        u32 best = __reduce_max_sync(0xffffffffu, key);
        col = __reduce_min_sync(0xffffffffu, key == best ? col : ~0u);
        key = best;
#else
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            u32 v = __shfl_down_sync(0xffffffffu, key, d);
            u32 i = __shfl_down_sync(0xffffffffu, col, d);
            if (v > key || (v == key && i < col)) { key = v; col = i; }
        }
#endif
    }

    TESSERA_FN void block_best() {
        constexpr u32 warps = ROUTE_ARGMAX_THREADS / 32;
        warp_best();
        if constexpr (warps > 1) {
            __shared__ uint2 shared[warps];
            u32 tid = threadIdx.x;
            if ((tid & 31) == 0) shared[tid >> 5] = make_uint2(key, col);
            __syncthreads();
            if (tid < 32) {
                uint2 p = tid < warps ? shared[tid] : make_uint2(0, ~0u);
                key = p.x;
                col = p.y;
                warp_best();
            }
        }
    }
};

template <typename T>
TESSERA_FN void scan_logits(const T* input, u32* out, u32 width, u32 parts, u32 first, u32 whole) {
    TESSERA_PDL();
    constexpr u32 vec = 16 / sizeof(T);
    u32 row = blockIdx.x / parts;
    const T* x = input + u64(row) * width;
    u32 tid = (blockIdx.x % parts) * ROUTE_ARGMAX_THREADS + threadIdx.x;
    u32 stride = parts * ROUTE_ARGMAX_THREADS;
    Peak p;
    // Align each row independently, including sliced inputs and odd widths.
    u32 head = (0u - u32(reinterpret_cast<u64>(x) / sizeof(T))) & (vec - 1);
    constexpr u32 shift = 32 - 8 * sizeof(T);
    if (tid < head) p.consider(u32(x[tid]) << shift, tid);
    u32 end = width - (width - head) % vec;
    for (u64 i = head + tid * vec; i < end; i += stride * vec) {
        uint4 v = *reinterpret_cast<const uint4*>(x + i);
        u32 words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (u32 j = 0; j < vec; j++) {
            u32 bits = words[j * sizeof(T) / 4];
            if constexpr (sizeof(T) == 2)
                bits = j & 1 ? bits & 0xffff0000u : bits << 16;
            p.consider(bits, u32(i) + j);
        }
    }
    if (tid < width - end) p.consider(u32(x[end + tid]) << shift, end + tid);
    p.block_best();
    if (threadIdx.x == 0) {
        if (parts == 1) out[row] = p.key ? first + p.col : whole;
        else {
            out[2u * blockIdx.x] = p.key;
            out[2u * blockIdx.x + 1] = p.col;
        }
    }
}
}  // namespace

#define ARGMAX_SCAN(NAME, T) \
extern "C" __global__ __launch_bounds__(ROUTE_ARGMAX_THREADS) void NAME( \
    const T* input, u32* out, u32 width, u32 parts, u32 first, u32 whole) { \
    scan_logits(input, out, width, parts, first, whole); \
}

ARGMAX_SCAN(cuda_argmax_f32_v1, u32)
ARGMAX_SCAN(cuda_argmax_bf16_v1, u16)

extern "C" __global__ __launch_bounds__(ROUTE_ARGMAX_THREADS) void cuda_argmax_merge_v1(
    const u32* pairs, u32* out, u32 width, u32 parts, u32 first, u32 whole) {
    TESSERA_PDL();
    Peak p;
    for (u32 j = threadIdx.x; j < parts; j += ROUTE_ARGMAX_THREADS) {
        u32 at = 2u * (blockIdx.x * parts + j);
        u32 key = pairs[at], col = pairs[at + 1];
        if (key > p.key || (key == p.key && col < p.col)) { p.key = key; p.col = col; }
    }
    p.block_best();
    if (threadIdx.x == 0) out[blockIdx.x] = p.col < width ? first + p.col : whole;
}
#endif
