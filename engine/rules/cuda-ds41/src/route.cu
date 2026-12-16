// CUDA fused sqrt-softplus MoE router for DeepSeek-V4.1.
#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN float dsr_ld(const void* p, u64 idx, u32 bf16) {
    if (bf16 != 0u) return prim::from_bf16(static_cast<const u16*>(p)[idx]);
    return static_cast<const float*>(p)[idx];
}

TESSERA_FN void dsr_st(void* p, u64 idx, float v, u32 bf16) {
    if (bf16 != 0u) static_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else static_cast<float*>(p)[idx] = v;
}

TESSERA_FN float dsr_rnd(float v, u32 bf16) {
    return (bf16 != 0u) ? prim::round_bf16(v) : v;
}

TESSERA_FN u32 dsr_ord(float v) {
    u32 b = __float_as_uint(v + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

TESSERA_FN void dsr_shfl_max(u64& key, float& sc) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        u32 olo = __shfl_xor_sync(0xffffffffu, u32(key), mask);
        u32 ohi = __shfl_xor_sync(0xffffffffu, u32(key >> 32u), mask);
        float osc = __shfl_xor_sync(0xffffffffu, sc, mask);
        u64 okey = (u64(ohi) << 32u) | u64(olo);
        if (okey > key) {
            key = okey;
            sc = osc;
        }
    }
}

template <u32 SLOTS>
TESSERA_FN void ds41_route_body(
    const void* raw, const void* bias_t, const void* bias_v, const void* mask,
    void* out_gates, u32* out_ids,
    float inv_temp, float sqrt_up, float sqrt_dn, float route_scale,
    u32 rows, u32 width, u32 k, u32 flags) {
    u32 warp = threadIdx.x >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 warps_per_cta = blockDim.x >> 5u;
    u32 row = blockIdx.x * warps_per_cta + warp;
    if (row >= rows) return;

    u32 raw_bf16 = flags & 1u;
    u32 sc_bf16 = (flags >> 1u) & 1u;
    u32 bt_bf16 = (flags >> 2u) & 1u;
    u32 bv_bf16 = (flags >> 3u) & 1u;
    u32 mk_bf16 = (flags >> 4u) & 1u;
    u32 add_bf16 = (flags >> 5u) & 1u;
    u32 mul_bf16 = (flags >> 6u) & 1u;
    u32 bias_bf16 = (flags >> 7u) & 1u;
    u32 unit_bf16 = (flags >> 8u) & 1u;
    u32 out_bf16 = (flags >> 9u) & 1u;
    u32 has_vl = (flags >> 10u) & 1u;
    u32 norm = (flags >> 11u) & 1u;
    u32 write_ids = (flags >> 12u) & 1u;
    u32 vlm_bf16 = (flags >> 13u) & 1u;

    float tm = 1.0f;
    float vm = 0.0f;
    if (has_vl != 0u) {
        tm = dsr_ld(mask, u64(row), mk_bf16);
        vm = dsr_rnd(1.0f - tm, vlm_bf16);
    }

    float neg_inf = __uint_as_float(0xff800000u);
    u64 base = u64(row) * u64(width);
    u32 ro[SLOTS];
    float rs[SLOTS];
    u32 best_ord = 0u;
    u32 best_idx = 0xffffffffu;
    u32 best_slot = 0u;
    float best_sc = 0.0f;

#pragma unroll
    for (u32 j = 0u; j < SLOTS; j++) {
        u32 idx = j * 32u + lane;
        u32 ord = 0u;
        float sc = 0.0f;
        if (idx < width) {
            float x = dsr_ld(raw, base + u64(idx), raw_bf16);
            if (inv_temp != 1.0f) x *= inv_temp;
            float ax = fabsf(x);
            float sp = fmaxf(x, 0.0f) + log1pf(expf(-ax));
            float s = sp * sqrt_up;
            sc = (s > 0.0f) ? (sqrtf(fmaxf(s, 1e-6f)) * sqrt_dn) : 0.0f;
            sc = dsr_rnd(sc, sc_bf16);
            float bt = dsr_rnd(sc + dsr_ld(bias_t, u64(idx), bt_bf16), add_bf16);
            float v = bt;
            if (has_vl != 0u) {
                float bv = dsr_rnd(sc + dsr_ld(bias_v, u64(idx), bv_bf16), add_bf16);
                float pt = dsr_rnd(bt * tm, mul_bf16);
                float pv = dsr_rnd(bv * vm, mul_bf16);
                v = dsr_rnd(pt + pv, bias_bf16);
            }
            if (v > neg_inf) ord = dsr_ord(v);
        }
        ro[j] = ord;
        rs[j] = sc;
        if (ord > best_ord) {
            best_ord = ord;
            best_idx = idx;
            best_slot = j;
            best_sc = sc;
        }
    }

    float my_sc = 0.0f;
    float ordered_sum = 0.0f;
    u32 my_idx = width;
    for (u32 p = 0u; p < k; p++) {
        u64 cur_k = (best_ord != 0u)
            ? ((u64(best_ord) << 32u) | u64(0xffffffffu - best_idx))
            : 0ull;
        u64 mk = cur_k;
        float ms = best_sc;
        dsr_shfl_max(mk, ms);
        bool valid = (mk != 0ull);
        if (valid && cur_k == mk) {
            u32 old = best_slot;
            best_ord = 0u;
            best_idx = 0xffffffffu;
            best_slot = 0u;
            best_sc = 0.0f;
#pragma unroll
            for (u32 j = 0u; j < SLOTS; j++) {
                if (j == old) ro[j] = 0u;
                if (ro[j] > best_ord) {
                    best_ord = ro[j];
                    best_idx = j * 32u + lane;
                    best_slot = j;
                    best_sc = rs[j];
                }
            }
        }
        if (valid) ordered_sum += ms;
        if (lane == p) {
            my_sc = valid ? ms : 0.0f;
            my_idx = valid ? (0xffffffffu - u32(mk)) : width;
        }
    }

    if (lane < k) {
        u64 out_base = u64(row) * u64(k) + u64(lane);
        if (write_ids != 0u) out_ids[out_base] = my_idx;
        float g = (norm != 0u) ? ((ordered_sum == 0.0f) ? 0.0f : (my_sc / ordered_sum)) : my_sc;
        g = dsr_rnd(g, unit_bf16);
        dsr_st(out_gates, out_base, g * route_scale, out_bf16);
    }
}

}  // namespace

#define DS41_ROUTE_PARAMS                                                    \
    const void* raw, const void* bias_t, const void* bias_v,                 \
        const void* mask, void* out_gates, u32* out_ids, float inv_temp,     \
        float sqrt_up, float sqrt_dn, float route_scale, u32 rows,           \
        u32 width, u32 k, u32 flags

#define DS41_ROUTE_ARGS                                                      \
    raw, bias_t, bias_v, mask, out_gates, out_ids, inv_temp, sqrt_up,        \
        sqrt_dn, route_scale, rows, width, k, flags

// Fused DS4.1 router for width up to 128.
extern "C" __global__ __launch_bounds__(128) void tessera_ds41_route_128(DS41_ROUTE_PARAMS) {
    ds41_route_body<4u>(DS41_ROUTE_ARGS);
}

// Fused DS4.1 router for width up to 256.
extern "C" __global__ __launch_bounds__(128) void tessera_ds41_route_256(DS41_ROUTE_PARAMS) {
    ds41_route_body<8u>(DS41_ROUTE_ARGS);
}

// Fused DS4.1 router for width up to 384.
extern "C" __global__ __launch_bounds__(128) void tessera_ds41_route_384(DS41_ROUTE_PARAMS) {
    ds41_route_body<12u>(DS41_ROUTE_ARGS);
}

// Fused DS4.1 router for width up to 512.
extern "C" __global__ __launch_bounds__(128) void tessera_ds41_route_512(DS41_ROUTE_PARAMS) {
    ds41_route_body<16u>(DS41_ROUTE_ARGS);
}

#endif
