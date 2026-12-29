// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint PM_TX_BK = 64u;
constant constexpr uint PM_TX_STRIDE = 72u;
constant constexpr uint PM_MX4_BK = 32u;
constant constexpr uint PM_MX4_STRIDE = 40u;

using PmDevB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using PmGrpB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;

// Zeroes one out-of-range expert tile in `out`.
template <uint BN, uint NSG>
static inline void pm_tx_zero_oob(
    device float *out, threadgroup const uint *row_ids,
    uint nr, uint n, uint col0, uint rem_n, uint tid) {
    uint simd = tid >> 5u, lane = tid & 31u;
    uint c = (BN == 32u) ? ((lane & 7u) << 2u) : ((BN == 64u) ? ((lane & 15u) << 2u) : (lane << 2u));
    uint r_start = (BN == 32u) ? (simd * 4u + (lane >> 3u)) : ((BN == 64u) ? (simd * 2u + (lane >> 4u)) : simd);
    uint r_step = (BN == 32u) ? (NSG * 4u) : ((BN == 64u) ? (NSG * 2u) : NSG);
    for (uint r = r_start; r < nr; r += r_step) {
        uint rr = row_ids[r];
        if (c + 4u <= rem_n) *(device float4 *)(out + ulong(rr) * n + col0 + c) = float4(0.0f);
        else for (uint j = 0u; j < 4u && c + j < rem_n; j++) out[ulong(rr) * n + col0 + c + j] = 0.0f;
    }
}

// Clamped or plain SwiGLU on scalar gate and up values.
static inline float pm_swiglu(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = min(g, lim);
        u = clamp(u, -lim, lim);
    }
    return (g / (1.0f + exp(clamp(-g, -80.0f, 80.0f)))) * u;
}

// Scatters cooperative accumulator through `os`, applying post-op or SwiGLU.
template <bool FUSED_GU, uint BN, uint NSG, uint OUT_ROWS, typename A>
static inline void pm_tx_store(
    thread A &acc, threadgroup float *os, threadgroup const uint *row_ids,
    device float *out, uint nr, uint n, uint col0, uint rem_n,
    uint post, float cap, uint tid) {
    uint simd = tid >> 5u, lane = tid & 31u;
    for (uint r_off = 0u; r_off < nr; r_off += OUT_ROWS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto at = acc.get_multidimensional_index(i);
                uint col = uint(at[0]), row = uint(at[1]);
                if (row >= r_off && row < r_off + OUT_ROWS) {
                    os[(row - r_off) * BN + col] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_end = min(OUT_ROWS, nr - r_off);
        uint c = FUSED_GU ? ((lane & 7u) << 2u) : ((BN == 64u) ? ((lane & 15u) << 2u) : (lane << 2u));
        uint r_start = FUSED_GU ? (simd * 4u + (lane >> 3u)) : ((BN == 64u) ? (simd * 2u + (lane >> 4u)) : simd);
        uint r_step = FUSED_GU ? (NSG * 4u) : ((BN == 64u) ? (NSG * 2u) : NSG);
        for (uint r = r_start; r < r_end; r += r_step) {
            uint rr = row_ids[r_off + r];
            ulong dst = ulong(rr) * n + col0 + c;
            if (c + 4u <= rem_n) {
                if constexpr (FUSED_GU) {
                    float4 g = *(threadgroup float4 *)(os + r * BN + c);
                    float4 u = *(threadgroup float4 *)(os + r * BN + 32u + c);
                    *(device float4 *)(out + dst) = float4(
                        pm_swiglu(g.x, u.x, cap), pm_swiglu(g.y, u.y, cap),
                        pm_swiglu(g.z, u.z, cap), pm_swiglu(g.w, u.w, cap));
                } else {
                    float4 v = *(threadgroup float4 *)(os + r * BN + c);
                    if (post != 0u) {
                        v = float4(
                            mx4_post(v.x, post, cap), mx4_post(v.y, post, cap),
                            mx4_post(v.z, post, cap), mx4_post(v.w, post, cap));
                    }
                    *(device float4 *)(out + dst) = v;
                }
            } else {
                for (uint j = 0u; j < 4u && c + j < rem_n; j++) {
                    if constexpr (FUSED_GU) {
                        out[dst + j] = pm_swiglu(os[r * BN + c + j], os[r * BN + 32u + c + j], cap);
                    } else {
                        out[dst + j] = mx4_post(os[r * BN + c + j], post, cap);
                    }
                }
            }
        }
    }
}

// Gathers routed F32 activation rows as BF16 into SMEM.
template <uint BM, uint BK, uint STRIDE, uint NTH, bool K_ALIGNED>
static inline void pm_tx_stage_a(
    threadgroup bfloat *a_s, device const float *x, threadgroup const uint *x_rows,
    uint nr, uint k0, uint k, uint tid) {
    constexpr uint TH_PER_ROW = BK >> 2u;
    constexpr uint RSTEP = NTH / TH_PER_ROW;
    uint r0 = tid / TH_PER_ROW;
    uint c0 = (tid & (TH_PER_ROW - 1u)) << 2u;
    uint cc = k0 + c0;
    bool full_k = K_ALIGNED || (cc + 4u <= k);
    #pragma unroll
    for (uint r = r0; r < BM; r += RSTEP) {
        bfloat4 v = bfloat4(0.0bf);
        if (r < nr) {
            device const float *xp = x + ulong(x_rows[r]) * k + cc;
            if (full_k) {
                v = bfloat4(*(device const float4 *)xp);
            } else if (cc < k) {
                v.x = bfloat(xp[0]);
                if (cc + 1u < k) v.y = bfloat(xp[1]);
                if (cc + 2u < k) v.z = bfloat(xp[2]);
                if (cc + 3u < k) v.w = bfloat(xp[3]);
            }
        }
        *(threadgroup bfloat4 *)(a_s + r * STRIDE + c0) = v;
    }
}

// Stages one MXFP4 activation slice using hoisted pointers.
template <uint BM, uint NTH>
static inline void pm_mx4_stage_a(
    threadgroup bfloat *a_s, uint ar0, uint ac0, uint k0,
    device const float *xp0, device const float *xp1) {
    constexpr uint RSTEP = NTH >> 3u;
    if (ar0 < BM) {
        bfloat4 v0 = xp0 ? bfloat4(*(device const float4 *)(xp0 + k0)) : bfloat4(0.0bf);
        *(threadgroup bfloat4 *)(a_s + ar0 * PM_MX4_STRIDE + ac0) = v0;
    }
    if constexpr (BM > RSTEP) {
        if (ar0 + RSTEP < BM) {
            bfloat4 v1 = xp1 ? bfloat4(*(device const float4 *)(xp1 + k0)) : bfloat4(0.0bf);
            *(threadgroup bfloat4 *)(a_s + (ar0 + RSTEP) * PM_MX4_STRIDE + ac0) = v1;
        }
    }
}

// Decodes one MXFP4 weight row pair into `b_s`.
template <uint RSTEP>
static inline void pm_mx4_stage_b2(
    threadgroup bfloat *b_s, uint r0, uint sub, uint blk,
    device const uchar *wp0, device const uchar *wp1) {
    ulong boff = ulong(blk) * 17ull;
    bfloat4 v0 = bfloat4(0.0bf), v1 = bfloat4(0.0bf);
    if (wp0) {
        float sc;
        float4 w0, w1;
        mx4_decode8<float4>(wp0 + boff, sub, sc, w0, w1);
        v0 = bfloat4(w0 * sc);
        v1 = bfloat4(w1 * sc);
    }
    *(threadgroup bfloat4 *)(b_s + r0 * PM_MX4_STRIDE + sub * 8u) = v0;
    *(threadgroup bfloat4 *)(b_s + r0 * PM_MX4_STRIDE + sub * 8u + 4u) = v1;

    bfloat4 u0 = bfloat4(0.0bf), u1 = bfloat4(0.0bf);
    if (wp1) {
        float sc;
        float4 w0, w1;
        mx4_decode8<float4>(wp1 + boff, sub, sc, w0, w1);
        u0 = bfloat4(w0 * sc);
        u1 = bfloat4(w1 * sc);
    }
    *(threadgroup bfloat4 *)(b_s + (r0 + RSTEP) * PM_MX4_STRIDE + sub * 8u) = u0;
    *(threadgroup bfloat4 *)(b_s + (r0 + RSTEP) * PM_MX4_STRIDE + sub * 8u + 4u) = u1;
}

// Grouped Metal 4 matmul2d prefill for BF16 experts.
template <uint BM, uint BN, uint NSG>
static inline void pm_bf16_tx_body(
    device const float *x, device const bfloat *w, device const uint *ids, device float *out,
    uint rows, uint n, uint k, uint count, uint stride, uint offset, uint repeat,
    uint post, float cap, uint2 tg, uint tid,
    threadgroup bfloat *a_s, threadgroup float *os,
    threadgroup uint *row_ids, threadgroup uint *x_rows) {
    constexpr uint BK = PM_TX_BK, STRIDE = PM_TX_STRIDE;
    constexpr uint NTH = NSG * 32u, OUT_ROWS = (BM < 16u) ? BM : 16u;

    uint ob = tg.x, t = tg.y;
    if (t >= ids[0]) return;
    uint e = ids[1u + 3u * t], start = ids[2u + 3u * t], nr = ids[3u + 3u * t];
    uint max_tiles = min(rows, rows / BM + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    if (tid < nr) {
        uint rr = order[start + tid];
        row_ids[tid] = rr;
        x_rows[tid] = rr / repeat;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col0 = ob * BN;
    if (col0 >= n) return;
    uint rem_n = min(BN, n - col0);
    if (e == count) {
        pm_tx_zero_oob<BN, NSG>(out, row_ids, nr, n, col0, rem_n, tid);
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    PmGrpB ta(a_s, dextents<int32_t, 2>(BK, int(BM)), array<int32_t, 2>({1, int(STRIDE)}));
    auto acc = op.template get_destination_cooperative_tensor<PmGrpB, PmDevB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    ulong base_row = ulong(e) * stride + offset + col0;
    for (uint k0 = 0u; k0 < k; k0 += BK) {
        pm_tx_stage_a<BM, BK, STRIDE, NTH, false>(a_s, x, x_rows, nr, k0, k, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rem_k = min(BK, k - k0);
        PmDevB tb((device bfloat *)(w + base_row * k + k0), dextents<int32_t, 2>(int(rem_k), int(rem_n)), array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    pm_tx_store<false, BN, NSG, OUT_ROWS>(acc, os, row_ids, out, nr, n, col0, rem_n, post, cap, tid);
}

// Grouped double-buffered MXFP4 matmul2d: single or fused SwiGLU.
template <bool FUSED_GU, uint BM, uint BN, uint NSG, uint NBUF>
static inline void pm_mx4_body(
    device const float *x, device const uchar *wg, device const uchar *wu,
    device const uint *ids, device float *out,
    uint rows, uint n, uint k, uint count, uint stride, uint off_g, uint off_u, uint repeat,
    uint post, float cap, uint ks, uint2 tg, uint tid,
    threadgroup bfloat a_s[NBUF][BM * PM_MX4_STRIDE],
    threadgroup bfloat b_s[NBUF][BN * PM_MX4_STRIDE],
    threadgroup float *os, threadgroup uint *row_ids, threadgroup uint *x_rows) {
    constexpr uint BK = PM_MX4_BK, STRIDE = PM_MX4_STRIDE;
    constexpr uint NTH = NSG * 32u, RSTEP_A = NTH >> 3u, RSTEP_B = NTH >> 2u;
    constexpr uint BN_OUT = FUSED_GU ? 32u : BN;
    constexpr uint OUT_ROWS = (BM < 16u) ? BM : 16u;

    uint t = tg.y;
    if (t >= ids[0]) return;
    uint n_tiles = (n + BN_OUT - 1u) / BN_OUT;
    uint ob = (!FUSED_GU && ks > 1u) ? (tg.x % n_tiles) : tg.x;
    uint p = (!FUSED_GU && ks > 1u) ? (tg.x / n_tiles) : 0u;
    if (p >= ks) return;
    uint col0 = ob * BN_OUT;
    if (col0 >= n) return;

    uint e = ids[1u + 3u * t], start = ids[2u + 3u * t], nr = ids[3u + 3u * t];
    uint max_tiles = min(rows, rows / BM + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    if (tid < nr) {
        uint rr = order[start + tid];
        row_ids[tid] = rr;
        x_rows[tid] = rr / repeat;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out_p = (!FUSED_GU && ks > 1u) ? (out + ulong(p) * ulong(rows) * ulong(n)) : out;
    uint rem_n = min(BN_OUT, n - col0);
    uint nblk = k >> 5u;
    uint chunk = (!FUSED_GU && ks > 1u) ? ((nblk + ks - 1u) / ks) : nblk;
    uint b0 = p * chunk;
    uint b1 = min(nblk, b0 + chunk);
    if (e == count || b0 >= b1) {
        pm_tx_zero_oob<BN_OUT, NSG>(out_p, row_ids, nr, n, col0, rem_n, tid);
        return;
    }

    uint ar0 = tid >> 3u, ac0 = (tid & 7u) << 2u;
    device const float *xp0 = (ar0 < nr) ? (x + ulong(x_rows[ar0]) * k + ac0) : nullptr;
    device const float *xp1 = (BM > RSTEP_A && ar0 + RSTEP_A < nr)
        ? (x + ulong(x_rows[ar0 + RSTEP_A]) * k + ac0) : nullptr;

    uint sub = tid & 3u, r0 = tid >> 2u;
    ulong row_bytes = ulong(nblk) * 17ull;
    ulong base_g = ulong(e) * stride + off_g + col0;
    device const uchar *wp0 = (r0 < rem_n) ? (wg + (base_g + r0) * row_bytes) : nullptr;
    device const uchar *wp1 = nullptr;
    if constexpr (FUSED_GU) {
        ulong base_u = ulong(e) * stride + off_u + col0;
        wp1 = (r0 < rem_n) ? (wu + (base_u + r0) * row_bytes) : nullptr;
    } else {
        wp1 = (r0 + RSTEP_B < rem_n) ? (wg + (base_g + r0 + RSTEP_B) * row_bytes) : nullptr;
    }

    using StatA = tensor<threadgroup bfloat, extents<int32_t, int(BK), int(BM)>, tensor_inline>;
    using StatB = tensor<threadgroup bfloat, extents<int32_t, int(BK), int(BN)>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto acc = op.template get_destination_cooperative_tensor<StatA, StatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if constexpr (NBUF == 2u) {
        pm_mx4_stage_a<BM, NTH>(a_s[0], ar0, ac0, b0 << 5u, xp0, xp1);
        pm_mx4_stage_b2<RSTEP_B>(b_s[0], r0, sub, b0, wp0, wp1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint buf = 0u;
        for (uint blk = b0; blk < b1; blk++) {
            uint nxt = buf ^ 1u;
            StatA ta(a_s[buf], extents<int32_t, int(BK), int(BM)>(), array<int32_t, 2>({1, int(STRIDE)}));
            StatB tb(b_s[buf], extents<int32_t, int(BK), int(BN)>(), array<int32_t, 2>({1, int(STRIDE)}));
            op.run(ta, tb, acc);
            if (blk + 1u < b1) {
                pm_mx4_stage_a<BM, NTH>(a_s[nxt], ar0, ac0, (blk + 1u) << 5u, xp0, xp1);
                pm_mx4_stage_b2<RSTEP_B>(b_s[nxt], r0, sub, blk + 1u, wp0, wp1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf = nxt;
        }
    } else {
        StatA ta(a_s[0], extents<int32_t, int(BK), int(BM)>(), array<int32_t, 2>({1, int(STRIDE)}));
        StatB tb(b_s[0], extents<int32_t, int(BK), int(BN)>(), array<int32_t, 2>({1, int(STRIDE)}));
        for (uint blk = b0; blk < b1; blk++) {
            pm_mx4_stage_a<BM, NTH>(a_s[0], ar0, ac0, blk << 5u, xp0, xp1);
            pm_mx4_stage_b2<RSTEP_B>(b_s[0], r0, sub, blk, wp0, wp1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(ta, tb, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    pm_tx_store<FUSED_GU, BN, NSG, OUT_ROWS>(
        acc, os, row_ids, out_p, nr, n, col0, rem_n, (!FUSED_GU && ks > 1u) ? 0u : post, cap, tid);
}

#define PM_TX_ARGS(WT) \
    device const float *x [[buffer(0)]], device const WT *w [[buffer(1)]], \
    device const uint *ids [[buffer(2)]], device float *out [[buffer(3)]], \
    constant uint &rows [[buffer(4)]], constant uint &n [[buffer(5)]], \
    constant uint &k [[buffer(6)]], constant uint &count [[buffer(7)]], \
    constant uint &stride [[buffer(8)]], constant uint &offset [[buffer(9)]], \
    constant uint &repeat [[buffer(10)]], constant uint &first [[buffer(11)]], \
    constant uint &post [[buffer(12)]], constant float &cap [[buffer(13)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define PM_MX4_TX_ARGS \
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device const uint *ids [[buffer(2)]], device float *out [[buffer(3)]], \
    constant uint &rows [[buffer(4)]], constant uint &n [[buffer(5)]], \
    constant uint &k [[buffer(6)]], constant uint &count [[buffer(7)]], \
    constant uint &stride [[buffer(8)]], constant uint &offset [[buffer(9)]], \
    constant uint &repeat [[buffer(10)]], constant uint &first [[buffer(11)]], \
    constant uint &post [[buffer(12)]], constant float &cap [[buffer(13)]], \
    constant uint &ks [[buffer(14)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define PM_MX4_GU_ARGS \
    device const float *x [[buffer(0)]], device const uchar *wg [[buffer(1)]], \
    device const uchar *wu [[buffer(2)]], device const uint *ids [[buffer(3)]], \
    device float *out [[buffer(4)]], \
    constant uint &rows [[buffer(5)]], constant uint &n [[buffer(6)]], \
    constant uint &k [[buffer(7)]], constant uint &count [[buffer(8)]], \
    constant uint &stride [[buffer(9)]], constant uint &off_g [[buffer(10)]], \
    constant uint &off_u [[buffer(11)]], constant uint &repeat [[buffer(12)]], \
    constant float &lim [[buffer(13)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define PM_BF16_TX(NAME, BM) \
kernel void NAME(PM_TX_ARGS(bfloat)) { \
    (void)first; \
    threadgroup union { bfloat a_s[BM * PM_TX_STRIDE]; float os[((BM < 16u) ? BM : 16u) * 128u]; } sm; \
    threadgroup uint row_ids[BM]; \
    threadgroup uint x_rows[BM]; \
    pm_bf16_tx_body<BM, 128u, 4u>(x, w, ids, out, rows, n, k, count, stride, offset, repeat, post, cap, tg, tid, sm.a_s, sm.os, row_ids, x_rows); \
}

#define PM_MX4_TX(NAME, BM, BN, NSG, NBUF) \
kernel void NAME(PM_MX4_TX_ARGS) { \
    (void)first; \
    threadgroup union { \
        struct { bfloat a[NBUF][BM * PM_MX4_STRIDE]; bfloat b[NBUF][BN * PM_MX4_STRIDE]; } ab; \
        float os[((BM < 16u) ? BM : 16u) * BN]; \
    } sm; \
    threadgroup uint row_ids[BM]; \
    threadgroup uint x_rows[BM]; \
    pm_mx4_body<false, BM, BN, NSG, NBUF>(x, w, w, ids, out, rows, n, k, count, stride, offset, offset, repeat, post, cap, ks, tg, tid, sm.ab.a, sm.ab.b, sm.os, row_ids, x_rows); \
}

#define PM_MX4_GU(NAME, BM) \
kernel void NAME(PM_MX4_GU_ARGS) { \
    threadgroup union { \
        struct { bfloat a[2][BM * PM_MX4_STRIDE]; bfloat b[2][64u * PM_MX4_STRIDE]; } ab; \
        float os[((BM < 16u) ? BM : 16u) * 64u]; \
    } sm; \
    threadgroup uint row_ids[BM]; \
    threadgroup uint x_rows[BM]; \
    pm_mx4_body<true, BM, 64u, 4u, 2u>(x, wg, wu, ids, out, rows, n, k, count, stride, off_g, off_u, repeat, 0u, lim, 1u, tg, tid, sm.ab.a, sm.ab.b, sm.os, row_ids, x_rows); \
}

PM_BF16_TX(pm_bf16_tx, 64u)
PM_MX4_TX(pm_mxfp4_tx8, 8u, 64u, 4u, 2u)
PM_MX4_TX(pm_mxfp4_tx16, 16u, 64u, 4u, 2u)
PM_MX4_TX(pm_mxfp4_tx32, 32u, 64u, 4u, 2u)
PM_MX4_TX(pm_mxfp4_tx64, 64u, 128u, 8u, 1u)
PM_MX4_GU(pm_mxfp4_gu_tx8, 8u)
PM_MX4_GU(pm_mxfp4_gu_tx16, 16u)
PM_MX4_GU(pm_mxfp4_gu_tx32, 32u)
