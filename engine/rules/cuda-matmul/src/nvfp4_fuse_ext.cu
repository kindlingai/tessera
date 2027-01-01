// Fused clamped-ReLU^2 and wide-residual NVFP4 or BF16 tiled pack.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "nvfp4_common.cuh"

#define NV4E_THREADS 256

#ifndef NV4E_KIND
#define NV4E_KIND 1
#endif
#ifndef NV4E_TRIPS
#define NV4E_TRIPS 4
#endif
#ifndef NV4E_CACHE
#define NV4E_CACHE 1
#endif
#ifndef NV4E_CLAMP_BITS
#define NV4E_CLAMP_BITS 0u
#endif
#ifndef NV4E_OUT_BF16
#define NV4E_OUT_BF16 1
#endif
#ifndef NV4W_HAS_WRITE
#define NV4W_HAS_WRITE 0
#endif
#ifndef NV4W_DUAL
#define NV4W_DUAL 0
#endif
#ifndef NV4W_KEEP_NORM
#define NV4W_KEEP_NORM 1
#endif
#ifndef NV4W_BF_MASK
#define NV4W_BF_MASK 0u
#endif

#if defined(TESSERA_CUDA)
using namespace tessera;

namespace {

constexpr u32 NV4W_MAX_STREAMS = 8u;

TESSERA_FN float nv4e_relu2_one(float v) {
#if NV4E_CLAMP_BITS != 0u
    v = prim::softcap_bits(v, u32(NV4E_CLAMP_BITS));
#endif
    float r = fmaxf(v, 0.0f);
    return r * r;
}

TESSERA_FN float4 nv4e_relu2_4(float4 v) {
    float4 o = make_float4(
        nv4e_relu2_one(v.x), nv4e_relu2_one(v.y),
        nv4e_relu2_one(v.z), nv4e_relu2_one(v.w)
    );
#if NV4E_OUT_BF16
    uint2 pk = make_uint2(prim::to_bf16x2(o.x, o.y), prim::to_bf16x2(o.z, o.w));
    return nv4_u2_f4(pk);
#else
    return o;
#endif
}

TESSERA_FN float nv4w_scalar(const u8* p, u32 idx, bool bf) {
    return bf ? prim::from_bf16(reinterpret_cast<const u16*>(p)[idx])
              : reinterpret_cast<const float*>(p)[idx];
}

TESSERA_FN float nv4w_sig(float z) {
    return 1.0f / (1.0f + __expf(-z));
}

TESSERA_FN float4 nv4w_fma4(float4 a, float s, float4 b) {
    return make_float4(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z), fmaf(a.w, s, b.w));
}

TESSERA_FN float nv4w_sq4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

TESSERA_FN float4 nv4w_scale4(float4 v, float inv, float4 g) {
    return make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
}

struct Nv4wRow {
    const u8* streams;
    const u8* upd;
    u8* streams_out;
    u64 row_u;
    u64 row_s;
    u32 k;
    u32 s_cnt;
    bool emit;
    const float* ww;
    const float* ret;
    const float* rwa;
    const float* rwb;
};

template <bool SB, bool UB, bool SOB>
TESSERA_FN void nv4w_eval_elem(const Nv4wRow& r, u32 col, float4& acc_a, float4& acc_b) {
    acc_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    acc_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if NV4W_HAS_WRITE
    float4 u = nv4_load4<UB>(r.upd, r.row_u + col);
#pragma unroll 1
    for (u32 s = 0u; s < r.s_cnt; s++) {
        u64 so = r.row_s + u64(s) * r.k + col;
        float4 st = nv4_load4<SB>(r.streams, so);
        float ws = r.ww[s], rs = r.ret[s];
        float4 ns = make_float4(
            fmaf(st.x, rs, u.x * ws), fmaf(st.y, rs, u.y * ws),
            fmaf(st.z, rs, u.z * ws), fmaf(st.w, rs, u.w * ws)
        );
        if (r.emit) {
            if constexpr (SOB) {
                uint2 pk = make_uint2(prim::to_bf16x2(ns.x, ns.y), prim::to_bf16x2(ns.z, ns.w));
                u16* p = reinterpret_cast<u16*>(r.streams_out) + so;
                if ((reinterpret_cast<u64>(p) & 7ull) == 0ull) {
                    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(pk.x), "r"(pk.y) : "memory");
                } else {
                    p[0] = static_cast<u16>(pk.x); p[1] = static_cast<u16>(pk.x >> 16u);
                    p[2] = static_cast<u16>(pk.y); p[3] = static_cast<u16>(pk.y >> 16u);
                }
                ns = nv4_u2_f4(pk);
            } else {
                nv4_store4_cs<false>(r.streams_out, so, ns);
            }
        }
        acc_a = nv4w_fma4(ns, r.rwa[s], acc_a);
#if NV4W_DUAL
        acc_b = nv4w_fma4(ns, r.rwb[s], acc_b);
#endif
    }
#else
#pragma unroll 1
    for (u32 s = 0u; s < r.s_cnt; s++) {
        float4 st = nv4_load4<SB>(r.streams, r.row_s + u64(s) * r.k + col);
        acc_a = nv4w_fma4(st, r.rwa[s], acc_a);
    }
#endif
}

template <bool SOB>
TESSERA_FN void nv4w_mix_out(const Nv4wRow& r, u32 col, float4& acc_a, float4& acc_b) {
    acc_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    acc_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (u32 s = 0u; s < r.s_cnt; s++) {
        float4 st = nv4_load4<SOB>(r.streams_out, r.row_s + u64(s) * r.k + col);
        acc_a = nv4w_fma4(st, r.rwa[s], acc_a);
#if NV4W_DUAL
        acc_b = nv4w_fma4(st, r.rwb[s], acc_b);
#endif
    }
}

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
struct Nv4RowCtx {
    u32 ns, row, tid, warp, lane, by0, lr;
    u32* out_u32;
    u64 c_tiles;
    float* row_scales;

    TESSERA_FN bool init(u8* out, u32 m, u32 k, bool dyn) {
        ns = (k + 127u) >> 7u;
        u32 m_blk = ((m + 255u) >> 8u) << 1u;
        row = blockIdx.x;
        tid = threadIdx.x;
        warp = tid >> 5u;
        lane = tid & 31u;
        if (row >= (m_blk << 7u)) return false;
        out_u32 = reinterpret_cast<u32*>(out);
        c_tiles = u64(m_blk) * ns * 2048ull;
        u64 s_tiles = u64(m_blk) * ns * 256ull;
        row_scales = reinterpret_cast<float*>(out_u32 + c_tiles + s_tiles);
        by0 = row >> 7u;
        lr = row & 127u;
        if (row >= m) {
            nv4_zero_fp4_row(out_u32, c_tiles, row_scales, dyn, by0, lr, ns, row, tid, warp, lane);
            return false;
        }
        return true;
    }
};
#endif

}  // namespace

// Kind 1: (clamped) ReLU^2 -> static tiled FP4 pack.
#if NV4E_KIND == 1 && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
extern "C" __global__ __launch_bounds__(NV4E_THREADS) void tessera_nvfp4_pack_relu2_tiled(
    const u8* x, u8* out, u32 m, u32 k, u32 flags, float scale
) {
    u32 ns = (k + 127u) >> 7u;
    u32 m_blk = ((m + 255u) >> 8u) << 1u;
    u64 m_pad = u64(m_blk) << 7u;
    u64 warp_id = (u64(blockIdx.x) * 256ull + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= m_pad * ns) return;
    u32 row = static_cast<u32>(warp_id / ns);
    u32 s = static_cast<u32>(warp_id - u64(row) * ns);
    u32 by0 = row >> 7u, lr = row & 127u;
    u64 tile = u64(by0) * ns + s;
    u32* out_u32 = reinterpret_cast<u32*>(out);
    u64 c_off = tile * 2048ull + lr * 16u;
    u64 s_off = u64(m_blk) * ns * 2048ull + tile * 256ull + lr * 2u;
    if (row >= m) {
        if (lane < 16u) nv4_st_cs_u32(out_u32 + c_off + lane, 0u);
        if (lane < 2u) nv4_st_cs_u32(out_u32 + s_off + lane, 0u);
        return;
    }
    u32 col = (s << 7u) + (lane << 2u);
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < k) {
        a = nv4e_relu2_4(nv4_load4_dyn(x, u64(row) * k + col, (flags & 1u) != 0u));
    }
    __syncwarp();
    float inv6s = (scale > 0.0f) ? ((1.0f / 6.0f) / scale) : 0.0f;
    nv4_emit_fp4_tile(a, scale, inv6s, out_u32, c_off, s_off, lr, lane);
}
#endif

// Kind 2: (clamped) ReLU^2 -> dynamic per-row tiled FP4 pack.
#if NV4E_KIND == 2 && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
extern "C" __global__ __launch_bounds__(NV4E_THREADS) void tessera_nvfp4_pack_relu2_dyn(
    const u8* x, u8* out, u32 m, u32 k, u32 flags
) {
    __shared__ float sm[8];
#if NV4E_CACHE == 2
    extern __shared__ u16 sm_bf[];
#endif
    Nv4RowCtx ctx;
    if (!ctx.init(out, m, k, true)) return;
    u32 ns = ctx.ns, row = ctx.row, tid = ctx.tid, warp = ctx.warp, lane = ctx.lane;
    u32 by0 = ctx.by0, lr = ctx.lr;
    u32* out_u32 = ctx.out_u32;
    u64 c_tiles = ctx.c_tiles;
    float* row_scales = ctx.row_scales;

    u64 ro = u64(row) * k;
    bool x_bf = (flags & 1u) != 0u;
    float lmx = 0.0f;
#if NV4E_CACHE == 1
    float4 vals[NV4E_TRIPS];
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s = warp + t * 8u;
        u32 col = (s << 7u) + (lane << 2u);
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
            a = nv4e_relu2_4(nv4_load4_dyn(x, ro + col, x_bf));
            lmx = fmaxf(lmx, fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)));
        }
        vals[t] = a;
    }
#elif NV4E_CACHE == 2
    for (u32 s = warp; s < ns; s += 8u) {
        u32 col = (s << 7u) + (lane << 2u);
        if (col < k) {
            float4 a = nv4e_relu2_4(nv4_load4_dyn(x, ro + col, x_bf));
            lmx = fmaxf(lmx, fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)));
            *reinterpret_cast<uint2*>(sm_bf + col) =
                make_uint2(prim::to_bf16x2(a.x, a.y), prim::to_bf16x2(a.z, a.w));
        }
    }
#else
    for (u32 s = warp; s < ns; s += 8u) {
        u32 col = (s << 7u) + (lane << 2u);
        if (col < k) {
            float4 a = nv4e_relu2_4(nv4_load4_dyn(x, ro + col, x_bf));
            lmx = fmaxf(lmx, fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)));
        }
    }
#endif
    float row_mx = nv4_block_max8(lmx, sm, warp, lane);
    float row_sc = (row_mx > 1e-26f) ? (row_mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    if (tid == 0u) row_scales[row] = row_sc;
    float inv6s = (row_sc > 0.0f) ? ((1.0f / 6.0f) / row_sc) : 0.0f;

#if NV4E_CACHE == 1
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s = warp + t * 8u;
        if (s >= ns) continue;
        u64 tile = u64(by0) * ns + s;
        nv4_emit_fp4_tile(
            vals[t], row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane
        );
    }
#else
    for (u32 s = warp; s < ns; s += 8u) {
        u32 col = (s << 7u) + (lane << 2u);
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
#if NV4E_CACHE == 2
            a = nv4_u2_f4(*reinterpret_cast<const uint2*>(sm_bf + col));
#else
            a = nv4e_relu2_4(nv4_load4_dyn(x, ro + col, x_bf));
#endif
        }
        u64 tile = u64(by0) * ns + s;
        nv4_emit_fp4_tile(
            a, row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane
        );
    }
#endif
}
#endif

// Kind 3: (clamped) ReLU^2 -> 128x64 swizzled BF16 pack.
#if NV4E_KIND == 3
extern "C" __global__ __launch_bounds__(NV4E_THREADS) void tessera_nvfp4_pack_relu2_bf16(
    const u8* x, u8* out, u32 m, u32 k, u32 flags
) {
    u32 nc = k >> 6u;
    u32 m_blk = (m + 127u) >> 7u;
    u64 m_pad = u64(m_blk) << 7u;
    u64 tid = u64(blockIdx.x) * 256ull + threadIdx.x;
    u64 row_c = tid >> 3u;
    u32 c16 = static_cast<u32>(tid) & 7u;
    if (row_c >= m_pad * nc) return;
    u32 row = static_cast<u32>(row_c / nc);
    u32 c = static_cast<u32>(row_c - u64(row) * nc);
    u32 by = row >> 7u, lr = row & 127u;
    u64 tile = u64(by) * nc + c;
    u32 sw = (c16 ^ (lr & 7u)) << 2u;
    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    if (row < m) {
        u64 elem = u64(row) * k + (u64(c) << 6u) + (u64(c16) << 3u);
        float4 xa, xb;
        if ((flags & 1u) != 0u) {
            uint4 xv = nv4_ld_cs_u4_safe(x + elem * 2ull);
            xa = nv4_u2_f4(make_uint2(xv.x, xv.y));
            xb = nv4_u2_f4(make_uint2(xv.z, xv.w));
        } else {
            const float* xp = reinterpret_cast<const float*>(x) + elem;
            xa = nv4_ld_cs_f4_safe(xp);
            xb = nv4_ld_cs_f4_safe(xp + 4u);
        }
        float4 oa = nv4e_relu2_4(xa), ob = nv4e_relu2_4(xb);
        pk = make_uint4(
            prim::to_bf16x2(oa.x, oa.y), prim::to_bf16x2(oa.z, oa.w),
            prim::to_bf16x2(ob.x, ob.y), prim::to_bf16x2(ob.z, ob.w)
        );
    }
    u32* dst = reinterpret_cast<u32*>(out) + tile * 4096ull + u64(lr) * 32ull + sw;
    nv4_st_cs_u4(reinterpret_cast<uint4*>(dst), pk);
}
#endif

// Kind 4 & 5: wide-residual RMSNorm -> tiled FP4 pack.
#if (NV4E_KIND == 4 || NV4E_KIND == 5) && defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#if NV4E_KIND == 4
extern "C" __global__ __launch_bounds__(NV4E_THREADS) void tessera_nvfp4_pack_wide_tiled(
    const u8* streams, const u8* upd, const u8* w_logit, const u8* r_logit,
    const u8* read_a, const u8* gain_a, const u8* read_b, const u8* gain_b,
    u8* out_pack, u8* out_norm, u8* out_a, u8* streams_out,
    u32 m, u32 s_cnt, u32 k, float w_scale, float max_forget,
    float eps_a, float eps_b, u32 emit_out, float scale
) {
    constexpr bool DYN = false;
#else
extern "C" __global__ __launch_bounds__(NV4E_THREADS) void tessera_nvfp4_pack_wide_dyn(
    const u8* streams, const u8* upd, const u8* w_logit, const u8* r_logit,
    const u8* read_a, const u8* gain_a, const u8* read_b, const u8* gain_b,
    u8* out_pack, u8* out_norm, u8* out_a, u8* streams_out,
    u32 m, u32 s_cnt, u32 k, float w_scale, float max_forget,
    float eps_a, float eps_b, u32 emit_out
) {
    constexpr bool DYN = true;
    const float scale = 0.0f;
#endif
#if !NV4W_HAS_WRITE
    (void)upd; (void)w_logit; (void)r_logit; (void)streams_out;
    (void)w_scale; (void)max_forget; (void)emit_out;
#endif
#if !NV4W_DUAL
    (void)read_b; (void)gain_b; (void)out_a; (void)eps_b;
#endif
#if !NV4W_KEEP_NORM
    (void)out_norm;
#endif
    __shared__ float rwa[NV4W_MAX_STREAMS];
    __shared__ float rwb[NV4W_MAX_STREAMS];
    __shared__ float ww[NV4W_MAX_STREAMS];
    __shared__ float ret[NV4W_MAX_STREAMS];
    __shared__ float sm1[8];
#if NV4W_DUAL
    __shared__ float sm2[8];
#endif
#if NV4E_KIND == 5
    __shared__ float sm3[8];
#endif

    Nv4RowCtx ctx;
    if (!ctx.init(out_pack, m, k, DYN)) return;
    u32 ns = ctx.ns, row = ctx.row, tid = ctx.tid, warp = ctx.warp, lane = ctx.lane;
    u32 by0 = ctx.by0, lr = ctx.lr;
    u32* out_u32 = ctx.out_u32;
    u64 c_tiles = ctx.c_tiles;
    float* row_scales = ctx.row_scales;

    constexpr bool SB = (NV4W_BF_MASK & 1u) != 0u;
    constexpr bool UB = NV4W_HAS_WRITE && ((NV4W_BF_MASK >> 1u) & 1u) != 0u;
    constexpr bool WLB = NV4W_HAS_WRITE && ((NV4W_BF_MASK >> 2u) & 1u) != 0u;
    constexpr bool RLB = NV4W_HAS_WRITE && ((NV4W_BF_MASK >> 3u) & 1u) != 0u;
    constexpr bool RBA_B = ((NV4W_BF_MASK >> (NV4W_HAS_WRITE ? 4u : 1u)) & 1u) != 0u;
    constexpr bool GBA_B = ((NV4W_BF_MASK >> (NV4W_HAS_WRITE ? 5u : 2u)) & 1u) != 0u;
    constexpr bool RBB_B = NV4W_DUAL && ((NV4W_BF_MASK >> 6u) & 1u) != 0u;
    constexpr bool GBB_B = NV4W_DUAL && ((NV4W_BF_MASK >> 7u) & 1u) != 0u;
    constexpr bool OB_P = ((NV4W_BF_MASK >> (NV4W_DUAL ? 8u : (NV4W_HAS_WRITE ? 6u : 3u))) & 1u) != 0u;
    constexpr bool OB_A = NV4W_DUAL && ((NV4W_BF_MASK >> 9u) & 1u) != 0u;
    constexpr bool SOB = NV4W_HAS_WRITE && ((NV4W_BF_MASK >> (NV4W_DUAL ? 10u : 7u)) & 1u) != 0u;
    bool emit = NV4W_HAS_WRITE && (emit_out != 0u);

    if (tid < s_cnt) {
        rwa[tid] = nv4w_sig(nv4w_scalar(read_a, tid, RBA_B));
#if NV4W_DUAL
        rwb[tid] = nv4w_sig(nv4w_scalar(read_b, tid, RBB_B));
#endif
#if NV4W_HAS_WRITE
        ww[tid] = w_scale * nv4w_sig(nv4w_scalar(w_logit, tid, WLB));
        ret[tid] = 1.0f - max_forget * nv4w_sig(-nv4w_scalar(r_logit, tid, RLB));
#endif
    }
    prim::block_sync();

    u64 row_u = u64(row) * k;
    u64 row_s = row_u * s_cnt;
    Nv4wRow rw = {streams, upd, streams_out, row_u, row_s, k, s_cnt, emit, ww, ret, rwa, rwb};
#if NV4E_CACHE != 1
    Nv4wRow rw_no = {streams, upd, streams_out, row_u, row_s, k, s_cnt, false, ww, ret, rwa, rwb};
#endif
    float ssa = 0.0f;
#if NV4W_DUAL
    float ssb = 0.0f;
#endif
#if NV4E_CACHE == 1
    float4 va[NV4E_TRIPS];
#if NV4W_DUAL
    float4 vb[NV4E_TRIPS];
#endif
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s = warp + t * 8u;
        u32 col = (s << 7u) + (lane << 2u);
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
            nv4w_eval_elem<SB, UB, SOB>(rw, col, a, b);
            ssa += nv4w_sq4(a);
#if NV4W_DUAL
            ssb += nv4w_sq4(b);
#endif
        }
        va[t] = a;
#if NV4W_DUAL
        vb[t] = b;
#endif
    }
#else
    for (u32 s = warp; s < ns; s += 8u) {
        u32 col = (s << 7u) + (lane << 2u);
        if (col < k) {
            float4 a, b;
            nv4w_eval_elem<SB, UB, SOB>(rw, col, a, b);
            ssa += nv4w_sq4(a);
#if NV4W_DUAL
            ssb += nv4w_sq4(b);
#endif
        }
    }
#endif
    float inv_a = rsqrtf(nv4_block_sum8(ssa, sm1, warp, lane) / static_cast<float>(k) + eps_a);
    float inv_b = 0.0f;
#if NV4W_DUAL
    inv_b = rsqrtf(nv4_block_sum8(ssb, sm2, warp, lane) / static_cast<float>(k) + eps_b);
#endif

    auto finish_primary = [&](u32 col, float4 raw_p) -> float4 {
        float4 gp = nv4_load4_w<(NV4W_DUAL ? GBB_B : GBA_B)>(NV4W_DUAL ? gain_b : gain_a, col);
        float4 y = nv4w_scale4(raw_p, NV4W_DUAL ? inv_b : inv_a, gp);
        if constexpr (OB_P) {
            uint2 pk = make_uint2(prim::to_bf16x2(y.x, y.y), prim::to_bf16x2(y.z, y.w));
#if NV4W_KEEP_NORM
            u16* p = reinterpret_cast<u16*>(out_norm) + row_u + col;
            if ((reinterpret_cast<u64>(p) & 7ull) == 0ull) {
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(pk.x), "r"(pk.y) : "memory");
            } else {
                p[0] = static_cast<u16>(pk.x); p[1] = static_cast<u16>(pk.x >> 16u);
                p[2] = static_cast<u16>(pk.y); p[3] = static_cast<u16>(pk.y >> 16u);
            }
#endif
            return nv4_u2_f4(pk);
        } else {
#if NV4W_KEEP_NORM
            nv4_store4_cs<false>(out_norm, row_u + col, y);
#endif
            return y;
        }
    };

    float row_sc = scale;
    float inv6s = (scale > 0.0f) ? ((1.0f / 6.0f) / scale) : 0.0f;
#if NV4E_KIND == 5
    float lmx = 0.0f;
#if NV4E_CACHE == 1
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s = warp + t * 8u;
        u32 col = (s << 7u) + (lane << 2u);
        if (col < k) {
#if NV4W_DUAL
            float4 ga = nv4_load4_w<GBA_B>(gain_a, col);
            nv4_store4_cs<OB_A>(out_a, row_u + col, nv4w_scale4(va[t], inv_a, ga));
            float4 y = finish_primary(col, vb[t]);
            vb[t] = y;
#else
            float4 y = finish_primary(col, va[t]);
            va[t] = y;
#endif
            lmx = fmaxf(lmx, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
    }
#else
    for (u32 s = warp; s < ns; s += 8u) {
        u32 col = (s << 7u) + (lane << 2u);
        if (col < k) {
            float4 a, b;
            if (emit) nv4w_mix_out<SOB>(rw, col, a, b);
            else nv4w_eval_elem<SB, UB, SOB>(rw_no, col, a, b);
#if NV4W_DUAL
            float4 ga = nv4_load4_w<GBA_B>(gain_a, col);
            nv4_store4_cs<OB_A>(out_a, row_u + col, nv4w_scale4(a, inv_a, ga));
            float4 y = finish_primary(col, b);
#else
            float4 y = finish_primary(col, a);
#endif
            lmx = fmaxf(lmx, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
    }
#endif
    float row_mx = nv4_block_max8(lmx, sm3, warp, lane);
    row_sc = (row_mx > 1e-26f) ? (row_mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    if (tid == 0u) row_scales[row] = row_sc;
    inv6s = (row_sc > 0.0f) ? ((1.0f / 6.0f) / row_sc) : 0.0f;
#endif

#if NV4E_CACHE == 1
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s = warp + t * 8u;
        if (s >= ns) continue;
        u32 col = (s << 7u) + (lane << 2u);
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
            if constexpr (DYN) {
#if NV4W_DUAL
                y = vb[t];
#else
                y = va[t];
#endif
            } else {
#if NV4W_DUAL
                float4 ga = nv4_load4_w<GBA_B>(gain_a, col);
                nv4_store4_cs<OB_A>(out_a, row_u + col, nv4w_scale4(va[t], inv_a, ga));
                y = finish_primary(col, vb[t]);
#else
                y = finish_primary(col, va[t]);
#endif
            }
        }
        u64 tile = u64(by0) * ns + s;
        nv4_emit_fp4_tile(
            y, row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane
        );
    }
#else
    for (u32 s = warp; s < ns; s += 8u) {
        u32 col = (s << 7u) + (lane << 2u);
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (col < k) {
            float4 a, b;
            if (emit) nv4w_mix_out<SOB>(rw, col, a, b);
            else nv4w_eval_elem<SB, UB, SOB>(rw_no, col, a, b);
            if constexpr (DYN) {
                float4 gp = nv4_load4_w<(NV4W_DUAL ? GBB_B : GBA_B)>(NV4W_DUAL ? gain_b : gain_a, col);
                y = nv4w_scale4(NV4W_DUAL ? b : a, NV4W_DUAL ? inv_b : inv_a, gp);
                if constexpr (OB_P) {
                    uint2 pk = make_uint2(prim::to_bf16x2(y.x, y.y), prim::to_bf16x2(y.z, y.w));
                    y = nv4_u2_f4(pk);
                }
            } else {
#if NV4W_DUAL
                float4 ga = nv4_load4_w<GBA_B>(gain_a, col);
                nv4_store4_cs<OB_A>(out_a, row_u + col, nv4w_scale4(a, inv_a, ga));
                y = finish_primary(col, b);
#else
                y = finish_primary(col, a);
#endif
            }
        }
        u64 tile = u64(by0) * ns + s;
        nv4_emit_fp4_tile(
            y, row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane
        );
    }
#endif
}
#endif
#endif
