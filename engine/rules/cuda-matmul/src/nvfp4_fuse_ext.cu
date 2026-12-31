// Fused clamped-ReLU^2 and wide-residual NVFP4 or BF16 tiled pack.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "nvfp4_common.cuh"

#ifndef NV4E_THREADS
#define NV4E_THREADS 256
#endif

#ifndef NV4E_KIND
#define NV4E_KIND 1
#endif
#ifndef NV4E_TRIPS
#define NV4E_TRIPS 4
#endif
#ifndef NV4E_CACHE
#define NV4E_CACHE 1
#endif
#ifndef NV4E_VEC8
#define NV4E_VEC8 0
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
constexpr u32 NV4E_NW = u32(NV4E_THREADS) >> 5u;
constexpr u32 NV4E_NT = NV4E_VEC8 ? (NV4E_NW << 1u) : NV4E_NW;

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

#if NV4E_VEC8
struct Nv4eVec {
    float4 lo;
    float4 hi;
};

TESSERA_FN Nv4eVec nv4e_zero() {
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return {z, z};
}

TESSERA_FN uint4 nv4_ld_cs_u4(const u8* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

TESSERA_FN void nv4_st_cs_f4(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

TESSERA_FN Nv4eVec nv4_u4_vec(uint4 r) {
    return {nv4_u2_f4(make_uint2(r.x, r.y)), nv4_u2_f4(make_uint2(r.z, r.w))};
}

TESSERA_FN uint4 nv4_vec_bf16(Nv4eVec v) {
    return make_uint4(
        prim::to_bf16x2(v.lo.x, v.lo.y), prim::to_bf16x2(v.lo.z, v.lo.w),
        prim::to_bf16x2(v.hi.x, v.hi.y), prim::to_bf16x2(v.hi.z, v.hi.w)
    );
}

TESSERA_FN Nv4eVec nv4e_load_cs_dyn(const u8* base, u64 elem, bool bf) {
    if (bf) return nv4_u4_vec(nv4_ld_cs_u4(base + elem * 2ull));
    const float* p = reinterpret_cast<const float*>(base) + elem;
    return {nv4_ld_cs_f4(p), nv4_ld_cs_f4(p + 4u)};
}

template <bool BF>
TESSERA_FN Nv4eVec nv4e_load_cs(const u8* base, u64 elem) {
    if constexpr (BF) return nv4_u4_vec(nv4_ld_cs_u4(base + elem * 2ull));
    const float* p = reinterpret_cast<const float*>(base) + elem;
    return {nv4_ld_cs_f4(p), nv4_ld_cs_f4(p + 4u)};
}

template <bool BF>
TESSERA_FN Nv4eVec nv4e_load_w(const u8* base, u64 elem) {
    if constexpr (BF) {
        return nv4_u4_vec(__ldg(reinterpret_cast<const uint4*>(base + elem * 2ull)));
    }
    const float* p = reinterpret_cast<const float*>(base) + elem;
    return {
        __ldg(reinterpret_cast<const float4*>(p)),
        __ldg(reinterpret_cast<const float4*>(p + 4u))
    };
}

template <bool BF, bool CS>
TESSERA_FN void nv4e_store(u8* base, u64 elem, Nv4eVec v) {
    if constexpr (BF) {
        uint4* p = reinterpret_cast<uint4*>(base + elem * 2ull);
        uint4 pk = nv4_vec_bf16(v);
        if constexpr (CS) nv4_st_cs_u4(p, pk);
        else *p = pk;
    } else {
        float* p = reinterpret_cast<float*>(base) + elem;
        if constexpr (CS) {
            nv4_st_cs_f4(p, v.lo);
            nv4_st_cs_f4(p + 4u, v.hi);
        } else {
            *reinterpret_cast<float4*>(p) = v.lo;
            *reinterpret_cast<float4*>(p + 4u) = v.hi;
        }
    }
}

template <bool KEEP, bool CS>
TESSERA_FN Nv4eVec nv4e_round_bf16(u8* base, u64 elem, Nv4eVec v) {
    uint4 pk = nv4_vec_bf16(v);
    if constexpr (KEEP) {
        uint4* p = reinterpret_cast<uint4*>(base + elem * 2ull);
        if constexpr (CS) nv4_st_cs_u4(p, pk);
        else *p = pk;
    } else {
        (void)base; (void)elem;
    }
    return nv4_u4_vec(pk);
}

TESSERA_FN void nv4e_smem_store(u16* sm_bf, u32 col, Nv4eVec v) {
    *reinterpret_cast<uint4*>(sm_bf + col) = nv4_vec_bf16(v);
}

TESSERA_FN Nv4eVec nv4e_smem_load(const u16* sm_bf, u32 col) {
    return nv4_u4_vec(*reinterpret_cast<const uint4*>(sm_bf + col));
}

TESSERA_FN Nv4eVec nv4e_relu2(Nv4eVec v) { return {nv4e_relu2_4(v.lo), nv4e_relu2_4(v.hi)}; }
TESSERA_FN Nv4eVec nv4e_fma(Nv4eVec a, float s, Nv4eVec b) {
    return {nv4w_fma4(a.lo, s, b.lo), nv4w_fma4(a.hi, s, b.hi)};
}
TESSERA_FN float nv4e_sq(Nv4eVec v) { return nv4w_sq4(v.lo) + nv4w_sq4(v.hi); }
TESSERA_FN Nv4eVec nv4e_scale(Nv4eVec v, float inv, Nv4eVec g) {
    return {nv4w_scale4(v.lo, inv, g.lo), nv4w_scale4(v.hi, inv, g.hi)};
}
TESSERA_FN float nv4e_max(Nv4eVec v) {
    float a = fmaxf(fmaxf(v.lo.x, v.lo.y), fmaxf(v.lo.z, v.lo.w));
    float b = fmaxf(fmaxf(v.hi.x, v.hi.y), fmaxf(v.hi.z, v.hi.w));
    return fmaxf(a, b);
}
TESSERA_FN float nv4e_amax(Nv4eVec v) {
    float a = fmaxf(fmaxf(fabsf(v.lo.x), fabsf(v.lo.y)), fmaxf(fabsf(v.lo.z), fabsf(v.lo.w)));
    float b = fmaxf(fmaxf(fabsf(v.hi.x), fabsf(v.hi.y)), fmaxf(fabsf(v.hi.z), fabsf(v.hi.w)));
    return fmaxf(a, b);
}
#else
using Nv4eVec = float4;

TESSERA_FN Nv4eVec nv4e_zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
TESSERA_FN Nv4eVec nv4e_load_cs_dyn(const u8* base, u64 elem, bool bf) {
    return nv4_load4_dyn(base, elem, bf);
}
template <bool BF>
TESSERA_FN Nv4eVec nv4e_load_w(const u8* base, u64 elem) { return nv4_load4_w<BF>(base, elem); }

template <bool BF, bool CS>
TESSERA_FN void nv4e_store(u8* base, u64 elem, Nv4eVec v) {
    (void)CS;
    nv4_store4_cs<BF>(base, elem, v);
}

template <bool KEEP, bool CS>
TESSERA_FN Nv4eVec nv4e_round_bf16(u8* base, u64 elem, Nv4eVec v) {
    (void)CS;
    uint2 pk = make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
    if constexpr (KEEP) {
        u16* p = reinterpret_cast<u16*>(base) + elem;
        if ((reinterpret_cast<u64>(p) & 7ull) == 0ull) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(pk.x), "r"(pk.y) : "memory");
        } else {
            p[0] = static_cast<u16>(pk.x); p[1] = static_cast<u16>(pk.x >> 16u);
            p[2] = static_cast<u16>(pk.y); p[3] = static_cast<u16>(pk.y >> 16u);
        }
    } else {
        (void)base; (void)elem;
    }
    return nv4_u2_f4(pk);
}

TESSERA_FN void nv4e_smem_store(u16* sm_bf, u32 col, Nv4eVec v) {
    *reinterpret_cast<uint2*>(sm_bf + col) =
        make_uint2(prim::to_bf16x2(v.x, v.y), prim::to_bf16x2(v.z, v.w));
}

TESSERA_FN Nv4eVec nv4e_smem_load(const u16* sm_bf, u32 col) {
    return nv4_u2_f4(*reinterpret_cast<const uint2*>(sm_bf + col));
}

TESSERA_FN Nv4eVec nv4e_relu2(Nv4eVec v) { return nv4e_relu2_4(v); }
TESSERA_FN Nv4eVec nv4e_fma(Nv4eVec a, float s, Nv4eVec b) { return nv4w_fma4(a, s, b); }
TESSERA_FN float nv4e_sq(Nv4eVec v) { return nv4w_sq4(v); }
TESSERA_FN Nv4eVec nv4e_scale(Nv4eVec v, float inv, Nv4eVec g) { return nv4w_scale4(v, inv, g); }
TESSERA_FN float nv4e_max(Nv4eVec v) { return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)); }
TESSERA_FN float nv4e_amax(Nv4eVec v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}
#endif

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

#if NV4E_VEC8
#if NV4W_HAS_WRITE
TESSERA_FN void nv4w_bf16_apply8(
    Nv4eVec u, uint4 st_raw, u8* streams_out, u64 so, bool emit,
    float ws, float rs, float ra, float rb, Nv4eVec& acc_a, Nv4eVec& acc_b
) {
    Nv4eVec st = nv4_u4_vec(st_raw);
    Nv4eVec ns = {
        make_float4(
            fmaf(st.lo.x, rs, u.lo.x * ws), fmaf(st.lo.y, rs, u.lo.y * ws),
            fmaf(st.lo.z, rs, u.lo.z * ws), fmaf(st.lo.w, rs, u.lo.w * ws)),
        make_float4(
            fmaf(st.hi.x, rs, u.hi.x * ws), fmaf(st.hi.y, rs, u.hi.y * ws),
            fmaf(st.hi.z, rs, u.hi.z * ws), fmaf(st.hi.w, rs, u.hi.w * ws))
    };
    if (emit) {
        uint4 pk = nv4_vec_bf16(ns);
        nv4_st_cs_u4(reinterpret_cast<uint4*>(streams_out + so * 2ull), pk);
        ns = nv4_u4_vec(pk);
    }
    acc_a = nv4e_fma(ns, ra, acc_a);
#if NV4W_DUAL
    acc_b = nv4e_fma(ns, rb, acc_b);
#else
    (void)rb;
#endif
}
#endif

template <bool SB, bool UB, bool SOB>
TESSERA_FN void nv4w_eval(const Nv4wRow& r, u32 col, Nv4eVec& acc_a, Nv4eVec& acc_b) {
    acc_a = nv4e_zero();
    acc_b = nv4e_zero();
#if NV4W_HAS_WRITE
    Nv4eVec u = nv4e_load_cs<UB>(r.upd, r.row_u + col);
    if constexpr (SB) {
        if (!r.emit || SOB) {
            if (r.s_cnt == 3u) {
                u64 o0 = r.row_s + col, o1 = o0 + u64(r.k), o2 = o0 + 2ull * u64(r.k);
                uint4 s0 = nv4_ld_cs_u4(r.streams + o0 * 2ull);
                uint4 s1 = nv4_ld_cs_u4(r.streams + o1 * 2ull);
                uint4 s2 = nv4_ld_cs_u4(r.streams + o2 * 2ull);
                nv4w_bf16_apply8(u, s0, r.streams_out, o0, r.emit, r.ww[0], r.ret[0],
                    r.rwa[0], NV4W_DUAL ? r.rwb[0] : 0.0f, acc_a, acc_b);
                nv4w_bf16_apply8(u, s1, r.streams_out, o1, r.emit, r.ww[1], r.ret[1],
                    r.rwa[1], NV4W_DUAL ? r.rwb[1] : 0.0f, acc_a, acc_b);
                nv4w_bf16_apply8(u, s2, r.streams_out, o2, r.emit, r.ww[2], r.ret[2],
                    r.rwa[2], NV4W_DUAL ? r.rwb[2] : 0.0f, acc_a, acc_b);
                return;
            }
            u64 so = r.row_s + col;
#pragma unroll 1
            for (u32 s = 0u; s < r.s_cnt; s++, so += u64(r.k)) {
                uint4 st = nv4_ld_cs_u4(r.streams + so * 2ull);
                nv4w_bf16_apply8(u, st, r.streams_out, so, r.emit, r.ww[s], r.ret[s],
                    r.rwa[s], NV4W_DUAL ? r.rwb[s] : 0.0f, acc_a, acc_b);
            }
            return;
        }
    }
    u64 so = r.row_s + col;
#pragma unroll 1
    for (u32 s = 0u; s < r.s_cnt; s++, so += u64(r.k)) {
        Nv4eVec st = nv4e_load_cs<SB>(r.streams, so);
        float ws = r.ww[s], rs = r.ret[s];
        Nv4eVec ns = {
            make_float4(
                fmaf(st.lo.x, rs, u.lo.x * ws), fmaf(st.lo.y, rs, u.lo.y * ws),
                fmaf(st.lo.z, rs, u.lo.z * ws), fmaf(st.lo.w, rs, u.lo.w * ws)),
            make_float4(
                fmaf(st.hi.x, rs, u.hi.x * ws), fmaf(st.hi.y, rs, u.hi.y * ws),
                fmaf(st.hi.z, rs, u.hi.z * ws), fmaf(st.hi.w, rs, u.hi.w * ws))
        };
        if (r.emit) {
            if constexpr (SOB) ns = nv4e_round_bf16<true, true>(r.streams_out, so, ns);
            else nv4e_store<false, true>(r.streams_out, so, ns);
        }
        acc_a = nv4e_fma(ns, r.rwa[s], acc_a);
#if NV4W_DUAL
        acc_b = nv4e_fma(ns, r.rwb[s], acc_b);
#endif
    }
#else
    if constexpr (SB) {
        if (r.s_cnt == 3u) {
            u64 o0 = r.row_s + col, o1 = o0 + u64(r.k), o2 = o0 + 2ull * u64(r.k);
            uint4 s0 = nv4_ld_cs_u4(r.streams + o0 * 2ull);
            uint4 s1 = nv4_ld_cs_u4(r.streams + o1 * 2ull);
            uint4 s2 = nv4_ld_cs_u4(r.streams + o2 * 2ull);
            acc_a = nv4e_fma(nv4_u4_vec(s0), r.rwa[0], acc_a);
            acc_a = nv4e_fma(nv4_u4_vec(s1), r.rwa[1], acc_a);
            acc_a = nv4e_fma(nv4_u4_vec(s2), r.rwa[2], acc_a);
            return;
        }
    }
    u64 so = r.row_s + col;
#pragma unroll 1
    for (u32 s = 0u; s < r.s_cnt; s++, so += u64(r.k)) {
        acc_a = nv4e_fma(nv4e_load_cs<SB>(r.streams, so), r.rwa[s], acc_a);
    }
#endif
}

template <bool SOB>
TESSERA_FN void nv4w_mix_out(const Nv4wRow& r, u32 col, Nv4eVec& acc_a, Nv4eVec& acc_b) {
    acc_a = nv4e_zero();
    acc_b = nv4e_zero();
    if constexpr (SOB) {
        if (r.s_cnt == 3u) {
            u64 o0 = r.row_s + col, o1 = o0 + u64(r.k), o2 = o0 + 2ull * u64(r.k);
            Nv4eVec v0 = nv4_u4_vec(nv4_ld_cs_u4(r.streams_out + o0 * 2ull));
            Nv4eVec v1 = nv4_u4_vec(nv4_ld_cs_u4(r.streams_out + o1 * 2ull));
            Nv4eVec v2 = nv4_u4_vec(nv4_ld_cs_u4(r.streams_out + o2 * 2ull));
            acc_a = nv4e_fma(v0, r.rwa[0], acc_a);
            acc_a = nv4e_fma(v1, r.rwa[1], acc_a);
            acc_a = nv4e_fma(v2, r.rwa[2], acc_a);
#if NV4W_DUAL
            acc_b = nv4e_fma(v0, r.rwb[0], acc_b);
            acc_b = nv4e_fma(v1, r.rwb[1], acc_b);
            acc_b = nv4e_fma(v2, r.rwb[2], acc_b);
#endif
            return;
        }
    }
    u64 so = r.row_s + col;
#pragma unroll 1
    for (u32 s = 0u; s < r.s_cnt; s++, so += u64(r.k)) {
        Nv4eVec st = nv4e_load_cs<SOB>(r.streams_out, so);
        acc_a = nv4e_fma(st, r.rwa[s], acc_a);
#if NV4W_DUAL
        acc_b = nv4e_fma(st, r.rwb[s], acc_b);
#endif
    }
}
#else
template <bool SB, bool UB, bool SOB>
TESSERA_FN void nv4w_eval(const Nv4wRow& r, u32 col, Nv4eVec& acc_a, Nv4eVec& acc_b) {
    acc_a = nv4e_zero();
    acc_b = nv4e_zero();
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
            if constexpr (SOB) ns = nv4e_round_bf16<true, true>(r.streams_out, so, ns);
            else nv4_store4_cs<false>(r.streams_out, so, ns);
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
TESSERA_FN void nv4w_mix_out(const Nv4wRow& r, u32 col, Nv4eVec& acc_a, Nv4eVec& acc_b) {
    acc_a = nv4e_zero();
    acc_b = nv4e_zero();
#pragma unroll 1
    for (u32 s = 0u; s < r.s_cnt; s++) {
        float4 st = nv4_load4<SOB>(r.streams_out, r.row_s + u64(s) * r.k + col);
        acc_a = nv4w_fma4(st, r.rwa[s], acc_a);
#if NV4W_DUAL
        acc_b = nv4w_fma4(st, r.rwb[s], acc_b);
#endif
    }
}
#endif

#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
template <bool CS_OUT>
TESSERA_FN void nv4e_emit_tile(
    Nv4eVec v, float scale, float inv6s,
    u32* out_u32, u64 c_off, u64 s_off, u32 lr, u32 lane, bool live
) {
#if NV4E_VEC8
    nv4_emit_fp4_tile8<CS_OUT>(v.lo, v.hi, scale, inv6s, out_u32, c_off, s_off, lr, lane, live);
#else
    (void)CS_OUT; (void)live;
    nv4_emit_fp4_tile(v, scale, inv6s, out_u32, c_off, s_off, lr, lane);
#endif
}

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
            nv4_zero_fp4_row_nw<NV4E_NW>(
                out_u32, c_tiles, row_scales, dyn, by0, lr, ns, row, tid, warp, lane);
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
    __shared__ float sm[NV4E_NW];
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
    u32 half = NV4E_VEC8 ? (lane >> 4u) : 0u;
    u32 sub = NV4E_VEC8 ? (lane & 15u) : lane;
    constexpr u32 ESH = NV4E_VEC8 ? 3u : 2u;
    u32 s_base = NV4E_VEC8 ? (warp << 1u) : warp;
#if NV4E_CACHE != 1
    u32 trips_rt = (ns + NV4E_NT - 1u) / NV4E_NT;
#endif
    float lmx = 0.0f;
#if NV4E_CACHE == 1
    Nv4eVec vals[NV4E_TRIPS];
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s = s_base + half + t * NV4E_NT;
        u32 col = (s << 7u) + (sub << ESH);
        Nv4eVec a = nv4e_zero();
        if (col < k) {
            a = nv4e_relu2(nv4e_load_cs_dyn(x, ro + col, x_bf));
            lmx = fmaxf(lmx, nv4e_max(a));
        }
        vals[t] = a;
    }
#elif NV4E_CACHE == 2
    for (u32 t = 0u; t < trips_rt; t++) {
        u32 s = s_base + half + t * NV4E_NT;
        u32 col = (s << 7u) + (sub << ESH);
        if (col < k) {
            Nv4eVec a = nv4e_relu2(nv4e_load_cs_dyn(x, ro + col, x_bf));
            lmx = fmaxf(lmx, nv4e_max(a));
            nv4e_smem_store(sm_bf, col, a);
        }
    }
#else
    for (u32 t = 0u; t < trips_rt; t++) {
        u32 s = s_base + half + t * NV4E_NT;
        u32 col = (s << 7u) + (sub << ESH);
        if (col < k) {
            Nv4eVec a = nv4e_relu2(nv4e_load_cs_dyn(x, ro + col, x_bf));
            lmx = fmaxf(lmx, nv4e_max(a));
        }
    }
#endif
    float row_mx = nv4_block_max_nw<NV4E_NW>(lmx, sm, warp, lane);
    float row_sc = (row_mx > 1e-26f) ? (row_mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    if (tid == 0u) row_scales[row] = row_sc;
    float inv6s = (row_sc > 0.0f) ? ((1.0f / 6.0f) / row_sc) : 0.0f;

#if NV4E_CACHE == 1
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s_warp = s_base + t * NV4E_NT;
        if (s_warp >= ns) continue;
        u32 s = s_warp + half;
        u64 tile = u64(by0) * ns + s;
        nv4e_emit_tile<false>(
            vals[t], row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane, s < ns
        );
    }
#else
    for (u32 t = 0u; t < trips_rt; t++) {
        u32 s_warp = s_base + t * NV4E_NT;
        if (s_warp >= ns) break;
        u32 s = s_warp + half;
        u32 col = (s << 7u) + (sub << ESH);
        Nv4eVec a = nv4e_zero();
        if (col < k) {
#if NV4E_CACHE == 2
            a = nv4e_smem_load(sm_bf, col);
#else
            a = nv4e_relu2(nv4e_load_cs_dyn(x, ro + col, x_bf));
#endif
        }
        u64 tile = u64(by0) * ns + s;
        nv4e_emit_tile<true>(
            a, row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane, s < ns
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
    __shared__ float sm1[NV4E_NW];
#if NV4W_DUAL
    __shared__ float sm2[NV4E_NW];
#endif
#if NV4E_KIND == 5
    __shared__ float sm3[NV4E_NW];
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
    constexpr bool CS_OUT = (NV4E_CACHE != 1);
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
    u32 half = NV4E_VEC8 ? (lane >> 4u) : 0u;
    u32 sub = NV4E_VEC8 ? (lane & 15u) : lane;
    constexpr u32 ESH = NV4E_VEC8 ? 3u : 2u;
    u32 s_base = NV4E_VEC8 ? (warp << 1u) : warp;
#if NV4E_CACHE != 1
    u32 trips_rt = (ns + NV4E_NT - 1u) / NV4E_NT;
#endif

    float ssa = 0.0f;
#if NV4W_DUAL
    float ssb = 0.0f;
#endif
#if NV4E_CACHE == 1
    Nv4eVec va[NV4E_TRIPS];
#if NV4W_DUAL
    Nv4eVec vb[NV4E_TRIPS];
#endif
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s = s_base + half + t * NV4E_NT;
        u32 col = (s << 7u) + (sub << ESH);
        Nv4eVec a = nv4e_zero(), b = nv4e_zero();
        if (col < k) {
            nv4w_eval<SB, UB, SOB>(rw, col, a, b);
            ssa += nv4e_sq(a);
#if NV4W_DUAL
            ssb += nv4e_sq(b);
#endif
        }
        va[t] = a;
#if NV4W_DUAL
        vb[t] = b;
#endif
    }
#else
    for (u32 t = 0u; t < trips_rt; t++) {
        u32 s = s_base + half + t * NV4E_NT;
        u32 col = (s << 7u) + (sub << ESH);
        if (col < k) {
            Nv4eVec a, b;
            nv4w_eval<SB, UB, SOB>(rw, col, a, b);
            ssa += nv4e_sq(a);
#if NV4W_DUAL
            ssb += nv4e_sq(b);
#endif
        }
    }
#endif
#if NV4W_DUAL
    float2 sums = nv4_block_sum2_nw<NV4E_NW>(ssa, ssb, sm1, sm2, warp, lane);
    float inv_a = rsqrtf(sums.x / static_cast<float>(k) + eps_a);
    float inv_b = rsqrtf(sums.y / static_cast<float>(k) + eps_b);
#else
    float inv_a = rsqrtf(nv4_block_sum_nw<NV4E_NW>(ssa, sm1, warp, lane) / static_cast<float>(k) + eps_a);
    float inv_b = 0.0f;
#endif

    auto finish_primary = [&](u32 col, Nv4eVec raw_p) -> Nv4eVec {
        Nv4eVec gp = nv4e_load_w<(NV4W_DUAL ? GBB_B : GBA_B)>(NV4W_DUAL ? gain_b : gain_a, col);
        Nv4eVec y = nv4e_scale(raw_p, NV4W_DUAL ? inv_b : inv_a, gp);
        if constexpr (OB_P) {
            return nv4e_round_bf16<(NV4W_KEEP_NORM != 0), CS_OUT>(out_norm, row_u + col, y);
        } else {
#if NV4W_KEEP_NORM
            nv4e_store<false, CS_OUT>(out_norm, row_u + col, y);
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
        u32 s = s_base + half + t * NV4E_NT;
        u32 col = (s << 7u) + (sub << ESH);
        if (col < k) {
#if NV4W_DUAL
            Nv4eVec ga = nv4e_load_w<GBA_B>(gain_a, col);
            nv4e_store<OB_A, CS_OUT>(out_a, row_u + col, nv4e_scale(va[t], inv_a, ga));
            Nv4eVec y = finish_primary(col, vb[t]);
            vb[t] = y;
#else
            Nv4eVec y = finish_primary(col, va[t]);
            va[t] = y;
#endif
            lmx = fmaxf(lmx, nv4e_amax(y));
        }
    }
#else
    for (u32 t = 0u; t < trips_rt; t++) {
        u32 s = s_base + half + t * NV4E_NT;
        u32 col = (s << 7u) + (sub << ESH);
        if (col < k) {
            Nv4eVec a, b;
            if (emit) nv4w_mix_out<SOB>(rw, col, a, b);
            else nv4w_eval<SB, UB, SOB>(rw_no, col, a, b);
#if NV4W_DUAL
            Nv4eVec ga = nv4e_load_w<GBA_B>(gain_a, col);
            nv4e_store<OB_A, CS_OUT>(out_a, row_u + col, nv4e_scale(a, inv_a, ga));
            Nv4eVec y = finish_primary(col, b);
#else
            Nv4eVec y = finish_primary(col, a);
#endif
            lmx = fmaxf(lmx, nv4e_amax(y));
        }
    }
#endif
    float row_mx = nv4_block_max_nw<NV4E_NW>(lmx, sm3, warp, lane);
    row_sc = (row_mx > 1e-26f) ? (row_mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    if (tid == 0u) row_scales[row] = row_sc;
    inv6s = (row_sc > 0.0f) ? ((1.0f / 6.0f) / row_sc) : 0.0f;
#endif

#if NV4E_CACHE == 1
#pragma unroll
    for (u32 t = 0u; t < u32(NV4E_TRIPS); t++) {
        u32 s_warp = s_base + t * NV4E_NT;
        if (s_warp >= ns) continue;
        u32 s = s_warp + half;
        u32 col = (s << 7u) + (sub << ESH);
        Nv4eVec y = nv4e_zero();
        if (col < k) {
            if constexpr (DYN) {
#if NV4W_DUAL
                y = vb[t];
#else
                y = va[t];
#endif
            } else {
#if NV4W_DUAL
                Nv4eVec ga = nv4e_load_w<GBA_B>(gain_a, col);
                nv4e_store<OB_A, CS_OUT>(out_a, row_u + col, nv4e_scale(va[t], inv_a, ga));
                y = finish_primary(col, vb[t]);
#else
                y = finish_primary(col, va[t]);
#endif
            }
        }
        u64 tile = u64(by0) * ns + s;
        nv4e_emit_tile<CS_OUT>(
            y, row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane, s < ns
        );
    }
#else
    for (u32 t = 0u; t < trips_rt; t++) {
        u32 s_warp = s_base + t * NV4E_NT;
        if (s_warp >= ns) break;
        u32 s = s_warp + half;
        u32 col = (s << 7u) + (sub << ESH);
        Nv4eVec y = nv4e_zero();
        if (col < k) {
            Nv4eVec a, b;
            if (emit) nv4w_mix_out<SOB>(rw, col, a, b);
            else nv4w_eval<SB, UB, SOB>(rw_no, col, a, b);
            if constexpr (DYN) {
                Nv4eVec gp = nv4e_load_w<(NV4W_DUAL ? GBB_B : GBA_B)>(
                    NV4W_DUAL ? gain_b : gain_a, col);
                y = nv4e_scale(NV4W_DUAL ? b : a, NV4W_DUAL ? inv_b : inv_a, gp);
                if constexpr (OB_P) y = nv4e_round_bf16<false, CS_OUT>(out_norm, row_u + col, y);
            } else {
#if NV4W_DUAL
                Nv4eVec ga = nv4e_load_w<GBA_B>(gain_a, col);
                nv4e_store<OB_A, CS_OUT>(out_a, row_u + col, nv4e_scale(a, inv_a, ga));
                y = finish_primary(col, b);
#else
                y = finish_primary(col, a);
#endif
            }
        }
        u64 tile = u64(by0) * ns + s;
        nv4e_emit_tile<CS_OUT>(
            y, row_sc, inv6s, out_u32,
            tile * 2048ull + lr * 16u, c_tiles + tile * 256ull + lr * 2u, lr, lane, s < ns
        );
    }
#endif
}
#endif
#endif
