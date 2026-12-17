// A8W8 iu8 WMMA ROCm Q8_0 prefill GEMM kernels.

#include <tessera/1/core>

#if defined(TESSERA_HIP)

using namespace tessera;

#if defined(Q8PF_WAVES)
#define Q8I_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(Q8PF_WAVES, 16)))
#else
#define Q8I_BOUNDS(NT, MINW) \
    __launch_bounds__(NT) __attribute__((amdgpu_waves_per_eu(MINW, 16)))
#endif

namespace {

using v8f = prim::wmma_f32;
using v8i = prim::wmma_i32;
using i8_frag = prim::wmma_i8;
typedef float q8i_f32x4 __attribute__((ext_vector_type(4)));

constexpr u32 Q8I_BK = 64u;
constexpr u32 Q8I_BLK = 34u;

struct alignas(4) Q8IU4 {
    u32 x, y, z, w;
};

template <int CTRL>
TESSERA_FN u32 q8i_dpp(u32 v) {
    return static_cast<u32>(__builtin_amdgcn_mov_dpp(v, CTRL, 0xF, 0xF, true));
}

TESSERA_FN u32 q8i_swiz(u32 row) {
    return ((row >> 1u) & 3u) << 4u;
}

TESSERA_FN float q8i_max8(float m) {
    u32 b = __builtin_bit_cast(u32, m);
    m = fmaxf(m, __builtin_bit_cast(float, q8i_dpp<0xB1>(b)));
    b = __builtin_bit_cast(u32, m);
    m = fmaxf(m, __builtin_bit_cast(float, q8i_dpp<0x4E>(b)));
    int x = __builtin_bit_cast(int, m);
    int p = __builtin_amdgcn_permlane16(x, x, 0x32107654u, 0xBA98FEDCu, false, false);
    return fmaxf(m, __builtin_bit_cast(float, p));
}

TESSERA_FN u32 q8i_quant4(float4 v, float inv) {
    auto q = [&](float fv) -> u32 {
        return static_cast<u32>(max(-127, min(127, static_cast<int>(__builtin_rintf(fv * inv)))));
    };
    u32 ab = __builtin_amdgcn_perm(q(v.y), q(v.x), 0x00000400u);
    u32 cd = __builtin_amdgcn_perm(q(v.w), q(v.z), 0x00000400u);
    return __builtin_amdgcn_perm(cd, ab, 0x05040100u);
}

TESSERA_FN i8_frag q8i_load_frag(const u8 row_p[Q8I_BK], u32 sw, u32 kk, u32 lane) {
#if defined(__GFX12__)
    u32 off = (kk + prim::wmma_koff(lane)) ^ sw;
    return *reinterpret_cast<const i8_frag*>(&row_p[off]);
#else
    (void)lane;
    return *reinterpret_cast<const i8_frag*>(&row_p[kk ^ sw]);
#endif
}

template <u32 BM, u32 NT>
TESSERA_FN void q8i_fetch_x(const float* x, float4 rx[BM / (NT / 16u)], u32 r0, u32 kb, u32 m,
                            u32 k, bool full_m) {
    constexpr u32 X_ROWS = NT / 16u;
    constexpr u32 X_S = BM / X_ROWS;
    u32 tid = threadIdx.x, tr = tid >> 4u, tc = (tid & 15u) << 2u;
#pragma unroll
    for (u32 s = 0u; s < X_S; s++) {
        u32 row = r0 + s * X_ROWS + tr;
        rx[s] = (full_m || row < m) ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

template <u32 BM, u32 NT>
TESSERA_FN void q8i_stage_x_reg(const float4 rx[BM / (NT / 16u)], u8 s_x[BM][Q8I_BK],
                                float s_xsc[2][BM]) {
    constexpr u32 X_ROWS = NT / 16u;
    constexpr u32 X_S = BM / X_ROWS;
    u32 tid = threadIdx.x, tr = tid >> 4u, tc = (tid & 15u) << 2u;
    u32 g_sub = (tid >> 3u) & 1u;
    bool is_lead = (tid & 7u) == 0u;
#pragma unroll
    for (u32 s = 0u; s < X_S; s++) {
        float4 v = rx[s];
        float amax = q8i_max8(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        float inv = (amax > 1e-35f) ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
        u32 rl = s * X_ROWS + tr;
        *reinterpret_cast<u32*>(&s_x[rl][tc ^ q8i_swiz(rl)]) = q8i_quant4(v, inv);
        if (is_lead) s_xsc[g_sub][rl] = amax * (1.0f / 127.0f);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <u32 BM, u32 NT>
TESSERA_FN void q8i_load_stage_x(const float* x, u8 s_x[BM][Q8I_BK], float s_xsc[2][BM], u32 r0,
                                 u32 kb, u32 m, u32 k, bool full_m) {
    constexpr u32 X_ROWS = NT / 16u;
    constexpr u32 X_S = BM / X_ROWS;
    u32 tid = threadIdx.x, tr = tid >> 4u, tc = (tid & 15u) << 2u;
    u32 g_sub = (tid >> 3u) & 1u;
    bool is_lead = (tid & 7u) == 0u;
#pragma clang loop unroll(disable)
    for (u32 s = 0u; s < X_S; s++) {
        u32 rl = s * X_ROWS + tr, row = r0 + rl;
        float4 v = (full_m || row < m)
            ? *reinterpret_cast<const float4*>(x + u64(row) * k + kb + tc)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float amax = q8i_max8(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        float inv = (amax > 1e-35f) ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
        *reinterpret_cast<u32*>(&s_x[rl][tc ^ q8i_swiz(rl)]) = q8i_quant4(v, inv);
        if (is_lead) s_xsc[g_sub][rl] = amax * (1.0f / 127.0f);
    }
}

template <u32 BN, u32 NT>
TESSERA_FN void q8i_fetch_w(const u8* w, Q8IU4 rw[BN / (NT >> 2u)], u32 rtail[BN / (NT >> 2u)],
                            u32 c0, u32 gb, u32 ng, u32 n, bool full_n) {
    constexpr u32 CSTEP = NT >> 2u;
    constexpr u32 W_S = BN / CSTEP;
    u32 tid = threadIdx.x, q4 = tid & 3u, cl0 = tid >> 2u;
    if (full_n) {
#pragma unroll
        for (u32 s = 0u; s < W_S; s++) {
            const u8* bp = w + (u64(c0 + s * CSTEP + cl0) * ng + gb) * Q8I_BLK;
            rw[s] = *reinterpret_cast<const Q8IU4*>(bp + (q4 << 4u));
            rtail[s] = (q4 == 3u) ? *reinterpret_cast<const u32*>(bp + 64u) : 0u;
        }
        return;
    }
#pragma unroll
    for (u32 s = 0u; s < W_S; s++) {
        u32 col = c0 + s * CSTEP + cl0;
        if (col < n) {
            const u8* bp = w + (u64(col) * ng + gb) * Q8I_BLK;
            rw[s] = *reinterpret_cast<const Q8IU4*>(bp + (q4 << 4u));
            rtail[s] = (q4 == 3u) ? *reinterpret_cast<const u32*>(bp + 64u) : 0u;
        } else {
            rw[s] = {0u, 0u, 0u, 0u};
            rtail[s] = 0u;
        }
    }
}

template <u32 BN, u32 NT>
TESSERA_FN void q8i_stage_w(const Q8IU4 rw[BN / (NT >> 2u)], const u32 rtail[BN / (NT >> 2u)],
                            u8 s_w[BN][Q8I_BK], float s_wsc[2][BN]) {
    constexpr u32 CSTEP = NT >> 2u;
    constexpr u32 W_S = BN / CSTEP;
    u32 tid = threadIdx.x, q4 = tid & 3u, cl0 = tid >> 2u;
#pragma unroll
    for (u32 s = 0u; s < W_S; s++) {
        Q8IU4 v = rw[s];
        u32 nxt = q8i_dpp<0x39>(v.x);
        u32 sc_vx = q8i_dpp<0xA0>(v.x);
        u32 w0, w1, w2, w3;
        u16 sc_u16;
        if (q4 < 2u) {
            sc_u16 = static_cast<u16>(sc_vx);
            w0 = __builtin_amdgcn_alignbyte(v.y, v.x, 2u);
            w1 = __builtin_amdgcn_alignbyte(v.z, v.y, 2u);
            w2 = __builtin_amdgcn_alignbyte(v.w, v.z, 2u);
            w3 = __builtin_amdgcn_alignbyte(nxt, v.w, 2u);
        } else {
            sc_u16 = static_cast<u16>(sc_vx >> 16u);
            w0 = v.y;
            w1 = v.z;
            w2 = v.w;
            w3 = (q4 == 3u) ? rtail[s] : nxt;
        }
        u32 cl = s * CSTEP + cl0;
        *reinterpret_cast<uint4*>(&s_w[cl][(q4 * 16u) ^ q8i_swiz(cl)]) =
            make_uint4(w0, w1, w2, w3);
        if ((q4 & 1u) == 0u) {
            s_wsc[q4 >> 1u][cl] = static_cast<float>(__builtin_bit_cast(_Float16, sc_u16));
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <u32 BM, u32 BN, u32 WARPS_N, u32 WM, u32 WN>
TESSERA_FN void q8i_mma_k64(const u8 s_x[BM][Q8I_BK], const u8 s_w[BN][Q8I_BK],
                            const float s_xsc[2][BM], const float s_wsc[2][BN],
                            v8f (&acc)[WM][WN]) {
    const v8i zero_i = {0, 0, 0, 0, 0, 0, 0, 0};
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 wm_id = warp / WARPS_N, wn_id = warp % WARPS_N;
    u32 lane16 = lane & 15u, half_r = lane >> 4u, sw = q8i_swiz(lane16);
#pragma clang loop unroll(disable)
    for (u32 g_sub = 0u; g_sub < 2u; g_sub++) {
        u32 kb = g_sub << 5u;
#pragma unroll
        for (u32 mi = 0u; mi < WM; mi++) {
            u32 rm = (wm_id * WM + mi) * 16u;
#pragma unroll
            for (u32 ni = 0u; ni < WN; ni++) {
                u32 lc = (wn_id * WN + ni) * 16u + lane16;
                v8i iacc = zero_i;
#pragma unroll
                for (u32 kk = 0u; kk < 32u; kk += 16u) {
                    i8_frag wf = q8i_load_frag(s_w[lc], sw, kb + kk, lane);
                    i8_frag xh = q8i_load_frag(s_x[rm + lane16], sw, kb + kk, lane);
                    iacc = prim::mma_iu8(iacc, xh, wf);
                }
                float wsc = s_wsc[g_sub][lc];
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    float xs = s_xsc[g_sub][rm + prim::wmma_row(half_r, e)];
                    acc[mi][ni][e] =
                        fmaf(static_cast<float>(iacc[e]), xs * wsc, acc[mi][ni][e]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

TESSERA_FN float q8i_act(float v, u32 mode, float pa, float pb) {
    if (mode == 0u) return v;
    float vx = v * pa;
    if (mode == 1u) return vx / (1.0f + expf(-vx));
    if (mode == 2u) return pb / (1.0f + expf(-vx));
    return (mode == 3u) ? tanhf(vx) : v;
}

TESSERA_FN void q8i_write4(float* yp, q8i_f32x4 fv, u32 rem, bool vec4, bool use_nt) {
    if (vec4) {
        q8i_f32x4* dst = reinterpret_cast<q8i_f32x4*>(yp);
        if (use_nt) __builtin_nontemporal_store(fv, dst);
        else *dst = fv;
        return;
    }
    for (u32 j = 0u; j < 4u && j < rem; j++) yp[j] = fv[j];
}

struct Q8IOut {
    float* __restrict__ y;
    u32 r0, c0, m, n, mode;
    float pa, pb;
    bool use_nt;
};

template <u32 WM, u32 WN, u32 EPI_WN>
TESSERA_FN void q8i_store_out(const v8f acc[WM][WN], float epi[16u][EPI_WN * 16u + 4u],
                              const Q8IOut& out, u32 wm_id, u32 wn_id, u32 lane) {
    constexpr u32 COLS4 = EPI_WN * 4u;
    constexpr u32 ROW_INC = 32u / COLS4;
    u32 half = lane >> 4u, l16 = lane & 15u;
    u32 r0_l = lane / COLS4, c_in = (lane % COLS4) << 2u;

#pragma unroll
    for (u32 mi = 0u; mi < WM; mi++) {
        u32 row_base = out.r0 + (wm_id * WM + mi) * 16u;
#pragma unroll
        for (u32 nb = 0u; nb < WN; nb += EPI_WN) {
#pragma unroll
            for (u32 ni = 0u; ni < EPI_WN; ni++) {
                u32 col_s = ni * 16u + l16;
                const v8f& tile = acc[mi][nb + ni];
#pragma unroll
                for (u32 e = 0u; e < 8u; e++) {
                    epi[prim::wmma_row(half, e)][col_s] =
                        q8i_act(tile[e], out.mode, out.pa, out.pb);
                }
            }
            prim::lds_wait();

            u32 cn = out.c0 + (wn_id * WN + nb) * 16u + c_in;
            if (cn < out.n) {
                u32 rem = out.n - cn;
                bool vec4 = ((out.n & 3u) == 0u) && (rem >= 4u);
                float* col_y = out.y + cn;
#pragma unroll
                for (u32 rl = r0_l; rl < 16u; rl += ROW_INC) {
                    u32 row = row_base + rl;
                    if (row < out.m) {
                        q8i_f32x4 fv = *reinterpret_cast<const q8i_f32x4*>(&epi[rl][c_in]);
                        q8i_write4(col_y + u64(row) * out.n, fv, rem, vec4, out.use_nt);
                    }
                }
            }
            if (nb + EPI_WN < WN || mi + 1u < WM) prim::lds_wait();
        }
    }
}

template <u32 BM, u32 NT, bool PFX>
struct Q8IX {
    float4 rx[BM / (NT / 16u)];
    TESSERA_FN void prefetch(const float* x, u32 r0, u32 kb, u32 m, u32 k, bool full_m) {
        q8i_fetch_x<BM, NT>(x, rx, r0, kb, m, k, full_m);
    }
    TESSERA_FN void stage(const float*, u8 s_x[BM][Q8I_BK], float s_xsc[2][BM], u32, u32, u32, u32,
                          bool) const {
        q8i_stage_x_reg<BM, NT>(rx, s_x, s_xsc);
    }
};

template <u32 BM, u32 NT>
struct Q8IX<BM, NT, false> {
    TESSERA_FN void prefetch(const float*, u32, u32, u32, u32, bool) {}
    TESSERA_FN void stage(const float* x, u8 s_x[BM][Q8I_BK], float s_xsc[2][BM], u32 r0, u32 kb,
                          u32 m, u32 k, bool full_m) const {
        q8i_load_stage_x<BM, NT>(x, s_x, s_xsc, r0, kb, m, k, full_m);
    }
};

template <u32 BM, u32 BN, u32 NT, u32 WARPS_N, u32 WM, u32 WN, u32 EPI_WN, bool DB, bool PFX>
TESSERA_FN void q8i_core(const float* __restrict__ x, const u8* __restrict__ w,
                         float* __restrict__ y, u32 r0, u32 c0, u32 m, u32 n, u32 k, u32 mode,
                         float pa, float pb, bool use_nt) {
    constexpr u32 WARPS = NT / 32u;
    constexpr u32 BUFS = DB ? 2u : 1u;
    struct Buf {
        u8 x[BM][Q8I_BK];
        u8 w[BN][Q8I_BK];
        float xsc[2][BM];
        float wsc[2][BN];
    };
    union Smem {
        Buf b[BUFS];
        float epi[WARPS][16u][EPI_WN * 16u + 4u];
    };
    alignas(16) __shared__ Smem sm;
    static_assert(sizeof(sm.epi) <= sizeof(sm.b));

    u32 ng = k >> 5u;
    v8f acc[WM][WN] = {};

    if (ng > 0u) {
        bool full_m = (r0 + BM <= m), full_n = (c0 + BN <= n);
        Q8IX<BM, NT, PFX> xs;
        Q8IU4 rw[BN / (NT >> 2u)];
        u32 rtail[BN / (NT >> 2u)];

        xs.prefetch(x, r0, 0u, m, k, full_m);
        q8i_fetch_w<BN, NT>(w, rw, rtail, c0, 0u, ng, n, full_n);
        xs.stage(x, sm.b[0].x, sm.b[0].xsc, r0, 0u, m, k, full_m);
        q8i_stage_w<BN, NT>(rw, rtail, sm.b[0].w, sm.b[0].wsc);
        prim::lds_barrier();

        u32 cur = 0u;
        for (u32 g = 0u; g < ng; g += 2u) {
            bool more = (g + 2u < ng);
            u32 ngb = g + 2u;
            if (more) {
                xs.prefetch(x, r0, ngb << 5u, m, k, full_m);
                q8i_fetch_w<BN, NT>(w, rw, rtail, c0, ngb, ng, n, full_n);
            }
            q8i_mma_k64<BM, BN, WARPS_N, WM, WN>(sm.b[cur].x, sm.b[cur].w, sm.b[cur].xsc,
                                                 sm.b[cur].wsc, acc);
            if (more) {
                if constexpr (DB) {
                    u32 nxt = cur ^ 1u;
                    xs.stage(x, sm.b[nxt].x, sm.b[nxt].xsc, r0, ngb << 5u, m, k, full_m);
                    q8i_stage_w<BN, NT>(rw, rtail, sm.b[nxt].w, sm.b[nxt].wsc);
                    prim::lds_barrier();
                    cur = nxt;
                } else {
                    prim::lds_barrier();
                    xs.stage(x, sm.b[0].x, sm.b[0].xsc, r0, ngb << 5u, m, k, full_m);
                    q8i_stage_w<BN, NT>(rw, rtail, sm.b[0].w, sm.b[0].wsc);
                    prim::lds_barrier();
                }
            }
        }
    }

    prim::lds_barrier();
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    Q8IOut out{y, r0, c0, m, n, mode, pa, pb, use_nt};
    q8i_store_out<WM, WN, EPI_WN>(acc, sm.epi[warp], out, warp / WARPS_N, warp % WARPS_N, lane);
}

TESSERA_FN void q8i_swizzle(u32 group_m, u32& bm, u32& bn) {
    u32 tx = blockIdx.x, ty = blockIdx.y;
    if (group_m <= 1u) {
        bn = tx;
        bm = ty;
        return;
    }
    u32 nx = gridDim.x, ny = gridDim.y;
    u32 lin = ty * nx + tx;
    u32 gsz = group_m * nx;
    u32 g = lin / gsz, rem = lin - g * gsz;
    u32 m0 = g * group_m;
    u32 gm = (ny - m0 < group_m) ? (ny - m0) : group_m;
    u32 q = rem / gm;
    bn = (g & 1u) ? ((nx - 1u) - q) : q;
    bm = m0 + (rem - q * gm);
}

#define Q8I_MPF_PARAMS                                                                            \
    const float* __restrict__ x, u32 count, u32 m, u32 k, u32 group_m, u32 use_nt,                \
        const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2,          \
        const u8* __restrict__ w3, const u8* __restrict__ w4, const u8* __restrict__ w5,          \
        float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,                   \
        float* __restrict__ y3, float* __restrict__ y4, float* __restrict__ y5, u32 te0, u32 te1, \
        u32 te2, u32 te3, u32 te4, u32 te5, u32 n0, u32 n1, u32 n2, u32 n3, u32 n4, u32 n5,       \
        u32 md0, u32 md1, u32 md2, u32 md3, u32 md4, u32 md5, float a0, float a1, float a2,       \
        float a3, float a4, float a5, float b0, float b1, float b2, float b3, float b4, float b5

#define Q8I_MPF_ARGS                                                                           \
    x, count, m, k, group_m, use_nt, w0, w1, w2, w3, w4, w5, y0, y1, y2, y3, y4, y5, te0, te1, \
        te2, te3, te4, te5, n0, n1, n2, n3, n4, n5, md0, md1, md2, md3, md4, md5, a0, a1, a2,  \
        a3, a4, a5, b0, b1, b2, b3, b4, b5

template <u32 BM, u32 BN, u32 NT, u32 WARPS_N, u32 WM, u32 WN, u32 EPI_WN, bool DB>
TESSERA_FN void q8mpf_iu8_run(Q8I_MPF_PARAMS) {
    u32 bm, bn;
    q8i_swizzle(group_m, bm, bn);
    const u8* ws[6] = {w0, w1, w2, w3, w4, w5};
    float* ys[6] = {y0, y1, y2, y3, y4, y5};
    u32 tes[6] = {te0, te1, te2, te3, te4, te5};
    u32 ns[6] = {n0, n1, n2, n3, n4, n5};
    u32 mds[6] = {md0, md1, md2, md3, md4, md5};
    float as[6] = {a0, a1, a2, a3, a4, a5};
    float bs[6] = {b0, b1, b2, b3, b4, b5};
    u32 idx = 0u, prev_t = 0u;
#pragma unroll
    for (u32 i = 0u; i < 6u; i++) {
        if (i < count && bn >= tes[i]) {
            idx = i + 1u;
            prev_t = tes[i];
        }
    }
    if (idx >= count) return;
    q8i_core<BM, BN, NT, WARPS_N, WM, WN, EPI_WN, DB, false>(
        x, ws[idx], ys[idx], bm * BM, (bn - prev_t) * BN, m, ns[idx], k, mds[idx], as[idx], bs[idx],
        use_nt != 0u);
}

}  // namespace

#define Q8PF_IU8_ENTRY(BM, WARPS_N, WM, WN, PFX, MINW)                                            \
    extern "C" __global__ Q8I_BOUNDS(256, MINW) void rocm_q8pf_iu8_bn256_m##BM(                   \
        const float* __restrict__ x, const u8* __restrict__ w, float* __restrict__ y, u32 m,      \
        u32 n, u32 k, u32 mode, float a, float b) {                                               \
        q8i_core<BM##u, 256u, 256u, WARPS_N##u, WM##u, WN##u, 2u, false, PFX>(                    \
            x, w, y, blockIdx.y * BM##u, blockIdx.x * 256u, m, n, k, mode, a, b, false);          \
    }

Q8PF_IU8_ENTRY(16, 8, 1, 2, true, 8)
Q8PF_IU8_ENTRY(32, 4, 1, 4, true, 8)
Q8PF_IU8_ENTRY(64, 4, 2, 4, false, 4)

#define Q8MPF_IU8_ENTRY(NAME, BM, BN, NT, WARPS_N, WM, WN, EPI_WN, DB, MINW)     \
    extern "C" __global__ Q8I_BOUNDS(NT, MINW) void NAME(Q8I_MPF_PARAMS) {       \
        q8mpf_iu8_run<BM##u, BN##u, NT##u, WARPS_N##u, WM##u, WN##u, EPI_WN##u,  \
                      DB>(Q8I_MPF_ARGS);                                         \
    }

Q8MPF_IU8_ENTRY(rocm_q8mpf_iu8_r128x128, 128, 128, 256, 4, 4, 2, 2, false, 8)
Q8MPF_IU8_ENTRY(rocm_q8mpf_iu8_r64x128, 64, 128, 256, 4, 2, 2, 1, false, 8)
Q8MPF_IU8_ENTRY(rocm_q8mpf_iu8_r16x64, 16, 64, 128, 4, 1, 1, 1, true, 8)
Q8MPF_IU8_ENTRY(rocm_q8mpf_iu8_r16x32, 16, 32, 64, 2, 1, 1, 1, true, 8)

#undef Q8MPF_IU8_ENTRY
#undef Q8PF_IU8_ENTRY
#undef Q8I_MPF_ARGS
#undef Q8I_MPF_PARAMS
#undef Q8I_BOUNDS

#endif  // defined(TESSERA_HIP)
