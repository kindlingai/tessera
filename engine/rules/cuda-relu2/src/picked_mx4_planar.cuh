// Per-expert planar MXFP4 decode helpers for Pmx4Gu.
#if defined(TESSERA_CUDA) && defined(PMX4_PLANAR) && PMX4_PLANAR == 1

namespace {
static __device__ __forceinline__ void pmx4_decode8_raw(u32 q, float4& w0, float4& w1);
static __device__ __forceinline__ void pmx4_ldg_x8(const mma::x_t* p, float4& a, float4& b);
static __device__ __forceinline__ float pmx4_dot8(float4 w0, float4 w1, float4 xa, float4 xb);
static __device__ __forceinline__ float pmx4_warp_sum(float v);
}

static __device__ __forceinline__ uint4 pmx4_planar_ld_q(const u8* q_row, u32 b) {
    const u8* p = q_row + (u64(b) << 4u);
#if defined(PMX4_ALIGN16) && PMX4_ALIGN16 == 1
    return pmx4_ld4(p);
#else
    if ((reinterpret_cast<u64>(p) & 15ull) == 0ull) return pmx4_ld4(p);
    u32 d0 = u32(p[0]) | (u32(p[1]) << 8u) | (u32(p[2]) << 16u) | (u32(p[3]) << 24u);
    u32 d1 = u32(p[4]) | (u32(p[5]) << 8u) | (u32(p[6]) << 16u) | (u32(p[7]) << 24u);
    u32 d2 = u32(p[8]) | (u32(p[9]) << 8u) | (u32(p[10]) << 16u) | (u32(p[11]) << 24u);
    u32 d3 = u32(p[12]) | (u32(p[13]) << 8u) | (u32(p[14]) << 16u) | (u32(p[15]) << 24u);
    return make_uint4(d0, d1, d2, d3);
#endif
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_planar_acc_blk(
    float acc_g[NR], float acc_u[NR], const mma::x_t* x, const u64 x_off[NR], uint4 qg, uint4 qu,
    u8 sc_g, u8 sc_u, u32 b) {
    u64 col0 = u64(b) << 5u;
    u32 gq[4] = {qg.x, qg.y, qg.z, qg.w};
    u32 uq[4] = {qu.x, qu.y, qu.z, qu.w};
    float dg[NR], du[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        dg[r] = 0.0f;
        du[r] = 0.0f;
    }
#pragma unroll
    for (u32 s = 0u; s < 4u; s++) {
        float4 wg0, wg1, wu0, wu1;
        pmx4_decode8_raw(gq[s], wg0, wg1);
        pmx4_decode8_raw(uq[s], wu0, wu1);
        u64 c = col0 + u64(s << 3u);
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float4 xa, xb;
            pmx4_ldg_x8(x + x_off[r] + c, xa, xb);
            dg[r] += pmx4_dot8(wg0, wg1, xa, xb);
            du[r] += pmx4_dot8(wu0, wu1, xa, xb);
        }
    }
    float fg = pmx4_e8m0(u32(sc_g)), fu = pmx4_e8m0(u32(sc_u));
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        acc_g[r] = fmaf(fg, dg[r], acc_g[r]);
        acc_u[r] = fmaf(fu, du[r], acc_u[r]);
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_gu_accum_planar(
    float acc_g[NR], float acc_u[NR], const mma::x_t* x, const u64 x_off[NR], const u8* wg,
    const u8* wu, u64 w_row, u32 stride, u32 k, u32 lane) {
#pragma unroll
    for (u32 r = 0u; r < NR; r++) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }
    u32 k_blks = k >> 5u;
    u64 q_rb = u64(k_blks) << 4u, s_rb = u64(k_blks);
    u64 q_exp = u64(stride) * q_rb;
    u64 e = w_row / u64(stride), row = w_row - e * u64(stride);
    u64 exp_off = e * u64(stride) * (q_rb + s_rb);
    const u8* qg_row = wg + exp_off + row * q_rb;
    const u8* sg_row = wg + exp_off + q_exp + row * s_rb;
    const u8* qu_row = wu + exp_off + row * q_rb;
    const u8* su_row = wu + exp_off + q_exp + row * s_rb;
    uint4 pg = make_uint4(0u, 0u, 0u, 0u), pu = make_uint4(0u, 0u, 0u, 0u);
    u8 psg = 0x7Fu, psu = 0x7Fu;
    if (lane < k_blks) {
        pg = pmx4_planar_ld_q(qg_row, lane);
        pu = pmx4_planar_ld_q(qu_row, lane);
        psg = __ldg(sg_row + lane);
        psu = __ldg(su_row + lane);
    }
#pragma unroll 1
    for (u32 b0 = 0u; b0 < k_blks; b0 += 32u) {
        uint4 cg = pg, cu = pu;
        u8 csg = psg, csu = psu;
        u32 nb = b0 + 32u + lane;
        if (nb < k_blks) {
            pg = pmx4_planar_ld_q(qg_row, nb);
            pu = pmx4_planar_ld_q(qu_row, nb);
            psg = __ldg(sg_row + nb);
            psu = __ldg(su_row + nb);
        }
        u32 b = b0 + lane;
        if (b < k_blks) {
            pmx4_planar_acc_blk<NR>(acc_g, acc_u, x, x_off, cg, cu, csg, csu, b);
        }
    }
}

template <u32 NR>
static __device__ __forceinline__ void pmx4_grp_finish_planar(
    float (*sm_out)[16], const u64* sm_xoff, const mma::x_t* x, const u8* wg, const u8* wu, u32 k,
    u64 w_row0, u32 stride, float lim, u32 nc, u32 warp, u32 lane) {
    u64 x_off[NR];
#pragma unroll
    for (u32 r = 0u; r < NR; r++) x_off[r] = sm_xoff[r];
#pragma unroll 1
    for (u32 c = 0u; c < nc; c++) {
        float acc_g[NR], acc_u[NR];
        pmx4_gu_accum_planar<NR>(acc_g, acc_u, x, x_off, wg, wu, w_row0 + u64(c), stride, k, lane);
        u32 oc = (warp << 2u) + c;
#pragma unroll
        for (u32 r = 0u; r < NR; r++) {
            float g = pmx4_warp_sum(acc_g[r]);
            float u = pmx4_warp_sum(acc_u[r]);
            if (lane == 0u) sm_out[r][oc] = pmx4_swiglu(g, u, lim);
        }
    }
}

#endif
