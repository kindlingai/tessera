// Fused HIP DSpark Markov and confidence head kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_HIP)

#ifndef TESSERA_LANES
#define TESSERA_LANES 32u
#endif
#ifndef RDM_WAVES
#define RDM_WAVES 4u
#endif

#define RDM_THREADS (RDM_WAVES * TESSERA_LANES)
#define RDM_TC_WAVES 4u
#define RDM_TC_THREADS (RDM_TC_WAVES * TESSERA_LANES)

#if defined(RDM_WAVES_PER_EU) && RDM_WAVES_PER_EU > 0
#define RDM_OCC __attribute__((amdgpu_waves_per_eu(RDM_WAVES_PER_EU, 16)))
#else
#define RDM_OCC
#endif

#define RDM_BOUNDS __launch_bounds__(RDM_THREADS) RDM_OCC
#define RDM_TC_BOUNDS __launch_bounds__(RDM_TC_THREADS) RDM_OCC

namespace {

constexpr u32 RM_LANE_MASK = TESSERA_LANES - 1u;
constexpr u32 RM_LANE_BITS = (TESSERA_LANES == 64u) ? 6u : 5u;

struct RmFlags {
    u32 raw;
    TESSERA_FN bool on(u32 shift) const {
        return ((raw >> shift) & 1u) != 0u;
    }
};

struct RmStep {
    const u8* emb;
    const u16* w2;
    const u8* base3;
    u32* out;
    u32 p0;
    u32 p_cnt;
    u32 part;
    u32 from;
    u32 to;
    u32 width;
    u32 rank;
    u32 n_steps;
    u32 step_idx;
    u32 parts;
    RmFlags fl;
};

TESSERA_FN float rm_neg_inf() {
    return __uint_as_float(0xff800000u);
}

TESSERA_FN float rm_ld1(const u8* buf, u64 at, bool bf16) {
    return prim::load_fmt(buf, at, u32(bf16));
}

TESSERA_FN void rm_st1(u8* buf, u64 at, bool bf16, float val) {
    prim::store_fmt(buf, at, val, u32(bf16));
}

TESSERA_FN float4 rm_ld4(const u8* buf, u64 at, bool bf16) {
    return bf16 ? prim::load_io4<true>(buf, at) : prim::load_io4<false>(buf, at);
}

TESSERA_FN void rm_st4(u8* buf, u64 at, bool bf16, float4 val) {
    if (bf16) {
        prim::store_io4<true>(buf, at, val);
    } else {
        prim::store_io4<false>(buf, at, val);
    }
}

TESSERA_FN float rm_rnd1(float v, bool bf16) {
    return bf16 ? prim::round_bf16(v) : v;
}

TESSERA_FN float4 rm_rnd4(float4 v, bool bf16) {
    if (!bf16) {
        return v;
    }
    return make_float4(
        prim::round_bf16(v.x),
        prim::round_bf16(v.y),
        prim::round_bf16(v.z),
        prim::round_bf16(v.w));
}

TESSERA_FN u32 rm_f2u(float v) {
    if (!(v >= 0.0f)) {
        return 0u;
    }
    return (v >= 4294967296.0f) ? 0xffffffffu : static_cast<u32>(v);
}

TESSERA_FN float rm_dot4(float acc, float4 a, float4 b) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc))));
}

TESSERA_FN void rm_pick(float& bv, u32& bi, float v, u32 i) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

TESSERA_FN void rm_wave_max(float& v, u32& i) {
#pragma unroll
    for (u32 mask = TESSERA_LANES >> 1u; mask > 0u; mask >>= 1u) {
        float ov = prim::wave_xor_f32(v, mask);
        u32 oi = prim::wave_xor_u32(i, mask);
        rm_pick(v, i, ov, oi);
    }
}

TESSERA_FN void rm_block_max(float& v, u32& i, float* sv, u32* si) {
    rm_wave_max(v, i);
    if constexpr (RDM_WAVES == 1u) {
        (void)sv;
        (void)si;
    } else {
        u32 lane = threadIdx.x & RM_LANE_MASK;
        u32 wave = threadIdx.x / TESSERA_LANES;
        if (lane == 0u) {
            sv[wave] = v;
            si[wave] = i;
        }
        prim::lds_barrier();
        if (wave == 0u) {
            float wv = (lane < RDM_WAVES) ? sv[lane] : rm_neg_inf();
            u32 wi = (lane < RDM_WAVES) ? si[lane] : 0xffffffffu;
            rm_wave_max(wv, wi);
            if (lane == 0u) {
                sv[0] = wv;
                si[0] = wi;
            }
        }
        prim::lds_barrier();
        v = sv[0];
        i = si[0];
    }
}

TESSERA_FN float rm_wave_sum(float acc) {
#if defined(__GFX12__) && TESSERA_LANES == 32
    return prim::wave_sum_f32(acc);
#else
#pragma unroll
    for (u32 mask = TESSERA_LANES >> 1u; mask > 0u; mask >>= 1u) {
        acc += __shfl_xor(acc, static_cast<int>(mask));
    }
    return acc;
#endif
}

TESSERA_FN float rm_block_sum(float acc, float* scratch) {
    acc = rm_wave_sum(acc);
    if constexpr (RDM_WAVES == 1u) {
        (void)scratch;
        return acc;
    } else {
        u32 lane = threadIdx.x & RM_LANE_MASK;
        u32 wave = threadIdx.x / TESSERA_LANES;
        if (lane == 0u) {
            scratch[wave] = acc;
        }
        prim::lds_barrier();
        if (wave == 0u) {
            float merged = (lane < RDM_WAVES) ? scratch[lane] : 0.0f;
            merged = rm_wave_sum(merged);
            if (lane == 0u) {
                scratch[0] = merged;
            }
        }
        prim::lds_barrier();
        return scratch[0];
    }
}

TESSERA_FN u32 rm_vec_shift(u32 width, bool bf16) {
    if (bf16 && (width & 7u) == 0u) {
        return 3u;
    }
    return ((width & 3u) == 0u) ? 2u : 0u;
}

TESSERA_FN void rm_span(u32 width, u32 parts, u32 part, u32 shift, u32& from, u32& to) {
    u64 units = u64(width >> shift);
    u64 chunk = (units + u64(parts) - 1ull) / u64(parts);
    u64 lo = u64(part) * chunk;
    u64 hi = lo + chunk;
    if (lo > units) {
        lo = units;
    }
    if (hi > units) {
        hi = units;
    }
    from = u32(lo << shift);
    to = u32(hi << shift);
}

TESSERA_FN void rm_take4(float4 v, u32 base, float& best, u32& arg) {
    if (v.x > best) {
        best = v.x;
        arg = base;
    }
    if (v.y > best) {
        best = v.y;
        arg = base + 1u;
    }
    if (v.z > best) {
        best = v.z;
        arg = base + 2u;
    }
    if (v.w > best) {
        best = v.w;
        arg = base + 3u;
    }
}

TESSERA_FN void rm_scan(
    const u8* x,
    u64 row_off,
    u32 from,
    u32 to,
    u32 width,
    bool bf16,
    u32 shift,
    float& best,
    u32& arg) {
    u32 tid = threadIdx.x;
    best = rm_neg_inf();
    arg = width;
    if (shift == 3u) {
        const u16* xp = reinterpret_cast<const u16*>(x) + row_off;
        for (u32 i = from + tid * 8u; i < to; i += RDM_THREADS * 8u) {
            float4 lo, hi;
            prim::unpack_bf16x8(*reinterpret_cast<const uint4*>(xp + i), lo, hi);
            rm_take4(lo, i, best, arg);
            rm_take4(hi, i + 4u, best, arg);
        }
    } else if (shift == 2u) {
        for (u32 i = from + tid * 4u; i < to; i += RDM_THREADS * 4u) {
            rm_take4(rm_ld4(x, row_off + u64(i), bf16), i, best, arg);
        }
    } else {
        for (u32 i = from + tid; i < to; i += RDM_THREADS) {
            float v = rm_ld1(x, row_off + u64(i), bf16);
            if (v > best) {
                best = v;
                arg = i;
            }
        }
    }
}

TESSERA_FN void rm_reduce(
    const u32* peaks,
    u32 row,
    u32 width,
    u32 parts,
    float& best,
    u32& arg) {
    u64 base = u64(row) * u64(parts);
    best = rm_neg_inf();
    arg = width;
    for (u32 p = threadIdx.x; p < parts; p += RDM_THREADS) {
        u64 at = (base + u64(p)) * 2ull;
        u32 idx = peaks[at + 1ull];
        if (idx < width) {
            rm_pick(best, arg, __uint_as_float(peaks[at]), idx);
        }
    }
    __shared__ float sv[RDM_WAVES];
    __shared__ u32 si[RDM_WAVES];
    rm_block_max(best, arg, sv, si);
}

TESSERA_FN void rm_emit_pair(
    float* out,
    u32 row,
    float best,
    u32 arg,
    u32 width,
    u32 first,
    u32 whole,
    bool val_bf16) {
    u64 dst = u64(row) * 2ull;
    if (arg < width) {
        out[dst] = rm_rnd1(best, val_bf16);
        out[dst + 1ull] = static_cast<float>(first + arg);
    } else {
        out[dst] = rm_neg_inf();
        out[dst + 1ull] = static_cast<float>(whole);
    }
}

template <typename Ptr>
TESSERA_FN Ptr rm_sel4(u32 idx, Ptr a, Ptr b, Ptr c, Ptr d) {
    Ptr lo = ((idx & 1u) == 0u) ? a : b;
    Ptr hi = ((idx & 1u) == 0u) ? c : d;
    return ((idx & 2u) == 0u) ? lo : hi;
}

template <typename Ptr>
TESSERA_FN Ptr rm_sel16(
    u32 idx,
    Ptr p0, Ptr p1, Ptr p2, Ptr p3, Ptr p4, Ptr p5, Ptr p6, Ptr p7,
    Ptr p8, Ptr p9, Ptr p10, Ptr p11, Ptr p12, Ptr p13, Ptr p14, Ptr p15) {
    Ptr q0 = rm_sel4(idx, p0, p1, p2, p3);
    Ptr q1 = rm_sel4(idx, p4, p5, p6, p7);
    Ptr q2 = rm_sel4(idx, p8, p9, p10, p11);
    Ptr q3 = rm_sel4(idx, p12, p13, p14, p15);
    return rm_sel4(idx >> 2u, q0, q1, q2, q3);
}

template <u32 PT>
TESSERA_FN void rm_step_wave(const RmStep& a, const u16* sm_x, float* sv, u32* si) {
    u32 tid = threadIdx.x;
    u32 wave = tid / TESSERA_LANES;
    u32 lane = tid & RM_LANE_MASK;
    bool base_bf16 = a.fl.on(1u);
    bool out_bf16 = a.fl.on(3u);

    u32 g_shift = 0u;
    while (g_shift < RM_LANE_BITS && (8u << g_shift) < a.rank) {
        g_shift++;
    }
    u32 grp = 1u << g_shift;
    u32 rows_wave = TESSERA_LANES >> g_shift;
    u32 stride_v = RDM_WAVES * rows_wave;
    u32 row_lane = lane >> g_shift;
    u32 sub_lane = lane & (grp - 1u);
    u32 c_init = sub_lane << 3u;
    u32 c_step = grp << 3u;

    float best[PT];
    u32 arg[PT];
#pragma unroll
    for (u32 ip = 0u; ip < PT; ip++) {
        best[ip] = rm_neg_inf();
        arg[ip] = a.width;
    }

    for (u32 vb = a.from + wave * rows_wave; vb < a.to; vb += stride_v) {
        u32 v = vb + row_lane;
        bool active = (v < a.to);
        float acc[PT];
#pragma unroll
        for (u32 ip = 0u; ip < PT; ip++) {
            acc[ip] = 0.0f;
        }
        if (active) {
            u64 w_row = u64(v) * u64(a.rank);
            for (u32 c = c_init; c < a.rank; c += c_step) {
                float4 wa, wb;
                prim::unpack_bf16x8(*reinterpret_cast<const uint4*>(a.w2 + w_row + c), wa, wb);
#pragma unroll
                for (u32 ip = 0u; ip < PT; ip++) {
                    if (ip < a.p_cnt) {
                        uint4 xv = *reinterpret_cast<const uint4*>(
                            sm_x + u64(ip) * u64(a.rank) + c);
                        float4 xa, xb;
                        prim::unpack_bf16x8(xv, xa, xb);
                        acc[ip] = rm_dot4(rm_dot4(acc[ip], wa, xa), wb, xb);
                    }
                }
            }
        }
        for (u32 mask = 1u; mask < grp; mask <<= 1u) {
#pragma unroll
            for (u32 ip = 0u; ip < PT; ip++) {
                acc[ip] += prim::wave_xor_f32(acc[ip], mask);
            }
        }
        if (sub_lane == 0u && active) {
#pragma unroll
            for (u32 ip = 0u; ip < PT; ip++) {
                if (ip < a.p_cnt) {
                    u64 b_off =
                        (u64(a.p0 + ip) * u64(a.n_steps) + u64(a.step_idx)) * u64(a.width) + v;
                    float val = rm_rnd1(rm_ld1(a.base3, b_off, base_bf16) + acc[ip], out_bf16);
                    if (val > best[ip]) {
                        best[ip] = val;
                        arg[ip] = v;
                    }
                }
            }
        }
    }

#pragma unroll
    for (u32 ip = 0u; ip < PT; ip++) {
        if (ip < a.p_cnt) {
            rm_block_max(best[ip], arg[ip], sv, si);
            if (tid == 0u) {
                u64 dst = (u64(a.p0 + ip) * u64(a.parts) + u64(a.part)) * 2ull;
                a.out[dst] = __float_as_uint(best[ip]);
                a.out[dst + 1ull] = arg[ip];
            }
        }
    }
}

#if (defined(__GFX11__) || defined(__GFX12__)) && TESSERA_LANES == 32

union alignas(16) RmTcSmem {
    short w[RDM_TC_WAVES][16][64];
    struct {
        float v[RDM_TC_WAVES][16];
        u32 i[RDM_TC_WAVES][16];
    } red;
};

TESSERA_FN uint4 rm_ld_emb8(const u8* emb, u64 off, bool bf16) {
    if (bf16) {
        return *reinterpret_cast<const uint4*>(reinterpret_cast<const u16*>(emb) + off);
    }
    const float* ep = reinterpret_cast<const float*>(emb) + off;
    return prim::pack_bf16x8(
        *reinterpret_cast<const float4*>(ep),
        *reinterpret_cast<const float4*>(ep + 4));
}

TESSERA_FN void rm_step_tc(const RmStep& a, short* sm_x) {
    __shared__ RmTcSmem sm;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 lane16 = lane & 15u;
    u32 half_r = lane >> 4u;
    bool emb_bf16 = a.fl.on(0u);
    bool base_bf16 = a.fl.on(1u);
    bool out_bf16 = a.fl.on(3u);

    u32 rank_pad = (a.rank + 15u) & ~15u;
    u32 x_stride = rank_pad + 8u;
    u32 x_chunks = rank_pad >> 3u;
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (u32 idx = tid; idx < 16u * x_chunks; idx += RDM_TC_THREADS) {
        u32 ip = idx / x_chunks;
        u32 kc = (idx - ip * x_chunks) << 3u;
        uint4 xv = zero4;
        if (ip < a.p_cnt && kc < a.rank) {
            xv = rm_ld_emb8(a.emb, u64(a.p0 + ip) * u64(a.rank) + kc, emb_bf16);
        }
        *reinterpret_cast<uint4*>(sm_x + u64(ip) * u64(x_stride) + kc) = xv;
    }
    prim::lds_barrier();

    u32 r0 = lane >> 3u;
    u32 c8 = lane & 7u;
    u32 lsw = (lane16 & 7u) << 3u;
    const short* sx_row = sm_x + u64(lane16) * u64(x_stride);
    bool pick_ok = (lane16 < a.p_cnt);
    u64 b_row = pick_ok
        ? (u64(a.p0 + lane16) * u64(a.n_steps) + u64(a.step_idx)) * u64(a.width)
        : 0ull;

    float best = rm_neg_inf();
    u32 arg = a.width;
    for (u32 vb = a.from + (warp << 4u); vb < a.to; vb += RDM_TC_WAVES * 16u) {
        prim::wmma_f32 acc = {};
        for (u32 k0 = 0u; k0 < a.rank; k0 += 64u) {
            u32 kc = k0 + (c8 << 3u);
            bool kc_ok = (kc < a.rank);
            uint4 wv[4];
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                u32 vr = vb + r0 + (s << 2u);
                wv[s] = (vr < a.to && kc_ok)
                    ? *reinterpret_cast<const uint4*>(a.w2 + u64(vr) * u64(a.rank) + kc)
                    : zero4;
            }
#pragma unroll
            for (u32 s = 0u; s < 4u; s++) {
                u32 r = r0 + (s << 2u);
                *reinterpret_cast<uint4*>(&sm.w[warp][r][(c8 ^ (r & 7u)) << 3u]) = wv[s];
            }
            prim::lds_wait();
            u32 k_rem = a.rank - k0;
            u32 k_lim = (k_rem < 64u) ? k_rem : 64u;
#pragma unroll
            for (u32 kk = 0u; kk < 64u; kk += 16u) {
                if (kk < k_lim) {
                    prim::wmma_bf16 wf =
                        prim::wmma_frag_ld<prim::wmma_bf16>(sm.w[warp][lane16], lsw, kk, lane);
                    prim::wmma_bf16 xf =
                        prim::wmma_frag_ld<prim::wmma_bf16>(sx_row, 0u, k0 + kk, lane);
                    acc = prim::mma_bf16(acc, wf, xf);
                }
            }
        }
        if (pick_ok) {
#pragma unroll
            for (u32 e = 0u; e < 8u; e++) {
                u32 v = vb + prim::wmma_row(half_r, e);
                if (v < a.to) {
                    float val = rm_rnd1(rm_ld1(a.base3, b_row + v, base_bf16) + acc[e], out_bf16);
                    if (val > best) {
                        best = val;
                        arg = v;
                    }
                }
            }
        }
    }

    rm_pick(best, arg, prim::wave_xor_f32(best, 16u), prim::wave_xor_u32(arg, 16u));
    prim::lds_barrier();
    if (lane < 16u) {
        sm.red.v[warp][lane] = best;
        sm.red.i[warp][lane] = arg;
    }
    prim::lds_barrier();
    if (tid < a.p_cnt) {
        float bv = sm.red.v[0][tid];
        u32 bi = sm.red.i[0][tid];
#pragma unroll
        for (u32 w = 1u; w < RDM_TC_WAVES; w++) {
            rm_pick(bv, bi, sm.red.v[w][tid], sm.red.i[w][tid]);
        }
        u64 dst = (u64(a.p0 + tid) * u64(a.parts) + u64(a.part)) * 2ull;
        a.out[dst] = __float_as_uint(bv);
        a.out[dst + 1ull] = bi;
    }
}

#endif

}  // namespace

// Gathers slot-0 anchor embeddings from block tokens.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_anchor(
    const u8* __restrict__ table,
    const u32* __restrict__ block_tokens,
    u8* __restrict__ out,
    u32 picks,
    u32 block,
    u32 rank,
    u32 vocab,
    u32 first,
    u32 flags) {
    u32 r4 = rank >> 2u;
    u32 gid = blockIdx.x * RDM_THREADS + threadIdx.x;
    if (gid >= picks * r4) {
        return;
    }
    RmFlags fl{flags};
    u32 p = gid / r4;
    u32 c = (gid - p * r4) << 2u;
    u32 tok = block_tokens[p * block];
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tok >= first && (tok - first) < vocab) {
        u64 src = u64(tok - first) * u64(rank) + c;
        v = rm_ld4(table, src, fl.on(0u));
        if (fl.on(2u) && !fl.on(0u)) {
            v = rm_rnd4(v, true);
        }
    }
    rm_st4(out, u64(p) * u64(rank) + c, fl.on(1u), v);
}

// Single-stage argmax over BF16 or F32 rows.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_argmax(
    const u8* __restrict__ x,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 first,
    u32 whole,
    u32 flags) {
    u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    bool x_bf16 = RmFlags{flags}.on(0u);
    u32 shift = rm_vec_shift(width, x_bf16);
    float best;
    u32 arg;
    rm_scan(x, u64(row) * u64(width), 0u, width, width, x_bf16, shift, best, arg);
    __shared__ float sv[RDM_WAVES];
    __shared__ u32 si[RDM_WAVES];
    rm_block_max(best, arg, sv, si);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

// Single-stage argmax writing `[val, global_idx_f32]` pairs.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_argmax_pair(
    const u8* __restrict__ x,
    float* __restrict__ out,
    u32 rows,
    u32 width,
    u32 first,
    u32 whole,
    u32 flags) {
    u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    RmFlags fl{flags};
    bool x_bf16 = fl.on(0u);
    u32 shift = rm_vec_shift(width, x_bf16);
    float best;
    u32 arg;
    rm_scan(x, u64(row) * u64(width), 0u, width, width, x_bf16, shift, best, arg);
    __shared__ float sv[RDM_WAVES];
    __shared__ u32 si[RDM_WAVES];
    rm_block_max(best, arg, sv, si);
    if (threadIdx.x == 0u) {
        rm_emit_pair(out, row, best, arg, width, first, whole, fl.on(1u));
    }
}

// Stage-1 chunked peaks writing raw `(val_bits, idx)` pairs.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_peaks(
    const u8* __restrict__ x,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 flags) {
    u32 blk = blockIdx.x;
    u32 row = blk / parts;
    u32 part = blk - row * parts;
    if (row >= rows) {
        return;
    }
    bool x_bf16 = RmFlags{flags}.on(0u);
    u32 shift = rm_vec_shift(width, x_bf16);
    u32 from, to;
    rm_span(width, parts, part, shift, from, to);
    float best;
    u32 arg;
    rm_scan(x, u64(row) * u64(width), from, to, width, x_bf16, shift, best, arg);
    __shared__ float sv[RDM_WAVES];
    __shared__ u32 si[RDM_WAVES];
    rm_block_max(best, arg, sv, si);
    if (threadIdx.x == 0u) {
        u64 dst = (u64(row) * u64(parts) + u64(part)) * 2ull;
        out[dst] = __float_as_uint(best);
        out[dst + 1ull] = arg;
    }
}

// Stage-2 reduction from raw `(val_bits, idx)` peaks to `u32`.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_reduce(
    const u32* __restrict__ peaks,
    u32* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole) {
    u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float best;
    u32 arg;
    rm_reduce(peaks, row, width, parts, best, arg);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

// Stage-2 reduction from raw peaks to `[val, global_idx_f32]`.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_reduce_pair(
    const u32* __restrict__ peaks,
    float* __restrict__ out,
    u32 rows,
    u32 width,
    u32 parts,
    u32 first,
    u32 whole,
    u32 flags) {
    u32 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    float best;
    u32 arg;
    rm_reduce(peaks, row, width, parts, best, arg);
    if (threadIdx.x == 0u) {
        rm_emit_pair(out, row, best, arg, width, first, whole, RmFlags{flags}.on(1u));
    }
}

// Selects global winning token id across gathered rank pairs.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_winner(
    const float* __restrict__ gathered,
    u32* __restrict__ out,
    u32 rows,
    u32 ranks,
    u32 pad_bits,
    u32 flags) {
    u32 p = blockIdx.x * RDM_THREADS + threadIdx.x;
    if (p >= rows) {
        return;
    }
    RmFlags fl{flags};
    bool val_bf16 = fl.on(0u);
    u64 val_base = u64(p) * 2ull * u64(ranks);
    u64 idx_base = val_base + u64(ranks);
    float best = rm_neg_inf();
    u32 best_r = ranks;
    for (u32 r = 0u; r < ranks; r++) {
        float v = rm_rnd1(gathered[val_base + r], val_bf16);
        if (v > best) {
            best = v;
            best_r = r;
        }
    }
    u32 tok = 0u;
    if (best_r < ranks) {
        tok = rm_f2u(gathered[idx_base + best_r]);
    } else if (fl.on(1u)) {
        float first = rm_rnd1(gathered[idx_base], fl.on(3u));
        float pad_v = rm_rnd1(first * 0.0f + __uint_as_float(pad_bits), fl.on(2u));
        tok = rm_f2u(pad_v);
    }
    out[p] = tok;
}

// Packs up to 16 per-step token vectors into `[picks * steps]`.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_pack(
    const u32* __restrict__ p0,
    const u32* __restrict__ p1,
    const u32* __restrict__ p2,
    const u32* __restrict__ p3,
    const u32* __restrict__ p4,
    const u32* __restrict__ p5,
    const u32* __restrict__ p6,
    const u32* __restrict__ p7,
    const u32* __restrict__ p8,
    const u32* __restrict__ p9,
    const u32* __restrict__ p10,
    const u32* __restrict__ p11,
    const u32* __restrict__ p12,
    const u32* __restrict__ p13,
    const u32* __restrict__ p14,
    const u32* __restrict__ p15,
    u32* __restrict__ out,
    u32 picks,
    u32 steps) {
    u32 gid = blockIdx.x * RDM_THREADS + threadIdx.x;
    if (gid >= picks * steps) {
        return;
    }
    u32 p = gid / steps;
    u32 s = gid - p * steps;
    const u32* src = rm_sel16(
        s, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15);
    out[gid] = rm_f2u(static_cast<float>(src[p]));
}

// Fused confidence head over draft hidden states and embeddings.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_conf(
    const u8* __restrict__ draft,
    const u8* __restrict__ proj,
    const u8* __restrict__ bias,
    const u8* __restrict__ e0,
    const u8* __restrict__ e1,
    const u8* __restrict__ e2,
    const u8* __restrict__ e3,
    const u8* __restrict__ e4,
    const u8* __restrict__ e5,
    const u8* __restrict__ e6,
    const u8* __restrict__ e7,
    const u8* __restrict__ e8,
    const u8* __restrict__ e9,
    const u8* __restrict__ e10,
    const u8* __restrict__ e11,
    const u8* __restrict__ e12,
    const u8* __restrict__ e13,
    const u8* __restrict__ e14,
    const u8* __restrict__ e15,
    u8* __restrict__ out,
    u32 picks,
    u32 steps,
    u32 hidden,
    u32 rank,
    u32 flags) {
    u32 row = blockIdx.x;
    if (row >= picks * steps) {
        return;
    }
    RmFlags fl{flags};
    u32 tid = threadIdx.x;
    u32 p = row / steps;
    u32 s = row - p * steps;
    bool draft_bf16 = fl.on(0u);
    bool emb_bf16 = fl.on(1u);
    bool proj_bf16 = fl.on(2u);
    bool feat_bf16 = fl.on(7u);

    u64 d_off = u64(row) * u64(hidden);
    float acc = 0.0f;
    for (u32 c = tid * 4u; c < hidden; c += RDM_THREADS * 4u) {
        float4 dv = rm_rnd4(rm_ld4(draft, d_off + c, draft_bf16), feat_bf16 && !draft_bf16);
        float4 pv = rm_ld4(proj, u64(c), proj_bf16);
        acc = rm_dot4(acc, dv, pv);
    }
    if (rank > 0u) {
        const u8* emb = rm_sel16(
            s, e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15);
        u64 e_off = u64(p) * u64(rank);
        u64 p_base = u64(hidden);
        for (u32 c = tid * 4u; c < rank; c += RDM_THREADS * 4u) {
            float4 ev = rm_rnd4(rm_ld4(emb, e_off + c, emb_bf16), feat_bf16 && !emb_bf16);
            float4 pv = rm_ld4(proj, p_base + c, proj_bf16);
            acc = rm_dot4(acc, ev, pv);
        }
    }
    __shared__ float smem[RDM_WAVES];
    float tot = rm_block_sum(acc, smem);
    if (tid == 0u) {
        float d = (picks * steps > 1u) ? rm_rnd1(tot, fl.on(5u)) : tot;
        float b = rm_ld1(bias, 0ull, fl.on(3u));
        rm_st1(out, u64(row), fl.on(4u), prim::fast_sigmoid(d + b));
    }
}

// Fused Markov BF16 GEMV, base add, and chunked peaks.
extern "C" __global__ RDM_BOUNDS void rocm_dspark_step_peaks(
    const u8* __restrict__ emb,
    const u8* __restrict__ w2,
    const u8* __restrict__ base3,
    u32* __restrict__ out,
    u32 picks,
    u32 width,
    u32 rank,
    u32 n_steps,
    u32 step_idx,
    u32 parts,
    u32 p_tile,
    u32 flags) {
    u32 blk = blockIdx.x;
    u32 p_blk = blk / parts;
    u32 part = blk - p_blk * parts;
    u32 p0 = p_blk * p_tile;
    if (p0 >= picks) {
        return;
    }
    u32 p_cnt = (p0 + p_tile <= picks) ? p_tile : (picks - p0);
    extern __shared__ uint4 raw_smem[];
    u16* sm_x = reinterpret_cast<u16*>(raw_smem);
    RmFlags fl{flags};
    u32 total = p_cnt * rank;
    if (fl.on(0u)) {
        const uint4* src = reinterpret_cast<const uint4*>(
            reinterpret_cast<const u16*>(emb) + u64(p0) * u64(rank));
        for (u32 idx = threadIdx.x; idx < (total >> 3u); idx += RDM_THREADS) {
            raw_smem[idx] = src[idx];
        }
    } else {
        const float* src = reinterpret_cast<const float*>(emb) + u64(p0) * u64(rank);
        for (u32 idx = threadIdx.x; idx < total; idx += RDM_THREADS) {
            sm_x[idx] = prim::to_bf16(src[idx]);
        }
    }
    prim::lds_barrier();

    u32 from, to;
    rm_span(width, parts, part, 0u, from, to);
    RmStep a{
        emb,
        reinterpret_cast<const u16*>(w2),
        base3,
        out,
        p0,
        p_cnt,
        part,
        from,
        to,
        width,
        rank,
        n_steps,
        step_idx,
        parts,
        fl,
    };
    __shared__ float sv[RDM_WAVES];
    __shared__ u32 si[RDM_WAVES];
    if (p_cnt == 1u) {
        rm_step_wave<1u>(a, sm_x, sv, si);
        return;
    }
    for (u32 off = 0u; off < p_cnt; off += 4u) {
        RmStep sub = a;
        sub.p0 = p0 + off;
        sub.p_cnt = (off + 4u <= p_cnt) ? 4u : (p_cnt - off);
        rm_step_wave<4u>(sub, sm_x + u64(off) * u64(rank), sv, si);
    }
}

// RDNA BF16 WMMA fused step matmul and chunked peaks.
extern "C" __global__ RDM_TC_BOUNDS void rocm_dspark_step_tc(
    const u8* __restrict__ emb,
    const u8* __restrict__ w2,
    const u8* __restrict__ base3,
    u32* __restrict__ out,
    u32 picks,
    u32 width,
    u32 rank,
    u32 n_steps,
    u32 step_idx,
    u32 parts,
    u32 p_tile,
    u32 flags) {
#if (defined(__GFX11__) || defined(__GFX12__)) && TESSERA_LANES == 32
    u32 blk = blockIdx.x;
    u32 p_blk = blk / parts;
    u32 part = blk - p_blk * parts;
    u32 p0 = p_blk * p_tile;
    if (p0 >= picks) {
        return;
    }
    u32 p_cnt = (p0 + p_tile <= picks) ? p_tile : (picks - p0);
    u32 tiles = (width + 63u) >> 6u;
    u32 base_t = tiles / parts;
    u32 rem_t = tiles - base_t * parts;
    u32 t0 = part * base_t + ((part < rem_t) ? part : rem_t);
    u32 t1 = t0 + base_t + ((part < rem_t) ? 1u : 0u);
    u64 f64 = u64(t0) << 6ull;
    u64 t64 = u64(t1) << 6ull;
    u32 from = (f64 < u64(width)) ? u32(f64) : width;
    u32 to = (t64 < u64(width)) ? u32(t64) : width;
    extern __shared__ uint4 raw_smem[];
    RmStep a{
        emb,
        reinterpret_cast<const u16*>(w2),
        base3,
        out,
        p0,
        p_cnt,
        part,
        from,
        to,
        width,
        rank,
        n_steps,
        step_idx,
        parts,
        RmFlags{flags},
    };
    rm_step_tc(a, reinterpret_cast<short*>(raw_smem));
#else
    (void)emb;
    (void)w2;
    (void)base3;
    (void)out;
    (void)picks;
    (void)width;
    (void)rank;
    (void)n_steps;
    (void)step_idx;
    (void)parts;
    (void)p_tile;
    (void)flags;
#endif
}

#endif
