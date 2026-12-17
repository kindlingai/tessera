// Native CUDA multi-Householder Gated DeltaProduct kernels.

#include <tessera/1/core>

using namespace tessera;

#if defined(TESSERA_CUDA)

namespace {

TESSERA_FN u32 cdh_warp_min(u32 v) {
#pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
TESSERA_FN float cdh_sum(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 4);
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 8);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 16);
}
template <u32 N> struct alignas(4 * N) CdhVec { float v[N]; };
template <u32 CHUNK> struct alignas(16) CdhSmem {
    u32 first_sg[4], r[CHUNK], pos[CHUNK];
    float fade[CHUNK];
    u32 cnt, next;
};

TESSERA_FN float cdh_ld1(const float* p, u64 idx, bool bf) {
    return bf ? prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]) : p[idx];
}
TESSERA_FN float4 cdh_ld4(const float* p, u64 off, bool bf) {
    if (!bf) return *reinterpret_cast<const float4*>(p + off);
    uint2 r = *reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(p) + off);
    return make_float4(__uint_as_float(r.x << 16u), __uint_as_float(r.x & 0xFFFF0000u),
                       __uint_as_float(r.y << 16u), __uint_as_float(r.y & 0xFFFF0000u));
}
template <u32 N>
TESSERA_FN CdhVec<N> cdh_ldv(const float* p, u64 off, bool bf) {
    if (!bf) return *reinterpret_cast<const CdhVec<N>*>(p + off);
    CdhVec<N> out;
    if constexpr (N == 4u) {
        float4 f = cdh_ld4(p, off, true);
        out.v[0] = f.x; out.v[1] = f.y; out.v[2] = f.z; out.v[3] = f.w;
    } else {
        u32 r = *reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(p) + off);
        out.v[0] = __uint_as_float(r << 16u); out.v[1] = __uint_as_float(r & 0xFFFF0000u);
    }
    return out;
}
template <u32 N>
TESSERA_FN void cdh_stv(float* p, u64 off, CdhVec<N> val, bool bf) {
    if (!bf) { *reinterpret_cast<CdhVec<N>*>(p + off) = val; return; }
    if constexpr (N == 4u) {
        *reinterpret_cast<uint2*>(reinterpret_cast<u16*>(p) + off) =
            make_uint2(prim::to_bf16x2(val.v[0], val.v[1]), prim::to_bf16x2(val.v[2], val.v[3]));
    } else {
        *reinterpret_cast<u32*>(reinterpret_cast<u16*>(p) + off) =
            prim::to_bf16x2(val.v[0], val.v[1]);
    }
}
template <u32 I_PER, typename V> TESSERA_FN void cdh_zero(V st[I_PER]) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = V{};
}
template <u32 I_PER, typename V> TESSERA_FN void cdh_load(V st[I_PER], const float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) st[u] = *reinterpret_cast<const V*>(base + u64(u) * u64(width));
}
template <u32 I_PER, typename V> TESSERA_FN void cdh_store(const V st[I_PER], float* base, u32 width) {
#pragma unroll
    for (u32 u = 0u; u < I_PER; u++) *reinterpret_cast<V*>(base + u64(u) * u64(width)) = st[u];
}

// One Householder delta step over I_PER rows.
template <u32 I_PER, u32 N, bool HAS_BF16>
TESSERA_FN CdhVec<N> cdh_step(
    CdhVec<N> st[I_PER], const float* kr, const float* qr, u64 k_off, u64 q_off,
    bool bf_k, bool bf_q, CdhVec<N> vin, float fade, float beta, float scale,
    bool apply_fade, bool read_q) {
    CdhVec<N> a0 = {}, a1 = {}, chg, o0 = {}, o1 = {};
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        float4 k4 = cdh_ld4(kr, k_off + g, HAS_BF16 && bf_k);
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            if (apply_fade) {
                st[g].v[n] *= fade; st[g + 1u].v[n] *= fade;
                st[g + 2u].v[n] *= fade; st[g + 3u].v[n] *= fade;
            }
            a0.v[n] = fmaf(st[g].v[n], k4.x, fmaf(st[g + 1u].v[n], k4.y, a0.v[n]));
            a1.v[n] = fmaf(st[g + 2u].v[n], k4.z, fmaf(st[g + 3u].v[n], k4.w, a1.v[n]));
        }
    }
#pragma unroll
    for (u32 n = 0u; n < N; n++) chg.v[n] = (vin.v[n] - cdh_sum(a0.v[n] + a1.v[n])) * beta;
#pragma unroll
    for (u32 g = 0u; g < I_PER; g += 4u) {
        float4 k4 = cdh_ld4(kr, k_off + g, HAS_BF16 && bf_k);
        float4 q4 = read_q ? cdh_ld4(qr, q_off + g, HAS_BF16 && bf_q) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (u32 n = 0u; n < N; n++) {
            st[g].v[n] = fmaf(k4.x, chg.v[n], st[g].v[n]);
            st[g + 1u].v[n] = fmaf(k4.y, chg.v[n], st[g + 1u].v[n]);
            st[g + 2u].v[n] = fmaf(k4.z, chg.v[n], st[g + 2u].v[n]);
            st[g + 3u].v[n] = fmaf(k4.w, chg.v[n], st[g + 3u].v[n]);
            if (read_q) {
                o0.v[n] = fmaf(st[g].v[n], q4.x, fmaf(st[g + 1u].v[n], q4.y, o0.v[n]));
                o1.v[n] = fmaf(st[g + 2u].v[n], q4.z, fmaf(st[g + 3u].v[n], q4.w, o1.v[n]));
            }
        }
    }
    if (read_q) {
#pragma unroll
        for (u32 n = 0u; n < N; n++) o0.v[n] = cdh_sum(o0.v[n] + o1.v[n]) * scale;
    }
    return o0;
}

// Register-resident multi-Householder delta recurrence body.
template <u32 DK, u32 CHUNK, u32 VEC, bool SINGLE_PASS, bool ONE, bool HAS_BF16>
TESSERA_FN void cdh_run(
    const float* q, const float* k, const float* v, const float* decay, const float* rate,
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store) {
    constexpr u32 I_PER = DK / 8u, TILE_W = VEC * 16u;
    u32 commit = store & 1u, io = HAS_BF16 ? ((store >> 1u) & 63u) : 0u, hh = store >> 8u;
    bool bf_v = HAS_BF16 && ((io & 4u) != 0u), bf_o = HAS_BF16 && ((io & 32u) != 0u);
    __shared__ CdhSmem<CHUNK> sm;
    u32 j_tiles = (width + TILE_W - 1u) / TILE_W;
    u32 j_tile = blockIdx.x % j_tiles, sh = blockIdx.x / j_tiles;
    u32 s = sh / heads, h = sh % heads;
    if (s >= seqs || rows == 0u) return;
    u32 tid = threadIdx.x, sg = tid >> 5u, lane = tid & 31u, cursor = 0u;
    if constexpr (!SINGLE_PASS) {
        u32 hit = rows;
        for (u32 r = tid; r < rows; r += CDH_THREADS) { if (slots[r] == s) { hit = r; break; } }
        u32 wmin = cdh_warp_min(hit);
        if (lane == 0u) sm.first_sg[sg] = wmin;
        __syncthreads();
        cursor = min(min(sm.first_sg[0], sm.first_sg[1]), min(sm.first_sg[2], sm.first_sg[3]));
        if (cursor >= rows) return;
    }
    u32 kh = h / (heads / kv_heads), j_sub = lane & 3u, i_part = lane >> 2u;
    u32 i_base = i_part * I_PER, j_col = j_tile * TILE_W + sg * (VEC * 4u) + j_sub * VEC;
    bool active = (j_col < width);
    u64 tile_off = (u64(sh) * u64(DK) + u64(i_base)) * u64(width) + u64(j_col);
    using V = CdhVec<VEC>;
    V st[I_PER], last = {};
    bool loaded = false;
    u32 prev = 0xFFFFFFFFu;
    if constexpr (ONE) {
        if (slots[0] != s || !active) return;
        if (positions[0] == 0u) cdh_zero<I_PER>(st);
        else cdh_load<I_PER>(st, state + tile_off, width);
        float fade = expf(cdh_ld1(decay, u64(h), HAS_BF16 && ((io & 8u) != 0u)));
        u64 q_off = u64(kh) * u64(DK) + u64(i_base);
        for (u32 m = 0u; m < hh; m++) {
            u64 k_off = (u64(kh) * u64(hh) + u64(m)) * u64(DK) + u64(i_base);
            V vin = cdh_ldv<VEC>(v, (u64(h) * u64(hh) + u64(m)) * u64(width) + u64(j_col), bf_v);
            float beta = cdh_ld1(rate, u64(h) * u64(hh) + u64(m), HAS_BF16 && ((io & 16u) != 0u));
            last = cdh_step<I_PER, VEC, HAS_BF16>(
                st, k, q, k_off, q_off, (io & 2u) != 0u, (io & 1u) != 0u,
                vin, fade, beta, scale, m == 0u, m + 1u == hh);
        }
        if (i_part == 0u) cdh_stv<VEC>(out, u64(h) * u64(width) + u64(j_col), last, bf_o);
        if (commit) cdh_store<I_PER>(st, keep + tile_off, width);
        return;
    }
    while (cursor < rows) {
        if (tid == 0u) {
            u32 cnt = 0u, r = cursor;
            while (r < rows && cnt < CHUNK) {
                if (slots[r] == s) { sm.r[cnt] = r; sm.pos[cnt] = positions[r]; cnt++; }
                r++;
            }
            sm.cnt = cnt; sm.next = SINGLE_PASS ? rows : r;
        }
        __syncthreads();
        u32 cnt = sm.cnt; cursor = sm.next;
        if (cnt == 0u) break;
        if (tid < cnt) {
            u64 idx = u64(sm.r[tid]) * u64(heads) + u64(h);
            sm.fade[tid] = expf(cdh_ld1(decay, idx, HAS_BF16 && ((io & 8u) != 0u)));
        }
        if (!loaded) {
            loaded = true;
            if (active) {
                if (sm.pos[0] == 0u) cdh_zero<I_PER>(st);
                else cdh_load<I_PER>(st, state + tile_off, width);
            }
        }
        __syncthreads();
        if (active) {
            for (u32 c = 0u; c < cnt; c++) {
                u32 pos = sm.pos[c], rr = sm.r[c];
                if (pos == 0u && prev != 0xFFFFFFFFu && prev != 0u) cdh_zero<I_PER>(st);
                u64 oo = u64(rr * heads + h) * u64(width) + u64(j_col);
                if (pos != prev) {
                    u64 q_off = u64(rr * kv_heads + kh) * u64(DK) + u64(i_base);
                    u64 k_row = u64(rr * kv_heads + kh) * u64(hh);
                    u64 h_row = u64(rr * heads + h) * u64(hh);
                    for (u32 m = 0u; m < hh; m++) {
                        V vin = cdh_ldv<VEC>(v, (h_row + u64(m)) * u64(width) + u64(j_col), bf_v);
                        float beta = cdh_ld1(rate, h_row + u64(m), HAS_BF16 && ((io & 16u) != 0u));
                        last = cdh_step<I_PER, VEC, HAS_BF16>(
                            st, k, q, (k_row + u64(m)) * u64(DK) + u64(i_base), q_off,
                            (io & 2u) != 0u, (io & 1u) != 0u, vin, sm.fade[c], beta, scale,
                            m == 0u, m + 1u == hh);
                    }
                    prev = pos;
                }
                if (i_part == 0u) cdh_stv<VEC>(out, oo, last, bf_o);
            }
        }
        if constexpr (!SINGLE_PASS) { if (cursor < rows) __syncthreads(); }
    }
    if (commit && loaded && active) cdh_store<I_PER>(st, keep + tile_off, width);
}

}  // namespace

#define CDH_PARAMS                                                                              \
    const float* q, const float* k, const float* v, const float* decay, const float* rate,      \
    const u32* slots, const u32* positions, const float* state, float* out, float* keep,        \
    float scale, u32 seqs, u32 heads, u32 kv_heads, u32 width, u32 rows, u32 store

#define CDH_ENTRY(NAME, MG, DK, CH, VL, DEC, ONE, BF)                                           \
extern "C" __global__ __launch_bounds__(CDH_THREADS, MG) void NAME(CDH_PARAMS) {                \
    TESSERA_PDL(); cdh_run<DK, CH, VL, DEC, ONE, BF>(                                           \
        q, k, v, decay, rate, slots, positions, state, out, keep,                               \
        scale, seqs, heads, kv_heads, width, rows, store);                                      \
}

CDH_ENTRY(cuda_delta_hh_one128, CDH_DEC_GROUPS, 128u, 16u, 4u, true, true, false)
CDH_ENTRY(cuda_delta_hh_dec128, CDH_DEC_GROUPS, 128u, 16u, 4u, true, false, false)
CDH_ENTRY(cuda_delta_hh_wide128, CDH_DEC_GROUPS, 128u, 16u, 4u, false, false, false)
CDH_ENTRY(cuda_delta_hh_128, CDH_C128_GROUPS, 128u, 8u, 2u, false, false, false)
CDH_ENTRY(cuda_delta_hh_64, CDH_C64_GROUPS, 64u, 8u, 2u, false, false, false)
CDH_ENTRY(cuda_delta_hh_one128_bf16, CDH_DEC_GROUPS, 128u, 16u, 4u, true, true, true)
CDH_ENTRY(cuda_delta_hh_dec128_bf16, CDH_DEC_GROUPS, 128u, 16u, 4u, true, false, true)
CDH_ENTRY(cuda_delta_hh_wide128_bf16, CDH_DEC_GROUPS, 128u, 16u, 4u, false, false, true)
CDH_ENTRY(cuda_delta_hh_128_bf16, CDH_C128_GROUPS, 128u, 8u, 2u, false, false, true)
CDH_ENTRY(cuda_delta_hh_64_bf16, CDH_C64_GROUPS, 64u, 8u, 2u, false, false, true)

#endif  // defined(TESSERA_CUDA)
