// Lossless reverse-order streaming MXFP8 Lightning Indexer + Top-K kernels.
#include <tessera/1/core>
#include <tessera/1/mma>
#include "mla_common.cuh"

#if defined(TESSERA_CUDA)

#ifndef IDXTK_MIN_BLOCKS
#define IDXTK_MIN_BLOCKS 2
#endif

static __device__ __forceinline__ u32 idxtk_float_key(float v) {
    u32 b = __float_as_uint(v);
    u32 mag = b & 0x7fffffffu;
    bool valid = (mag <= 0x7f800000u) && (b != 0xff800000u);
    u32 ord = (mag == 0u) ? 0x80000000u : ((b & 0x80000000u) ? ~b : (b ^ 0x80000000u));
    return valid ? ord : 0u;
}

static __device__ __forceinline__ u32 idxtk_score_key(float v) {
#if defined(Y_BF16)
    v = __uint_as_float(u32(mma::f32_to_bf16(v)) << 16u);
#endif
    return idxtk_float_key(v);
}

static __device__ __forceinline__ u64 idxtk_pack(u32 ord, u32 idx) {
    return (u64(ord) << 32u) | u64(~idx);
}

// Bitonic sort 256 u64 keys in shared memory descending.
static __device__ __forceinline__ void idxtk_sort256_smem(u64* stg, u32 lane) {
    for (u32 span = 2u; span <= 256u; span <<= 1u) {
        for (u32 stride = span >> 1u; stride > 0u; stride >>= 1u) {
#pragma unroll
            for (u32 q = 0u; q < 4u; q++) {
                u32 p = (q << 5u) + lane;
                u32 lo = ((p & ~(stride - 1u)) << 1u) | (p & (stride - 1u));
                u32 hi = lo | stride;
                bool desc = (lo & span) == 0u;
                u64 a = stg[lo], b = stg[hi];
                if (desc ? (a < b) : (a > b)) { stg[lo] = b; stg[hi] = a; }
            }
            __syncwarp();
        }
    }
}

// Warp-parallel merge of sorted top-k and staged survivors.
static __device__ __forceinline__ void idxtk_flush_stage(
    u64* stg, u32& stg_cnt, u64* scratch, u32 row, u32& cur_buf, u32& filled, u64& thresh,
    u32 k, u32 lane) {
    if (stg_cnt == 0u) return;
    for (u32 i = stg_cnt + lane; i < 256u; i += 32u) stg[i] = 0ull;
    __syncwarp();
    idxtk_sort256_smem(stg, lane);

    u64* buf0 = scratch + u64(row) * (2ull * u64(k));
    u32 na = filled, nb = stg_cnt;
    u32 nt = min(na + nb, k);
    u64* dst = cur_buf ? buf0 : (buf0 + k);
    if (na == 0u) {
        for (u32 i = lane; i < nt; i += 32u) dst[i] = stg[i];
    } else {
        const u64* src = cur_buf ? (buf0 + k) : buf0;
        u32 d0 = (nt * lane) >> 5u;
        u32 d1 = (nt * (lane + 1u)) >> 5u;
        u32 lo = (d0 > na) ? (d0 - na) : 0u;
        u32 hi = min(d0, nb);
        while (lo < hi) {
            u32 mid = (lo + hi) >> 1u;
            u32 a_idx = d0 - mid;
            if (stg[mid] > src[a_idx - 1u]) lo = mid + 1u;
            else hi = mid;
        }
        u32 ib = lo, ia = d0 - ib;
        u64 va = (ia < na) ? src[ia] : 0ull;
        u64 vb = (ib < nb) ? stg[ib] : 0ull;
        for (u32 p = d0; p < d1; p++) {
            if (va >= vb) {
                dst[p] = va;
                ia++;
                va = (ia < na) ? src[ia] : 0ull;
            } else {
                dst[p] = vb;
                ib++;
                vb = (ib < nb) ? stg[ib] : 0ull;
            }
        }
    }
    __syncwarp();
    cur_buf ^= 1u;
    filled = nt;
    stg_cnt = 0u;
    thresh = (filled == k) ? dst[k - 1u] : 0ull;
}

static __device__ __forceinline__ void idxtk_push32(
    float acc[8], u32 j0, u32 my_to, u32 lane,
    u64* stg, u32& stg_cnt, u64* scratch, u32 row, u32& cur_buf, u32& filled, u64& thresh, u32 k) {
    u32 g = lane >> 2u, t = lane & 3u;
    bool hi1 = (g & 1u) != 0u;
    float p0 = (hi1 ? acc[4] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[4], 4u);
    float p1 = (hi1 ? acc[5] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[5], 4u);
    float p2 = (hi1 ? acc[6] : acc[2]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[2] : acc[6], 4u);
    float p3 = (hi1 ? acc[7] : acc[3]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[3] : acc[7], 4u);
    bool hi2 = (g & 2u) != 0u;
    float q0 = (hi2 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p0 : p2, 8u);
    float q1 = (hi2 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p1 : p3, 8u);
    q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 16u);
    q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 16u);

    u64 pk0 = 0ull, pk1 = 0ull;
    bool take0 = false, take1 = false;
    if (g < 4u) {
        u32 c = ((g & 1u) << 1u) | (g >> 1u);
        u32 k0 = j0 + (c << 3u) + (t << 1u);
        if (k0 < my_to) {
            u32 ord0 = idxtk_score_key(q0);
            if (ord0 != 0u) {
                pk0 = idxtk_pack(ord0, k0);
                take0 = (pk0 > thresh);
            }
        }
        if (k0 + 1u < my_to) {
            u32 ord1 = idxtk_score_key(q1);
            if (ord1 != 0u) {
                pk1 = idxtk_pack(ord1, k0 + 1u);
                take1 = (pk1 > thresh);
            }
        }
    }
    u32 m0 = __ballot_sync(0xFFFFFFFFu, take0);
    u32 m1 = __ballot_sync(0xFFFFFFFFu, take1);
    u32 n0 = __popc(m0), n1 = __popc(m1);
    if ((n0 | n1) == 0u) return;
    u32 lm = (1u << lane) - 1u;
    if (take0) stg[stg_cnt + __popc(m0 & lm)] = pk0;
    if (take1) stg[stg_cnt + n0 + __popc(m1 & lm)] = pk1;
    stg_cnt += n0 + n1;
    if (stg_cnt >= 224u) {
        idxtk_flush_stage(stg, stg_cnt, scratch, row, cur_buf, filled, thresh, k, lane);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

struct alignas(16) idx_topk_smem {
    u8 k[3][64][128];
    u64 stage[8][256];
    u32 grp_slot[8], grp_mask[8], grp_lim[8];
    u32 max_to, n_groups;
};

// Groups CTA rows by slot and computes per-slot key limits.
static __device__ __forceinline__ void idxtk_group_rows(
    u32 r0, u32 nr, u32 lim_all, const u32* slots, const u32* positions,
    u32* grp_slot, u32* grp_mask, u32* grp_lim, u32* row_to, u32& max_to, u32& n_groups) {
    u32 mto = 0u, ng = 0u;
    for (u32 i = 0u; i < nr; i++) {
        u32 r = r0 + i, s = slots[r];
        u32 to = (positions[r] < lim_all) ? (positions[r] + 1u) : lim_all;
        if (row_to != nullptr) row_to[i] = to;
        if (to > mto) mto = to;
        u32 gi = 0u;
        for (; gi < ng; gi++) {
            if (grp_slot[gi] == s) break;
        }
        if (gi == ng) {
            grp_slot[ng] = s;
            grp_mask[ng] = 1u << i;
            grp_lim[ng] = to;
            ng++;
        } else {
            grp_mask[gi] |= 1u << i;
            if (to > grp_lim[gi]) grp_lim[gi] = to;
        }
    }
    max_to = mto;
    n_groups = ng;
}

static __device__ __forceinline__ void idxtk_stage64(
    const u8* kp, u8 dst[64][128], u32 slot, u32 ctx, u32 j0, u32 lim,
    const u32* pt, u32 sh, u32 tid) {
    u32 kr0 = tid >> 3u, c = tid & 7u;
    bool fast_pg = ((j0 & 63u) == 0u) && sh >= 4u && sh < 32u;
    u32 pg4 = 0u, lane = tid & 31u;
    if (fast_pg && lane < 4u) {
        u32 jk = j0 + (lane << 4u);
        if (jk < lim) pg4 = __ldg(pt + u64(slot) * ctx + (jk >> sh)) & 0x3FFFFFFFu;
    }
    u32 row_mask = fast_pg ? ((1u << sh) - 1u) : 0u;
#pragma unroll
    for (u32 q = 0u; q < 2u; q++) {
        u32 kr = kr0 + (q << 5u), j = j0 + kr, bytes = (j < lim) ? 16u : 0u;
        u32 pg = fast_pg ? __shfl_sync(0xFFFFFFFFu, pg4, kr >> 4u) : 0u;
        u64 row_idx = 0ull;
        if (j < lim) {
            row_idx = fast_pg ? ((u64(pg) << sh) | u64(j & row_mask))
                              : kv_row_at(pt, slot, j, ctx, sh);
        }
        const u8* src = (j < lim) ? (kp + row_idx * 128ull + (u64(c) << 4u)) : kp;
        attn_cp_async16(&dst[kr][(c ^ (kr & 7u)) << 4u], src, bytes);
    }
    attn_cp_commit();
}

static __device__ __forceinline__ void idxtk_prime_chunks(
    const u8* kp, u8 ring[3][64][128], u32 slot, u32 ctx, u32 lim, u32 n_chunks,
    const u32* pt, u32 sh, u32 tid) {
    u32 c0 = n_chunks - 1u;
    idxtk_stage64(kp, ring[0], slot, ctx, c0 << 6u, lim, pt, sh, tid);
    if (n_chunks > 1u) {
        idxtk_stage64(kp, ring[1], slot, ctx, (c0 - 1u) << 6u, lim, pt, sh, tid);
    }
}

static __device__ __forceinline__ void idxtk_wait_and_prefetch(
    const u8* kp, u8 ring[3][64][128], u32 slot, u32 ctx, u32 lim, u32 n_chunks,
    u32 step, u32 st, const u32* pt, u32 sh, u32 tid) {
    if (step + 1u < n_chunks) attn_cp_wait1();
    else attn_cp_wait0();
    prim::block_sync();
    if (step + 2u < n_chunks) {
        u32 wr = (st == 0u) ? 2u : (st - 1u);
        u32 ci = n_chunks - 1u - step;
        idxtk_stage64(kp, ring[wr], slot, ctx, (ci - 2u) << 6u, lim, pt, sh, tid);
    }
}

static __device__ __forceinline__ void idxtk_score32_mx8(
    const u8 tile[32][128], const u32 qa[2][4][4], const u32 q_sa[2], const float w_reg[2][2],
    u32 lane, float acc[8]) {
    u32 krow0 = ((lane >> 4u) << 3u) + (lane & 7u), krow1 = 16u + krow0;
    u32 l_ch = (lane >> 3u) & 1u, l_row7 = lane & 7u;
    u32 kb[4];
    attn_ldm_x4(kb, &tile[krow0][(l_ch ^ l_row7) << 4u]);
    idx_mx8_half16<true>(tile, qa, q_sa, w_reg, krow0, krow1, l_ch, l_row7, kb, acc + 0u);
    idx_mx8_half16<false>(tile, qa, q_sa, w_reg, krow1, 0u, l_ch, l_row7, kb, acc + 4u);
}

extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDXTK_MIN_BLOCKS) void tessera_indexer_topk_mx8(
    const mma::x_t* q, const u8* k_ptr, const mma::o_t* weights, const u32* slots,
    const u32* positions, u32* out, u64* scratch, u32 rows, u32 out_keys, u32 live_keys,
    u32 context, u32 k, u32 whole, const u32* page_table, u32 page_shift) {
    u32 r0 = blockIdx.x << 3u;
    if (r0 >= rows) return;
    __shared__ idx_topk_smem sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 row = r0 + warp;
    u32 nr = min(rows - r0, 8u);
    u32 lim_all = min(out_keys, live_keys);
    TESSERA_PDL_WAIT();

    if (tid == 0u) {
        idxtk_group_rows(
            r0, nr, lim_all, slots, positions, sm.grp_slot, sm.grp_mask, sm.grp_lim,
            nullptr, sm.max_to, sm.n_groups);
    }
    prim::block_sync();

    u32 my_to = (row < rows) ? ((positions[row] < lim_all) ? (positions[row] + 1u) : lim_all) : 0u;
    u32 qa[2][4][4], q_sa[2];
    float w_reg[2][2];
    if (row < rows && my_to > 0u) {
        const mma::o_t* wb = weights + u64(row) * 32ull;
        const mma::x_t* qb = q + u64(row) * 4096ull;
#pragma unroll
        for (u32 hi = 0u; hi < 2u; hi++) {
            u32 h0 = hi * 16u, sa_pack = 0u;
            w_reg[hi][0] = mma::load_o(wb, h0 + g);
            w_reg[hi][1] = mma::load_o(wb, h0 + g + 8u);
            const mma::x_t* q0 = qb + u64(h0 + g) * 128ull;
            const mma::x_t* q8 = qb + u64(h0 + g + 8u) * 128ull;
#pragma unroll
            for (u32 ds = 0u; ds < 4u; ds++) {
                u32 k0 = (ds << 5u) + (t << 2u);
                float inv0, inv1;
                float4 a0 = mma::load_x4(q0 + k0);
                float4 b0 = mma::load_x4(q0 + k0 + 16u);
                float4 a1 = mma::load_x4(q8 + k0);
                float4 b1 = mma::load_x4(q8 + k0 + 16u);
                u32 sc0 = mla_max4_scale(a0, b0, inv0), sc1 = mla_max4_scale(a1, b1, inv1);
                sa_pack |= (((lane & 1u) ? sc1 : sc0) & 0xFFu) << (ds << 3u);
                qa[hi][ds][0] = mla_pack4_fp8(a0, inv0); qa[hi][ds][1] = mla_pack4_fp8(a1, inv1);
                qa[hi][ds][2] = mla_pack4_fp8(b0, inv0); qa[hi][ds][3] = mla_pack4_fp8(b1, inv1);
            }
            q_sa[hi] = sa_pack;
        }
    }

    u32 cur_buf = 0u, filled = 0u, stg_cnt = 0u;
    u64 thresh = 0ull;

    u32 passes = sm.n_groups;
    for (u32 pass = 0u; pass < passes; pass++) {
        u32 cur_slot = sm.grp_slot[pass];
        bool active = ((sm.grp_mask[pass] >> warp) & 1u) != 0u;
        u32 lim = sm.grp_lim[pass];
        u32 n_chunks = (lim + 63u) >> 6u;
        if (n_chunks > 0u) {
            idxtk_prime_chunks(k_ptr, sm.k, cur_slot, context, lim, n_chunks, page_table, page_shift, tid);
            u32 st = 0u;
            for (u32 step = 0u; step < n_chunks; step++) {
                u32 j0 = (n_chunks - 1u - step) << 6u;
                idxtk_wait_and_prefetch(
                    k_ptr, sm.k, cur_slot, context, lim, n_chunks, step, st, page_table, page_shift, tid);
                if (active) {
                    for (int half = 1; half >= 0; half--) {
                        u32 hj = j0 + (u32(half) << 5u);
                        if (hj < my_to) {
                            float acc[8];
                            idxtk_score32_mx8(
                                sm.k[st] + (u32(half) << 5u), qa, q_sa, w_reg, lane, acc);
                            idxtk_push32(
                                acc, hj, my_to, lane, sm.stage[warp], stg_cnt, scratch, row, cur_buf, filled, thresh, k);
                        }
                    }
                }
                st = (st == 2u) ? 0u : (st + 1u);
            }
        }
        if (pass + 1u < passes) prim::block_sync();
    }

    if (row < rows) {
        if (stg_cnt > 0u) {
            idxtk_flush_stage(sm.stage[warp], stg_cnt, scratch, row, cur_buf, filled, thresh, k, lane);
        }
        u64* buf0 = scratch + u64(row) * (2ull * u64(k));
        const u64* top = cur_buf ? (buf0 + k) : buf0;
        u32* out_row = out + u64(row) * k;
        TESSERA_PDL_GO();
        for (u32 i = lane; i < k; i += 32u) {
            out_row[i] = (i < filled) ? (~u32(top[i])) : whole;
        }
    }
}

struct alignas(16) idx_topk_qt4_smem {
    union {
        u8 k[3][64][128];
        u64 sort[2048];
        u64 compact[4096];
    } u;
    u32 hist[2048];
    u32 grp_slot[32], grp_mask[32], grp_lim[32], row_to[32], row_filled[32], row_buf[32];
    u64 row_thr[32];
    u32 wsum[8], scan[4], max_to, n_groups;
    u64 thr_tmp;
};
static_assert(sizeof(idx_topk_qt4_smem) == 42048u, "idx_topk_qt4_smem size mismatch");

// Warp-register bitonic sort of 32 u64 keys.
static __device__ __forceinline__ u64 idxtk_bitonic32(u64 v, u32 lane, bool asc_top) {
#pragma unroll
    for (u32 s = 2u; s <= 32u; s <<= 1u) {
        bool asc = (s == 32u) ? asc_top : ((lane & s) != 0u);
#pragma unroll
        for (u32 d = s >> 1u; d > 0u; d >>= 1u) {
            u64 o = __shfl_xor_sync(0xFFFFFFFFu, v, d);
            bool take_max = (((lane & d) != 0u) == asc);
            v = take_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
        }
    }
    return v;
}

// Finds exact k-th largest u64 via 11-bit SMEM radix.
static __device__ __forceinline__ u64 idxtk_qt4_thr_cta(
    const u64* s_arr, u32 total, u32 k, u32* hist, u32* wsum, u32* scan, u64* thr_tmp,
    u32 tid, u32 warp, u32 lane) {
    u64 pref = 0ull, pmask = 0ull;
    u32 cur_sh = 64u, rem = k, cand_cnt = total;
    while (cand_cnt > 32u && cur_sh > 0u) {
#pragma unroll
        for (u32 b = tid; b < 2048u; b += 256u) hist[b] = 0u;
        prim::block_sync();
        u32 sh = (cur_sh >= 11u) ? (cur_sh - 11u) : 0u;
        u32 bmask = (cur_sh >= 11u) ? 0x7FFu : ((1u << cur_sh) - 1u);
        for (u32 i0 = 0u; i0 < total; i0 += 256u) {
            u32 i = i0 + tid;
            bool ok = false;
            u32 bin = 0u;
            if (i < total) {
                u64 v = s_arr[i];
                if ((v & pmask) == pref) {
                    ok = true;
                    bin = u32((v >> sh) & u64(bmask));
                }
            }
            u32 am = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok) {
                u32 peer = __match_any_sync(am, bin);
                if (lane == (__ffs(peer) - 1u)) atomicAdd(&hist[bin], __popc(peer));
            }
        }
        prim::block_sync();
        u32 c[8], my_sum = 0u;
#pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            c[j] = hist[2047u - (tid * 8u + j)];
            my_sum += c[j];
        }
        u32 w_inc = my_sum;
#pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            u32 prev = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += prev;
        }
        if (lane == 31u) wsum[warp] = w_inc;
        prim::block_sync();
        u32 w_base = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            if (w < warp) w_base += wsum[w];
        }
        u32 inc = w_base + w_inc, exc = inc - my_sum;
        if (exc < rem && inc >= rem) {
            u32 acc = exc;
#pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                if (acc < rem && acc + c[j] >= rem) {
                    scan[0] = 2047u - (tid * 8u + j);
                    scan[1] = acc;
                    scan[2] = c[j];
                }
                acc += c[j];
            }
        }
        prim::block_sync();
        u32 tb = scan[0], gt_add = scan[1], cnt_tb = scan[2];
        rem -= gt_add;
        cand_cnt = cnt_tb;
        pref = (pref & pmask) | (u64(tb) << sh);
        cur_sh = sh;
        pmask = (cur_sh >= 64u) ? 0ull : (~0ull << cur_sh);
    }
    if (cur_sh == 0u) return pref;
    prim::block_sync();
    if (tid == 0u) scan[0] = 0u;
    prim::block_sync();
    u64* cands = reinterpret_cast<u64*>(hist);
    for (u32 i = tid; i < total; i += 256u) {
        u64 v = s_arr[i];
        if ((v & pmask) == pref) {
            u32 pos = atomicAdd(&scan[0], 1u);
            cands[pos] = v;
        }
    }
    prim::block_sync();
    if (warp == 0u) {
        u32 cnt = scan[0];
        u64 val = (lane < cnt) ? cands[lane] : 0ull;
        val = idxtk_bitonic32(val, lane, false);
        if (lane == rem - 1u) *thr_tmp = val;
    }
    prim::block_sync();
    return *thr_tmp;
}

// Compacts state and buf in SMEM to exact top-k.
static __device__ __forceinline__ u64 idxtk_qt4_compact_cta(
    u64* state, u64* buf, u32 k, u32 n_buf, u64* s_arr, u32* hist, u32* wsum, u32* scan,
    u64* thr_tmp, u32 tid, u32 warp, u32 lane) {
    for (u32 i = tid; i < k; i += 256u) s_arr[i] = state[i];
    for (u32 i = tid; i < n_buf; i += 256u) s_arr[k + i] = buf[i];
    prim::block_sync();
    u32 total = k + n_buf;
    u64 thr = idxtk_qt4_thr_cta(s_arr, total, k, hist, wsum, scan, thr_tmp, tid, warp, lane);
    prim::block_sync();
    if (tid == 0u) scan[0] = 0u;
    prim::block_sync();
    u32 lm = (1u << lane) - 1u;
    for (u32 i0 = 0u; i0 < total; i0 += 256u) {
        u32 i = i0 + tid;
        u64 v = (i < total) ? s_arr[i] : 0ull;
        bool keep = (i < total) && (v >= thr);
        u32 m = __ballot_sync(0xFFFFFFFFu, keep);
        if (m != 0u) {
            u32 base = 0u;
            if (lane == 0u) base = atomicAdd(&scan[0], __popc(m));
            base = __shfl_sync(0xFFFFFFFFu, base, 0u);
            if (keep) state[base + __popc(m & lm)] = v;
        }
    }
    prim::block_sync();
    return thr;
}

static __device__ __forceinline__ void idxtk_qt4_score32(
    const u8 tile[32][128], const u32 q_reg[4][4], u32 q_sa, float w0, float w1, u32 lane,
    float acc_lo[8], float acc_hi[8]) {
    u32 l_row7 = lane & 7u, l_ch = (lane >> 3u) & 1u;
    u32 krow0 = ((lane >> 4u) << 3u) + l_row7, kb[4];
    attn_ldm_x4(kb, &tile[krow0][(l_ch ^ l_row7) << 4u]);
#pragma unroll
    for (u32 half = 0u; half < 2u; half++) {
        float s0[4] = {}, s1[4] = {};
        u32 kr = krow0 + (half << 4u);
#pragma unroll
        for (u32 ds = 0u; ds < 4u; ds++) {
            u32 sa = q_sa >> (ds << 3u);
            mma::mma_mx8(s0, q_reg[ds], kb, sa, 0x7F7F7F7Fu);
            mma::mma_mx8(s1, q_reg[ds], kb + 2u, sa, 0x7F7F7F7Fu);
            if (ds < 3u) attn_ldm_x4(kb, &tile[kr][((((ds + 1u) << 1u) | l_ch) ^ l_row7) << 4u]);
            else if (half == 0u) attn_ldm_x4(kb, &tile[krow0 + 16u][(l_ch ^ l_row7) << 4u]);
        }
        u32 off = half << 2u;
        acc_lo[off + 0u] = fmaxf(s0[0], 0.f) * w0;
        acc_lo[off + 1u] = fmaxf(s0[1], 0.f) * w0;
        acc_lo[off + 2u] = fmaxf(s1[0], 0.f) * w0;
        acc_lo[off + 3u] = fmaxf(s1[1], 0.f) * w0;
        acc_hi[off + 0u] = fmaxf(s0[2], 0.f) * w1;
        acc_hi[off + 1u] = fmaxf(s0[3], 0.f) * w1;
        acc_hi[off + 2u] = fmaxf(s1[2], 0.f) * w1;
        acc_hi[off + 3u] = fmaxf(s1[3], 0.f) * w1;
    }
}

static __device__ __forceinline__ void idxtk_qt4_red(
    const float acc[8], u32 g, float& q0, float& q1) {
    bool hi1 = (g & 1u) != 0u;
    float p0 = (hi1 ? acc[4] : acc[0]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[0] : acc[4], 4u);
    float p1 = (hi1 ? acc[5] : acc[1]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[1] : acc[5], 4u);
    float p2 = (hi1 ? acc[6] : acc[2]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[2] : acc[6], 4u);
    float p3 = (hi1 ? acc[7] : acc[3]) + __shfl_xor_sync(0xFFFFFFFFu, hi1 ? acc[3] : acc[7], 4u);
    bool hi2 = (g & 2u) != 0u;
    q0 = (hi2 ? p2 : p0) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p0 : p2, 8u);
    q1 = (hi2 ? p3 : p1) + __shfl_xor_sync(0xFFFFFFFFu, hi2 ? p1 : p3, 8u);
}

// Batched CTA-cooperative compaction for all ready rows in the CTA.
static __device__ __forceinline__ void idxtk_qt4_compact_batch(
    idx_topk_qt4_smem& sm, u64* scratch, u32 r0, u32 nr, u32 rows, u32 k, u32 pad, bool drain_all,
    u32 r_lo, u32 r_hi, u32 ri_lo, u32 ri_hi, u32 filled_lo, u32 filled_hi,
    u32& buf_lo, u32& buf_hi, u64& thresh_lo, u64& thresh_hi, u32 tid, u32 warp, u32 lane) {
    if ((lane & 15u) == 0u) {
        sm.row_buf[(warp << 2u) + ri_lo] = (r_lo < rows && filled_lo == k) ? buf_lo : 0u;
        sm.row_buf[(warp << 2u) + ri_hi] = (r_hi < rows && filled_hi == k) ? buf_hi : 0u;
    }
    if (!drain_all) attn_cp_wait0();
    prim::block_sync();
    u32 min_nb = drain_all ? 1u : (k >> 1u);
    for (u32 ri = 0u; ri < nr; ri++) {
        u32 nb = sm.row_buf[ri];
        if (drain_all ? (nb > 0u) : (nb >= min_nb || nb > k - pad)) {
            u64* base = scratch + u64(r0 + ri) * (2ull * u64(k));
            u64 t = idxtk_qt4_compact_cta(
                base, base + k, k, nb, sm.u.compact, sm.hist, sm.wsum, sm.scan, &sm.thr_tmp,
                tid, warp, lane);
            if (tid == 0u) {
                sm.row_thr[ri] = t;
                sm.row_buf[ri] = 0u;
            }
        }
    }
    prim::block_sync();
    u32 idx_lo = (warp << 2u) + ri_lo;
    u32 idx_hi = (warp << 2u) + ri_hi;
    if (filled_lo == k && buf_lo > 0u && sm.row_buf[idx_lo] == 0u) {
        thresh_lo = sm.row_thr[idx_lo];
        buf_lo = 0u;
    }
    if (filled_hi == k && buf_hi > 0u && sm.row_buf[idx_hi] == 0u) {
        thresh_hi = sm.row_thr[idx_hi];
        buf_hi = 0u;
    }
}

// Half-warp lockstep push of 32 scores for two rows.
static __device__ __forceinline__ void idxtk_qt4_push32(
    float s0, float s1, u32 k0, u32 my_to, bool act, u32 row, u32& filled, u32& buf_cnt,
    u64& thresh, u64& min_init, u64* scratch, u32 k, u32 lane) {
    u64 pk0 = 0ull, pk1 = 0ull;
    bool take0 = false, take1 = false;
    if (act) {
        if (k0 < my_to) {
            u32 ord0 = idxtk_score_key(s0);
            if (ord0 != 0u) {
                pk0 = idxtk_pack(ord0, k0);
                take0 = (pk0 > thresh);
            }
        }
        if (k0 + 1u < my_to) {
            u32 ord1 = idxtk_score_key(s1);
            if (ord1 != 0u) {
                pk1 = idxtk_pack(ord1, k0 + 1u);
                take1 = (pk1 > thresh);
            }
        }
    }
    u32 m0_all = __ballot_sync(0xFFFFFFFFu, take0);
    u32 m1_all = __ballot_sync(0xFFFFFFFFu, take1);
    if ((m0_all | m1_all) == 0u) return;

    u32 sub = lane >> 4u, hlane = lane & 15u, hlm = (1u << hlane) - 1u;
    u32 m0 = (m0_all >> (sub << 4u)) & 0xFFFFu;
    u32 m1 = (m1_all >> (sub << 4u)) & 0xFFFFu;
    u32 n0 = __popc(m0), n = n0 + __popc(m1);
    u64 lmin = ~0ull;
    bool filling = (n > 0u) && (filled < k);
    u32 room = filling ? (k - filled) : 0u;

    if (n > 0u) {
        u64* base = scratch + u64(row) * (2ull * u64(k));
        u64* state = base;
        u64* buf = base + k;
        u32 off0 = __popc(m0 & hlm);
        u32 off1 = n0 + __popc(m1 & hlm);
        if (filling) {
            if (take0) {
                if (off0 < room) {
                    state[filled + off0] = pk0;
                    if (pk0 < lmin) lmin = pk0;
                } else {
                    buf[buf_cnt + (off0 - room)] = pk0;
                }
            }
            if (take1) {
                if (off1 < room) {
                    state[filled + off1] = pk1;
                    if (pk1 < lmin) lmin = pk1;
                } else {
                    buf[buf_cnt + (off1 - room)] = pk1;
                }
            }
        } else {
            if (take0) buf[buf_cnt + off0] = pk0;
            if (take1) buf[buf_cnt + off1] = pk1;
            buf_cnt += n;
        }
    }

    if (__ballot_sync(0xFFFFFFFFu, filling) != 0u) {
#pragma unroll
        for (u32 off = 8u; off > 0u; off >>= 1u) {
            u64 o = __shfl_xor_sync(0xFFFFFFFFu, lmin, off, 16);
            if (o < lmin) lmin = o;
        }
        if (filling) {
            if (lmin < min_init) min_init = lmin;
            if (n < room) {
                filled += n;
            } else {
                buf_cnt += (n - room);
                filled = k;
                thresh = min_init;
            }
        }
    }
}

// Cooperatively bitonic-sorts one row in SMEM and emits indices.
static __device__ __forceinline__ void idxtk_qt4_emit(
    const u64* state, u64* sbuf, u32* out_row, u32 filled, u32 k, u32 whole,
    u32 tid, u32 warp, u32 lane, bool last_row) {
    if (filled > 1u) {
        u32 pow2 = 1u << (32u - __clz(filled - 1u));
        for (u32 i = tid; i < pow2; i += 256u) {
            sbuf[i] = (i < filled) ? state[i] : 0ull;
        }
        prim::block_sync();
        if (pow2 >= 32u) {
            u32 n_blks = pow2 >> 5u;
            for (u32 blk = warp; blk < n_blks; blk += 8u) {
                u64 v = sbuf[(blk << 5u) + lane];
                v = idxtk_bitonic32(v, lane, (blk & 1u) != 0u);
                sbuf[(blk << 5u) + lane] = v;
            }
            prim::block_sync();
            u32 half_n = pow2 >> 1u;
            for (u32 span = 64u; span <= pow2; span <<= 1u) {
                for (u32 stride = span >> 1u; stride >= 32u; stride >>= 1u) {
                    for (u32 p = tid; p < half_n; p += 256u) {
                        u32 lo = ((p & ~(stride - 1u)) << 1u) | (p & (stride - 1u));
                        u32 hi = lo | stride;
                        bool desc = (lo & span) == 0u;
                        u64 a = sbuf[lo], b = sbuf[hi];
                        if (desc ? (a < b) : (a > b)) { sbuf[lo] = b; sbuf[hi] = a; }
                    }
                    prim::block_sync();
                }
                for (u32 blk = warp; blk < n_blks; blk += 8u) {
                    u32 idx = (blk << 5u) + lane;
                    bool asc = (idx & span) != 0u;
                    u64 v = sbuf[idx];
#pragma unroll
                    for (u32 d = 16u; d > 0u; d >>= 1u) {
                        u64 o = __shfl_xor_sync(0xFFFFFFFFu, v, d);
                        bool take_max = (((lane & d) != 0u) == asc);
                        v = take_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
                    }
                    sbuf[idx] = v;
                }
                prim::block_sync();
            }
        } else {
            u32 half_n = pow2 >> 1u;
            for (u32 span = 2u; span <= pow2; span <<= 1u) {
                for (u32 stride = span >> 1u; stride > 0u; stride >>= 1u) {
                    if (tid < half_n) {
                        u32 lo = ((tid & ~(stride - 1u)) << 1u) | (tid & (stride - 1u));
                        u32 hi = lo | stride;
                        bool desc = (lo & span) == 0u;
                        u64 a = sbuf[lo], b = sbuf[hi];
                        if (desc ? (a < b) : (a > b)) { sbuf[lo] = b; sbuf[hi] = a; }
                    }
                    prim::block_sync();
                }
            }
        }
    }
    if (last_row) TESSERA_PDL_GO();
    if (filled <= 1u) {
        u32 v0 = (filled == 1u && tid == 0u) ? (~u32(state[0])) : whole;
        for (u32 i = tid; i < k; i += 256u) {
            out_row[i] = (i == 0u) ? v0 : whole;
        }
    } else {
        for (u32 i = tid; i < k; i += 256u) {
            out_row[i] = (i < filled) ? (~u32(sbuf[i])) : whole;
        }
    }
    if (!last_row) prim::block_sync();
}

extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDXTK_MIN_BLOCKS) void tessera_indexer_topk_qt4_mx8(
    const mma::x_t* q, const u8* k_ptr, const mma::o_t* weights, const u32* slots,
    const u32* positions, u32* out, u64* scratch, u32 rows, u32 out_keys, u32 live_keys,
    u32 context, u32 k, u32 whole, const u32* page_table, u32 page_shift) {
    u32 r0 = blockIdx.x << 5u;
    if (r0 >= rows) return;
    __shared__ idx_topk_qt4_smem sm;
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, g = lane >> 2u, t = lane & 3u;
    u32 sub = g >> 2u, hd = g & 3u, ri_lo = sub, ri_hi = 2u + sub;
    u32 row_base = r0 + (warp << 2u), r_lo = row_base + ri_lo, r_hi = row_base + ri_hi;
    u32 nr = min(rows - r0, 32u);
    u32 lim_all = min(out_keys, live_keys);
    TESSERA_PDL_WAIT();

    if (tid == 0u) {
        idxtk_group_rows(
            r0, nr, lim_all, slots, positions, sm.grp_slot, sm.grp_mask, sm.grp_lim,
            sm.row_to, sm.max_to, sm.n_groups);
        for (u32 i = nr; i < 32u; i++) sm.row_to[i] = 0u;
    }
    prim::block_sync();

    u32 my_to_lo = (r_lo < rows) ? sm.row_to[(warp << 2u) + ri_lo] : 0u;
    u32 my_to_hi = (r_hi < rows) ? sm.row_to[(warp << 2u) + ri_hi] : 0u;
    float w0 = (r_lo < rows) ? mma::load_o(weights, u64(r_lo) * 4ull + hd) : 0.0f;
    float w1 = (r_hi < rows) ? mma::load_o(weights, u64(r_hi) * 4ull + hd) : 0.0f;
    u32 q_reg[4][4], q_sa = 0u;
    const mma::x_t* q0 = (r_lo < rows) ? (q + (u64(r_lo) * 4ull + hd) * 128ull) : nullptr;
    const mma::x_t* q8 = (r_hi < rows) ? (q + (u64(r_hi) * 4ull + hd) * 128ull) : nullptr;
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
        u32 k0 = (ds << 5u) + (t << 2u);
        float inv0, inv1;
        float4 a0 = (q0 != nullptr) ? mma::load_x4(q0 + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b0 = (q0 != nullptr) ? mma::load_x4(q0 + k0 + 16u) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 a1 = (q8 != nullptr) ? mma::load_x4(q8 + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b1 = (q8 != nullptr) ? mma::load_x4(q8 + k0 + 16u) : make_float4(0.f, 0.f, 0.f, 0.f);
        u32 sc0 = mla_max4_scale(a0, b0, inv0), sc1 = mla_max4_scale(a1, b1, inv1);
        q_sa |= (((lane & 1u) ? sc1 : sc0) & 0xFFu) << (ds << 3u);
        q_reg[ds][0] = mla_pack4_fp8(a0, inv0); q_reg[ds][1] = mla_pack4_fp8(a1, inv1);
        q_reg[ds][2] = mla_pack4_fp8(b0, inv0); q_reg[ds][3] = mla_pack4_fp8(b1, inv1);
    }

    u32 filled_lo = 0u, buf_lo = 0u, filled_hi = 0u, buf_hi = 0u;
    u64 thresh_lo = 0ull, min_lo = ~0ull, thresh_hi = 0ull, min_hi = ~0ull;
    u32 g_loc = g & 3u, c_off = ((((g_loc & 1u) << 1u) | (g_loc >> 1u)) << 3u) + (t << 1u);

    u32 passes = sm.n_groups;
    for (u32 pass = 0u; pass < passes; pass++) {
        u32 cur_slot = sm.grp_slot[pass];
        u32 w_mask = (sm.grp_mask[pass] >> (warp << 2u)) & 0xFu;
        bool act_lo = ((w_mask >> ri_lo) & 1u) != 0u;
        bool act_hi = ((w_mask >> ri_hi) & 1u) != 0u;
        u32 w_max_to = 0u;
#pragma unroll
        for (u32 ri = 0u; ri < 4u; ri++) {
            if ((w_mask >> ri) & 1u) w_max_to = max(w_max_to, sm.row_to[(warp << 2u) + ri]);
        }
        u32 lim = sm.grp_lim[pass];
        u32 n_chunks = (lim + 63u) >> 6u;
        if (n_chunks > 0u) {
            idxtk_prime_chunks(k_ptr, sm.u.k, cur_slot, context, lim, n_chunks, page_table, page_shift, tid);
            u32 st = 0u, pad = (k >= 64u) ? 64u : 32u;
            for (u32 step = 0u; step < n_chunks; step++) {
                u32 ci = n_chunks - 1u - step, j0 = ci << 6u;
                idxtk_wait_and_prefetch(
                    k_ptr, sm.u.k, cur_slot, context, lim, n_chunks, step, st, page_table, page_shift, tid);
                for (int half = 1; half >= 0; half--) {
                    u32 hj = j0 + (u32(half) << 5u);
                    if (w_mask != 0u && hj < w_max_to) {
                        float acc_lo[8], acc_hi[8], s0_lo, s1_lo, s0_hi, s1_hi;
                        idxtk_qt4_score32(
                            sm.u.k[st] + (u32(half) << 5u), q_reg, q_sa, w0, w1, lane, acc_lo, acc_hi);
                        idxtk_qt4_red(acc_lo, g, s0_lo, s1_lo);
                        idxtk_qt4_red(acc_hi, g, s0_hi, s1_hi);
                        idxtk_qt4_push32(
                            s0_lo, s1_lo, hj + c_off, my_to_lo, act_lo, r_lo,
                            filled_lo, buf_lo, thresh_lo, min_lo, scratch, k, lane);
                        idxtk_qt4_push32(
                            s0_hi, s1_hi, hj + c_off, my_to_hi, act_hi, r_hi,
                            filled_hi, buf_hi, thresh_hi, min_hi, scratch, k, lane);
                    }
                    if (half == 0 || k < 64u) {
                        bool need = ((filled_lo == k) && (buf_lo > k - pad))
                                 || ((filled_hi == k) && (buf_hi > k - pad));
                        if (__syncthreads_or(need)) {
                            idxtk_qt4_compact_batch(
                                sm, scratch, r0, nr, rows, k, pad, false,
                                r_lo, r_hi, ri_lo, ri_hi, filled_lo, filled_hi,
                                buf_lo, buf_hi, thresh_lo, thresh_hi, tid, warp, lane);
                            if (half == 1) {
                                idxtk_stage64(k_ptr, sm.u.k[st], cur_slot, context, j0, lim, page_table, page_shift, tid);
                                attn_cp_wait0();
                                prim::block_sync();
                            }
                            u32 st1 = (st == 2u) ? 0u : (st + 1u);
                            if (step + 1u < n_chunks) {
                                idxtk_stage64(k_ptr, sm.u.k[st1], cur_slot, context, (ci - 1u) << 6u, lim, page_table, page_shift, tid);
                            }
                            if (step + 2u < n_chunks) {
                                u32 st2 = (st1 == 2u) ? 0u : (st1 + 1u);
                                idxtk_stage64(k_ptr, sm.u.k[st2], cur_slot, context, (ci - 2u) << 6u, lim, page_table, page_shift, tid);
                            }
                        }
                    }
                }
                st = (st == 2u) ? 0u : (st + 1u);
            }
        }
        if (pass + 1u < passes) prim::block_sync();
    }

    bool need_drain = ((filled_lo == k) && (buf_lo > 0u)) || ((filled_hi == k) && (buf_hi > 0u));
    if (__syncthreads_or(need_drain)) {
        idxtk_qt4_compact_batch(
            sm, scratch, r0, nr, rows, k, 32u, true,
            r_lo, r_hi, ri_lo, ri_hi, filled_lo, filled_hi,
            buf_lo, buf_hi, thresh_lo, thresh_hi, tid, warp, lane);
    }
    if ((lane & 15u) == 0u) {
        sm.row_filled[(warp << 2u) + ri_lo] = filled_lo;
        sm.row_filled[(warp << 2u) + ri_hi] = filled_hi;
    }
    prim::block_sync();

    for (u32 ri = 0u; ri < nr; ri++) {
        u32 row = r0 + ri;
        const u64* state = scratch + u64(row) * (2ull * u64(k));
        idxtk_qt4_emit(
            state, sm.u.sort, out + u64(row) * k, sm.row_filled[ri], k, whole,
            tid, warp, lane, ri + 1u == nr);
    }
}

#else

extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDXTK_MIN_BLOCKS) void tessera_indexer_topk_mx8(
    const mma::x_t* q, const u8* k_ptr, const mma::o_t* weights, const u32* slots,
    const u32* positions, u32* out, u64* scratch, u32 rows, u32 out_keys, u32 live_keys,
    u32 context, u32 k, u32 whole, const u32* page_table, u32 page_shift) {
    (void)q; (void)k_ptr; (void)weights; (void)slots; (void)positions; (void)out; (void)scratch;
    (void)rows; (void)out_keys; (void)live_keys; (void)context; (void)k; (void)whole;
    (void)page_table; (void)page_shift;
}

extern "C" __global__ __launch_bounds__(IDX_QT_THREADS, IDXTK_MIN_BLOCKS) void tessera_indexer_topk_qt4_mx8(
    const mma::x_t* q, const u8* k_ptr, const mma::o_t* weights, const u32* slots,
    const u32* positions, u32* out, u64* scratch, u32 rows, u32 out_keys, u32 live_keys,
    u32 context, u32 k, u32 whole, const u32* page_table, u32 page_shift) {
    (void)q; (void)k_ptr; (void)weights; (void)slots; (void)positions; (void)out; (void)scratch;
    (void)rows; (void)out_keys; (void)live_keys; (void)context; (void)k; (void)whole;
    (void)page_table; (void)page_shift;
}

#endif

#endif
