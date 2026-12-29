// tessera:safe_math
#include <metal_stdlib>

using namespace metal;

// Expert buckets that fit in threadgroup memory.
constant uint TM_GROUP_BUCKETS = 1025u;

// Groups routed rows by expert into fixed-size work tiles.
template <typename C, uint FLAGS, uint ORDER = 0u>
static inline uint tm_pick_group_run(
    device const uint *ids, device uint *meta, C counts, C cursor,
    uint rows, uint count, uint first, uint bm, uint tid,
    threadgroup uint *sg_c, threadgroup uint *sg_t) {
    constexpr mem_flags F = mem_flags(FLAGS);
    uint buckets = count + 1u;
    for (uint e = tid; e < buckets; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(F);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        atomic_fetch_add_explicit(&counts[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(F);
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device uint *tiles = meta + 1u;
    device uint *order = meta + 1u + 3u * max_tiles;
    uint simd = tid >> 5u, lane = tid & 31u, carry_c = 0u, carry_t = 0u;
    constexpr uint PASSES = (ORDER >= 3u) ? 4u : ((ORDER == 2u) ? 3u : ((ORDER == 1u) ? 2u : 1u));
    for (uint pass = 0u; pass < PASSES; pass++) {
        for (uint base = 0u; base < buckets; base += 256u) {
            uint b = base + tid;
            uint c = (b < buckets) ? atomic_load_explicit(&counts[b], memory_order_relaxed) : 0u;
            bool take;
            if constexpr (ORDER >= 3u) {
                take = (pass == 0u) ? (c > 32u)
                    : ((pass == 1u) ? (c > 16u && c <= 32u)
                    : ((pass == 2u) ? (c >= 5u && c <= 16u) : (c >= 1u && c <= 4u)));
            } else if constexpr (ORDER == 2u) {
                take = (pass == 0u) ? (c > 16u)
                    : ((pass == 1u) ? (c >= 4u && c <= 16u) : (c >= 1u && c < 4u));
            } else if constexpr (ORDER == 1u) {
                take = (pass == 0u) ? (c > 4u) : (c >= 1u && c <= 4u);
            } else {
                take = (c > 0u);
            }
            uint eff_bm = (ORDER == 4u && max_tiles == rows && c > 32u && bm > 16u) ? 16u : bm;
            uint mc = take ? c : 0u;
            uint mtc = take ? ((c + eff_bm - 1u) / eff_bm) : 0u;
            uint ce = simd_prefix_exclusive_sum(mc), te = simd_prefix_exclusive_sum(mtc);
            if (lane == 31u) { sg_c[simd] = ce + mc; sg_t[simd] = te + mtc; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                uint vc = (lane < 8u) ? sg_c[lane] : 0u, vt = (lane < 8u) ? sg_t[lane] : 0u;
                uint pc = simd_prefix_exclusive_sum(vc), pt = simd_prefix_exclusive_sum(vt);
                if (lane < 8u) { sg_c[lane] = pc; sg_t[lane] = pt; }
                if (lane == 7u) { sg_c[8] = pc + vc; sg_t[8] = pt + vt; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b < buckets && take) {
                uint cur = carry_c + sg_c[simd] + ce, t0 = carry_t + sg_t[simd] + te;
                atomic_store_explicit(&cursor[b], cur, memory_order_relaxed);
                if constexpr (ORDER >= 3u) {
                    uint q = c / mtc, rem = c % mtc, off = 0u;
                    for (uint ti = 0u; ti < mtc; ti++) {
                        uint sz = q + uint(ti < rem);
                        tiles[3u * t0] = b; tiles[3u * t0 + 1u] = cur + off;
                        tiles[3u * t0 + 2u] = sz; off += sz; t0++;
                    }
                } else {
                    for (uint off = 0u; off < c; off += bm) {
                        tiles[3u * t0] = b; tiles[3u * t0 + 1u] = cur + off;
                        tiles[3u * t0 + 2u] = min(bm, c - off); t0++;
                    }
                }
            }
            carry_c += sg_c[8]; carry_t += sg_t[8];
            threadgroup_barrier(F);
        }
    }
    if (tid == 0u) meta[0] = carry_t;
    threadgroup_barrier(F);
    for (uint r = tid; r < rows; r += 256u) {
        uint raw_id = ids[r];
        uint b = (raw_id >= first && raw_id - first < count) ? (raw_id - first) : count;
        uint pos = atomic_fetch_add_explicit(&cursor[b], 1u, memory_order_relaxed);
        order[pos] = r;
    }
    return carry_t;
}

// Dispatches counts to threadgroup memory or device `meta`.
template <uint ORDER>
static inline uint tm_pick_group_disp(
    device const uint *ids, device uint *meta,
    threadgroup atomic_uint *tg_counts, threadgroup atomic_uint *tg_cursor,
    threadgroup uint *sg_c, threadgroup uint *sg_t,
    uint rows, uint count, uint first, uint bm, uint tid) {
    uint buckets = count + 1u;
    if (buckets <= TM_GROUP_BUCKETS) {
        constexpr uint F = uint(mem_flags::mem_threadgroup);
        return tm_pick_group_run<threadgroup atomic_uint *, F, ORDER>(
            ids, meta, tg_counts, tg_cursor, rows, count, first, bm, tid, sg_c, sg_t);
    }
    uint max_tiles = min(rows, (rows / bm) + buckets);
    device atomic_uint *counts = (device atomic_uint *)(meta + 1u + 3u * max_tiles + rows);
    constexpr uint F = uint(mem_flags::mem_threadgroup) | uint(mem_flags::mem_device);
    return tm_pick_group_run<device atomic_uint *, F, ORDER>(
        ids, meta, counts, counts + buckets, rows, count, first, bm, tid, sg_c, sg_t);
}

#define TM_GROUP_KERNEL(NAME, ORDER)                                                             \
    kernel void NAME(                                                                            \
        device const uint *ids [[buffer(0)]], device uint *meta [[buffer(1)]],                   \
        constant uint &rows [[buffer(2)]], constant uint &count [[buffer(3)]],                   \
        constant uint &first [[buffer(4)]], constant uint &bm [[buffer(5)]],                     \
        uint tid [[thread_index_in_threadgroup]]) {                                              \
        threadgroup atomic_uint tg_counts[TM_GROUP_BUCKETS];                                     \
        threadgroup atomic_uint tg_cursor[TM_GROUP_BUCKETS];                                     \
        threadgroup uint sg_c[9], sg_t[9];                                                       \
        tm_pick_group_disp<ORDER>(                                                               \
            ids, meta, tg_counts, tg_cursor, sg_c, sg_t, rows, count, first, bm, tid);           \
    }

#define TM_GROUP_IND_KERNEL(NAME, ORDER)                                                         \
    kernel void NAME(                                                                            \
        device const uint *ids [[buffer(0)]], device uint *meta [[buffer(1)]],                   \
        constant uint &rows [[buffer(2)]], constant uint &count [[buffer(3)]],                   \
        constant uint &first [[buffer(4)]], constant uint &bm [[buffer(5)]],                     \
        constant uint &grid_x [[buffer(6)]], constant uint &swap [[buffer(7)]],                  \
        constant uint &turn_x [[buffer(8)]], constant uint &grid_x2 [[buffer(9)]],               \
        constant uint &grid_x3 [[buffer(10)]],                                                   \
        uint tid [[thread_index_in_threadgroup]]) {                                              \
        threadgroup atomic_uint tg_counts[TM_GROUP_BUCKETS];                                     \
        threadgroup atomic_uint tg_cursor[TM_GROUP_BUCKETS];                                     \
        threadgroup uint sg_c[9], sg_t[9];                                                       \
        uint total = tm_pick_group_disp<ORDER>(                                                  \
            ids, meta, tg_counts, tg_cursor, sg_c, sg_t, rows, count, first, bm, tid);           \
        if (tid == 0u) {                                                                         \
            uint buckets = count + 1u;                                                           \
            uint max_tiles = min(rows, (rows / bm) + buckets);                                   \
            uint base = 1u + 3u * max_tiles + rows + 2u * buckets;                               \
            meta[base] = (swap != 0u) ? total : grid_x;                                          \
            meta[base + 1u] = (swap != 0u) ? grid_x : total;                                     \
            meta[base + 2u] = 1u;                                                                \
            if (turn_x > 0u) {                                                                   \
                meta[base + 3u] = turn_x;                                                        \
                meta[base + 4u] = total;                                                         \
                meta[base + 5u] = 1u;                                                            \
            }                                                                                    \
            if (grid_x2 > 0u) {                                                                  \
                meta[base + 6u] = grid_x2;                                                       \
                meta[base + 7u] = total;                                                         \
                meta[base + 8u] = 1u;                                                            \
            }                                                                                    \
            if (grid_x3 > 0u) {                                                                  \
                meta[base + 9u] = grid_x3;                                                       \
                meta[base + 10u] = total;                                                        \
                meta[base + 11u] = 1u;                                                           \
            }                                                                                    \
        }                                                                                        \
    }

TM_GROUP_KERNEL(tm_pick_group, 0u)
TM_GROUP_KERNEL(tm_pick_group_hf, 1u)
TM_GROUP_KERNEL(tm_pick_group_lpt, 2u)
TM_GROUP_KERNEL(tm_pick_group_lpt4, 3u)
TM_GROUP_KERNEL(tm_pick_group_lpts, 4u)
TM_GROUP_IND_KERNEL(tm_pick_group_ind, 0u)
TM_GROUP_IND_KERNEL(tm_pick_group_ihf, 1u)
TM_GROUP_IND_KERNEL(tm_pick_group_ilpt, 2u)
TM_GROUP_IND_KERNEL(tm_pick_group_ilpt4, 3u)
TM_GROUP_IND_KERNEL(tm_pick_group_ilpts, 4u)
