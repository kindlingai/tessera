// Single-pass lazy conv commit and peek CUDA kernel.

#include <tessera/1/conv>

using namespace tessera;

#if defined(TESSERA_CUDA)

#ifndef LCONV_THREADS
#define LCONV_THREADS 32u
#endif
#ifndef LCONV_MIN_BLOCKS
#define LCONV_MIN_BLOCKS 8u
#endif

namespace {

constexpr u32 LCONV_MAX_M = 32u;

template <bool W_BF16, bool POST_RMS, bool IO_BF16, bool FLUSH_ONLY>
TESSERA_FN void lconv_run(
    const void* x, const u8* w, const u32* slots, const u32* positions, const u32* parents,
    const void* prev_x, const u32* prev_slots, const u32* prev_pos, const u32* prev_parents,
    const u32* prev_acc_idx, u32 prev_rows, u32 k_acc,
    const float* state, void* out, float* keep,
    float eps, float scale, u32 rows_peek, u32 seqs, u32 width, u32 rms_dim) {
    if (blockDim.x != LCONV_THREADS || blockDim.y != 1u || blockDim.z != 1u) return;
    if (seqs == 0u || width == 0u || (width & 3u) != 0u) return;
    if constexpr (POST_RMS) {
        if (rms_dim < 4u || rms_dim > 128u || (rms_dim & (rms_dim - 1u)) != 0u ||
            (width % rms_dim) != 0u) {
            return;
        }
    }
    if (k_acc > LCONV_MAX_M) return;
    u32 lim = FLUSH_ONLY ? 0u : rows_peek;
    if (lim > LCONV_MAX_M) return;
    if (k_acc == 0u && lim == 0u) return;
    u64 io_align = IO_BF16 ? 7ull : 15ull;
    if (state == nullptr || (reinterpret_cast<u64>(state) & 15ull) != 0ull) return;
    if (keep != nullptr && (reinterpret_cast<u64>(keep) & 15ull) != 0ull) return;
    u32 s = blockIdx.y;
    if (s >= seqs) return;
    if (k_acc > 0u) {
        if (prev_rows == 0u || prev_rows > LCONV_MAX_M || prev_x == nullptr ||
            prev_slots == nullptr || prev_pos == nullptr || prev_parents == nullptr ||
            prev_acc_idx == nullptr || (reinterpret_cast<u64>(prev_x) & io_align) != 0ull) {
            return;
        }
        bool seen = false;
        u32 last_idx = 0xFFFFFFFFu;
        for (u32 i = 0u; i < k_acc; i++) {
            u32 idx = prev_acc_idx[i];
            if (idx >= prev_rows || prev_slots[idx] >= seqs) return;
            if (prev_slots[idx] != s) continue;
            u32 par = prev_parents[idx];
            if (!seen) {
                if (par != 0xFFFFFFFFu) return;
            } else if (par != last_idx || par >= idx) {
                return;
            }
            last_idx = idx;
            seen = true;
        }
    }
    if (lim > 0u) {
        if (x == nullptr || w == nullptr || slots == nullptr || positions == nullptr ||
            out == nullptr || (reinterpret_cast<u64>(x) & io_align) != 0ull ||
            (reinterpret_cast<u64>(out) & io_align) != 0ull ||
            (reinterpret_cast<u64>(w) & 15ull) != 0ull) {
            return;
        }
    }

    u64 c = (u64(blockIdx.x) * u64(LCONV_THREADS) + u64(threadIdx.x)) << 2ull;
    bool on = c < u64(width);

    u64 st_base = u64(s) * 3ull * u64(width) + c;
    float4 h0 = conv_zero4(), h1 = conv_zero4(), h2 = conv_zero4();
    if (on) {
        h0 = conv_ld4(state + st_base);
        h1 = conv_ld4(state + st_base + u64(width));
        h2 = conv_ld4(state + st_base + 2ull * u64(width));
    }

    // Apply rooted per-slot accepts, duplicate before reset.
    if (k_acc > 0u) {
        u32 last_p = 0xFFFFFFFFu;
        bool committed = false;
        for (u32 i = 0u; i < k_acc; i++) {
            u32 idx = prev_acc_idx[i];
            if (prev_slots[idx] != s) continue;
            u32 po = prev_pos[idx];
            if (committed && po == last_p) continue;
            if (po == 0u) h0 = h1 = h2 = conv_zero4();
            float4 cur = on ? conv_ld_io4<IO_BF16>(prev_x, u64(idx) * u64(width) + c) : conv_zero4();
            h0 = h1;
            h1 = h2;
            h2 = cur;
            last_p = po;
            committed = true;
        }
        if (committed && on && keep != nullptr) {
            conv_st4(keep + st_base, h0);
            conv_st4(keep + st_base + u64(width), h1);
            conv_st4(keep + st_base + 2ull * u64(width), h2);
        }
    }

    if constexpr (FLUSH_ONLY) return;
    if (lim == 0u) return;

    // Build active bitmask for step N tree or linear peek.
    u32 active = 0u;
    for (u32 r = 0u; r < lim; r++) {
        if (slots[r] != s) continue;
        u32 p = (parents != nullptr) ? parents[r] : (r > 0u ? r - 1u : 0xFFFFFFFFu);
        if (p == 0xFFFFFFFFu || (p < r && ((active >> p) & 1u) != 0u)) active |= (1u << r);
    }

    ConvTap4<W_BF16> taps4;
    if (on) taps4.load(w, c);

    // Evaluate step N conv+SiLU+RMS directly from committed registers.
    for (u32 r = 0u; r < lim; r++) {
        u32 r_slot = slots[r];
        if (r_slot != s) {
            if (s == 0u && r_slot >= seqs && on) {
                conv_st_io4<IO_BF16>(out, u64(r) * u64(width) + c, conv_zero4());
            }
            continue;
        }
        if (((active >> r) & 1u) == 0u) {
            if (on) conv_st_io4<IO_BF16>(out, u64(r) * u64(width) + c, conv_zero4());
            continue;
        }
        // Collapse duplicate position onto its canonical ancestor.
        u32 cur = r;
        while (true) {
            u32 p = (parents != nullptr) ? parents[cur] : (cur > 0u ? cur - 1u : 0xFFFFFFFFu);
            if (p < cur && positions[cur] == positions[p]) cur = p;
            else break;
        }
        float4 cur_x = on ? conv_ld_io4<IO_BF16>(x, u64(cur) * u64(width) + c) : conv_zero4();
        float4 lag[3] = {conv_zero4(), conv_zero4(), conv_zero4()};
        u32 walk = cur, in_tree = 1u, root_pos = positions[cur], live_off = 0u;
        if (root_pos == 0u) in_tree = 0u;
        for (u32 k = 0u; k < 3u; k++) {
            float4 v = conv_zero4();
            if (in_tree != 0u) {
                u32 p = (parents != nullptr) ? parents[walk] : (walk > 0u ? walk - 1u : 0xFFFFFFFFu);
                if (p < walk) {
                    walk = p;
                    while (true) {
                        u32 gp = (parents != nullptr) ? parents[walk]
                                                      : (walk > 0u ? walk - 1u : 0xFFFFFFFFu);
                        if (gp < walk && positions[walk] == positions[gp]) walk = gp;
                        else break;
                    }
                    if (on) v = conv_ld_io4<IO_BF16>(x, u64(walk) * u64(width) + c);
                    if (positions[walk] == 0u) {
                        in_tree = 0u;
                        root_pos = 0u;
                    }
                } else {
                    in_tree = 0u;
                    root_pos = positions[walk];
                }
            }
            if (in_tree == 0u && root_pos != 0u) {
                if (live_off == 0u) v = h2;
                else if (live_off == 1u) v = h1;
                else if (live_off == 2u) v = h0;
                live_off++;
            }
            lag[2u - k] = v;
        }
        float4 sum = on ? taps4.sum(lag[0], lag[1], lag[2], cur_x) : conv_zero4();
        float4 y = conv_post<POST_RMS>(sum, eps, scale, rms_dim);
        if (on) conv_st_io4<IO_BF16>(out, u64(r) * u64(width) + c, y);
    }
}

}  // namespace

#define LCONV_ENTRY(NAME, W_BF16, POST_RMS, IO_BF16, FLUSH_ONLY)                                 \
extern "C" __global__ __launch_bounds__(LCONV_THREADS, LCONV_MIN_BLOCKS) void NAME(              \
    const void* x, const u8* w, const u32* slots, const u32* positions, const u32* parents,      \
    const void* prev_x, const u32* prev_slots, const u32* prev_pos, const u32* prev_parents,     \
    const u32* prev_acc_idx, u32 prev_rows, u32 k_acc,                                           \
    const float* state, void* out, float* keep,                                                  \
    float eps, float scale, u32 rows_peek, u32 seqs, u32 width, u32 rms_dim) {                   \
    lconv_run<W_BF16, POST_RMS, IO_BF16, FLUSH_ONLY>(                                            \
        x, w, slots, positions, parents, prev_x, prev_slots, prev_pos, prev_parents,             \
        prev_acc_idx, prev_rows, k_acc, state, out, keep, eps, scale, rows_peek, seqs, width,    \
        rms_dim);                                                                                \
}

LCONV_ENTRY(cuda_conv_lazy_128, false, false, false, false)
LCONV_ENTRY(cuda_conv_lazy_128_bf16, true, false, true, false)
LCONV_ENTRY(cuda_conv_lazy_128_rms, false, true, false, false)
LCONV_ENTRY(cuda_conv_lazy_128_rms_bf16, true, true, true, false)
LCONV_ENTRY(cuda_conv_lazy_128_flush, false, false, false, true)
LCONV_ENTRY(cuda_conv_lazy_128_flush_bf16, false, false, true, true)

#undef LCONV_ENTRY

#endif
