// Fused auxiliary kernels for grouped picked and dense trellis chains.

// Decoded tile metadata for compact grouped pre-turn kernels.
struct TmPgMeta {
    uint b;
    uint start;
    uint nr;
    device const uint *order;
};

static inline TmPgMeta tm_pg_meta(
    device const uint *ids, uint rows, uint count, uint bm, uint t) {
    uint max_tiles = min(rows, rows / bm + count + 1u);
    return {
        ids[1u + 3u * t],
        ids[2u + 3u * t],
        ids[3u + 3u * t],
        ids + 1u + 3u * max_tiles,
    };
}

static inline uint tm_pg_pad_h(uint nr) {
    return (nr <= 8u) ? 8u : ((nr <= 16u) ? 16u : ((nr <= 32u) ? 32u : ((nr <= 48u) ? 48u : 64u)));
}

static inline void tm_pg_put_swiz(
    device half *xt, uint blk, uint nr, uint r, uint lane, float4 v) {
    ulong dst = ulong(blk * nr + r) * 32ull + tm_swiz_off(lane);
    ((device half4 *)xt)[dst] = tm_swiz_half4(v, lane);
}

// Dual compact Hadamard pre-turn for sibling gate and up projections.
kernel void tm_pick_turn_pg2(
    device const float *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const float *su0 [[buffer(2)]], device const float *su1 [[buffer(3)]],
    device half *xh [[buffer(4)]], constant uint &rows [[buffer(5)]],
    constant uint &k [[buffer(6)]], constant uint &count [[buffer(7)]],
    constant uint &repeat [[buffer(8)]], constant uint &bm [[buffer(9)]],
    constant uint &su_modes [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint blk = tg.x, t = tg.y;
    if (t >= ids[0] || blk >= (k >> 7u)) return;
    TmPgMeta m = tm_pg_meta(ids, rows, count, bm, t);
    if (m.b == count) return;
    uint simd = tid >> 5u, lane = tid & 31u, col = (blk << 7u) + (lane << 2u);
    ulong s_off = ulong(m.b) * k + col;
    float4 sc0 = tm_load_scale4(su0, s_off, su_modes & 3u);
    float4 sc1 = tm_load_scale4(su1, s_off, (su_modes >> 2u) & 3u);
    device half *xt0 = xh + ulong(m.start) * 2ull * ulong(k);
    device half *xt1 = xt0 + ulong(rows) * 2ull * ulong(k);
    if (m.nr < ((su_modes & 16u) ? 5u : 4u)) {
        if (simd < m.nr) {
            float4 xv = *(device const float4 *)(x + ulong(m.order[m.start + simd] / repeat) * k + col);
            tm_pg_put_swiz(xt0, blk, m.nr, simd, lane, tm_turn_in(xv, sc0, lane));
            tm_pg_put_swiz(xt1, blk, m.nr, simd, lane, tm_turn_in(xv, sc1, lane));
        }
        return;
    }
    uint h = tm_pg_pad_h(m.nr);
    for (uint r = simd; r < h; r += 4u) {
        half4 o0 = half4(0.0h), o1 = half4(0.0h);
        if (r < m.nr) {
            float4 xv = *(device const float4 *)(x + ulong(m.order[m.start + r] / repeat) * k + col);
            o0 = half4(tm_turn_in(xv, sc0, lane));
            o1 = half4(tm_turn_in(xv, sc1, lane));
        }
        ulong dst = ulong(r) * k + col;
        *(device half4 *)(xt0 + dst) = o0;
        *(device half4 *)(xt1 + dst) = o1;
    }
}

// Fused dual split-K reduce, gated post-op, and down compact pre-turn.
kernel void tm_pick_redturn2(
    device const float *up_part [[buffer(0)]], device const float *gate_part [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device const float *up_sv [[buffer(3)]],
    device const float *gate_sv [[buffer(4)]], device const float *down_su [[buffer(5)]],
    device half *xh [[buffer(6)]], constant uint &rows [[buffer(7)]],
    constant uint &n [[buffer(8)]], constant uint &count [[buffer(9)]],
    constant uint &bm [[buffer(10)]], constant uint &ks [[buffer(11)]],
    constant uint &posts [[buffer(12)]], constant float &up_cap [[buffer(13)]],
    constant float &gate_cap [[buffer(14)]], constant uint &scale_modes [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint ob = tg.x, t = tg.y;
    if (t >= ids[0] || ob >= (n >> 7u)) return;
    TmPgMeta m = tm_pg_meta(ids, rows, count, bm, t);
    if (m.b == count) return;
    uint simd = tid >> 5u, lane = tid & 31u, col = (ob << 7u) + (lane << 2u);
    ulong s_off = ulong(m.b) * n + col;
    float4 usv = tm_load_scale4(up_sv, s_off, scale_modes & 3u);
    float4 gsv = tm_load_scale4(gate_sv, s_off, (scale_modes >> 2u) & 3u);
    float4 dsu = tm_load_scale4(down_su, s_off, (scale_modes >> 4u) & 3u);
    uint up_post = posts & 15u, gate_post = (posts >> 4u) & 15u;
    ulong stride = ulong(rows) * n;
    device half *xt = xh + ulong(m.start) * 2ull * ulong(n);
    if (m.nr < ((scale_modes & 64u) ? 5u : 4u)) {
        if (simd < m.nr) {
            ulong off = ulong(m.order[m.start + simd]) * n + col;
            float4 uv = tm_turn_out(tm_sum_p4(up_part, stride, off, ks), usv, lane);
            uv = tm_pick_post_cap(uv, up_post, up_cap, nullptr, col, off);
            float4 gv = tm_turn_out(tm_sum_p4(gate_part, stride, off, ks), gsv, lane);
            float4 v = tm_turn_in(tm_pick_post_val(gv, gate_post, gate_cap, uv), dsu, lane);
            tm_pg_put_swiz(xt, ob, m.nr, simd, lane, v);
        }
        return;
    }
    uint h = tm_pg_pad_h(m.nr);
    for (uint r = simd; r < h; r += 4u) {
        float4 v = float4(0.0f);
        if (r < m.nr) {
            ulong off = ulong(m.order[m.start + r]) * n + col;
            float4 uv = tm_turn_out(tm_sum_p4(up_part, stride, off, ks), usv, lane);
            uv = tm_pick_post_cap(uv, up_post, up_cap, nullptr, col, off);
            float4 gv = tm_turn_out(tm_sum_p4(gate_part, stride, off, ks), gsv, lane);
            v = tm_turn_in(tm_pick_post_val(gv, gate_post, gate_cap, uv), dsu, lane);
        }
        *(device half4 *)(xt + ulong(r) * n + col) = half4(v);
    }
}

// Hoisted dual half4 input transform for gate and up.
kernel void tm_turn_in_pf2(
    device const float *x [[buffer(0)]], device const float *su0 [[buffer(1)]],
    device const float *su1 [[buffer(2)]], device half4 *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &m_out [[buffer(5)]],
    constant uint &k [[buffer(6)]], constant uint &flags [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u) || row >= m_out) return;
    uint col = (blk << 7u) + (lane << 2u);
    ulong off = (ulong(row) * k + col) >> 2u;
    ulong stride = (ulong(m_out) * k) >> 2u;
    if (row >= m) {
        out[off] = half4(0.0h);
        out[stride + off] = half4(0.0h);
        return;
    }
    float4 xv = tm_load_x4(x, ulong(row) * k + col, (flags & 4u) != 0u);
    if (flags & 1u) {
        float4 v0 = tm_turn_in(xv, *(device const float4 *)(su0 + col), lane);
        float4 v1 = tm_turn_in(xv, *(device const float4 *)(su1 + col), lane);
        out[off] = half4(v0);
        out[stride + off] = half4(v1);
    } else {
        half4 h = half4(xv);
        out[off] = h;
        out[stride + off] = h;
    }
}

// Fused SwiGLU or clamped SwiGLU and half4 input transform.
kernel void tm_turn_in_swiglu(
    device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
    device const float *suh [[buffer(2)]], device half4 *out [[buffer(3)]],
    constant uint &m [[buffer(4)]], constant uint &k [[buffer(5)]],
    constant uint &flags [[buffer(6)]], constant float &cap [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    if (row >= m) {
        if (flags & 2u) out[(ulong(row) * k + col) >> 2u] = half4(0.0h);
        return;
    }
    ulong off = ulong(row) * k + col;
    float4 gv = tm_load_x4(gate, off, (flags & 4u) != 0u);
    float4 uv = tm_load_x4(up, off, (flags & 8u) != 0u);
    float4 xv = tm_gated_act(gv, uv, (flags >> 4u) & 3u, cap);
    if (flags & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    out[off >> 2u] = half4(xv);
}

// Fused dual dense split-K reduce, gated activation, and optional turn-in.
kernel void tm_reduce_gated(
    device const float *g_part [[buffer(0)]], device const float *u_part [[buffer(1)]],
    device const float *g_svh [[buffer(2)]], device const float *u_svh [[buffer(3)]],
    device const float *d_suh [[buffer(4)]], device float *out [[buffer(5)]],
    constant uint &m [[buffer(6)]], constant uint &m_out [[buffer(7)]],
    constant uint &k [[buffer(8)]], constant uint &g_ks [[buffer(9)]],
    constant uint &u_ks [[buffer(10)]], constant uint &flags [[buffer(11)]],
    constant float &cap [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nwarps [[simdgroups_per_threadgroup]]) {
    uint ob = tg.x;
    if (ob >= (k >> 7u)) return;
    uint simd = tid >> 5u, lane = tid & 31u, base = (ob << 7u) + (lane << 2u);
    bool g_turn = (flags & 1u) != 0u, g_sc_on = (flags & 2u) != 0u;
    bool u_turn = (flags & 4u) != 0u, u_sc_on = (flags & 8u) != 0u;
    bool d_turn = (flags & 16u) != 0u, emit_h = (flags & 32u) != 0u;
    uint act = (flags >> 8u) & 3u, rpt = (flags >> 12u) & 255u;
    float4 gsc = g_sc_on ? *(device const float4 *)(g_svh + base) : float4(1.0f);
    float4 usc = u_sc_on ? *(device const float4 *)(u_svh + base) : float4(1.0f);
    float4 dsu = (emit_h && d_turn) ? *(device const float4 *)(d_suh + base) : float4(1.0f);
    uint r0 = tg.y * rpt, r1 = min(m_out, r0 + rpt);
    ulong p_stride = ulong(m) * 128u;
    ulong g_ob = ulong(ob) * g_ks * p_stride + (lane << 2u);
    ulong u_ob = ulong(ob) * u_ks * p_stride + (lane << 2u);
    for (uint r = r0 + simd; r < r1; r += nwarps) {
        ulong out_off = ulong(r) * k + base;
        if (r >= m) {
            if (emit_h) ((device half4 *)out)[out_off >> 2u] = half4(0.0h);
            continue;
        }
        ulong row_off = ulong(r) * 128u;
        float4 gv = tm_sum_p4(g_part + g_ob + row_off, p_stride, 0ull, g_ks);
        if (g_turn) gv = tm_turn_out(gv, gsc, lane);
        float4 uv = tm_sum_p4(u_part + u_ob + row_off, p_stride, 0ull, u_ks);
        if (u_turn) uv = tm_turn_out(uv, usc, lane);
        float4 xv = tm_gated_act(gv, uv, act, cap);
        if (emit_h) {
            if (d_turn) xv = tm_turn_in(xv, dsu, lane);
            ((device half4 *)out)[out_off >> 2u] = half4(xv);
        } else {
            *(device float4 *)(out + out_off) = xv;
        }
    }
}

static inline float tm_a8p_amax(float4 v) {
    return simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
}

static inline float tm_a8p_row_max(float amax, uint simd, uint lane, threadgroup float *part) {
    if (lane == 0u) part[simd] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = 0.0f;
    for (uint s = 0u; s < 8u; s++) m = max(m, part[s]);
    return m;
}

static inline void tm_a8p_put(
    device int8_t *out, ulong dst_row, uint k, uint blk, uint lane, float4 v, float inv) {
    *(device char4 *)(out + dst_row * k + (blk << 7u) + (lane << 2u)) =
        char4(clamp(rint(v * inv), -127.0f, 127.0f));
}

// Multi-row picked A8 prep keeping scales in registers.
template <uint PASSES>
static inline void tm_a8p_rows_reg(
    device const float *x, device const uint *order, device const float *su,
    device int8_t *out, device float *scales, uint start, uint nr, uint r0, uint r_end,
    uint t, uint bm, uint k, uint kb, uint repeat, uint su_mode, ulong suoff,
    uint simd, uint lane, uint tid, threadgroup float (*part)[8]) {
    float4 sc[PASSES];
    #pragma unroll
    for (uint p = 0u; p < PASSES; ++p) {
        uint blk = simd + p * 8u;
        sc[p] = (blk < kb)
            ? tm_load_scale4(su, suoff + (blk << 7u) + (lane << 2u), su_mode)
            : float4(0.0f);
    }
    uint active_end = min(r_end, nr);
    for (uint r = r0; r < active_end; ++r) {
        ulong dst_row = ulong(t) * bm + r;
        ulong xoff = ulong(order[start + r] / repeat) * k;
        float4 v[PASSES];
        float amax = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < PASSES; ++p) {
            uint blk = simd + p * 8u;
            if (blk < kb) {
                uint col = (blk << 7u) + (lane << 2u);
                v[p] = tm_turn_in(*(device const float4 *)(x + xoff + col), sc[p], lane);
                amax = max(amax, tm_a8p_amax(v[p]));
            }
        }
        amax = tm_a8p_row_max(amax, simd, lane, part[r & 1u]);
        float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
        if (tid == 0u) scales[dst_row] = precise::divide(amax, 127.0f);
        #pragma unroll
        for (uint p = 0u; p < PASSES; ++p) {
            uint blk = simd + p * 8u;
            if (blk < kb) tm_a8p_put(out, dst_row, k, blk, lane, v[p], inv);
        }
    }
    for (uint r = max(r0, nr); r < r_end; ++r) {
        ulong dst_row = ulong(t) * bm + r;
        if (tid == 0u) scales[dst_row] = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < PASSES; ++p) {
            uint blk = simd + p * 8u;
            if (blk < kb) {
                *(device char4 *)(out + dst_row * k + (blk << 7u) + (lane << 2u)) = char4(0);
            }
        }
    }
}

// Fast row-scale A8 prep with exact pass counts.
kernel void tm_picka8_prep_fast(
    device const float *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const float *su [[buffer(2)]], device int8_t *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]], constant uint &k [[buffer(5)]],
    constant uint &count [[buffer(6)]], constant uint &repeat [[buffer(7)]],
    constant uint &bm [[buffer(8)]], constant uint &su_mode [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[2][8];
    uint t = tg.y, kb = k >> 7u;
    if (t >= ids[0]) return;
    uint b = ids[1u + 3u * t], start = ids[2u + 3u * t], nr = ids[3u + 3u * t];
    uint h = min((nr + 15u) & ~15u, bm);
    uint rpt = (bm >= 64u) ? 16u : max(1u, bm >> 2u);
    uint r0 = tg.x * rpt;
    if (b == count || r0 >= h) return;
    uint r_end = min(r0 + rpt, h);
    uint max_tiles = min(rows, rows / bm + count + 1u);
    device const uint *order = ids + 1u + 3u * max_tiles;
    device float *scales = (device float *)(out + ulong(max_tiles) * bm * k);
    uint simd = tid >> 5u, lane = tid & 31u;
    ulong suoff = ulong(b) * k;
    #define TM_A8P_TRY(LIM, P)                                                                   \
        if (kb <= (LIM)) {                                                                       \
            tm_a8p_rows_reg<P>(x, order, su, out, scales, start, nr, r0, r_end, t, bm, k, kb,    \
                repeat, su_mode, suoff, simd, lane, tid, part);                                  \
            return;                                                                              \
        }
    TM_A8P_TRY(16u, 2u)
    TM_A8P_TRY(24u, 3u)
    TM_A8P_TRY(32u, 4u)
    TM_A8P_TRY(40u, 5u)
    TM_A8P_TRY(48u, 6u)
    #undef TM_A8P_TRY
    for (uint r = r0; r < r_end; ++r) {
        ulong dst_row = ulong(t) * bm + r;
        if (r >= nr) {
            for (uint blk = simd; blk < kb; blk += 8u) {
                *(device char4 *)(out + dst_row * k + (blk << 7u) + (lane << 2u)) = char4(0);
            }
            if (tid == 0u) scales[dst_row] = 0.0f;
            continue;
        }
        uint xr = order[start + r] / repeat;
        ulong xoff = ulong(xr) * k;
        float amax = 0.0f;
        for (uint blk = simd; blk < kb; blk += 8u) {
            uint col = (blk << 7u) + (lane << 2u);
            float4 v = tm_turn_in(*(device const float4 *)(x + xoff + col),
                tm_load_scale4(su, suoff + col, su_mode), lane);
            amax = max(amax, tm_a8p_amax(v));
        }
        amax = tm_a8p_row_max(amax, simd, lane, part[r & 1u]);
        float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
        for (uint blk = simd; blk < kb; blk += 8u) {
            uint col = (blk << 7u) + (lane << 2u);
            float4 v = tm_turn_in(*(device const float4 *)(x + xoff + col),
                tm_load_scale4(su, suoff + col, su_mode), lane);
            tm_a8p_put(out, dst_row, k, blk, lane, v, inv);
        }
        if (tid == 0u) scales[dst_row] = precise::divide(amax, 127.0f);
    }
}
