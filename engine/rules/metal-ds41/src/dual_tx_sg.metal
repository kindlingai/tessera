#if __METAL_VERSION__ >= 400
constant uint DUAL_SG_PS = 136u;

struct DualSgSmem {
    alignas(16) bfloat p_s[64u * DUAL_SG_PS];
    float4 tmp_s[16u * 8u];
    float4 psum_s[16u * 8u];
    ulong4 koff_s[8u * 8u];
    float4 m_s[2u * 8u];
    float4 l_s[2u * 8u];
    float4 corr_s[2u * 8u];
    uint tile_ok[8u];
    uint tile_swa[8u];
    uint odd_s;
};

static inline constexpr uint16_t dual_sg_run(uint16_t j, uint16_t e) {
    return ((j >> 1) * 4 + e * 2 + (j & 1)) * 4;
}

static inline float4 dual_sg_f32(device const uchar *buf, ulong off, uint fmt) {
    if (fmt == 1u) return float4(*(device const bfloat4 *)(buf + (off << 1u)));
    if (fmt == 2u) return dual_fp8_f4(*(device const uchar4 *)(buf + off));
    if (fmt == 3u) return dual_nvfp4_f4(buf, off);
    return *(device const float4 *)(buf + (off << 2u));
}

template <uint KV_MODE>
static inline bfloat4 dual_sg_load4(device const uchar *base, ulong off, uint fmt) {
    if constexpr (KV_MODE == 1u) {
        return *(device const bfloat4 *)(base + (off << 1u));
    } else if constexpr (KV_MODE == 2u) {
        return bfloat4(dual_fp8_f4(*(device const uchar4 *)(base + off)));
    } else if constexpr (KV_MODE == 3u) {
        return bfloat4(dual_nvfp4_f4(base, off));
    } else {
        if (fmt == 1u) return *(device const bfloat4 *)(base + (off << 1u));
        if (fmt == 2u) return bfloat4(dual_fp8_f4(*(device const uchar4 *)(base + off)));
        if (fmt == 3u) return bfloat4(dual_nvfp4_f4(base, off));
        return bfloat4(*(device const float4 *)(base + (off << 2u)));
    }
}

template <typename K, typename V, typename S, typename O>
static inline bool dual_sg_tiles_known(
    thread const K &kb, thread const V &vb, thread const S &s, thread const O &o,
    uint x0, uint h) {
    if (kb.get_capacity() < 32 || vb.get_capacity() < 32
        || s.get_capacity() < 32 || o.get_capacity() < 32) {
        return false;
    }
    bool ok = true;
    for (uint16_t i = 0; i < 32; i++) {
        uint16_t j = i >> 3, e = (i >> 2) & 1, n = i & 3;
        uint16_t at = dual_sg_run(j, e) + n;
        uint16_t kt = (e * 4 + j) * 4 + n;
        int x = int(x0 + e * 16u + n), y = int(h + j * 8u);
        bool v = kb.is_valid_element(kt) && vb.is_valid_element(at)
            && s.is_valid_element(at) && o.is_valid_element(at);
        if (!v) {
            ok = false;
            continue;
        }
        auto a = kb.get_multidimensional_index(kt);
        auto b = vb.get_multidimensional_index(at);
        auto f = s.get_multidimensional_index(at);
        auto g = o.get_multidimensional_index(at);
        ok = ok && a[0] == x && a[1] == y && b[0] == x && b[1] == y
            && f[0] == x && f[1] == y && g[0] == x && g[1] == y;
    }
    return simd_all(ok);
}

static inline void dual_sg_accum(
    float score, thread float &m, thread float &l,
    thread const float4 kv[4], thread float4 acc[4]) {
    float next = max(m, score);
    float safe = (next == -INFINITY) ? 0.0f : next;
    float corr = (l > 0.0f) ? exp2(m - safe) : 0.0f;
    float wt = exp2(score - safe);
    m = next;
    l = l * corr + wt;
    #pragma unroll
    for (uint s = 0u; s < 4u; s++) acc[s] = fma(kv[s], float4(wt), acc[s] * corr);
}

// Scalar fallback for unknown layouts or uncast F32 split-K.
static inline void dual_sg_slow(
    thread const DualCtx &c, thread const DualTile &t, uint sinks_bf16, uint tid, float qscale) {
    uint simd = tid >> 5u, lane = tid & 31u;
    for (uint hh = 0u; hh < 4u; hh++) {
        uint h = hh * 16u + simd;
        if (h >= t.nh) continue;
        float m = -INFINITY, l = 0.0f;
        if (t.split == 0u) {
            float sv = dual_load_sink(c.sinks, t.h0 + h, sinks_bf16);
            if (sv > -INFINITY) { m = sv * DUAL_LOG2E; l = 1.0f; }
        }
        ulong qb = (ulong(t.row) * c.heads + t.h0 + h) * DUAL_DIM;
        float4 qr[4], acc[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; s++) {
            uint d = s * 128u + lane * 4u;
            qr[s] = dual_sg_f32(c.q_buf, qb + d, t.q_bf16) * qscale;
            acc[s] = float4(0.0f);
        }
        for (uint k = t.k_begin; k < t.k_end; k++) {
            ulong koff;
            uint src = dual_resolve_key(
                c, t.s, t.lo, t.n_swa, t.klen, t.id_base, k, t.k_end, koff);
            if (src == 0u) continue;
            device const uchar *kbuf = (src == 1u) ? c.swa_buf : c.comp_buf;
            uint k_fmt = (src == 1u) ? t.swa_fmt : t.comp_fmt;
            float dsum = 0.0f;
            float4 kv[4];
            #pragma unroll
            for (uint s = 0u; s < 4u; s++) {
                kv[s] = dual_sg_f32(kbuf, koff + s * 128u + lane * 4u, k_fmt);
                dsum += dot(qr[s], kv[s]);
            }
            dual_sg_accum(simd_sum(dsum), m, l, kv, acc);
        }
        ulong list = ulong(t.row) * c.heads + t.h0 + h;
        if (c.splits == 1u) {
            float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; s++) {
                dual_store4(
                    c.out_buf, list * DUAL_DIM + s * 128u + lane * 4u, acc[s] * inv, t.out_bf16);
            }
        } else {
            device float *part = (device float *)c.out_buf;
            ulong ob = (list * c.splits + t.split) * ulong(DUAL_DIM + 2u);
            if (lane == 0u) { part[ob] = m; part[ob + 1u] = l; }
            #pragma unroll
            for (uint s = 0u; s < 4u; s++) {
                ulong off = ob + 2ull + s * 128u + lane * 4u;
                *(device float2 *)(part + off) = float2(acc[s].x, acc[s].y);
                *(device float2 *)(part + off + 2ull) = float2(acc[s].z, acc[s].w);
            }
        }
    }
}

static inline bool dual_sg_init(
    thread const DualCtx &c, uint3 tg, uint tid, uint simd, uint lane, uint h,
    threadgroup DualSgSmem &sm, thread DualTile &t, thread uint &sinks_bf16) {
    if (!dual_init_tile_range<64u, 32u, 512u>(c, tg, tid, t, sinks_bf16)) return false;

    if (simd < 2u && (lane & 9u) == 0u) {
        float4 m0, l0;
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            float mv = -INFINITY, lv = 0.0f;
            uint hl = simd * 32u + h + j * 8u;
            if (hl < t.nh && t.split == 0u) {
                float sv = dual_load_sink(c.sinks, t.h0 + hl, sinks_bf16);
                if (sv > -INFINITY) { mv = sv * DUAL_LOG2E; lv = 1.0f; }
            }
            m0[j] = mv;
            l0[j] = lv;
        }
        sm.m_s[simd * 8u + h] = m0;
        sm.l_s[simd * 8u + h] = l0;
    }
    return true;
}

static inline float4 dual_sg_row_stats(
    threadgroup DualSgSmem &sm, uint hh, uint h, thread float4 &safe, thread float4 &corr) {
    float4 old_m = sm.m_s[hh * 8u + h];
    float4 old_l = sm.l_s[hh * 8u + h];
    float4 next = old_m;
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ti++) next = max(next, sm.tmp_s[((ti << 1u) | hh) * 8u + h]);
    safe = select(next, float4(0.0f), next == -INFINITY);
    corr = select(float4(0.0f), exp2(old_m - safe), old_l > 0.0f);
    return next;
}

static inline void dual_sg_store_p(
    threadgroup DualSgSmem &sm, uint hh, uint h, uint kg, uint x0, thread const bfloat4 p_reg[8]) {
    if (kg >= 4u) return;
    #pragma unroll
    for (uint16_t j = 0; j < 4; j++) {
        #pragma unroll
        for (uint16_t e = 0; e < 2; e++) {
            uint row_p = (hh * 32u + j * 8u + h) * DUAL_SG_PS;
            *(threadgroup bfloat4 *)(sm.p_s + row_p + kg * 32u + x0 + e * 16u) =
                p_reg[j * 2 + e];
        }
    }
}

static inline float dual_sg_mask4(thread float4 &sv, uint mask_4, float qscale) {
    bool4 valid = bool4(
        (mask_4 & 1u) != 0u, (mask_4 & 2u) != 0u,
        (mask_4 & 4u) != 0u, (mask_4 & 8u) != 0u);
    sv = select(float4(-INFINITY), sv * qscale, valid);
    return max(max(sv.x, sv.y), max(sv.z, sv.w));
}

static inline float4 dual_sg_max4(float4 v) {
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}

static inline float4 dual_sg_sum4(float4 v) {
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}

static inline float dual_sg_exp4(float4 sv, float base, thread bfloat4 &dst) {
    bfloat4 w = bfloat4(exp2(sv - base));
    dst = w;
    float4 pw = float4(w);
    return pw.x + pw.y + pw.z + pw.w;
}

static inline void dual_sg_commit_ml(
    threadgroup DualSgSmem &sm, uint hh, uint h, uint kg, uint lane, float4 next, float4 corr) {
    if (kg != 0u || (lane & 9u) != 0u) return;
    sm.m_s[hh * 8u + h] = next;
    float4 nl = sm.l_s[hh * 8u + h] * corr;
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ti++) nl += sm.psum_s[((ti << 1u) | hh) * 8u + h];
    sm.l_s[hh * 8u + h] = nl;
}

// Single-simdgroup 32x32x32 NAX dual-source attention kernel.
template <uint KV_MODE>
static inline void dual_sg_body(
    thread const DualCtx &c, uint3 tg, uint tid, threadgroup DualSgSmem &sm) {
    constexpr uint NTH = 512u;
    uint simd = tid >> 5u, lane = tid & 31u;
    uint h = ((lane >> 1u) & 3u) | ((lane >> 2u) & 4u);
    uint x0 = ((lane & 1u) << 2u) | (lane & 8u);

    DualTile t;
    uint sinks_bf16 = 0u;
    if (!dual_sg_init(c, tg, tid, simd, lane, h, sm, t, sinks_bf16)) return;

    using ET = extents<int32_t, 32, 32>;
    using DevT = tensor<device bfloat, ET, tensor_inline>;
    using TgT = tensor<threadgroup bfloat, ET, tensor_inline>;
    constexpr auto qk_desc = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(
        32, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto vb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<TgT, decltype(vb), float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<TgT, decltype(vb), float>();

    bool use_q_bf16 = (c.splits == 1u) || (t.q_bf16 != 0u);
    float qscale = c.scale * DUAL_LOG2E;
    if (simd == 0u) {
        auto qk_chk = qk_op.template get_destination_cooperative_tensor<DevT, decltype(kb), float>();
        bool bad = (t.nh < 64u) || !use_q_bf16 || !dual_sg_tiles_known(kb, vb, qk_chk, o0, x0, h);
        if (lane == 0u) sm.odd_s = bad ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm.odd_s != 0u) {
        dual_sg_slow(c, t, sinks_bf16, tid, qscale);
        return;
    }

    device bfloat *q_bf = (c.splits == 1u)
        ? dual_prepare_q<NTH>(c, t.q_off, t.nh, t.q_bf16, t.out_bf16, tid)
        : (device bfloat *)(c.q_buf + (t.q_off << 1u));
    #pragma unroll
    for (uint16_t i = 0; i < 32; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }

    uint kg = simd >> 1u, hh = simd & 1u;
    device bfloat *q_half = q_bf + ulong(hh) * 32ull * DUAL_DIM;

    for (uint p0 = t.k_begin; p0 < t.k_end; p0 += 256u) {
        uint k_base = p0 + kg * 32u;
        ulong4 koff = ulong4(0ull);
        uint my_ok = 0u, my_swa = 0u, my_has = 0u, my_safe_swa = 0u;
        ulong my_safe_off = 0ull;
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            uint k = h + j * 8u;
            ulong off;
            uint src = dual_resolve_key(
                c, t.s, t.lo, t.n_swa, t.klen, t.id_base, k_base + k, t.k_end, off);
            if (src != 0u) {
                koff[j] = off;
                my_ok |= (1u << k);
                if (src == 1u) my_swa |= (1u << k);
                if (my_has == 0u) {
                    my_has = 1u;
                    my_safe_off = off;
                    my_safe_swa = (src == 1u) ? 1u : 0u;
                }
            }
        }
        uint ok_mask = simd_or(my_ok);
        uint swa_mask = simd_or(my_swa);
        uint safe_lane = simd_min((my_has != 0u) ? lane : 32u);
        if (safe_lane < 32u) {
            uint lo32 = simd_broadcast(uint(my_safe_off), ushort(safe_lane));
            uint hi32 = simd_broadcast(uint(my_safe_off >> 32u), ushort(safe_lane));
            ulong safe_off = (ulong(hi32) << 32u) | ulong(lo32);
            uint safe_swa = simd_broadcast(my_safe_swa, ushort(safe_lane));
            if (safe_swa != 0u) swa_mask |= ~ok_mask;
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                if (((ok_mask >> (h + j * 8u)) & 1u) == 0u) koff[j] = safe_off;
            }
        }
        if (hh == 0u && (lane & 9u) == 0u) sm.koff_s[kg * 8u + h] = koff;
        if (hh == 0u && lane == 0u) {
            sm.tile_ok[kg] = ok_mask;
            sm.tile_swa[kg] = swa_mask;
        }

        auto qk = qk_op.template get_destination_cooperative_tensor<DevT, decltype(kb), float>();
        float4 tmax = float4(-INFINITY);
        if (ok_mask != 0u) {
            #pragma unroll
            for (uint16_t i = 0; i < 32; i++) qk[i] = 0.0f;
            device const uchar *kp[4];
            ulong ko[4];
            uint kfmt = 0u;
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                bool is_swa = ((swa_mask >> (h + uint(j) * 8u)) & 1u) != 0u;
                device const uchar *buf = is_swa ? c.swa_buf : c.comp_buf;
                if constexpr (KV_MODE == 1u || KV_MODE == 2u) {
                    kp[j] = buf + ((koff[j] + ulong(x0)) << (KV_MODE == 1u ? 1u : 0u));
                    ko[j] = 0ull;
                } else {
                    kp[j] = buf;
                    ko[j] = koff[j] + ulong(x0);
                    if constexpr (KV_MODE == 0u) {
                        uint f = is_swa ? t.swa_fmt : t.comp_fmt;
                        kfmt |= (f << (uint(j) * 2u));
                    }
                }
            }
            #pragma unroll
            for (uint d = 0u; d < DUAL_DIM; d += 32u) {
                #pragma unroll
                for (uint16_t i = 0; i < 32; i += 4) {
                    uint16_t j = (i >> 2) & 3;
                    ulong off = (KV_MODE == 1u || KV_MODE == 2u)
                        ? ulong(d + (i & 16))
                        : (ko[j] + ulong(d + (i & 16)));
                    bfloat4 w = dual_sg_load4<KV_MODE>(
                        kp[j], off, (KV_MODE == 0u) ? ((kfmt >> (uint(j) * 2u)) & 3u) : KV_MODE);
                    kb[i] = w.x; kb[i + 1] = w.y; kb[i + 2] = w.z; kb[i + 3] = w.w;
                }
                DevT tq(q_half + d, ET(), array<int32_t, 2>({1, int(DUAL_DIM)}));
                qk_op.run(tq, kb, qk);
            }
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                float mj = -INFINITY;
                #pragma unroll
                for (uint16_t e = 0; e < 2; e++) {
                    uint16_t at = dual_sg_run(j, e);
                    float4 sv = float4(qk[at], qk[at + 1], qk[at + 2], qk[at + 3]);
                    mj = max(mj, dual_sg_mask4(sv, ok_mask >> (x0 + e * 16u), qscale));
                    qk[at] = sv.x; qk[at + 1] = sv.y; qk[at + 2] = sv.z; qk[at + 3] = sv.w;
                }
                tmax[j] = mj;
            }
            tmax = dual_sg_max4(tmax);
        }
        if ((lane & 9u) == 0u) sm.tmp_s[simd * 8u + h] = tmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 safe, corr;
        float4 next = dual_sg_row_stats(sm, hh, h, safe, corr);
        bfloat4 p_reg[8];
        float4 psum = float4(0.0f);
        if (ok_mask != 0u) {
            #pragma unroll
            for (uint16_t j = 0; j < 4; j++) {
                #pragma unroll
                for (uint16_t e = 0; e < 2; e++) {
                    uint16_t at = dual_sg_run(j, e);
                    float4 sv = float4(qk[at], qk[at + 1], qk[at + 2], qk[at + 3]);
                    psum[j] += dual_sg_exp4(sv, safe[j], p_reg[j * 2 + e]);
                }
            }
            psum = dual_sg_sum4(psum);
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < 8; i++) p_reg[i] = bfloat4(0.0bf);
        }
        if ((lane & 9u) == 0u) sm.psum_s[simd * 8u + h] = psum;
        if (kg == 0u && (lane & 9u) == 0u) sm.corr_s[hh * 8u + h] = corr;
        dual_sg_store_p(sm, hh, h, kg, x0, p_reg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dual_sg_commit_ml(sm, hh, h, kg, lane, next, corr);
        if (p0 > t.k_begin) {
            float4 c0 = sm.corr_s[h], c1 = sm.corr_s[8u + h];
            if (any(c0 != 1.0f)) {
                #pragma unroll
                for (uint16_t i = 0; i < 32; i++) o0[i] *= c0[(i >> 4) * 2 + ((i >> 2) & 1)];
            }
            if (any(c1 != 1.0f)) {
                #pragma unroll
                for (uint16_t i = 0; i < 32; i++) o1[i] *= c1[(i >> 4) * 2 + ((i >> 2) & 1)];
            }
        }
        #define DUAL_SG_PV(T_IDX, P_COL)                                                               \
            if (sm.tile_ok[(T_IDX)] != 0u) {                                                           \
                ulong4 vr = sm.koff_s[(T_IDX) * 8u + h];                                               \
                uint vswa = sm.tile_swa[(T_IDX)];                                                      \
                device const uchar *vp[4];                                                             \
                ulong vo[4];                                                                           \
                uint vfmt = 0u;                                                                        \
                _Pragma("unroll")                                                                      \
                for (uint16_t j = 0; j < 4; j++) {                                                     \
                    bool is_swa = ((vswa >> (h + uint(j) * 8u)) & 1u) != 0u;                           \
                    device const uchar *buf = is_swa ? c.swa_buf : c.comp_buf;                         \
                    if constexpr (KV_MODE == 1u || KV_MODE == 2u) {                                    \
                        vp[j] = buf + ((vr[j] + ulong(simd * 32u + x0)) << (KV_MODE == 1u ? 1u : 0u)); \
                        vo[j] = 0ull;                                                                  \
                    } else {                                                                           \
                        vp[j] = buf;                                                                   \
                        vo[j] = vr[j] + ulong(simd * 32u + x0);                                        \
                        if constexpr (KV_MODE == 0u) {                                                 \
                            uint f = is_swa ? t.swa_fmt : t.comp_fmt;                                  \
                            vfmt |= (f << (uint(j) * 2u));                                             \
                        }                                                                              \
                    }                                                                                  \
                }                                                                                      \
                _Pragma("unroll")                                                                      \
                for (uint16_t i = 0; i < 32; i += 4) {                                                 \
                    uint16_t j = (i >> 4) * 2 + ((i >> 2) & 1);                                        \
                    ulong off = (KV_MODE == 1u || KV_MODE == 2u)                                       \
                        ? ulong((i & 8) * 2)                                                           \
                        : (vo[j] + ulong((i & 8) * 2));                                                \
                    bfloat4 w = dual_sg_load4<KV_MODE>(                                                \
                        vp[j], off, (KV_MODE == 0u) ? ((vfmt >> (uint(j) * 2u)) & 3u) : KV_MODE);      \
                    vb[i] = w.x; vb[i + 1] = w.y; vb[i + 2] = w.z; vb[i + 3] = w.w;                    \
                }                                                                                      \
                TgT tp0(sm.p_s + (P_COL), ET(), array<int32_t, 2>({1, int(DUAL_SG_PS)}));              \
                TgT tp1(                                                                               \
                    sm.p_s + 32u * DUAL_SG_PS + (P_COL), ET(),                                         \
                    array<int32_t, 2>({1, int(DUAL_SG_PS)}));                                          \
                pv_op.run(tp0, vb, o0);                                                                \
                pv_op.run(tp1, vb, o1);                                                                \
            }
        for (uint ti = 0u; ti < 4u; ti++) { DUAL_SG_PV(ti, ti * 32u); }
        if (p0 + 128u < t.k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kg >= 4u) {
                #pragma unroll
                for (uint16_t j = 0; j < 4; j++) {
                    #pragma unroll
                    for (uint16_t e = 0; e < 2; e++) {
                        uint row_p = (hh * 32u + j * 8u + h) * DUAL_SG_PS;
                        *(threadgroup bfloat4 *)(sm.p_s + row_p + (kg - 4u) * 32u + x0 + e * 16u) =
                            p_reg[j * 2 + e];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ti = 0u; ti < 4u; ti++) { DUAL_SG_PV(4u + ti, ti * 32u); }
        }
        #undef DUAL_SG_PV
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c.splits == 1u && t.q_bf16 == 0u) {
        threadgroup_barrier(mem_flags::mem_device);
    }
    bool whole = (c.splits == 1u);
    float4 inv0 = whole ? select(float4(0.0f), 1.0f / sm.l_s[h], sm.l_s[h] > 0.0f) : float4(1.0f);
    float4 inv1 = whole
        ? select(float4(0.0f), 1.0f / sm.l_s[8u + h], sm.l_s[8u + h] > 0.0f)
        : float4(1.0f);
    #define DUAL_SG_STORE(O, HH_OUT, INV)                                                              \
        _Pragma("unroll")                                                                              \
        for (uint16_t j = 0; j < 4; j++) {                                                             \
            ulong list = ulong(t.row) * c.heads + t.h0 + (HH_OUT) * 32u + h + j * 8u;                  \
            if (whole) {                                                                               \
                ulong ob = list * DUAL_DIM + simd * 32u + x0;                                          \
                _Pragma("unroll")                                                                      \
                for (uint16_t e = 0; e < 2; e++) {                                                     \
                    uint16_t idx = dual_sg_run(j, e);                                                  \
                    float4 v = float4((O)[idx], (O)[idx + 1], (O)[idx + 2], (O)[idx + 3]) * (INV)[j];  \
                    dual_store4(c.out_buf, ob + e * 16u, v, t.out_bf16);                               \
                }                                                                                      \
            } else {                                                                                   \
                device float *part = (device float *)c.out_buf;                                        \
                ulong ob = (list * c.splits + t.split) * ulong(DUAL_DIM + 2u);                         \
                if (simd == 0u && (lane & 9u) == 0u) {                                                 \
                    part[ob] = sm.m_s[(HH_OUT) * 8u + h][j];                                           \
                    part[ob + 1u] = sm.l_s[(HH_OUT) * 8u + h][j];                                      \
                }                                                                                      \
                _Pragma("unroll")                                                                      \
                for (uint16_t e = 0; e < 2; e++) {                                                     \
                    uint16_t idx = dual_sg_run(j, e);                                                  \
                    ulong off = ob + 2ull + simd * 32u + x0 + e * 16u;                                 \
                    *(device float2 *)(part + off) = float2((O)[idx], (O)[idx + 1]);                   \
                    *(device float2 *)(part + off + 2ull) = float2((O)[idx + 2], (O)[idx + 3]);        \
                }                                                                                      \
            }                                                                                          \
        }
    DUAL_SG_STORE(o0, 0u, inv0);
    DUAL_SG_STORE(o1, 1u, inv1);
    #undef DUAL_SG_STORE
}

#define DUAL_SG_KERNEL(NAME, KV_MODE)                                                  \
    kernel void NAME(DUAL_TX_ARGS) {                                                   \
        DUAL_TX_CTX;                                                                   \
        static_assert(sizeof(DualSgSmem) <= 24576u, #NAME " smem > 24 KB");            \
        threadgroup DualSgSmem sm;                                                     \
        dual_sg_body<KV_MODE>(c, tg, tid, sm);                                         \
    }

DUAL_SG_KERNEL(dual_tx_sg, 1u)
DUAL_SG_KERNEL(dual_tx_sg_fp8, 2u)
DUAL_SG_KERNEL(dual_tx_sg_nvfp4, 3u)
DUAL_SG_KERNEL(dual_tx_sg_f32, 0u)
#endif
