#if __METAL_VERSION__ >= 400

template <uint GH, uint BK, uint STRIDE>
struct DualTxUnionSmem {
    union {
        bfloat kv_s[BK * STRIDE];
        float s_s[GH * BK];
    } kvs;
    bfloat p_s[GH * BK];
    float m_s[GH];
    float l_s[GH];
    float corr_s[GH];
    ulong koff_s[BK];
    uint ksrc_s[BK];
    atomic_uint any_corr;
    uint any_key;
};

// True when all BK keys lie contiguously in bf16 swa_buf.
template <uint BK>
static inline bool dual_swa_contig(
    thread const DualCtx &c, thread const DualTile &t, uint k0, thread ulong &base_off) {
    if (t.swa_fmt != 1u || k0 + BK > t.n_swa || k0 + BK > t.k_end) return false;
    uint swa_mode = c.flags & 3u;
    uint ragged = (c.flags >> 4u) & 1u;
    uint t0 = t.lo + k0;
    if (ragged == 0u) {
        base_off = (ulong(t.s) * c.live_ctx + t0) * DUAL_DIM;
        return true;
    }
    if (swa_mode == 0u) {
        uint r0 = t0 % c.swa_param;
        if (r0 + BK > c.swa_param) return false;
        base_off = (ulong(t.s) * c.swa_param + r0) * DUAL_DIM;
        return true;
    }
    if (swa_mode == 1u) {
        if (c.seqs != 1u) return false;
        base_off = ulong(t0) * DUAL_DIM;
        return true;
    }
    uint p0 = t0 >> c.swa_pshift;
    uint p1 = (t0 + BK - 1u) >> c.swa_pshift;
    uint pg0 = c.swa_pt[ulong(t.s) * c.swa_param + p0];
    if (p0 != p1) {
        if (p1 != p0 + 1u) return false;
        if (c.swa_pt[ulong(t.s) * c.swa_param + p1] != pg0 + 1u) return false;
    }
    uint pmask = (1u << c.swa_pshift) - 1u;
    base_off = ((ulong(pg0) << c.swa_pshift) | (t0 & pmask)) * DUAL_DIM;
    return true;
}

// Online softmax reading union s_s and writing separate p_s.
template <uint GH, uint BK, uint NTH, uint STRIDE>
static inline void dual_union_softmax(
    threadgroup DualTxUnionSmem<GH, BK, STRIDE> &sm, uint nh, float qscale, uint tid) {
    constexpr uint SGS = NTH / 32u, HPG = GH / SGS;
    static_assert(GH % SGS == 0u && (BK == 32u || BK == 64u), "bad union softmax shape");
    uint sg = tid >> 5u, lane = tid & 31u;
    bool k0 = (sm.ksrc_s[lane] != 0u);
    bool k1 = (BK == 64u) && (sm.ksrc_s[lane + (BK == 64u ? 32u : 0u)] != 0u);
    #pragma unroll
    for (uint it = 0u; it < HPG; ++it) {
        uint h = sg + it * SGS;
        bool a0 = (h < nh) && k0;
        bool a1 = (BK == 64u) && (h < nh) && k1;
        float l0 = a0 ? (sm.kvs.s_s[h * BK + lane] * qscale) : -INFINITY;
        float l1 = a1 ? (sm.kvs.s_s[h * BK + lane + (BK == 64u ? 32u : 0u)] * qscale) : -INFINITY;
        float rmax = simd_max((BK == 64u) ? max(l0, l1) : l0);
        float pm = sm.m_s[h], pl = sm.l_s[h];
        float cm = max(pm, rmax);
        float anc = (cm > -INFINITY) ? cm : 0.0f;
        float p0 = a0 ? exp2(l0 - anc) : 0.0f;
        float p1 = a1 ? exp2(l1 - anc) : 0.0f;
        float rsum = simd_sum((BK == 64u) ? (p0 + p1) : p0);
        sm.p_s[h * BK + lane] = bfloat(p0);
        if constexpr (BK == 64u) sm.p_s[h * BK + lane + 32u] = bfloat(p1);
        if (lane == 0u) {
            float sp = (pl > 0.0f) ? ((cm > pm) ? exp2(pm - anc) : 1.0f) : 0.0f;
            dual_softmax_commit(sm, h, cm, pl, sp, rsum);
        }
    }
}

template <uint BK, uint STRIDE, uint NTH, typename Qt, typename TgK, typename QkAccOp, typename CoOp>
static inline void dual_qk_chunk(
    thread QkAccOp &op, thread const Qt &tq, thread const TgK &tk,
    threadgroup bfloat *kv_s, uint tid, thread const ulong2 *kr, thread CoOp &s_ct) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dual_restore_kv<BK, 128u, STRIDE, NTH>(tid, kv_s, kr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tq, tk, s_ct);
}

template <
    uint GH, uint BK, uint STRIDE, uint NTH, bool DIRECT, bool UNION_KVS,
    typename Qt, typename St, typename QElem, typename QExt, typename SExt,
    typename TgK, typename QkOp, typename QkAccOp>
static inline void dual_qk_core(
    thread QkOp &qk_op, thread QkAccOp &qk_acc_op, device QElem *q_ptr, QExt qe, SExt se,
    thread const TgK &tk, device bfloat *sp, threadgroup bfloat *kv_s, threadgroup float *s_s,
    uint tid, thread const ulong2 *k1, thread const ulong2 *k2, thread const ulong2 *k3) {
    array<int32_t, 2> qs({1, int(DUAL_DIM)});
    Qt tq0(q_ptr, qe, qs), tq1(q_ptr + 128u, qe, qs), tq2(q_ptr + 256u, qe, qs), tq3(q_ptr + 384u, qe, qs);
    if constexpr (DIRECT) {
        using DevK = tensor<device bfloat, extents<int32_t, 128, int32_t(BK)>, tensor_inline>;
        auto ke = extents<int32_t, 128, int32_t(BK)>();
        DevK dk0(sp, ke, qs), dk1(sp + 128u, ke, qs), dk2(sp + 256u, ke, qs), dk3(sp + 384u, ke, qs);
        auto s_ct = qk_op.template get_destination_cooperative_tensor<Qt, DevK, float>();
        qk_op.run(tq0, dk0, s_ct);
        qk_acc_op.run(tq1, dk1, s_ct);
        qk_acc_op.run(tq2, dk2, s_ct);
        qk_acc_op.run(tq3, dk3, s_ct);
        St ts(s_s, se, array<int32_t, 2>({1, int(BK)}));
        s_ct.store(ts);
    } else {
        auto s_ct = qk_op.template get_destination_cooperative_tensor<Qt, TgK, float>();
        qk_op.run(tq0, tk, s_ct);
        dual_qk_chunk<BK, STRIDE, NTH>(qk_acc_op, tq1, tk, kv_s, tid, k1, s_ct);
        dual_qk_chunk<BK, STRIDE, NTH>(qk_acc_op, tq2, tk, kv_s, tid, k2, s_ct);
        dual_qk_chunk<BK, STRIDE, NTH>(qk_acc_op, tq3, tk, kv_s, tid, k3, s_ct);
        if constexpr (UNION_KVS) threadgroup_barrier(mem_flags::mem_threadgroup);
        St ts(s_s, se, array<int32_t, 2>({1, int(BK)}));
        s_ct.store(ts);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <
    uint GH, uint BK, uint STRIDE, uint NTH, bool DIRECT, bool UNION_KVS,
    typename TgK, typename QkOp, typename QkAccOp>
static inline void dual_qk_run(
    thread QkOp &qk_op, thread QkAccOp &qk_acc_op, device bfloat *q_bf, device float *q_f32,
    bool use_q_bf16, uint nh, thread const TgK &tk, device bfloat *sp,
    threadgroup bfloat *kv_s, threadgroup float *s_s, uint tid,
    thread const ulong2 *k1, thread const ulong2 *k2, thread const ulong2 *k3) {
    using DevQ = tensor<device bfloat, extents<int32_t, 128, int32_t(GH)>, tensor_inline>;
    using TgS = tensor<threadgroup float, extents<int32_t, int32_t(BK), int32_t(GH)>, tensor_inline>;
    if (use_q_bf16) {
        if (nh == GH) {
            dual_qk_core<GH, BK, STRIDE, NTH, DIRECT, UNION_KVS, DevQ, TgS>(
                qk_op, qk_acc_op, q_bf,
                extents<int32_t, 128, int32_t(GH)>(),
                extents<int32_t, int32_t(BK), int32_t(GH)>(),
                tk, sp, kv_s, s_s, tid, k1, k2, k3);
        } else {
            dual_qk_core<GH, BK, STRIDE, NTH, DIRECT, UNION_KVS, DualDevB, DualTgF>(
                qk_op, qk_acc_op, q_bf,
                dextents<int32_t, 2>(128, int(nh)),
                dextents<int32_t, 2>(int(BK), int(nh)),
                tk, sp, kv_s, s_s, tid, k1, k2, k3);
        }
    } else {
        dual_qk_core<GH, BK, STRIDE, NTH, DIRECT, UNION_KVS, DualDevF, DualTgF>(
            qk_op, qk_acc_op, q_f32,
            dextents<int32_t, 2>(128, int(nh)),
            dextents<int32_t, 2>(int(BK), int(nh)),
            tk, sp, kv_s, s_s, tid, k1, k2, k3);
    }
}

template <uint BK, uint STRIDE, uint NTH, typename Sm>
static inline void dual_prefetch_quad(
    thread const DualCtx &c, thread const DualTile &t,
    threadgroup Sm &sm, threadgroup bfloat *kv_s, uint tid,
    thread ulong2 *k0, thread ulong2 *k1, thread ulong2 *k2, thread ulong2 *k3) {
    dual_prefetch_kv<BK, NTH, 0u, 128u>(c, tid, t.swa_fmt, t.comp_fmt, sm.ksrc_s, sm.koff_s, k0);
    dual_prefetch_kv<BK, NTH, 128u, 128u>(c, tid, t.swa_fmt, t.comp_fmt, sm.ksrc_s, sm.koff_s, k1);
    dual_prefetch_kv<BK, NTH, 256u, 128u>(c, tid, t.swa_fmt, t.comp_fmt, sm.ksrc_s, sm.koff_s, k2);
    dual_prefetch_kv<BK, NTH, 384u, 128u>(c, tid, t.swa_fmt, t.comp_fmt, sm.ksrc_s, sm.koff_s, k3);
    dual_restore_kv<BK, 128u, STRIDE, NTH>(tid, kv_s, k0);
    if (tid == 0u) atomic_store_explicit(&sm.any_corr, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename Sm, typename CoOp>
static inline void dual_scale_o4(
    threadgroup Sm &sm, thread CoOp &o0, thread CoOp &o1, thread CoOp &o2, thread CoOp &o3) {
    if (atomic_load_explicit(&sm.any_corr, memory_order_relaxed) == 0u) return;
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            float rc = sm.corr_s[uint(o0.get_multidimensional_index(i)[1])];
            o0[i] *= rc; o1[i] *= rc; o2[i] *= rc; o3[i] *= rc;
        }
    }
}

template <uint BK, uint STRIDE, uint NTH, typename Tp, typename TgK, typename PvOp, typename CoOp>
static inline void dual_pv_chunk(
    thread PvOp &op, thread const Tp &tp, thread const TgK &tk,
    threadgroup bfloat *kv_s, uint tid, thread const ulong2 *kr, thread CoOp &acc) {
    dual_restore_kv<BK, 128u, STRIDE, NTH>(tid, kv_s, kr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tp, tk, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <
    uint BK, uint STRIDE, uint NTH, bool RESTORE_K3,
    typename Sm, typename PvOp, typename Tp, typename TgK, typename CoOp>
static inline void dual_pv_reg4(
    thread const DualCtx &c, thread const DualTile &t, uint k0,
    thread PvOp &pv_op, thread const Tp &tp, thread const TgK &tk,
    threadgroup bfloat *kv_s, threadgroup Sm &sm, uint tid,
    thread const ulong2 *k0_reg, thread const ulong2 *k1_reg,
    thread const ulong2 *k2_reg, thread const ulong2 *k3_reg,
    thread CoOp &o0, thread CoOp &o1, thread CoOp &o2, thread CoOp &o3) {
    if constexpr (RESTORE_K3) {
        dual_pv_chunk<BK, STRIDE, NTH>(pv_op, tp, tk, kv_s, tid, k3_reg, o3);
    } else {
        pv_op.run(tp, tk, o3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    dual_pv_chunk<BK, STRIDE, NTH>(pv_op, tp, tk, kv_s, tid, k2_reg, o2);
    dual_pv_chunk<BK, STRIDE, NTH>(pv_op, tp, tk, kv_s, tid, k1_reg, o1);
    dual_restore_kv<BK, 128u, STRIDE, NTH>(tid, kv_s, k0_reg);
    if (k0 + BK < t.k_end) dual_resolve_tile<BK>(c, t, k0 + BK, tid, sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pv_op.run(tp, tk, o0);
    if (k0 + BK < t.k_end) threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint GH, uint NTH, uint CHUNK_H, typename Sm, typename CoOp>
static inline void dual_emit_quad(
    thread const DualCtx &c, thread const DualTile &t,
    threadgroup Sm &sm, threadgroup float *stage, uint tid,
    thread CoOp &o0, thread CoOp &o1, thread CoOp &o2, thread CoOp &o3) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid < GH) {
        float l = sm.l_s[tid];
        sm.corr_s[tid] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c.splits == 1u) {
        dual_emit_coal<NTH, 128u, CHUNK_H>(o0, 0u, c, stage, sm.corr_s, t.row, t.h0, t.nh, t.out_bf16, tid);
        dual_emit_coal<NTH, 128u, CHUNK_H>(o1, 128u, c, stage, sm.corr_s, t.row, t.h0, t.nh, t.out_bf16, tid);
        dual_emit_coal<NTH, 128u, CHUNK_H>(o2, 256u, c, stage, sm.corr_s, t.row, t.h0, t.nh, t.out_bf16, tid);
        dual_emit_coal<NTH, 128u, CHUNK_H>(o3, 384u, c, stage, sm.corr_s, t.row, t.h0, t.nh, t.out_bf16, tid);
        return;
    }
    dual_emit_inv(o0, 0u, c, sm.corr_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
    dual_emit_inv(o1, 128u, c, sm.corr_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
    dual_emit_inv(o2, 256u, c, sm.corr_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
    dual_emit_inv(o3, 384u, c, sm.corr_s, t.row, t.h0, t.nh, t.split, t.out_bf16);
    dual_write_part_ml(c, t, sm.m_s, sm.l_s, tid);
}

// Union kv_s/s_s dual attention with contiguous SWA fast path.
template <uint GH, uint BK, uint SGS, uint CHUNK_H>
static inline void dual_union_body(
    thread const DualCtx &c, uint3 tg, uint tid,
    threadgroup DualTxUnionSmem<GH, BK, 136u> &sm) {
    constexpr uint STRIDE = 136u;
    constexpr uint NTH = SGS * 32u;
    constexpr uint K_ITERS = (BK * 16u) / NTH;
    static_assert((BK * 16u) % NTH == 0u, "union kv tile not divisible by threads");
    static_assert(GH * BK * sizeof(float) <= BK * STRIDE * sizeof(bfloat), "s_s exceeds kv_s");
    static_assert(CHUNK_H * 128u * sizeof(float) <= BK * STRIDE * sizeof(bfloat), "stage exceeds kv_s");

    DualTile t;
    if (!dual_init_tile<GH, BK, NTH>(c, tg, tid, sm, t)) return;

    bool use_q_bf16 = (c.splits == 1u) || (t.q_bf16 != 0u);
    device bfloat *q_bf = (c.splits == 1u)
        ? dual_prepare_q<NTH>(c, t.q_off, t.nh, t.q_bf16, t.out_bf16, tid)
        : (device bfloat *)(c.q_buf + (t.q_off << 1u));
    device float *q_f32 = (device float *)(c.q_buf + (t.q_off << 2u));

    using DevK = tensor<device bfloat, extents<int32_t, 128, int32_t(BK)>, tensor_inline>;
    using TgK = tensor<threadgroup bfloat, extents<int32_t, 128, int32_t(BK)>, tensor_inline>;
    using TgP = tensor<threadgroup bfloat, extents<int32_t, int32_t(BK), int32_t(GH)>, tensor_inline>;

    constexpr auto qk_desc = matmul2d_descriptor(
        GH, BK, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto qk_acc_desc = matmul2d_descriptor(
        GH, BK, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(
        GH, 128, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<SGS>> qk_op;
    matmul2d<qk_acc_desc, execution_simdgroups<SGS>> qk_acc_op;
    matmul2d<pv_desc, execution_simdgroups<SGS>> pv_op;

    auto o0 = pv_op.template get_destination_cooperative_tensor<TgP, TgK, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<TgP, TgK, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<TgP, TgK, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<TgP, TgK, float>();
    dual_zero_ct(o0); dual_zero_ct(o1); dual_zero_ct(o2); dual_zero_ct(o3);

    TgK tk(sm.kvs.kv_s, extents<int32_t, 128, int32_t(BK)>(), array<int32_t, 2>({1, int(STRIDE)}));
    TgP tp(sm.p_s, extents<int32_t, int32_t(BK), int32_t(GH)>(), array<int32_t, 2>({1, int(BK)}));
    float qscale = c.scale * DUAL_LOG2E;
    ulong2 k0_reg[K_ITERS], k1_reg[K_ITERS], k2_reg[K_ITERS], k3_reg[K_ITERS];

    for (uint k0 = t.k_begin; k0 < t.k_end; k0 += BK) {
        if (sm.any_key == 0u) {
            if (k0 + BK < t.k_end) {
                dual_resolve_tile<BK>(c, t, k0 + BK, tid, sm);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            continue;
        }
        ulong swa_off = 0ull;
        bool direct = dual_swa_contig<BK>(c, t, k0, swa_off);
        device bfloat *sp = (device bfloat *)(c.swa_buf + (swa_off << 1u));
        if (direct) {
            if (tid == 0u) atomic_store_explicit(&sm.any_corr, 0u, memory_order_relaxed);
            dual_qk_run<GH, BK, STRIDE, NTH, true, true>(
                qk_op, qk_acc_op, q_bf, q_f32, use_q_bf16, t.nh, tk, sp,
                sm.kvs.kv_s, sm.kvs.s_s, tid, k1_reg, k2_reg, k3_reg);
        } else {
            dual_prefetch_quad<BK, STRIDE, NTH>(c, t, sm, sm.kvs.kv_s, tid, k0_reg, k1_reg, k2_reg, k3_reg);
            dual_qk_run<GH, BK, STRIDE, NTH, false, true>(
                qk_op, qk_acc_op, q_bf, q_f32, use_q_bf16, t.nh, tk, sp,
                sm.kvs.kv_s, sm.kvs.s_s, tid, k1_reg, k2_reg, k3_reg);
        }

        dual_union_softmax<GH, BK, NTH, STRIDE>(sm, t.nh, qscale, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 > t.k_begin) dual_scale_o4(sm, o0, o1, o2, o3);

        if (direct) {
            array<int32_t, 2> ds({1, int(DUAL_DIM)});
            auto ke = extents<int32_t, 128, int32_t(BK)>();
            DevK dk0(sp, ke, ds), dk1(sp + 128u, ke, ds), dk2(sp + 256u, ke, ds), dk3(sp + 384u, ke, ds);
            pv_op.run(tp, dk0, o0);
            pv_op.run(tp, dk1, o1);
            pv_op.run(tp, dk2, o2);
            pv_op.run(tp, dk3, o3);
            if (k0 + BK < t.k_end) {
                dual_resolve_tile<BK>(c, t, k0 + BK, tid, sm);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            dual_pv_reg4<BK, STRIDE, NTH, true>(
                c, t, k0, pv_op, tp, tk, sm.kvs.kv_s, sm, tid,
                k0_reg, k1_reg, k2_reg, k3_reg, o0, o1, o2, o3);
        }
    }

    dual_emit_quad<GH, NTH, CHUNK_H>(c, t, sm, (threadgroup float *)sm.kvs.kv_s, tid, o0, o1, o2, o3);
}

#define DUAL_TX_UNION_KERNEL(NAME, GH, BK, SGS, CHUNK_H, MAX_SMEM)                      \
    kernel void NAME(DUAL_TX_ARGS) {                                                    \
        DUAL_TX_CTX;                                                                    \
        static_assert(                                                                  \
            sizeof(DualTxUnionSmem<GH, BK, 136u>) <= (MAX_SMEM),                        \
            #NAME " smem exceeds limit");                                               \
        threadgroup DualTxUnionSmem<GH, BK, 136u> sm;                                   \
        dual_union_body<GH, BK, SGS, CHUNK_H>(c, tg, tid, sm);                          \
    }

DUAL_TX_UNION_KERNEL(dual_tx_64_bk64_u16,  64u, 64u, 16u, 32u, 28160u)

// GH=32 BK=64 dual attention for single and split-K decode.
kernel void dual_tx_32_bk64(DUAL_TX_ARGS) {
    DUAL_TX_CTX;
    constexpr uint GH = 32u, BK = 64u, STRIDE = 136u, SGS = 16u, NTH = 512u;
    static_assert(sizeof(DualTxSplitSmem<GH, BK, STRIDE>) <= 32768u, "dual_tx_32_bk64 smem > 32 KB");
    threadgroup DualTxSplitSmem<GH, BK, STRIDE> sm;
    DualTile t;
    if (!dual_init_tile<GH, BK, NTH>(c, tg, tid, sm, t)) return;
    bool use_q_bf16 = (c.splits == 1u) || (t.q_bf16 != 0u);
    device bfloat *q_bf = (c.splits == 1u)
        ? dual_prepare_q<NTH>(c, t.q_off, t.nh, t.q_bf16, t.out_bf16, tid)
        : (device bfloat *)(c.q_buf + (t.q_off << 1u));
    device float *q_f32 = (device float *)(c.q_buf + (t.q_off << 2u));

    constexpr auto qk_desc = matmul2d_descriptor(GH, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto qk_acc_desc = matmul2d_descriptor(GH, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(GH, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<SGS>> qk_op;
    matmul2d<qk_acc_desc, execution_simdgroups<SGS>> qk_acc_op;
    matmul2d<pv_desc, execution_simdgroups<SGS>> pv_op;

    auto o0 = pv_op.template get_destination_cooperative_tensor<DualTgB64x32, DualTgB128x64, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<DualTgB64x32, DualTgB128x64, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<DualTgB64x32, DualTgB128x64, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<DualTgB64x32, DualTgB128x64, float>();
    dual_zero_ct(o0); dual_zero_ct(o1); dual_zero_ct(o2); dual_zero_ct(o3);

    DualTgB128x64 tk(sm.kv_s, extents<int32_t, 128, 64>(), array<int32_t, 2>({1, int(STRIDE)}));
    DualTgB64x32 tp(sm.p_s, extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 64}));
    float qscale = c.scale * DUAL_LOG2E;
    ulong2 k0_reg[2], k1_reg[2], k2_reg[2], k3_reg[2];

    for (uint k0 = t.k_begin; k0 < t.k_end; k0 += BK) {
        if (sm.any_key == 0u) {
            if (k0 + BK < t.k_end) {
                dual_resolve_tile<BK>(c, t, k0 + BK, tid, sm);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            continue;
        }
        dual_prefetch_quad<BK, STRIDE, NTH>(c, t, sm, sm.kv_s, tid, k0_reg, k1_reg, k2_reg, k3_reg);
        dual_qk_run<GH, BK, STRIDE, NTH, false, false>(
            qk_op, qk_acc_op, q_bf, q_f32, use_q_bf16, t.nh, tk, (device bfloat *)nullptr,
            sm.kv_s, sm.s_s, tid, k1_reg, k2_reg, k3_reg);
        dual_online_softmax<GH, BK, NTH, true>(sm, t.nh, qscale, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 > t.k_begin) dual_scale_o4(sm, o0, o1, o2, o3);
        dual_pv_reg4<BK, STRIDE, NTH, false>(
            c, t, k0, pv_op, tp, tk, sm.kv_s, sm, tid,
            k0_reg, k1_reg, k2_reg, k3_reg, o0, o1, o2, o3);
    }

    dual_emit_quad<GH, NTH, 32u>(c, t, sm, (threadgroup float *)sm.kv_s, tid, o0, o1, o2, o3);
}
#endif
