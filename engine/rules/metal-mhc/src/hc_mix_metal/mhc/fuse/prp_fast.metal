// Opt-in low-M fused post-mix, RMS-proj, and pre-norm Metal kernels.

template <bool V4> struct MhcVec { using type = float4; };
template <> struct MhcVec<false> { using type = float2; };

template <bool V4>
static inline typename MhcVec<V4>::type mhc_load_v(device const uchar *p, ulong off, uint bf16) {
    if constexpr (V4) return mhc_load4(p, off, bf16);
    else return mhc_load2(p, off, bf16);
}

template <bool V4>
static inline void mhc_store_v(
    device uchar *p, ulong off, typename MhcVec<V4>::type v, uint bf16
) {
    if constexpr (V4) mhc_store4(p, off, v, bf16);
    else mhc_store2(p, off, v, bf16);
}

template <bool V4>
static inline void mhc_store_rtv(
    device uchar *p, ulong off, thread typename MhcVec<V4>::type &v, uint bf16
) {
    if constexpr (V4) mhc_store4_rt(p, off, v, bf16);
    else mhc_store2_rt(p, off, v, bf16);
}

template <bool V4>
static inline typename MhcVec<V4>::type mhc_rt_v(typename MhcVec<V4>::type v) {
    if constexpr (V4) return as_type<float4>(uint4(mhc_pack_bf16_4(v)) << 16u);
    else return as_type<float2>(uint2(mhc_pack_bf16_2(v)) << 16u);
}

static inline void mhc_load_gates(
    device const uchar *post, device const uchar *comb, device const uchar *pre,
    uint row0, uint nr, uint tid, uint tpg, bool load_pre, constant MhcFuseCfg &cfg,
    threadgroup float *sm_c, threadgroup float *sm_p, threadgroup float *sm_q
) {
    uint pb = (cfg.bm >> 2u) & 1u, cb = (cfg.bm >> 3u) & 1u, qb = (cfg.bm >> 7u) & 1u;
    uint rows_pass = tpg >> 4u, gid = tid >> 4u, local = tid & 15u;
    for (uint b = 0u; b < nr; b += rows_pass) {
        uint rl = b + gid, gr = row0 + rl;
        if (cfg.sh_iters > 0u) {
            float v = (rl < nr)
                ? mhc_load1(comb, ulong(gr) * ulong(cfg.sh_stride) + ulong(cfg.sh_off) + local, cb)
                : 0.0f;
            v = mhc_sinkhorn_16(v, cfg.sh_iters, cfg.sh_eps);
            if (rl < nr) sm_c[rl * 16u + (local & 3u) * 4u + (local >> 2u)] = v;
        } else if (rl < nr) {
            sm_c[rl * 16u + local] = mhc_load1(comb, ulong(gr) * 16ul + local, cb);
        }
    }
    uint p_tot = nr * 4u;
    for (uint idx = tid; idx < p_tot; idx += tpg) {
        uint rl = idx >> 2u, pi = idx & 3u, gr = row0 + rl;
        float pv = mhc_load1(post, ulong(gr) * ulong(cfg.post_stride) + ulong(cfg.post_off) + pi, pb);
        sm_p[rl * 4u + pi] = (cfg.post_sig != 0u) ? ((1.0f / (1.0f + exp(-pv))) * cfg.post_scale) : pv;
        if (load_pre) {
            float qv = mhc_load1(pre, ulong(gr) * ulong(cfg.pre_stride) + ulong(cfg.pre_off) + pi, qb);
            sm_q[rl * 4u + pi] = 1.0f / (1.0f + exp(-qv)) + cfg.pre_eps;
        }
    }
}

static inline void mhc_scale_norm(
    device const uchar *norm_w, device uchar *out_norm,
    uint row, float inv_pre, constant MhcFuseCfg &cfg,
    uint2 tg, uint tid, uint2 tpg, uint2 grid
) {
    uint nw_bf = (cfg.bm >> 8u) & 1u, on_bf = (cfg.bm >> 9u) & 1u;
    uint d8 = cfg.dim >> 3u, stride = grid.x * tpg.x, start = tg.x * tpg.x + tid;
    ulong ob = ulong(row) * ulong(cfg.dim);
    for (uint j = start; j < d8; j += stride) {
        ulong off = ulong(j) << 3u;
        float4 v0, v1, g0, g1;
        mhc_load8(out_norm, ob + off, on_bf, v0, v1);
        mhc_load8(norm_w, off, nw_bf, g0, g1);
        mhc_store8(out_norm, ob + off, v0 * inv_pre * g0, v1 * inv_pre * g1, on_bf);
    }
}

template <uint RM, bool V4>
static inline void mhc_1l_proj(
    device const uchar *hyper, device const uchar *y, device const uchar *fn_w,
    device const uchar *scale, device const uchar *base, device uchar *out_proj,
    uint col, uint row0, uint nr, uint tid, constant MhcFuseCfg &cfg,
    threadgroup const float *sm_c, threadgroup const float *sm_p,
    threadgroup float *sm_d, threadgroup float *sm_sq
) {
    using Vec = typename MhcVec<V4>::type;
    constexpr uint SH = V4 ? 2u : 1u;
    uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, wb = (cfg.bm >> 4u) & 1u;
    uint sc_bf = (cfg.bm >> 5u) & 1u, bs_bf = (cfg.bm >> 6u) & 1u;
    uint op_bf = (cfg.bm >> 10u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
    ulong k = ulong(cfg.dim) * 4ul, w_col = ulong(col) * k;
    float d[RM], sq[RM];
    #pragma unroll
    for (uint r = 0u; r < RM; r++) { d[r] = 0.0f; sq[r] = 0.0f; }

    uint nvec = cfg.dim >> SH;
    for (uint j = tid; j < nvec; j += 256u) {
        ulong off = ulong(j) << SH;
        Vec w0 = mhc_load_v<V4>(fn_w, w_col + off, wb);
        Vec w1 = mhc_load_v<V4>(fn_w, w_col + ulong(cfg.dim) + off, wb);
        Vec w2 = mhc_load_v<V4>(fn_w, w_col + 2ul * ulong(cfg.dim) + off, wb);
        Vec w3 = mhc_load_v<V4>(fn_w, w_col + 3ul * ulong(cfg.dim) + off, wb);
        #pragma unroll
        for (uint r = 0u; r < RM; r++) {
            if (RM == 1u || r < nr) {
                ulong gr = ulong(row0 + r), hb0 = gr * k + off;
                Vec yv = mhc_load_v<V4>(y, gr * ulong(cfg.dim) + off, yb);
                Vec h0 = mhc_load_v<V4>(hyper, hb0, hb);
                Vec h1 = mhc_load_v<V4>(hyper, hb0 + cfg.dim, hb);
                Vec h2 = mhc_load_v<V4>(hyper, hb0 + 2ul * cfg.dim, hb);
                Vec h3 = mhc_load_v<V4>(hyper, hb0 + 3ul * cfg.dim, hb);
                #pragma unroll
                for (uint s = 0u; s < 4u; s++) {
                    float ps = sm_p[r * 4u + s];
                    uint cb_i = r * 16u + s * 4u;
                    float c0 = sm_c[cb_i], c1 = sm_c[cb_i + 1u];
                    float c2 = sm_c[cb_i + 2u], c3 = sm_c[cb_i + 3u];
                    Vec ov = fma(ps, yv, fma(c0, h0, fma(c1, h1, fma(c2, h2, c3 * h3))));
                    if (oh_bf != 0u) ov = mhc_rt_v<V4>(ov);
                    Vec ws = (s == 0u) ? w0 : ((s == 1u) ? w1 : ((s == 2u) ? w2 : w3));
                    sq[r] += dot(ov, ov);
                    d[r] += dot(ov, ws);
                }
            }
        }
    }

    uint sg = tid >> 5u, lane = tid & 31u;
    #pragma unroll
    for (uint r = 0u; r < RM; r++) {
        if (RM == 1u || r < nr) {
            float ds = simd_sum(d[r]), ss = simd_sum(sq[r]);
            if (lane == 0u) { sm_d[r * 8u + sg] = ds; sm_sq[r * 8u + sg] = ss; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nr) {
        float d_tot = 0.0f, s_tot = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < 8u; g++) {
            d_tot += sm_d[tid * 8u + g];
            s_tot += sm_sq[tid * 8u + g];
        }
        float inv_mid = rsqrt(s_tot / float(k) + cfg.rms_eps);
        uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
        float sv = mhc_load1(scale, ulong(si), sc_bf);
        float bv = mhc_load1(base, ulong(col), bs_bf);
        mhc_store1(out_proj, ulong(row0 + tid) * 24ul + ulong(col), fma(d_tot * inv_mid, sv, bv), op_bf);
    }
}

// Single-launch role-split fused post-mix, RMS-proj, and pre-norm.
kernel void mhcm_prp_1l(MHCM_PRP_ARGS) {
    threadgroup float sm_c[256], sm_p[64], sm_q[4], sm_d[128], sm_sq[128];
    if (tg.x < cfg.rows) {
        uint row = tg.x;
        uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, pb = (cfg.bm >> 2u) & 1u;
        uint cb = (cfg.bm >> 3u) & 1u, qb = (cfg.bm >> 7u) & 1u, nw_bf = (cfg.bm >> 8u) & 1u;
        uint on_bf = (cfg.bm >> 9u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
        mhc_load_row_gates(
            post, comb, pre, row, tid, pb, cb, qb,
            cfg.post_stride, cfg.post_off, cfg.post_scale, cfg.post_sig,
            cfg.sh_iters, cfg.sh_eps, cfg.sh_stride, cfg.sh_off,
            true, cfg.pre_stride, cfg.pre_off, cfg.pre_eps, sm_c, sm_p, sm_q);
        uint sg = tid >> 5u, lane = tid & 31u, nsg = tpg.x >> 5u, d8 = cfg.dim >> 3u;
        ulong ybase = ulong(row) * ulong(cfg.dim), hbase = ybase * 4ul;
        if (d8 <= tpg.x) {
            mhcm_post_pre_v8<1u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, 1u, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sm_c, sm_p, sm_q, sm_d, tid, tpg.x, sg, lane, nsg);
            return;
        }
        if (d8 <= tpg.x * 2u) {
            mhcm_post_pre_v8<2u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, 1u, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sm_c, sm_p, sm_q, sm_d, tid, tpg.x, sg, lane, nsg);
            return;
        }
        if (d8 <= tpg.x * 3u) {
            mhcm_post_pre_v8<3u>(hyper, y, norm_w, out_norm, out_hyper, hbase, ybase, cfg.dim, d8, 1u, cfg.norm_eps, hb, yb, nw_bf, on_bf, oh_bf, sm_c, sm_p, sm_q, sm_d, tid, tpg.x, sg, lane, nsg);
            return;
        }
        float acc = 0.0f;
        for (uint j = tid; j < d8; j += tpg.x) {
            ulong off = ulong(j) << 3u;
            float4 vp0, vp1;
            mhc_post_step8(hyper, y, out_hyper, hbase + off, ybase + off, cfg.dim, hb, yb, oh_bf, 1u, sm_c, sm_p, sm_q, true, vp0, vp1);
            acc += dot(vp0, vp0) + dot(vp1, vp1);
            mhc_store8(out_norm, ybase + off, vp0, vp1, on_bf);
        }
        float inv = rsqrt(mhc_group_sum(acc, sm_d, sg, lane, nsg) / float(cfg.dim) + cfg.norm_eps);
        for (uint j = tid; j < d8; j += tpg.x) {
            ulong off = ulong(j) << 3u;
            float4 v0, v1, g0, g1;
            mhc_load8(out_norm, ybase + off, on_bf, v0, v1);
            mhc_load8(norm_w, off, nw_bf, g0, g1);
            mhc_store8(out_norm, ybase + off, v0 * inv * g0, v1 * inv * g1, on_bf);
        }
        return;
    }

    uint idx = tg.x - cfg.rows, col = idx % 24u, rt = idx / 24u, rm = cfg.ks, row0 = rt * rm;
    if (row0 >= cfg.rows) return;
    uint nr = min(rm, cfg.rows - row0);
    mhc_load_gates(post, comb, pre, row0, nr, tid, 256u, false, cfg, sm_c, sm_p, sm_p);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rm == 1u) {
        mhc_1l_proj<1u, true>(hyper, y, fn_w, scale, base, out_proj, col, row0, nr, tid, cfg, sm_c, sm_p, sm_d, sm_sq);
    } else if (rm == 4u) {
        mhc_1l_proj<4u, true>(hyper, y, fn_w, scale, base, out_proj, col, row0, nr, tid, cfg, sm_c, sm_p, sm_d, sm_sq);
    } else if (rm == 8u) {
        mhc_1l_proj<8u, true>(hyper, y, fn_w, scale, base, out_proj, col, row0, nr, tid, cfg, sm_c, sm_p, sm_d, sm_sq);
    } else {
        mhc_1l_proj<16u, false>(hyper, y, fn_w, scale, base, out_proj, col, row0, nr, tid, cfg, sm_c, sm_p, sm_d, sm_sq);
    }
}

static inline void mhc_skf_finish(
    device const uchar *scale, device const uchar *base,
    device const uchar *norm_w, device uchar *out_norm,
    device uchar *out_proj, device const float *scratch,
    constant MhcFuseCfg &cfg, uint2 tg, uint tid, uint2 tpg, uint2 grid
) {
    uint row = tg.y;
    if (row >= cfg.rows) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint sc_bf = (cfg.bm >> 5u) & 1u, bs_bf = (cfg.bm >> 6u) & 1u, op_bf = (cfg.bm >> 10u) & 1u;
    uint stride = (cfg.rows * 8u + 31u) & ~31u;
    ulong row_off = ulong(row) * 8ul;
    float sp_acc = 0.0f;
    for (uint s = lane; s < cfg.ks; s += 32u) {
        sp_acc += scratch[ulong(s) * ulong(stride) + row_off + 5u];
    }
    float inv_pre = rsqrt(simd_sum(sp_acc) / float(cfg.dim) + cfg.norm_eps);

    if (tg.x == 0u) {
        float sm_acc = 0.0f;
        for (uint s = lane; s < cfg.ks; s += 32u) {
            sm_acc += scratch[ulong(s) * ulong(stride) + row_off + 4u];
        }
        float inv_mid = rsqrt(simd_sum(sm_acc) / float(4u * cfg.dim) + cfg.rms_eps);
        for (uint cg = sg; cg < 6u; cg += 4u) {
            float4 d4 = float4(0.0f);
            ulong cg_base = ulong(cg) * ulong(cfg.ks) * ulong(stride) + row_off;
            for (uint s = lane; s < cfg.ks; s += 32u) {
                d4 += *(device const float4 *)(scratch + cg_base + ulong(s) * ulong(stride));
            }
            float v0 = simd_sum(d4.x), v1 = simd_sum(d4.y);
            float v2 = simd_sum(d4.z), v3 = simd_sum(d4.w);
            if (lane < 4u) {
                uint col = cg * 4u + lane;
                float dt = (lane == 0u) ? v0 : ((lane == 1u) ? v1 : ((lane == 2u) ? v2 : v3));
                uint si = (col < 4u) ? 0u : ((col < 8u) ? 1u : 2u);
                float sv = mhc_load1(scale, ulong(si), sc_bf);
                float bv = mhc_load1(base, ulong(col), bs_bf);
                mhc_store1(out_proj, ulong(row) * 24ul + ulong(col), fma(dt * inv_mid, sv, bv), op_bf);
            }
        }
    }
    mhc_scale_norm(norm_w, out_norm, row, inv_pre, cfg, tg, tid, tpg, grid);
}

template <bool V4>
static inline void mhc_skf_rows(
    device const uchar *hyper, device const uchar *y,
    device uchar *out_norm, device uchar *out_hyper, device float *scratch,
    ulong off, ulong sc_base, uint cg, uint sg, uint lane, bool first,
    typename MhcVec<V4>::type w0, typename MhcVec<V4>::type w1,
    typename MhcVec<V4>::type w2, typename MhcVec<V4>::type w3,
    constant MhcFuseCfg &cfg, threadgroup const float *sm_c,
    threadgroup const float *sm_p, threadgroup const float *sm_q
) {
    using Vec = typename MhcVec<V4>::type;
    uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u;
    uint on_bf = (cfg.bm >> 9u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
    ulong k = ulong(cfg.dim) * 4ul;
    bool writer = (cg == 0u && sg == 0u);
    for (uint r = 0u; r < cfg.rows; r++) {
        ulong hb0 = ulong(r) * k + off;
        Vec yv = mhc_load_v<V4>(y, ulong(r) * ulong(cfg.dim) + off, yb);
        Vec h0 = mhc_load_v<V4>(hyper, hb0, hb);
        Vec h1 = mhc_load_v<V4>(hyper, hb0 + cfg.dim, hb);
        Vec h2 = mhc_load_v<V4>(hyper, hb0 + 2ul * cfg.dim, hb);
        Vec h3 = mhc_load_v<V4>(hyper, hb0 + 3ul * cfg.dim, hb);
        Vec vp = Vec(0.0f);
        float d = 0.0f, sq_mid = 0.0f, sq_pre = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; s++) {
            float ps = sm_p[r * 4u + s];
            uint cb_i = r * 16u + s * 4u;
            float c0 = sm_c[cb_i], c1 = sm_c[cb_i + 1u];
            float c2 = sm_c[cb_i + 2u], c3 = sm_c[cb_i + 3u];
            Vec ov = fma(ps, yv, fma(c0, h0, fma(c1, h1, fma(c2, h2, c3 * h3))));
            if (writer) {
                mhc_store_rtv<V4>(out_hyper, (ulong(r) * 4ul + s) * ulong(cfg.dim) + off, ov, oh_bf);
                sq_mid += dot(ov, ov);
                vp = fma(sm_q[r * 4u + s], ov, vp);
            } else if (oh_bf != 0u) {
                ov = mhc_rt_v<V4>(ov);
            }
            Vec ws = (s == 0u) ? w0 : ((s == 1u) ? w1 : ((s == 2u) ? w2 : w3));
            d += dot(ov, ws);
        }
        if (writer) {
            sq_pre = dot(vp, vp);
            mhc_store_v<V4>(out_norm, ulong(r) * ulong(cfg.dim) + off, vp, on_bf);
        }
        float ds = simd_sum(d);
        if (lane == 0u) {
            ulong slot = sc_base + ulong(r) * 8ul;
            if (first) scratch[slot + sg] = ds;
            else scratch[slot + sg] += ds;
        }
        if (writer) {
            float sm_s = simd_sum(sq_mid), sp_s = simd_sum(sq_pre);
            if (lane == 0u) {
                ulong slot = sc_base + ulong(r) * 8ul;
                if (first) { scratch[slot + 4u] = sm_s; scratch[slot + 5u] = sp_s; }
                else { scratch[slot + 4u] += sm_s; scratch[slot + 5u] += sp_s; }
            }
        }
    }
}

template <bool V4>
static inline void mhc_skf_body(
    device const uchar *hyper, device const uchar *y, device const uchar *post,
    device const uchar *comb, device const uchar *fn_w, device const uchar *pre,
    device uchar *out_norm, device uchar *out_hyper, device float *scratch,
    constant MhcFuseCfg &cfg, threadgroup float *sm_c, threadgroup float *sm_p,
    threadgroup float *sm_q, uint bx, uint cg, uint tid
) {
    using Vec = typename MhcVec<V4>::type;
    constexpr uint CW = V4 ? 128u : 64u;
    constexpr ulong VS = V4 ? 4ul : 2ul;
    if (bx * CW >= cfg.dim) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint wb = (cfg.bm >> 4u) & 1u, col = cg * 4u + sg;
    uint stride = (cfg.rows * 8u + 31u) & ~31u;
    ulong k = ulong(cfg.dim) * 4ul, w_col = ulong(col) * k;
    ulong sc_base = (ulong(cg) * ulong(cfg.ks) + ulong(bx)) * ulong(stride);

    bool one_trip = (ulong(cfg.ks) * ulong(CW) >= ulong(cfg.dim));
    Vec w0 = Vec(0.0f), w1 = Vec(0.0f), w2 = Vec(0.0f), w3 = Vec(0.0f);
    if (one_trip) {
        ulong off = ulong(bx * CW) + ulong(lane) * VS;
        w0 = mhc_load_v<V4>(fn_w, w_col + off, wb);
        w1 = mhc_load_v<V4>(fn_w, w_col + ulong(cfg.dim) + off, wb);
        w2 = mhc_load_v<V4>(fn_w, w_col + 2ul * ulong(cfg.dim) + off, wb);
        w3 = mhc_load_v<V4>(fn_w, w_col + 3ul * ulong(cfg.dim) + off, wb);
    }
    mhc_load_gates(post, comb, pre, 0u, cfg.rows, tid, 128u, cg == 0u, cfg, sm_c, sm_p, sm_q);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (one_trip) {
        ulong off = ulong(bx * CW) + ulong(lane) * VS;
        mhc_skf_rows<V4>(hyper, y, out_norm, out_hyper, scratch, off, sc_base, cg, sg, lane, true, w0, w1, w2, w3, cfg, sm_c, sm_p, sm_q);
        return;
    }
    for (uint d0 = bx * CW; d0 < cfg.dim; d0 += cfg.ks * CW) {
        bool first = (d0 == bx * CW);
        ulong off = ulong(d0) + ulong(lane) * VS;
        w0 = mhc_load_v<V4>(fn_w, w_col + off, wb);
        w1 = mhc_load_v<V4>(fn_w, w_col + ulong(cfg.dim) + off, wb);
        w2 = mhc_load_v<V4>(fn_w, w_col + 2ul * ulong(cfg.dim) + off, wb);
        w3 = mhc_load_v<V4>(fn_w, w_col + 3ul * ulong(cfg.dim) + off, wb);
        mhc_skf_rows<V4>(hyper, y, out_norm, out_hyper, scratch, off, sc_base, cg, sg, lane, first, w0, w1, w2, w3, cfg, sm_c, sm_p, sm_q);
    }
}

// High-occupancy barrier-free split-K SIMT fused post-mix, RMS-proj, pre-norm.
kernel void mhcm_prp_skf(MHCM_PRP_ARGS) {
    threadgroup float sm_c[1024], sm_p[256], sm_q[256];
    if (cfg.phase != 0u) {
        mhc_skf_finish(scale, base, norm_w, out_norm, out_proj, scratch, cfg, tg, tid, tpg, grid);
        return;
    }
    if (tg.y >= 6u || cfg.rows == 0u) return;
    if ((cfg.dim & 127u) == 0u) {
        mhc_skf_body<true>(hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg, sm_c, sm_p, sm_q, tg.x, tg.y, tid);
    } else {
        mhc_skf_body<false>(hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg, sm_c, sm_p, sm_q, tg.x, tg.y, tid);
    }
}

#if __METAL_VERSION__ >= 400
using MhcNax32A16 = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>;
using MhcNax32A32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>;
using MhcNax32B = tensor<threadgroup bfloat, extents<int32_t, 32, 24>, tensor_inline>;

static inline void mhc_naxf_finish(
    device const uchar *scale, device const uchar *base,
    device const uchar *norm_w, device uchar *out_norm,
    device uchar *out_proj, device const float *scratch,
    constant MhcFuseCfg &cfg, threadgroup float *sm_red,
    uint2 tg, uint tid, uint2 tpg, uint2 grid
) {
    uint row = tg.y;
    if (row >= cfg.rows) return;
    uint sg = tid >> 5u, lane = tid & 31u;
    uint sc_bf = (cfg.bm >> 5u) & 1u, bs_bf = (cfg.bm >> 6u) & 1u, op_bf = (cfg.bm >> 10u) & 1u;
    ulong row_base = ulong(row) * ulong(cfg.ks) * 32ul;
    float sp_acc = 0.0f;
    for (uint s = lane; s < cfg.ks; s += 32u) {
        sp_acc += scratch[row_base + ulong(s) * 32ul + 25u];
    }
    float inv_pre = rsqrt(simd_sum(sp_acc) / float(cfg.dim) + cfg.norm_eps);

    if (tg.x == 0u) {
        float acc_c = 0.0f;
        if (lane < 25u) {
            for (uint s = sg; s < cfg.ks; s += 4u) {
                acc_c += scratch[row_base + ulong(s) * 32ul + lane];
            }
        }
        sm_red[sg * 32u + lane] = acc_c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = sm_red[lane] + sm_red[32u + lane] + sm_red[64u + lane] + sm_red[96u + lane];
            float sm_tot = simd_broadcast(v, ushort(24u));
            float inv_mid = rsqrt(sm_tot / float(4u * cfg.dim) + cfg.rms_eps);
            if (lane < 24u) {
                uint si = (lane < 4u) ? 0u : ((lane < 8u) ? 1u : 2u);
                float sv = mhc_load1(scale, ulong(si), sc_bf);
                float bv = mhc_load1(base, ulong(lane), bs_bf);
                mhc_store1(out_proj, ulong(row) * 24ul + ulong(lane), fma(v * inv_mid, sv, bv), op_bf);
            }
        }
    }
    mhc_scale_norm(norm_w, out_norm, row, inv_pre, cfg, tg, tid, tpg, grid);
}

static inline void mhc_naxf_wload(
    device const uchar *fn_w, uint dim, uint d0, uint s, uint wr, uint wc, uint tid,
    thread float4 &fw0, thread float4 &fw1
) {
    ulong k = ulong(dim) * 4ul;
    device const float *wp = (device const float *)fn_w + ulong(s) * ulong(dim) + d0 + wc;
    fw0 = *(device const float4 *)(wp + ulong(wr) * k);
    fw1 = (tid < 64u) ? *(device const float4 *)(wp + ulong(wr + 16u) * k) : float4(0.0f);
}

static inline void mhc_naxf_wput(
    threadgroup bfloat *wb_s, uint wr, uint wc, uint tid, float4 fw0, float4 fw1
) {
    *(threadgroup bfloat4 *)(wb_s + wr * 40u + wc) = bfloat4(fw0);
    if (tid < 64u) *(threadgroup bfloat4 *)(wb_s + (wr + 16u) * 40u + wc) = bfloat4(fw1);
}

static inline void mhc_naxf_row(
    device const uchar *hyper, device const uchar *y, device uchar *out_hyper,
    uint r, uint rl, uint d0, uint s, uint lc, constant MhcFuseCfg &cfg,
    threadgroup const float *sm_c, threadgroup const float *sm_p,
    threadgroup const float *sm_q, threadgroup bfloat *xs_s,
    thread float &sq_mid, thread float4 &vp
) {
    float4 ov = float4(0.0f);
    if (r < cfg.rows) {
        uint hb = (cfg.bm >> 0u) & 1u, yb = (cfg.bm >> 1u) & 1u, oh_bf = (cfg.bm >> 11u) & 1u;
        ulong k = ulong(cfg.dim) * 4ul, off = ulong(d0 + lc), hb0 = ulong(r) * k + off;
        float4 yv = mhc_load4(y, ulong(r) * ulong(cfg.dim) + off, yb);
        float4 h0 = mhc_load4(hyper, hb0, hb);
        float4 h1 = mhc_load4(hyper, hb0 + cfg.dim, hb);
        float4 h2 = mhc_load4(hyper, hb0 + 2ul * cfg.dim, hb);
        float4 h3 = mhc_load4(hyper, hb0 + 3ul * cfg.dim, hb);
        float ps = sm_p[r * 4u + s], qs = sm_q[r * 4u + s];
        uint cb_i = r * 16u + s * 4u;
        float c0 = sm_c[cb_i], c1 = sm_c[cb_i + 1u];
        float c2 = sm_c[cb_i + 2u], c3 = sm_c[cb_i + 3u];
        ov = fma(ps, yv, fma(c0, h0, fma(c1, h1, fma(c2, h2, c3 * h3))));
        mhc_store4_rt(out_hyper, (ulong(r) * 4ul + s) * ulong(cfg.dim) + off, ov, oh_bf);
        sq_mid += dot(ov, ov);
        vp = fma(qs, ov, vp);
    }
    *(threadgroup bfloat4 *)(xs_s + rl * 40u + lc) = bfloat4(ov);
}

static inline void mhc_naxf_sq(
    device float *scratch, uint r, uint bx, uint tid, uint ks, uint rows, float sq_mid, float sq_pre
) {
    for (uint sh = 1u; sh < 8u; sh <<= 1u) {
        sq_mid += simd_shuffle_xor(sq_mid, sh);
        sq_pre += simd_shuffle_xor(sq_pre, sh);
    }
    if ((tid & 7u) == 0u && r < rows) {
        ulong sb = (ulong(r) * ulong(ks) + ulong(bx)) * 32ul;
        scratch[sb + 24u] = sq_mid;
        scratch[sb + 25u] = sq_pre;
    }
}

template <bool W_BF16, uint BM, typename TgA, typename Op, typename Acc>
static inline void mhc_naxf_run(
    thread Op &op, thread Acc &acc, threadgroup bfloat *xs_s,
    threadgroup bfloat *wb_s, device const uchar *fn_w, uint dim, uint d0, uint s
) {
    TgA ta(xs_s, extents<int32_t, 32, int(BM)>(), array<int32_t, 2>({1, 40}));
    if constexpr (W_BF16) {
        ulong k = ulong(dim) * 4ul;
        MhcNaxDevB tb((device bfloat *)fn_w + ulong(s) * ulong(dim) + d0,
                      dextents<int32_t, 2>(32, 24), array<int32_t, 2>({1, int(k)}));
        op.run(ta, tb, acc);
    } else {
        MhcNax32B tb(wb_s, extents<int32_t, 32, 24>(), array<int32_t, 2>({1, 40}));
        op.run(ta, tb, acc);
    }
}

template <typename Acc>
static inline void mhc_naxf_store(
    thread Acc &acc, device float *scratch, uint row_off, uint bx, uint ks, uint rows
) {
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto at = acc.get_multidimensional_index(i);
        uint col = uint(at[0]), row = row_off + uint(at[1]);
        if (col < 24u && row < rows) {
            scratch[(ulong(row) * ulong(ks) + ulong(bx)) * 32ul + col] = acc[i];
        }
    }
}

template <bool W_BF16, uint BM, typename TgA, typename MatB>
static inline void mhc_naxf_one(
    device const uchar *hyper, device const uchar *y, device const uchar *post,
    device const uchar *comb, device const uchar *fn_w, device const uchar *pre,
    device uchar *out_norm, device uchar *out_hyper, device float *scratch,
    constant MhcFuseCfg &cfg, threadgroup float *sm_c, threadgroup float *sm_p,
    threadgroup float *sm_q, threadgroup bfloat *xs, threadgroup bfloat *ws_buf,
    uint bx, uint tid
) {
    if (bx * 32u >= cfg.dim || cfg.rows == 0u) return;
    uint on_bf = (cfg.bm >> 9u) & 1u;
    uint lr = tid >> 3u, lc = (tid & 7u) * 4u, wr = tid >> 3u, wc = (tid & 7u) * 4u;

    float4 fw0 = float4(0.0f), fw1 = float4(0.0f);
    if constexpr (!W_BF16) mhc_naxf_wload(fn_w, cfg.dim, bx * 32u, 0u, wr, wc, tid, fw0, fw1);
    mhc_load_gates(post, comb, pre, 0u, cfg.rows, tid, 128u, true, cfg, sm_c, sm_p, sm_q);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        int(BM), 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<TgA, MatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    float sq_m0 = 0.0f, sq_p0 = 0.0f, sq_m1 = 0.0f, sq_p1 = 0.0f;
    uint step = 0u;
    for (uint d0 = bx * 32u; d0 < cfg.dim; d0 += cfg.ks * 32u) {
        float4 vp0 = float4(0.0f), vp1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s, ++step) {
            uint cur = step & 1u;
            threadgroup bfloat *xs_c = xs + cur * (BM * 40u);
            threadgroup bfloat *wb_c = ws_buf + cur * (24u * 40u);
            mhc_naxf_row(hyper, y, out_hyper, lr, lr, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs_c, sq_m0, vp0);
            if constexpr (BM == 32u) {
                mhc_naxf_row(hyper, y, out_hyper, lr + 16u, lr + 16u, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs_c, sq_m1, vp1);
            }
            if constexpr (!W_BF16) mhc_naxf_wput(wb_c, wr, wc, tid, fw0, fw1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (!W_BF16) {
                uint d0_n = (s < 3u) ? d0 : (d0 + cfg.ks * 32u);
                uint s_n = (s < 3u) ? (s + 1u) : 0u;
                if (d0_n < cfg.dim) mhc_naxf_wload(fn_w, cfg.dim, d0_n, s_n, wr, wc, tid, fw0, fw1);
            }
            mhc_naxf_run<W_BF16, BM, TgA>(op, acc, xs_c, wb_c, fn_w, cfg.dim, d0, s);
        }
        if (lr < cfg.rows) {
            sq_p0 += dot(vp0, vp0);
            mhc_store4(out_norm, ulong(lr) * ulong(cfg.dim) + ulong(d0 + lc), vp0, on_bf);
        }
        if constexpr (BM == 32u) {
            if (lr + 16u < cfg.rows) {
                sq_p1 += dot(vp1, vp1);
                mhc_store4(out_norm, ulong(lr + 16u) * ulong(cfg.dim) + ulong(d0 + lc), vp1, on_bf);
            }
        }
    }
    mhc_naxf_store(acc, scratch, 0u, bx, cfg.ks, cfg.rows);
    mhc_naxf_sq(scratch, lr, bx, tid, cfg.ks, cfg.rows, sq_m0, sq_p0);
    if constexpr (BM == 32u) {
        mhc_naxf_sq(scratch, lr + 16u, bx, tid, cfg.ks, cfg.rows, sq_m1, sq_p1);
    }
}

template <bool W_BF16, typename MatB>
static inline void mhc_naxf_two(
    device const uchar *hyper, device const uchar *y, device const uchar *post,
    device const uchar *comb, device const uchar *fn_w, device const uchar *pre,
    device uchar *out_norm, device uchar *out_hyper, device float *scratch,
    constant MhcFuseCfg &cfg, threadgroup float *sm_c, threadgroup float *sm_p,
    threadgroup float *sm_q, threadgroup bfloat *xs, threadgroup bfloat *ws_buf,
    uint bx, uint tid
) {
    if (bx * 32u >= cfg.dim || cfg.rows == 0u) return;
    uint on_bf = (cfg.bm >> 9u) & 1u;
    uint lr = tid >> 3u, lc = (tid & 7u) * 4u, wr = tid >> 3u, wc = (tid & 7u) * 4u;

    float4 fw0 = float4(0.0f), fw1 = float4(0.0f);
    if constexpr (!W_BF16) mhc_naxf_wload(fn_w, cfg.dim, bx * 32u, 0u, wr, wc, tid, fw0, fw1);
    mhc_load_gates(post, comb, pre, 0u, cfg.rows, tid, 128u, true, cfg, sm_c, sm_p, sm_q);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc0 = op.template get_destination_cooperative_tensor<MhcNax32A32, MatB, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<MhcNax32A32, MatB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    float sm0 = 0.0f, sp0 = 0.0f, sm1 = 0.0f, sp1 = 0.0f;
    float sm2 = 0.0f, sp2 = 0.0f, sm3 = 0.0f, sp3 = 0.0f;
    uint step = 0u;
    for (uint d0 = bx * 32u; d0 < cfg.dim; d0 += cfg.ks * 32u) {
        float4 vp0 = float4(0.0f), vp1 = float4(0.0f), vp2 = float4(0.0f), vp3 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s, ++step) {
            uint cur = step & 1u;
            threadgroup bfloat *xs0 = xs, *xs1 = xs + 32u * 40u;
            threadgroup bfloat *wb_c = ws_buf + cur * (24u * 40u);
            mhc_naxf_row(hyper, y, out_hyper, lr, lr, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs0, sm0, vp0);
            mhc_naxf_row(hyper, y, out_hyper, lr + 16u, lr + 16u, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs0, sm1, vp1);
            if constexpr (!W_BF16) mhc_naxf_wput(wb_c, wr, wc, tid, fw0, fw1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            mhc_naxf_row(hyper, y, out_hyper, lr + 32u, lr, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs1, sm2, vp2);
            mhc_naxf_row(hyper, y, out_hyper, lr + 48u, lr + 16u, d0, s, lc, cfg, sm_c, sm_p, sm_q, xs1, sm3, vp3);
            mhc_naxf_run<W_BF16, 32u, MhcNax32A32>(op, acc0, xs0, wb_c, fn_w, cfg.dim, d0, s);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if constexpr (!W_BF16) {
                uint d0_n = (s < 3u) ? d0 : (d0 + cfg.ks * 32u);
                uint s_n = (s < 3u) ? (s + 1u) : 0u;
                if (d0_n < cfg.dim) mhc_naxf_wload(fn_w, cfg.dim, d0_n, s_n, wr, wc, tid, fw0, fw1);
            }
            mhc_naxf_run<W_BF16, 32u, MhcNax32A32>(op, acc1, xs1, wb_c, fn_w, cfg.dim, d0, s);
        }
        if (lr < cfg.rows) { sp0 += dot(vp0, vp0); mhc_store4(out_norm, ulong(lr) * ulong(cfg.dim) + ulong(d0 + lc), vp0, on_bf); }
        if (lr + 16u < cfg.rows) { sp1 += dot(vp1, vp1); mhc_store4(out_norm, ulong(lr + 16u) * ulong(cfg.dim) + ulong(d0 + lc), vp1, on_bf); }
        if (lr + 32u < cfg.rows) { sp2 += dot(vp2, vp2); mhc_store4(out_norm, ulong(lr + 32u) * ulong(cfg.dim) + ulong(d0 + lc), vp2, on_bf); }
        if (lr + 48u < cfg.rows) { sp3 += dot(vp3, vp3); mhc_store4(out_norm, ulong(lr + 48u) * ulong(cfg.dim) + ulong(d0 + lc), vp3, on_bf); }
    }
    mhc_naxf_store(acc0, scratch, 0u, bx, cfg.ks, cfg.rows);
    mhc_naxf_store(acc1, scratch, 32u, bx, cfg.ks, cfg.rows);
    mhc_naxf_sq(scratch, lr, bx, tid, cfg.ks, cfg.rows, sm0, sp0);
    mhc_naxf_sq(scratch, lr + 16u, bx, tid, cfg.ks, cfg.rows, sm1, sp1);
    mhc_naxf_sq(scratch, lr + 32u, bx, tid, cfg.ks, cfg.rows, sm2, sp2);
    mhc_naxf_sq(scratch, lr + 48u, bx, tid, cfg.ks, cfg.rows, sm3, sp3);
}

#define MHC_NAXF_ONE_KERNEL(NAME, WBF, BM, TGA, MATB, WBUF_LEN) \
    kernel void NAME(MHCM_PRP_ARGS) { \
        threadgroup float sm_c[(BM) * 16u], sm_p[(BM) * 4u], sm_q[(BM) * 4u]; \
        threadgroup bfloat xs[2u * (BM) * 40u], ws_buf[WBUF_LEN]; \
        if (cfg.phase != 0u) { \
            mhc_naxf_finish(scale, base, norm_w, out_norm, out_proj, scratch, cfg, sm_c, tg, tid, tpg, grid); \
            return; \
        } \
        mhc_naxf_one<WBF, BM, TGA, MATB>(hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg, sm_c, sm_p, sm_q, xs, ws_buf, tg.x, tid); \
    }

#define MHC_NAXF_TWO_KERNEL(NAME, WBF, MATB, WBUF_LEN) \
    kernel void NAME(MHCM_PRP_ARGS) { \
        threadgroup float sm_c[1024], sm_p[256], sm_q[256]; \
        threadgroup bfloat xs[2u * 32u * 40u], ws_buf[WBUF_LEN]; \
        if (cfg.phase != 0u) { \
            mhc_naxf_finish(scale, base, norm_w, out_norm, out_proj, scratch, cfg, sm_c, tg, tid, tpg, grid); \
            return; \
        } \
        mhc_naxf_two<WBF, MATB>(hyper, y, post, comb, fn_w, pre, out_norm, out_hyper, scratch, cfg, sm_c, sm_p, sm_q, xs, ws_buf, tg.x, tid); \
    }

MHC_NAXF_ONE_KERNEL(mhcm_prp_n16f, false, 16u, MhcNax32A16, MhcNax32B, 2u * 24u * 40u)
MHC_NAXF_ONE_KERNEL(mhcm_prp_n16b, true, 16u, MhcNax32A16, MhcNaxDevB, 1u)
MHC_NAXF_ONE_KERNEL(mhcm_prp_n32f, false, 32u, MhcNax32A32, MhcNax32B, 2u * 24u * 40u)
MHC_NAXF_ONE_KERNEL(mhcm_prp_n32b, true, 32u, MhcNax32A32, MhcNaxDevB, 1u)
MHC_NAXF_TWO_KERNEL(mhcm_prp_n64f, false, MhcNax32B, 2u * 24u * 40u)
MHC_NAXF_TWO_KERNEL(mhcm_prp_n64b, true, MhcNaxDevB, 1u)
#endif
