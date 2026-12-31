//! Bit-exact parity, negative validation, and host-staging timing tests for MongrelKV I/O.

use crate::bounded_io::encode_row;
use crate::bounded_kv::RopeSpec;
use crate::mongrel::{AttnLayer, DeltaLayer, MixerKind, MongrelPlan, SsmLayer};
use crate::mongrel_io::{hydrate_slot, transpose_state};
use mongrelkv::{
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
    HybridEnvelope, HybridFamily, HybridRecurrentQuant, KvQuantKind, MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_KV, MkkvLayer,
    MkkvPage, MongrelKvScope, PageFormat, PageSecurityPolicy, PartialRopeDeltaTable, Qwen4GdnState,
    Qwen4Header, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage, RopeStyle,
    dequantize_hybrid_kv_to_f32, dequantize_mkkv_layer_to_f32, encode_mkkv_v1, encode_mkkv_v2,
    quantize_f32_to_f16_bytes, quantize_f32_to_q8_0_bytes, quantize_mkkv_tensor, sha256_bytes,
    sha256_hex,
};
use std::time::Instant;
use tessera_engine_hooks::{
    MongrelConfig, MongrelPage, MongrelPayload, MongrelRequest, SwaPolicy, verify_bytes,
};
use tessera_graph::{DType, Pairs};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, FP8_FORM, Load, U32_FORM};
use tessera_lower::{KeptInfo, Plan, Slot};
use tessera_mem::Buffer;
use tessera_run::testing::{host, lockstep};
use tessera_run::{Held, Run};
use tessera_testkit::TestBuf;

fn synth_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let bits = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as u32;
        let u = (bits as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn make_kv_runner(
    form: &'static dyn Load,
    context: usize,
    page_rows: usize,
    interleaved: bool,
    slots: usize,
    layer_geoms: &[(u32, usize, usize)], // (layer_id, kv_heads, head_dim)
) -> (Box<dyn Run>, MongrelPlan) {
    let mut plan = Plan::default();
    let mut attn = Vec::new();
    let mut mixers = Vec::new();
    let mut next_kept = 0u32;
    let mut buf_id = 0u32;

    for &(lid, kv_heads, head_dim) in layer_geoms {
        let width = kv_heads * head_dim;
        let elems = slots * context * width;
        let info = KeptInfo {
            slots: slots as u32,
            context: context as u32,
            width: width as u32,
            interleaved,
            page_rows: page_rows as u32,
            sparse: false,
            replicated: false,
        };
        let k_kept = next_kept;
        let v_kept = next_kept + 1;
        next_kept += 2;
        for kid in [k_kept, v_kept] {
            let slot = Slot {
                form,
                ..Slot::floats(buf_id, elems)
            };
            plan.kept.push((kid, slot));
            plan.kept_info.push(info);
            plan.buffers.push(form.bytes(elems));
            plan.zones.push(0);
            buf_id += 1;
        }
        let ai = attn.len();
        attn.push(AttnLayer {
            layer_id: lid,
            k_kept,
            v_kept,
            shared_from: None,
            is_global: true,
            swa_window: None,
            kv_heads,
            k_head_dim: head_dim,
            v_head_dim: head_dim,
            rope: Some(RopeSpec {
                offset: 0,
                width: head_dim,
                turned: (head_dim / 4).max(2),
                theta: 1_000_000.0,
                pairs: Pairs::Halves,
                mrope: None,
            }),
        });
        mixers.push(MixerKind::Attn(ai));
    }

    if page_rows < context && !interleaved {
        let pages_per_slot = context.div_ceil(page_rows);
        let total_pages = slots * pages_per_slot;
        plan.table = Some(Slot {
            form: U32_FORM,
            ..Slot::floats(buf_id, total_pages)
        });
        plan.buffers.push(total_pages * 4);
        plan.zones.push(0);
    }

    let mut runner = lockstep(plan.clone(), &host()).unwrap();
    *runner.held_mut() = Held::default();
    let table_buf = plan.table.map(|t| t.buffer);
    let total_pages = plan.table.map_or(0, |t| t.len);
    let mut b_idx = 0u32;
    runner
        .held_mut()
        .bind(&plan, |z, n, _| {
            let cur = b_idx;
            b_idx += 1;
            let mut bytes = vec![0u8; n];
            if table_buf == Some(cur) {
                for (p, chunk) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let phys = (total_pages - 1 - p) as u32;
                    *chunk = phys.to_le_bytes();
                }
            }
            Ok(Buffer::new(z, TestBuf::new(bytes, true)))
        })
        .unwrap();

    let mplan = MongrelPlan {
        mixers,
        attn,
        delta: Vec::new(),
        ssm: Vec::new(),
        swa_rewritten: true,
        has_qsa: false,
        has_other_state: false,
        context,
    };
    (runner, mplan)
}

#[allow(clippy::too_many_arguments)]
fn ref_encode_rows(
    vals: &[f32],
    fmt: DType,
    width: usize,
    n_tokens: usize,
    pos0: usize,
    seq_slot: usize,
    info: &KeptInfo,
    table: Option<&[u32]>,
    total_bytes: usize,
) -> Vec<u8> {
    let rb = width * fmt.bytes();
    let mut expected = vec![0u8; total_bytes];
    for t in 0..n_tokens {
        let pos = pos0 + t;
        let phys = if let Some(tbl) = table
            && !info.interleaved
            && info.page_rows < info.context
        {
            let page = info.page_rows as usize;
            let pps = (info.context as usize).div_ceil(page);
            let entry = (tbl[seq_slot * pps + pos / page] & 0x3fff_ffff) as usize;
            entry * page + (pos % page)
        } else if info.interleaved {
            pos * info.slots as usize + seq_slot
        } else {
            seq_slot * info.context as usize + pos
        };
        let off = phys * rb;
        encode_row(
            &vals[t * width..(t + 1) * width],
            fmt,
            &mut expected[off..off + rb],
        );
    }
    expected
}

fn make_mkkv_page(
    quants: &[KvQuantKind; 4],
    mixed_v2: bool,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
    pos_offset: u32,
    captured_origin: u32,
) -> MongrelPage {
    let ids = [5u16, 11, 17, 23];
    let elems = (n_tokens as usize) * (n_kv_heads as usize) * (head_dim as usize);
    let mut layers = Vec::with_capacity(4);
    for (idx, (&lid, &q)) in ids.iter().zip(quants.iter()).enumerate() {
        let k_src = synth_f32(1000 + idx as u64 * 13, elems, 3.5);
        let v_src = synth_f32(2000 + idx as u64 * 17, elems, 3.5);
        let (kd, ks) = quantize_mkkv_tensor(&k_src, q).unwrap();
        let (vd, vs) = quantize_mkkv_tensor(&v_src, q).unwrap();
        layers.push(MkkvLayer {
            layer_id: lid,
            head_dim,
            is_global: true,
            quant: if mixed_v2 { Some(q) } else { None },
            k_data: kd,
            v_data: vd,
            k_scales_f16: ks,
            v_scales_f16: vs,
        });
    }
    let mkkv = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: quants[0],
        group_size: if mixed_v2 { 0 } else { quants[0].group_size() },
        n_tokens,
        n_kv_heads,
        is_mixed_v2: mixed_v2,
        layers,
    };
    MongrelPage {
        format: PageFormat::Mkkv,
        page_sha256: "a".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "a".repeat(64)),
        pos_offset,
        captured_origin,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: None,
        swa_policy: SwaPolicy::CompactSkip,
        manifest: None,
        payload: std::sync::Arc::new(MongrelPayload::Mkkv(mkkv)),
    }
}

#[test]
fn mkkv_bit_exact_parity_all_quants_dtypes_and_offsets() {
    let context = 96;
    let n_tokens = 36u32;
    let n_kv_heads = 2u16;
    let head_dim = 64u16;
    let geoms = [
        (5u32, n_kv_heads as usize, head_dim as usize),
        (11, n_kv_heads as usize, head_dim as usize),
        (17, n_kv_heads as usize, head_dim as usize),
        (23, n_kv_heads as usize, head_dim as usize),
    ];
    let quant_cases: [(&str, [KvQuantKind; 4], bool); 4] = [
        ("bf16", [KvQuantKind::Bf16; 4], false),
        ("int8_g32", [KvQuantKind::Int8Group32; 4], false),
        ("int4_g32", [KvQuantKind::Int4Group32; 4], false),
        (
            "mixed_v2",
            [
                KvQuantKind::Int4Group32,
                KvQuantKind::Bf16,
                KvQuantKind::Int4Group32,
                KvQuantKind::Int8Group32,
            ],
            true,
        ),
    ];
    let forms: [&'static dyn Load; 4] = [F32_FORM, BF16_FORM, F16_FORM, FP8_FORM];
    let layouts: [(usize, bool, usize, u32, u32); 3] = [
        (context, false, 0, 0, 0), // contiguous, delta=0
        (16, false, 1, 12, 4),     // paged, slot=1, pos_offset=12, delta=+8
        (context, true, 1, 5, 9),  // interleaved, slot=1, pos_offset=5, delta=-4
    ];

    for (qname, quants, mixed_v2) in quant_cases {
        for form in forms {
            let fmt = DType::float_named(form.name()).unwrap();
            for (page_rows, interleaved, seq_slot, pos_offset, captured_origin) in layouts {
                let page = make_mkkv_page(
                    &quants,
                    mixed_v2,
                    n_tokens,
                    n_kv_heads,
                    head_dim,
                    pos_offset,
                    captured_origin,
                );
                let (mut runner, plan) =
                    make_kv_runner(form, context, page_rows, interleaved, 2, &geoms);
                let rep = hydrate_slot(runner.as_mut(), &plan, seq_slot, context, &page).unwrap();
                assert_eq!(rep.attn_layers, vec![5, 11, 17, 23]);

                let table = runner
                    .plan()
                    .table
                    .map(|t| runner.held().read_u32s(t, t.len).unwrap());
                let MongrelPayload::Mkkv(ref mkkv) = *page.payload else {
                    unreachable!();
                };
                let delta_pos = i128::from(pos_offset) - i128::from(captured_origin);
                for (li, ml) in plan.attn.iter().enumerate() {
                    let pl = &mkkv.layers[li];
                    let (mut k_ref, v_ref) = dequantize_mkkv_layer_to_f32(
                        pl,
                        mkkv.quant,
                        mkkv.n_tokens,
                        mkkv.n_kv_heads,
                    )
                    .unwrap();
                    if delta_pos != 0 {
                        let spec = ml.rope.unwrap();
                        let tbl = PartialRopeDeltaTable::new_with_options(
                            delta_pos,
                            ml.k_head_dim,
                            spec.turned * 2,
                            f64::from(spec.theta),
                            RopeStyle::Gemma4Proportional,
                            1.0,
                            None,
                        )
                        .unwrap();
                        for head in k_ref.chunks_exact_mut(ml.k_head_dim) {
                            tbl.apply_in_place(head).unwrap();
                        }
                    }
                    let k_idx = runner
                        .plan()
                        .kept
                        .iter()
                        .position(|&(id, _)| id == ml.k_kept)
                        .unwrap();
                    let v_idx = runner
                        .plan()
                        .kept
                        .iter()
                        .position(|&(id, _)| id == ml.v_kept)
                        .unwrap();
                    let k_slot = runner.plan().kept[k_idx].1;
                    let v_slot = runner.plan().kept[v_idx].1;
                    let k_info = runner.plan().kept_info[k_idx];
                    let v_info = runner.plan().kept_info[v_idx];
                    let k_actual = runner.held().bytes(k_slot).unwrap();
                    let v_actual = runner.held().bytes(v_slot).unwrap();
                    let width = ml.kv_heads * ml.k_head_dim;
                    let k_want = ref_encode_rows(
                        &k_ref,
                        fmt,
                        width,
                        n_tokens as usize,
                        pos_offset as usize,
                        seq_slot,
                        &k_info,
                        table.as_deref(),
                        k_actual.len(),
                    );
                    let v_want = ref_encode_rows(
                        &v_ref,
                        fmt,
                        width,
                        n_tokens as usize,
                        pos_offset as usize,
                        seq_slot,
                        &v_info,
                        table.as_deref(),
                        v_actual.len(),
                    );
                    assert_eq!(
                        k_actual,
                        k_want,
                        "K mismatch q={qname} fmt={fmt:?} paged={} inter={interleaved} delta={delta_pos} layer={}",
                        page_rows < context,
                        ml.layer_id
                    );
                    assert_eq!(
                        v_actual,
                        v_want,
                        "V mismatch q={qname} fmt={fmt:?} paged={} inter={interleaved} delta={delta_pos} layer={}",
                        page_rows < context,
                        ml.layer_id
                    );
                }
            }
        }
    }
}

fn add_state_kept(plan: &mut Plan, buf_id: &mut u32, len: usize) -> u32 {
    let id = *buf_id;
    plan.kept.push((
        id,
        Slot {
            form: F32_FORM,
            ..Slot::floats(id, len)
        },
    ));
    plan.kept_info.push(KeptInfo {
        slots: 1,
        context: 1,
        width: len as u32,
        interleaved: false,
        page_rows: 1,
        sparse: false,
        replicated: false,
    });
    plan.buffers.push(F32_FORM.bytes(len));
    plan.zones.push(0);
    *buf_id += 1;
    id
}

fn add_kv_kept(
    plan: &mut Plan,
    buf_id: &mut u32,
    form: &'static dyn Load,
    context: usize,
    width: usize,
) -> u32 {
    let id = *buf_id;
    let elems = context * width;
    plan.kept.push((
        id,
        Slot {
            form,
            ..Slot::floats(id, elems)
        },
    ));
    plan.kept_info.push(KeptInfo {
        slots: 1,
        context: context as u32,
        width: width as u32,
        interleaved: false,
        page_rows: context as u32,
        sparse: false,
        replicated: false,
    });
    plan.buffers.push(form.bytes(elems));
    plan.zones.push(0);
    *buf_id += 1;
    id
}

#[test]
fn mhsp_and_chsp_bit_exact_parity_all_dtypes() {
    let context = 32;
    let n_pos = 16u32;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let gdn_nk = 2usize;
    let gdn_nv = 4usize;
    let gdn_dk = 8usize;
    let gdn_dv = 16usize;
    let hist_len = 3usize;
    let gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
    let forms: [&'static dyn Load; 4] = [F32_FORM, BF16_FORM, F16_FORM, FP8_FORM];

    // --- MHSP (F16 and Q8_0 across all 4 target DTypes) ---
    for kv_type in [Qwen4KvType::F16, Qwen4KvType::Q8_0] {
        for form in forms {
            let fmt = DType::float_named(form.name()).unwrap();
            let mut plan = Plan::default();
            let mut buf_id = 0u32;

            let kw = gdn_nk * gdn_dk;
            let vw = gdn_nv * gdn_dv;
            let c0 = add_state_kept(&mut plan, &mut buf_id, hist_len * kw);
            let c1 = add_state_kept(&mut plan, &mut buf_id, hist_len * kw);
            let c2 = add_state_kept(&mut plan, &mut buf_id, hist_len * vw);
            let st = add_state_kept(&mut plan, &mut buf_id, gdn_nv * gdn_dk * gdn_dv);
            let kk = add_kv_kept(&mut plan, &mut buf_id, form, context, kv_heads * head_dim);
            let vk = add_kv_kept(&mut plan, &mut buf_id, form, context, kv_heads * head_dim);

            let mut runner = lockstep(plan.clone(), &host()).unwrap();
            *runner.held_mut() = Held::default();
            runner
                .held_mut()
                .bind(&plan, |z, n, _| {
                    Ok(Buffer::new(z, TestBuf::new(vec![0u8; n], true)))
                })
                .unwrap();

            let mplan = MongrelPlan {
                mixers: vec![MixerKind::Delta(0), MixerKind::Attn(0)],
                attn: vec![AttnLayer {
                    layer_id: 1,
                    k_kept: kk,
                    v_kept: vk,
                    shared_from: None,
                    is_global: true,
                    swa_window: None,
                    kv_heads,
                    k_head_dim: head_dim,
                    v_head_dim: head_dim,
                    rope: None,
                }],
                delta: vec![DeltaLayer {
                    layer_id: 0,
                    state_kept: st,
                    conv_kept: [c0, c1, c2],
                    key_heads: gdn_nk,
                    value_heads: gdn_nv,
                    key_dim: gdn_dk,
                    value_dim: gdn_dv,
                    hist_len,
                }],
                ssm: Vec::new(),
                swa_rewritten: false,
                has_qsa: false,
                has_other_state: false,
                context,
            };

            let conv_raw = synth_f32(301, hist_len * gdn_c, 2.0);
            let st_raw = synth_f32(302, gdn_nv * gdn_dv * gdn_dk, 2.0);
            let k_src = synth_f32(303, (n_pos as usize) * kv_heads * head_dim, 4.0);
            let v_src = synth_f32(304, (n_pos as usize) * kv_heads * head_dim, 4.0);
            let (kb, vb) = match kv_type {
                Qwen4KvType::F16 => (
                    quantize_f32_to_f16_bytes(&k_src, "k").unwrap(),
                    quantize_f32_to_f16_bytes(&v_src, "v").unwrap(),
                ),
                Qwen4KvType::Q8_0 => (
                    quantize_f32_to_q8_0_bytes(&k_src, "k").unwrap(),
                    quantize_f32_to_q8_0_bytes(&v_src, "v").unwrap(),
                ),
            };
            let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
            let p_sha = sha256_bytes(
                &tok_hist
                    .iter()
                    .flat_map(|t| t.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let mhsp = Qwen4StatePage {
                envelope: HybridEnvelope::new_with_quant(
                    HybridFamily::Qwen4,
                    n_pos,
                    context as u32,
                    [1; 32],
                    [2; 32],
                    [3; 32],
                    p_sha,
                    HybridRecurrentQuant::Fp32,
                ),
                header: Qwen4Header {
                    hidden: 32,
                    n_layers: 2,
                    n_qsa: 1,
                    n_gdn: 1,
                    n_kv_heads: kv_heads as u32,
                    head_dim: head_dim as u32,
                    idx_hd: 0,
                    idx_kpool: 0,
                    ple_index: 0,
                    hc: 0,
                    gdn_nk: gdn_nk as u32,
                    gdn_nv: gdn_nv as u32,
                    gdn_dk: gdn_dk as u32,
                    gdn_dv: gdn_dv as u32,
                    gdn_dconv: (hist_len + 1) as u32,
                    ple_conv_k: 1,
                    ple_ngram: 1,
                    vocab: 64,
                    kv_type,
                    has_mtp: 0,
                    enable_thinking: 0,
                    reserved: 0,
                },
                layers: vec![
                    Qwen4LayerState {
                        row: Qwen4LayerRow {
                            layer_id: 0,
                            layer_type: MHSP_LAYER_TYPE_GDN,
                            presence: MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                            pool_stride: 1,
                            n_pool: n_pos,
                            reserved: 0,
                        },
                        k_bytes: None,
                        v_bytes: None,
                        indexer: None,
                        gdn: Some(Qwen4GdnState {
                            conv_state: Some(conv_raw.clone()),
                            state: Some(st_raw.clone()),
                        }),
                    },
                    Qwen4LayerState {
                        row: Qwen4LayerRow {
                            layer_id: 1,
                            layer_type: MHSP_LAYER_TYPE_QSA,
                            presence: MHSP_PRESENCE_KV,
                            pool_stride: 1,
                            n_pool: n_pos,
                            reserved: 0,
                        },
                        k_bytes: Some(kb.clone()),
                        v_bytes: Some(vb.clone()),
                        indexer: None,
                        gdn: None,
                    },
                ],
                ple_conv: Vec::new(),
                tok_hist,
                last_h_nextn: Vec::new(),
            };
            let page = MongrelPage {
                format: PageFormat::Mhsp,
                page_sha256: "b".repeat(64),
                isolation_salt: format!("mongrelkv:{}", "b".repeat(64)),
                pos_offset: 0,
                captured_origin: 0,
                n_tokens: n_pos,
                rope_base: None,
                rope_dim: None,
                rope_style: None,
                swa_policy: SwaPolicy::CompactSkip,
                manifest: None,
                payload: std::sync::Arc::new(MongrelPayload::Mhsp(mhsp)),
            };
            let rep = hydrate_slot(runner.as_mut(), &mplan, 0, context, &page).unwrap();
            assert_eq!((rep.delta_layers, rep.attn_layers), (vec![0], vec![1]));

            // Bit-exact check on K, V, and transposed GDN state.
            let k_ref = dequantize_hybrid_kv_to_f32(
                &kb,
                kv_type.is_q8_0(),
                n_pos,
                kv_heads as u32,
                head_dim as u32,
                "k",
            )
            .unwrap();
            let v_ref = dequantize_hybrid_kv_to_f32(
                &vb,
                kv_type.is_q8_0(),
                n_pos,
                kv_heads as u32,
                head_dim as u32,
                "v",
            )
            .unwrap();
            let k_actual = runner
                .held()
                .bytes(runner.plan().kept[kk as usize].1)
                .unwrap();
            let v_actual = runner
                .held()
                .bytes(runner.plan().kept[vk as usize].1)
                .unwrap();
            let k_want = ref_encode_rows(
                &k_ref,
                fmt,
                kv_heads * head_dim,
                n_pos as usize,
                0,
                0,
                &runner.plan().kept_info[kk as usize],
                None,
                k_actual.len(),
            );
            let v_want = ref_encode_rows(
                &v_ref,
                fmt,
                kv_heads * head_dim,
                n_pos as usize,
                0,
                0,
                &runner.plan().kept_info[vk as usize],
                None,
                v_actual.len(),
            );
            assert_eq!(k_actual, k_want, "MHSP K mismatch {kv_type:?} {fmt:?}");
            assert_eq!(v_actual, v_want, "MHSP V mismatch {kv_type:?} {fmt:?}");

            let tr_ref = transpose_state(&st_raw, gdn_nv, gdn_dv, gdn_dk, "ref").unwrap();
            let mut tr_bytes = vec![0u8; tr_ref.len() * 4];
            encode_row(&tr_ref, DType::F32, &mut tr_bytes);
            assert_eq!(
                runner
                    .held()
                    .bytes(runner.plan().kept[st as usize].1)
                    .unwrap(),
                tr_bytes
            );
        }
    }

    // --- CHSP (F16 and Q8_0 across all 4 target DTypes) ---
    let ssm_heads = 4usize;
    let ssm_hd = 8usize;
    let ssm_groups = 2usize;
    let ssm_ss = 16usize;
    let conv_dim = ssm_heads * ssm_hd + 2 * ssm_groups * ssm_ss;
    for kv_type in [CascadeKvType::F16, CascadeKvType::Q8_0] {
        for form in forms {
            let fmt = DType::float_named(form.name()).unwrap();
            let mut plan = Plan::default();
            let mut buf_id = 0u32;

            let xw = ssm_heads * ssm_hd;
            let gw = ssm_groups * ssm_ss;
            let c0 = add_state_kept(&mut plan, &mut buf_id, hist_len * xw);
            let c1 = add_state_kept(&mut plan, &mut buf_id, hist_len * gw);
            let c2 = add_state_kept(&mut plan, &mut buf_id, hist_len * gw);
            let st = add_state_kept(&mut plan, &mut buf_id, ssm_heads * ssm_ss * ssm_hd);
            let kk = add_kv_kept(&mut plan, &mut buf_id, form, context, kv_heads * head_dim);
            let vk = add_kv_kept(&mut plan, &mut buf_id, form, context, kv_heads * head_dim);

            let mut runner = lockstep(plan.clone(), &host()).unwrap();
            *runner.held_mut() = Held::default();
            runner
                .held_mut()
                .bind(&plan, |z, n, _| {
                    Ok(Buffer::new(z, TestBuf::new(vec![0u8; n], true)))
                })
                .unwrap();

            let mplan = MongrelPlan {
                mixers: vec![MixerKind::Ssm(0), MixerKind::Attn(0)],
                attn: vec![AttnLayer {
                    layer_id: 1,
                    k_kept: kk,
                    v_kept: vk,
                    shared_from: None,
                    is_global: true,
                    swa_window: None,
                    kv_heads,
                    k_head_dim: head_dim,
                    v_head_dim: head_dim,
                    rope: None,
                }],
                delta: Vec::new(),
                ssm: vec![SsmLayer {
                    layer_id: 0,
                    state_kept: st,
                    conv_kept: [c0, c1, c2],
                    heads: ssm_heads,
                    head_dim: ssm_hd,
                    groups: ssm_groups,
                    state_size: ssm_ss,
                    hist_len,
                }],
                swa_rewritten: false,
                has_qsa: false,
                has_other_state: false,
                context,
            };

            let conv_raw = synth_f32(401, hist_len * conv_dim, 2.0);
            let st_raw = synth_f32(402, ssm_heads * ssm_hd * ssm_ss, 2.0);
            let k_src = synth_f32(403, (n_pos as usize) * kv_heads * head_dim, 4.0);
            let v_src = synth_f32(404, (n_pos as usize) * kv_heads * head_dim, 4.0);
            let (kb, vb) = match kv_type {
                CascadeKvType::F16 => (
                    quantize_f32_to_f16_bytes(&k_src, "k").unwrap(),
                    quantize_f32_to_f16_bytes(&v_src, "v").unwrap(),
                ),
                CascadeKvType::Q8_0 => (
                    quantize_f32_to_q8_0_bytes(&k_src, "k").unwrap(),
                    quantize_f32_to_q8_0_bytes(&v_src, "v").unwrap(),
                ),
            };
            let chsp = CascadeStatePage {
                envelope: HybridEnvelope::new_with_quant(
                    HybridFamily::Cascade,
                    n_pos,
                    context as u32,
                    [4; 32],
                    [5; 32],
                    [6; 32],
                    [7; 32],
                    HybridRecurrentQuant::Fp32,
                ),
                header: CascadeHeader {
                    hidden: 32,
                    n_mamba: 1,
                    n_attn: 1,
                    n_heads: 4,
                    n_kv_heads: kv_heads as u32,
                    head_dim: head_dim as u32,
                    rope_dim: 0,
                    ssm_conv_kernel: (hist_len + 1) as u32,
                    ssm_inner_size: (ssm_heads * ssm_hd) as u32,
                    ssm_n_groups: ssm_groups as u32,
                    ssm_state_size: ssm_ss as u32,
                    ssm_n_heads: ssm_heads as u32,
                    ssm_head_dim: ssm_hd as u32,
                    kv_type,
                    last_hidden_valid: 1,
                    position_contract: b"nope_mamba2".to_vec(),
                    layer_pattern: b"M*".to_vec(),
                },
                mamba_layers: vec![CascadeMambaLayer {
                    conv_state: conv_raw.clone(),
                    ssm_state: st_raw.clone(),
                }],
                attn_layers: vec![CascadeAttnLayer {
                    k_bytes: kb.clone(),
                    v_bytes: vb.clone(),
                }],
                last_hidden: vec![0.0; 32],
            };
            let page = MongrelPage {
                format: PageFormat::Chsp,
                page_sha256: "c".repeat(64),
                isolation_salt: format!("mongrelkv:{}", "c".repeat(64)),
                pos_offset: 0,
                captured_origin: 0,
                n_tokens: n_pos,
                rope_base: None,
                rope_dim: None,
                rope_style: None,
                swa_policy: SwaPolicy::CompactSkip,
                manifest: None,
                payload: std::sync::Arc::new(MongrelPayload::Chsp(chsp)),
            };
            let rep = hydrate_slot(runner.as_mut(), &mplan, 0, context, &page).unwrap();
            assert_eq!((rep.ssm_layers, rep.attn_layers), (vec![0], vec![1]));

            let k_ref = dequantize_hybrid_kv_to_f32(
                &kb,
                kv_type.is_q8_0(),
                n_pos,
                kv_heads as u32,
                head_dim as u32,
                "k",
            )
            .unwrap();
            let v_ref = dequantize_hybrid_kv_to_f32(
                &vb,
                kv_type.is_q8_0(),
                n_pos,
                kv_heads as u32,
                head_dim as u32,
                "v",
            )
            .unwrap();
            let k_actual = runner
                .held()
                .bytes(runner.plan().kept[kk as usize].1)
                .unwrap();
            let v_actual = runner
                .held()
                .bytes(runner.plan().kept[vk as usize].1)
                .unwrap();
            let k_want = ref_encode_rows(
                &k_ref,
                fmt,
                kv_heads * head_dim,
                n_pos as usize,
                0,
                0,
                &runner.plan().kept_info[kk as usize],
                None,
                k_actual.len(),
            );
            let v_want = ref_encode_rows(
                &v_ref,
                fmt,
                kv_heads * head_dim,
                n_pos as usize,
                0,
                0,
                &runner.plan().kept_info[vk as usize],
                None,
                v_actual.len(),
            );
            assert_eq!(k_actual, k_want, "CHSP K mismatch {kv_type:?} {fmt:?}");
            assert_eq!(v_actual, v_want, "CHSP V mismatch {kv_type:?} {fmt:?}");

            let tr_ref = transpose_state(&st_raw, ssm_heads, ssm_hd, ssm_ss, "ref").unwrap();
            let mut tr_bytes = vec![0u8; tr_ref.len() * 4];
            encode_row(&tr_ref, DType::F32, &mut tr_bytes);
            assert_eq!(
                runner
                    .held()
                    .bytes(runner.plan().kept[st as usize].1)
                    .unwrap(),
                tr_bytes
            );
        }
    }
}

#[test]
fn damaged_non_finite_and_invalid_inputs_fail_closed_atomically() {
    let context = 16;
    let geoms = [
        (5u32, 2usize, 64usize),
        (11, 2, 64),
        (17, 2, 64),
        (23, 2, 64),
    ];

    // 1. MKKV BF16 NaN -> BF16 direct path must fail closed and leave runner untouched.
    {
        let mut page = make_mkkv_page(&[KvQuantKind::Bf16; 4], false, 4, 2, 64, 0, 0);
        if let MongrelPayload::Mkkv(ref mut m) = *std::sync::Arc::make_mut(&mut page.payload) {
            m.layers[2].v_data[10..12].copy_from_slice(&0x7FC0u16.to_le_bytes());
        }
        let (mut runner, plan) = make_kv_runner(BF16_FORM, context, context, false, 1, &geoms);
        assert!(hydrate_slot(runner.as_mut(), &plan, 0, context, &page).is_err());
        for &(_, slot) in &runner.plan().kept {
            assert!(runner.held().bytes(slot).unwrap().iter().all(|&b| b == 0));
        }
    }

    // 2. MKKV Int8Group32 non-canonical -128, negative scale, and zero-scale-nonzero must fail.
    for case in 0..3 {
        let mut page = make_mkkv_page(&[KvQuantKind::Int8Group32; 4], false, 4, 2, 64, 0, 0);
        if let MongrelPayload::Mkkv(ref mut m) = *std::sync::Arc::make_mut(&mut page.payload) {
            match case {
                0 => m.layers[1].k_data[7] = (-128i8) as u8,
                1 => m.layers[1].k_scales_f16[0..2].copy_from_slice(&0xBC00u16.to_le_bytes()), // -1.0
                _ => {
                    m.layers[1].k_scales_f16[0..2].copy_from_slice(&0x0000u16.to_le_bytes());
                    m.layers[1].k_data[0] = 3;
                }
            }
        }
        let (mut runner, plan) = make_kv_runner(BF16_FORM, context, context, false, 1, &geoms);
        assert!(
            hydrate_slot(runner.as_mut(), &plan, 0, context, &page).is_err(),
            "int8 damaged case {case} must fail closed"
        );
        for &(_, slot) in &runner.plan().kept {
            assert!(runner.held().bytes(slot).unwrap().iter().all(|&b| b == 0));
        }
    }

    // 3. MKKV Int4Group32 non-finite FP16 scale must fail.
    {
        let mut page = make_mkkv_page(&[KvQuantKind::Int4Group32; 4], false, 4, 2, 64, 0, 0);
        if let MongrelPayload::Mkkv(ref mut m) = *std::sync::Arc::make_mut(&mut page.payload) {
            m.layers[3].v_scales_f16[2..4].copy_from_slice(&0x7C00u16.to_le_bytes()); // +Inf
        }
        let (mut runner, plan) = make_kv_runner(F16_FORM, context, context, false, 1, &geoms);
        assert!(hydrate_slot(runner.as_mut(), &plan, 0, context, &page).is_err());
    }

    // 4. transpose_state with NaN/Inf must fail closed (both small and parallel-sized).
    let mut big = vec![1.0f32; 16 * 32 * 64];
    big[16 * 32 * 64 - 3] = f32::NAN;
    assert!(transpose_state(&big, 16, 32, 64, "nan_state").is_err());
    big[16 * 32 * 64 - 3] = f32::INFINITY;
    assert!(transpose_state(&big, 16, 32, 64, "inf_state").is_err());

    // 5. verify_bytes rejects bad CRC32 and bad SHA-256 fail-closed without double-hashing.
    {
        let page = make_mkkv_page(&[KvQuantKind::Bf16; 4], false, 4, 2, 512, 0, 0);
        let MongrelPayload::Mkkv(ref m) = *page.payload else {
            unreachable!();
        };
        let blob = encode_mkkv_v1(m).unwrap();
        let cfg = MongrelConfig::default();
        let bad_crc_pol = PageSecurityPolicy {
            expected_crc32: Some(mongrelkv::crc32_ieee(&blob) ^ 1),
            ..PageSecurityPolicy::default()
        };
        assert!(
            verify_bytes(
                &blob,
                None,
                None,
                &MongrelRequest::default(),
                &cfg,
                &bad_crc_pol
            )
            .is_err()
        );
        let bad_sha_pol = PageSecurityPolicy {
            expected_sha256: Some("0".repeat(64)),
            ..PageSecurityPolicy::default()
        };
        assert!(
            verify_bytes(
                &blob,
                None,
                None,
                &MongrelRequest::default(),
                &cfg,
                &bad_sha_pol
            )
            .is_err()
        );
    }

    // 6. Damaged MHSP/CHSP non-finite FP16, Q8_0 scale, conv, and recurrent state must fail closed.
    for is_chsp in [false, true] {
        for bad_kind in 0..4 {
            let mut plan = Plan::default();
            let mut buf_id = 0u32;
            let c0 = add_state_kept(&mut plan, &mut buf_id, 3 * 16);
            let c1 = add_state_kept(&mut plan, &mut buf_id, 3 * 16);
            let c2 = add_state_kept(&mut plan, &mut buf_id, 3 * 16);
            let st = add_state_kept(&mut plan, &mut buf_id, 2 * 8 * 8);
            let kk = add_kv_kept(&mut plan, &mut buf_id, F16_FORM, context, 2 * 32);
            let vk = add_kv_kept(&mut plan, &mut buf_id, F16_FORM, context, 2 * 32);
            let mut runner = lockstep(plan.clone(), &host()).unwrap();
            *runner.held_mut() = Held::default();
            runner
                .held_mut()
                .bind(&plan, |z, n, _| {
                    Ok(Buffer::new(z, TestBuf::new(vec![0u8; n], true)))
                })
                .unwrap();
            let mut conv = vec![0.25f32; 3 * 48];
            let mut state = vec![0.25f32; 2 * 8 * 8];
            let mut k_f16 = quantize_f32_to_f16_bytes(&vec![0.5f32; 4 * 2 * 32], "k").unwrap();
            let v_f16 = quantize_f32_to_f16_bytes(&vec![0.5f32; 4 * 2 * 32], "v").unwrap();
            let mut k_q8 = quantize_f32_to_q8_0_bytes(&vec![0.5f32; 4 * 2 * 32], "k").unwrap();
            let v_q8 = quantize_f32_to_q8_0_bytes(&vec![0.5f32; 4 * 2 * 32], "v").unwrap();
            let use_q8 = bad_kind == 1;
            match bad_kind {
                0 => k_f16[4..6].copy_from_slice(&0x7E00u16.to_le_bytes()), // NaN FP16
                1 => k_q8[0..2].copy_from_slice(&0x7C00u16.to_le_bytes()),  // +Inf Q8_0 scale
                2 => conv[5] = f32::NAN,
                _ => state[7] = f32::NEG_INFINITY,
            }
            let (mplan, page) = if !is_chsp {
                let mplan = MongrelPlan {
                    mixers: vec![MixerKind::Delta(0), MixerKind::Attn(0)],
                    attn: vec![AttnLayer {
                        layer_id: 1,
                        k_kept: kk,
                        v_kept: vk,
                        shared_from: None,
                        is_global: true,
                        swa_window: None,
                        kv_heads: 2,
                        k_head_dim: 32,
                        v_head_dim: 32,
                        rope: None,
                    }],
                    delta: vec![DeltaLayer {
                        layer_id: 0,
                        state_kept: st,
                        conv_kept: [c0, c1, c2],
                        key_heads: 2,
                        value_heads: 2,
                        key_dim: 8,
                        value_dim: 8,
                        hist_len: 3,
                    }],
                    ssm: Vec::new(),
                    swa_rewritten: false,
                    has_qsa: false,
                    has_other_state: false,
                    context,
                };
                let mhsp = Qwen4StatePage {
                    envelope: HybridEnvelope::new_with_quant(
                        HybridFamily::Qwen4,
                        4,
                        context as u32,
                        [1; 32],
                        [2; 32],
                        [3; 32],
                        [4; 32],
                        HybridRecurrentQuant::Fp32,
                    ),
                    header: Qwen4Header {
                        hidden: 32,
                        n_layers: 2,
                        n_qsa: 1,
                        n_gdn: 1,
                        n_kv_heads: 2,
                        head_dim: 32,
                        idx_hd: 0,
                        idx_kpool: 0,
                        ple_index: 0,
                        hc: 0,
                        gdn_nk: 2,
                        gdn_nv: 2,
                        gdn_dk: 8,
                        gdn_dv: 8,
                        gdn_dconv: 4,
                        ple_conv_k: 1,
                        ple_ngram: 1,
                        vocab: 64,
                        kv_type: if use_q8 {
                            Qwen4KvType::Q8_0
                        } else {
                            Qwen4KvType::F16
                        },
                        has_mtp: 0,
                        enable_thinking: 0,
                        reserved: 0,
                    },
                    layers: vec![
                        Qwen4LayerState {
                            row: Qwen4LayerRow {
                                layer_id: 0,
                                layer_type: MHSP_LAYER_TYPE_GDN,
                                presence: MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                                pool_stride: 1,
                                n_pool: 4,
                                reserved: 0,
                            },
                            k_bytes: None,
                            v_bytes: None,
                            indexer: None,
                            gdn: Some(Qwen4GdnState {
                                conv_state: Some(conv),
                                state: Some(state),
                            }),
                        },
                        Qwen4LayerState {
                            row: Qwen4LayerRow {
                                layer_id: 1,
                                layer_type: MHSP_LAYER_TYPE_QSA,
                                presence: MHSP_PRESENCE_KV,
                                pool_stride: 1,
                                n_pool: 4,
                                reserved: 0,
                            },
                            k_bytes: Some(if use_q8 { k_q8 } else { k_f16 }),
                            v_bytes: Some(if use_q8 { v_q8 } else { v_f16 }),
                            indexer: None,
                            gdn: None,
                        },
                    ],
                    ple_conv: Vec::new(),
                    tok_hist: vec![0, 1, 2, 3],
                    last_h_nextn: Vec::new(),
                };
                let page = MongrelPage {
                    format: PageFormat::Mhsp,
                    page_sha256: "d".repeat(64),
                    isolation_salt: format!("mongrelkv:{}", "d".repeat(64)),
                    pos_offset: 0,
                    captured_origin: 0,
                    n_tokens: 4,
                    rope_base: None,
                    rope_dim: None,
                    rope_style: None,
                    swa_policy: SwaPolicy::CompactSkip,
                    manifest: None,
                    payload: std::sync::Arc::new(MongrelPayload::Mhsp(mhsp)),
                };
                (mplan, page)
            } else {
                let mplan = MongrelPlan {
                    mixers: vec![MixerKind::Ssm(0), MixerKind::Attn(0)],
                    attn: vec![AttnLayer {
                        layer_id: 1,
                        k_kept: kk,
                        v_kept: vk,
                        shared_from: None,
                        is_global: true,
                        swa_window: None,
                        kv_heads: 2,
                        k_head_dim: 32,
                        v_head_dim: 32,
                        rope: None,
                    }],
                    delta: Vec::new(),
                    ssm: vec![SsmLayer {
                        layer_id: 0,
                        state_kept: st,
                        conv_kept: [c0, c1, c2],
                        heads: 2,
                        head_dim: 8,
                        groups: 2,
                        state_size: 8,
                        hist_len: 3,
                    }],
                    swa_rewritten: false,
                    has_qsa: false,
                    has_other_state: false,
                    context,
                };
                let chsp = CascadeStatePage {
                    envelope: HybridEnvelope::new_with_quant(
                        HybridFamily::Cascade,
                        4,
                        context as u32,
                        [1; 32],
                        [2; 32],
                        [3; 32],
                        [4; 32],
                        HybridRecurrentQuant::Fp32,
                    ),
                    header: CascadeHeader {
                        hidden: 32,
                        n_mamba: 1,
                        n_attn: 1,
                        n_heads: 2,
                        n_kv_heads: 2,
                        head_dim: 32,
                        rope_dim: 0,
                        ssm_conv_kernel: 4,
                        ssm_inner_size: 16,
                        ssm_n_groups: 2,
                        ssm_state_size: 8,
                        ssm_n_heads: 2,
                        ssm_head_dim: 8,
                        kv_type: if use_q8 {
                            CascadeKvType::Q8_0
                        } else {
                            CascadeKvType::F16
                        },
                        last_hidden_valid: 1,
                        position_contract: b"nope_mamba2".to_vec(),
                        layer_pattern: b"M*".to_vec(),
                    },
                    mamba_layers: vec![CascadeMambaLayer {
                        conv_state: conv,
                        ssm_state: state,
                    }],
                    attn_layers: vec![CascadeAttnLayer {
                        k_bytes: if use_q8 { k_q8 } else { k_f16 },
                        v_bytes: if use_q8 { v_q8 } else { v_f16 },
                    }],
                    last_hidden: vec![0.0; 32],
                };
                let page = MongrelPage {
                    format: PageFormat::Chsp,
                    page_sha256: "e".repeat(64),
                    isolation_salt: format!("mongrelkv:{}", "e".repeat(64)),
                    pos_offset: 0,
                    captured_origin: 0,
                    n_tokens: 4,
                    rope_base: None,
                    rope_dim: None,
                    rope_style: None,
                    swa_policy: SwaPolicy::CompactSkip,
                    manifest: None,
                    payload: std::sync::Arc::new(MongrelPayload::Chsp(chsp)),
                };
                (mplan, page)
            };
            assert!(
                hydrate_slot(runner.as_mut(), &mplan, 0, context, &page).is_err(),
                "damaged hybrid is_chsp={is_chsp} bad_kind={bad_kind} must fail closed"
            );
            for &(_, slot) in &runner.plan().kept {
                assert!(runner.held().bytes(slot).unwrap().iter().all(|&b| b == 0));
            }
        }
    }
}

#[test]
fn exhaustive_direct_bf16_and_f16_bit_identity() {
    use mongrelkv::{bf16_is_non_finite, bf16_to_f32, f16_is_non_finite, f16_to_f32};
    use tessera_graph::{Bf16, F16};

    for bits in 0u16..=u16::MAX {
        if !bf16_is_non_finite(bits) {
            assert_eq!(
                Bf16::from(bf16_to_f32(bits)).0,
                bits,
                "BF16 direct-copy identity failed for 0x{bits:04x}"
            );
        }
        if !f16_is_non_finite(bits) {
            assert_eq!(
                F16::from(f16_to_f32(bits)).0,
                bits,
                "F16 direct-copy identity failed for 0x{bits:04x}"
            );
        }
    }
}

#[test]
fn parallel_threshold_large_mkkv_and_transpose_parity() {
    // Exercise parallel fan-out (>= 64 KiB) across all 4 quant modes and all 4 DTypes.
    let context = 128usize;
    let n_tokens = 128u32;
    let n_kv_heads = 2u16;
    let head_dim = 256u16;
    let geoms = [
        (5u32, n_kv_heads as usize, head_dim as usize),
        (11, n_kv_heads as usize, head_dim as usize),
        (17, n_kv_heads as usize, head_dim as usize),
        (23, n_kv_heads as usize, head_dim as usize),
    ];
    let page = make_mkkv_page(
        &[
            KvQuantKind::Int4Group32,
            KvQuantKind::Bf16,
            KvQuantKind::Int8Group32,
            KvQuantKind::Int4Group32,
        ],
        true,
        n_tokens,
        n_kv_heads,
        head_dim,
        0,
        0,
    );
    let MongrelPayload::Mkkv(ref mkkv) = *page.payload else {
        unreachable!();
    };
    for form in [F32_FORM, BF16_FORM, F16_FORM, FP8_FORM] {
        let fmt = DType::float_named(form.name()).unwrap();
        let (mut runner, plan) = make_kv_runner(form, context, 32, false, 1, &geoms);
        hydrate_slot(runner.as_mut(), &plan, 0, context, &page).unwrap();
        let table = runner
            .plan()
            .table
            .map(|t| runner.held().read_u32s(t, t.len).unwrap());
        for (li, ml) in plan.attn.iter().enumerate() {
            let (k_ref, v_ref) = dequantize_mkkv_layer_to_f32(
                &mkkv.layers[li],
                mkkv.quant,
                mkkv.n_tokens,
                mkkv.n_kv_heads,
            )
            .unwrap();
            let k_idx = runner
                .plan()
                .kept
                .iter()
                .position(|&(id, _)| id == ml.k_kept)
                .unwrap();
            let v_idx = runner
                .plan()
                .kept
                .iter()
                .position(|&(id, _)| id == ml.v_kept)
                .unwrap();
            let k_actual = runner.held().bytes(runner.plan().kept[k_idx].1).unwrap();
            let v_actual = runner.held().bytes(runner.plan().kept[v_idx].1).unwrap();
            let width = ml.kv_heads * ml.k_head_dim;
            let k_want = ref_encode_rows(
                &k_ref,
                fmt,
                width,
                n_tokens as usize,
                0,
                0,
                &runner.plan().kept_info[k_idx],
                table.as_deref(),
                k_actual.len(),
            );
            let v_want = ref_encode_rows(
                &v_ref,
                fmt,
                width,
                n_tokens as usize,
                0,
                0,
                &runner.plan().kept_info[v_idx],
                table.as_deref(),
                v_actual.len(),
            );
            assert_eq!(
                k_actual, k_want,
                "parallel K mismatch fmt={fmt:?} layer={}",
                ml.layer_id
            );
            assert_eq!(
                v_actual, v_want,
                "parallel V mismatch fmt={fmt:?} layer={}",
                ml.layer_id
            );
        }
    }

    // Parallel transpose_state parity on 16 * 64 * 64 = 65536 elements.
    let (h, a, b) = (16usize, 64usize, 64usize);
    let src = synth_f32(999, h * a * b, 5.0);
    let got = transpose_state(&src, h, a, b, "par_tr").unwrap();
    let mut want = vec![0.0f32; h * a * b];
    for hi in 0..h {
        for ia in 0..a {
            for ib in 0..b {
                want[hi * a * b + ib * a + ia] = src[hi * a * b + ia * b + ib];
            }
        }
    }
    assert_eq!(got, want);
}

#[test]
fn bench_tessera_mongrel_load_and_hydrate_timing() {
    // Realistic Bolt E4B 4-layer global page at 4096 tokens in release (256 in debug so CI stays fast):
    // 4 layers * 4096 * 2 * 512 = 16.78M elements per K/V (64 MiB BF16 total K+V).
    let n_tokens = if cfg!(debug_assertions) {
        256u32
    } else {
        4096u32
    };
    let context = n_tokens as usize;
    let n_kv_heads = 2u16;
    let head_dim = 512u16;
    let geoms = [
        (5u32, n_kv_heads as usize, head_dim as usize),
        (11, n_kv_heads as usize, head_dim as usize),
        (17, n_kv_heads as usize, head_dim as usize),
        (23, n_kv_heads as usize, head_dim as usize),
    ];

    let page_bf16 = make_mkkv_page(
        &[KvQuantKind::Bf16; 4],
        false,
        n_tokens,
        n_kv_heads,
        head_dim,
        0,
        0,
    );
    let page_mixed = make_mkkv_page(
        &[
            KvQuantKind::Int4Group32,
            KvQuantKind::Int4Group32,
            KvQuantKind::Int4Group32,
            KvQuantKind::Int8Group32,
        ],
        true,
        n_tokens,
        n_kv_heads,
        head_dim,
        0,
        0,
    );
    let page_rebase = make_mkkv_page(
        &[
            KvQuantKind::Int4Group32,
            KvQuantKind::Int4Group32,
            KvQuantKind::Int4Group32,
            KvQuantKind::Int8Group32,
        ],
        true,
        n_tokens,
        n_kv_heads,
        head_dim,
        64,
        0,
    );

    let MongrelPayload::Mkkv(ref m_bf16) = *page_bf16.payload else {
        unreachable!();
    };
    let blob_bf16 = encode_mkkv_v1(m_bf16).unwrap();
    let sha_bf16 = sha256_hex(&blob_bf16);
    let MongrelPayload::Mkkv(ref m_mixed) = *page_mixed.payload else {
        unreachable!();
    };
    let blob_mixed = encode_mkkv_v2(m_mixed).unwrap();
    let sha_mixed = sha256_hex(&blob_mixed);

    let cfg = MongrelConfig::default();
    let req_bf16 = MongrelRequest {
        expected_sha256: Some(sha_bf16.clone()),
        ..MongrelRequest::default()
    };
    let pol_bf16 = PageSecurityPolicy {
        expected_sha256: Some(sha_bf16),
        ..PageSecurityPolicy::default()
    };
    let req_mixed = MongrelRequest {
        expected_sha256: Some(sha_mixed.clone()),
        ..MongrelRequest::default()
    };
    let pol_mixed = PageSecurityPolicy {
        expected_sha256: Some(sha_mixed),
        ..PageSecurityPolicy::default()
    };

    let (mut runner_bf16, plan) =
        make_kv_runner(BF16_FORM, context + 64, context + 64, false, 1, &geoms);
    let (mut runner_fp8, _) =
        make_kv_runner(FP8_FORM, context + 64, context + 64, false, 1, &geoms);

    // Warmup
    let _ = verify_bytes(&blob_mixed, None, None, &req_mixed, &cfg, &pol_mixed).unwrap();
    let _ = hydrate_slot(runner_bf16.as_mut(), &plan, 0, context + 64, &page_mixed).unwrap();

    let iters = 3;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = verify_bytes(&blob_bf16, None, None, &req_bf16, &cfg, &pol_bf16).unwrap();
    }
    let verify_bf16_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = hydrate_slot(runner_bf16.as_mut(), &plan, 0, context + 64, &page_bf16).unwrap();
    }
    let hydrate_bf16_ms = t1.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t2 = Instant::now();
    for _ in 0..iters {
        let _ = hydrate_slot(runner_bf16.as_mut(), &plan, 0, context + 64, &page_mixed).unwrap();
    }
    let hydrate_mixed_bf16_ms = t2.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = hydrate_slot(runner_fp8.as_mut(), &plan, 0, context + 64, &page_mixed).unwrap();
    }
    let hydrate_mixed_fp8_ms = t3.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t4 = Instant::now();
    for _ in 0..iters {
        let _ = hydrate_slot(runner_bf16.as_mut(), &plan, 0, context + 64, &page_rebase).unwrap();
    }
    let hydrate_rebase_ms = t4.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    eprintln!(
        "[TESSERA TIMING 4096tok 4L] verify_bf16={verify_bf16_ms:.2}ms hydrate_bf16->bf16={hydrate_bf16_ms:.2}ms hydrate_mixed->bf16={hydrate_mixed_bf16_ms:.2}ms hydrate_mixed->fp8={hydrate_mixed_fp8_ms:.2}ms hydrate_mixed_rebase={hydrate_rebase_ms:.2}ms"
    );
}

#[test]
fn wave2_i4_partial_overlap_i7_device_cache_f2_zero_scrub_and_issue11_warmup() {
    use crate::mongrel_io::{MongrelHydratedCache, hydrate_slot_from, warmup_mongrel_runner};
    use std::collections::HashMap;
    use tessera_lower::{Platform, Precision};
    use tessera_run::{Base, Error as RunError, KvBulkOp, Run};

    struct MockBulkRunner {
        inner: Box<dyn Run>,
        warmed_up: bool,
        fail_upload_once: bool,
        zero_scrub_calls: usize,
        dev_cache: HashMap<[u8; 32], Vec<u8>>,
        dev_copy_calls: usize,
    }

    impl Run for MockBulkRunner {
        fn base(&self) -> &Base {
            self.inner.base()
        }
        fn device(&self) -> String {
            self.inner.device()
        }
        fn platform(&self) -> Platform {
            self.inner.platform()
        }
        fn precision(&self) -> Precision {
            self.inner.precision()
        }
        fn base_mut(&mut self) -> &mut Base {
            self.inner.base_mut()
        }
        fn replan(&mut self, plan: &tessera_lower::Plan) -> Result<(), RunError> {
            self.inner.replan(plan)
        }
        fn submit(&mut self, steps: std::ops::Range<usize>) -> Result<(), RunError> {
            self.inner.submit(steps)
        }
        fn repeat(&mut self, step: usize, times: usize) -> Result<f64, RunError> {
            self.inner.repeat(step, times)
        }
        fn kv_bulk(&mut self, op: KvBulkOp<'_, '_>) -> Result<bool, RunError> {
            match op {
                KvBulkOp::Warmup => {
                    self.warmed_up = true;
                    Ok(true)
                }
                KvBulkOp::Upload(spans) => {
                    if self.fail_upload_once {
                        self.fail_upload_once = false;
                        let half = (spans.len() / 2).max(1);
                        for &(s, off, bytes) in &spans[..half] {
                            self.inner.held_mut().upload_at(s, off, bytes)?;
                        }
                        return Err(RunError::Sizing);
                    }
                    for &(s, off, bytes) in spans {
                        self.inner.held_mut().upload_at(s, off, bytes)?;
                    }
                    Ok(true)
                }
                KvBulkOp::Zero(spans) => {
                    self.zero_scrub_calls += 1;
                    for &(s, off, len) in spans {
                        let z = vec![0u8; len];
                        self.inner.held_mut().upload_at(s, off, &z)?;
                    }
                    Ok(true)
                }
                KvBulkOp::CachePut { key, bytes } => {
                    self.dev_cache.insert(key, bytes.to_vec());
                    Ok(true)
                }
                KvBulkOp::CacheCopy { key, runs } => {
                    let Some(buf) = self.dev_cache.get(&key).cloned() else {
                        return Ok(false);
                    };
                    for &(src_off, dst_slot, dst_off, len) in runs {
                        self.inner.held_mut().upload_at(
                            dst_slot,
                            dst_off,
                            &buf[src_off..src_off + len],
                        )?;
                    }
                    self.dev_copy_calls += 1;
                    Ok(true)
                }
                KvBulkOp::CacheClear => {
                    self.dev_cache.clear();
                    Ok(true)
                }
                _ => Ok(false),
            }
        }
    }

    let geoms = [
        (5u32, 2usize, 64usize),
        (11, 2, 64),
        (17, 2, 64),
        (23, 2, 64),
    ];
    let context = 64usize;
    let n_tokens = 8usize;
    let pos_offset = 4u32;
    let captured_origin = 0u32; // delta_pos = +4
    let page = make_mkkv_page(
        &[KvQuantKind::Bf16; 4],
        false,
        n_tokens as u32,
        2,
        64,
        pos_offset,
        captured_origin,
    );

    let (base_runner, plan) = make_kv_runner(BF16_FORM, context, 4, false, 2, &geoms);
    let mut mock = MockBulkRunner {
        inner: base_runner,
        warmed_up: false,
        fail_upload_once: false,
        zero_scrub_calls: 0,
        dev_cache: HashMap::new(),
        dev_copy_calls: 0,
    };

    // 1. Issue 11: startup warmup invokes KvBulkOp::Warmup.
    assert!(warmup_mongrel_runner(&mut mock).unwrap());
    assert!(mock.warmed_up);

    // 2. F2: mid-upload failure MUST zero-scrub all partially uploaded KV spans back to 0!
    mock.fail_upload_once = true;
    let err = hydrate_slot_from(
        &mut mock,
        &plan,
        0,
        context,
        &page,
        pos_offset as usize,
        None,
    );
    assert!(err.is_err(), "simulated mid-upload error must propagate");
    assert_eq!(
        mock.zero_scrub_calls, 1,
        "mid-upload failure must trigger F2 zero-scrub"
    );
    for &(_, slot) in &mock.inner.plan().kept {
        if slot.len > 0 && mock.inner.plan().table != Some(slot) {
            assert!(
                mock.inner
                    .held()
                    .bytes(slot)
                    .unwrap()
                    .iter()
                    .all(|&b| b == 0),
                "F2 zero-scrub must leave zero dirty KV bytes after mid-upload error"
            );
        }
    }

    // 3. Full hydration into slot 0 populates the bounded device hydrated cache (`I7`).
    let mut hcache = MongrelHydratedCache::default();
    let rep_full = hydrate_slot_from(
        &mut mock,
        &plan,
        0,
        context,
        &page,
        pos_offset as usize,
        Some(&mut hcache),
    )
    .unwrap();
    assert_eq!(rep_full.attn_layers, vec![5, 11, 17, 23]);
    assert_eq!(hcache.stats().misses, 1);
    assert_eq!(hcache.stats().entries, 1);
    assert_eq!(mock.dev_cache.len(), 1);

    // 4. I4 partial-overlap slice-injection into slot 1:
    //    Seed slot 1 with overlapping rows [4..7), then slice-inject ONLY [7..12) from base_pos=7.
    //    Must preserve delta_pos = pos_offset - captured_origin (+4, NEVER +7) and hit device cache!
    let (mut ref_runner, _) = make_kv_runner(BF16_FORM, context, 4, false, 2, &geoms);
    hydrate_slot_from(
        ref_runner.as_mut(),
        &plan,
        1,
        context,
        &page,
        pos_offset as usize,
        None,
    )
    .unwrap();
    let table = mock
        .inner
        .plan()
        .table
        .map(|t| mock.inner.held().read_u32s(t, t.len).unwrap());
    for ml in &plan.attn {
        for kept_id in [ml.k_kept, ml.v_kept] {
            let (slot, info, fmt) =
                crate::bounded_io::kv_slot(mock.inner.as_ref(), kept_id).unwrap();
            let rb = ml.kv_heads * ml.k_head_dim * fmt.bytes();
            let ref_bytes = ref_runner.held().bytes(slot).unwrap();
            for pos in 4..7 {
                let p = crate::bounded_io::phys_row(1, pos, &info, table.as_deref());
                let off = p * rb;
                mock.inner
                    .held_mut()
                    .upload_at(slot, off, &ref_bytes[off..off + rb])
                    .unwrap();
            }
        }
    }

    let rep_part =
        hydrate_slot_from(&mut mock, &plan, 1, context, &page, 7, Some(&mut hcache)).unwrap();
    assert_eq!(rep_part.attn_layers, vec![5, 11, 17, 23]);
    assert_eq!(hcache.stats().device_hits, 1);
    assert_eq!(mock.dev_copy_calls, 1);

    for ml in &plan.attn {
        for kept_id in [ml.k_kept, ml.v_kept] {
            let (slot, info, fmt) =
                crate::bounded_io::kv_slot(mock.inner.as_ref(), kept_id).unwrap();
            let rb = ml.kv_heads * ml.k_head_dim * fmt.bytes();
            let got_bytes = mock.inner.held().bytes(slot).unwrap();
            let exp_bytes = ref_runner.held().bytes(slot).unwrap();
            for pos in 4..12 {
                let p = crate::bounded_io::phys_row(1, pos, &info, table.as_deref());
                let off = p * rb;
                assert_eq!(
                    &got_bytes[off..off + rb],
                    &exp_bytes[off..off + rb],
                    "partial-overlap RoPE slice mismatch at kept {kept_id} pos {pos}"
                );
            }
        }
    }

    // Out-of-slice NaN inside [0..3) MUST still fail closed on uncached partial-overlap!
    let mut bad_page = page.clone();
    if let MongrelPayload::Mkkv(ref mut m) = *std::sync::Arc::make_mut(&mut bad_page.payload) {
        m.layers[0].k_data[0..2].copy_from_slice(&0x7FC0u16.to_le_bytes());
    }
    assert!(
        hydrate_slot_from(&mut mock, &plan, 1, context, &bad_page, 7, None).is_err(),
        "out-of-slice NaN must still fail closed on uncached partial-overlap slice-injection"
    );

    // Missing left gap (`base_pos < pos_offset`) must fail closed.
    assert!(hydrate_slot_from(&mut mock, &plan, 1, context, &page, 2, None).is_err());

    // Cache clear evicts both host metadata and device backing.
    hcache.clear(Some(&mut mock));
    assert_eq!(hcache.stats().entries, 0);
    assert!(mock.dev_cache.is_empty());
}
