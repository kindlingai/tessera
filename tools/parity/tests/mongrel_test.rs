//! End-to-end CPU tests for MongrelKV on Gemma 4, Qwen 3.5, and Nemotron-H.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tessera_engine::mongrelkv::{
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage,
    HybridEnvelope, HybridFamily, HybridRecurrentQuant, KvQuantKind, MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_KV, MkkvLayer,
    MkkvPage, MongrelKvScope, PageFormat, Qwen4GdnState, Qwen4Header, Qwen4KvType, Qwen4LayerRow,
    Qwen4LayerState, Qwen4StatePage, quantize_f32_to_f16_bytes, quantize_f32_to_q8_0_bytes,
    quantize_mkkv_tensor, sha256_bytes,
};
use tessera_engine::testing::{float_weights, host_settings, kept_k, read_kept, req, row};
use tessera_engine::{
    Batch, Engine, Fair, MongrelConfig, MongrelPage, MongrelPayload, MongrelRequest, Recipe,
    SwaPolicy, load_page,
};
use tessera_lower::kept as layout;
use tessera_models::{gemma4, nemotron_h, qwen35};
use tessera_trace::Linear;

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-mk-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}
fn read_kv_rows(eng: &mut Engine, kept_id: u32, slot: usize, n: usize) -> Vec<f32> {
    let (all, info) = read_kept(eng, kept_id);
    let w = info.width as usize;
    (0..n)
        .flat_map(|pos| {
            let r = if info.interleaved {
                pos * info.slots as usize + slot
            } else {
                slot * info.context as usize + pos
            };
            all[r * w..(r + 1) * w].to_vec()
        })
        .collect()
}
fn read_slot_state(eng: &mut Engine, kept_id: u32, slot: usize) -> Vec<f32> {
    let (all, info) = read_kept(eng, kept_id);
    let w = info.width as usize;
    all[slot * w..(slot + 1) * w].to_vec()
}
fn transpose_3d(src: &[f32], h: usize, a: usize, b: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; h * a * b];
    for hi in 0..h {
        for ia in 0..a {
            for ib in 0..b {
                dst[hi * a * b + ib * a + ia] = src[hi * a * b + ia * b + ib];
            }
        }
    }
    dst
}
fn max_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}
fn join_conv(eng: &mut Engine, ids: [u32; 3], hist: usize, w: [usize; 3]) -> Vec<f32> {
    let p = ids.map(|id| read_slot_state(eng, id, 0));
    let mut out = Vec::new();
    for t in 0..hist {
        for i in 0..3 {
            out.extend_from_slice(&p[i][t * w[i]..(t + 1) * w[i]]);
        }
    }
    out
}
fn gemma_cfg() -> gemma4::Config {
    let mut c = gemma4::small();
    (
        c.stack.max_seqs,
        c.stack.max_context,
        c.stack.vocab,
        c.stack.hidden,
    ) = (2, 32, 64, 32);
    (
        c.stack.heads,
        c.stack.head_dim,
        c.stack.ffn,
        c.kv_heads,
        c.full_kv_heads,
    ) = (2, 16, 64, 2, 2);
    (c.full_head_dim, c.full_turned, c.per_layer, c.window) = (64, 16, 0, 4);
    c
}

#[test]
fn gemma4_sparse_mkkv() {
    let cfg = gemma_cfg();
    let (g, s, r) = (
        gemma4::stepper::<Linear>(&cfg),
        host_settings(),
        Recipe::default(),
    );
    let w = float_weights(&g, 77);
    let (mut ref_eng, mut mk_eng) = (
        Engine::open(g.clone(), 32, &r, &s).unwrap(),
        Engine::open_mongrel(g.clone(), 32, &r, &s).unwrap(),
    );
    ref_eng.load(&w).unwrap();
    mk_eng.load(&w).unwrap();
    let (prefix, cont) = ([3u32, 7, 11, 15], [19u32, 23]);
    let std_rows: Vec<_> = prefix
        .iter()
        .chain(&cont)
        .enumerate()
        .map(|(p, &t)| row(1, t, p as u32))
        .collect();
    assert!(
        max_err(
            &ref_eng.last_logits(&std_rows).unwrap().0,
            &mk_eng.last_logits(&std_rows).unwrap().0
        ) < 1e-5
    );
    ref_eng
        .fill(
            &prefix
                .iter()
                .enumerate()
                .map(|(p, &t)| row(0, t, p as u32))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let plan = mk_eng.mongrel_plan().unwrap();
    assert!(plan.swa_rewritten);
    let l1 = plan.attn.iter().find(|l| l.layer_id == 1).unwrap();
    let (kd, ks) = quantize_mkkv_tensor(
        &read_kv_rows(&mut ref_eng, l1.k_kept, 0, 4),
        KvQuantKind::Int8Group32,
    )
    .unwrap();
    let (vd, vs) = quantize_mkkv_tensor(
        &read_kv_rows(&mut ref_eng, l1.v_kept, 0, 4),
        KvQuantKind::Int8Group32,
    )
    .unwrap();
    let mkkv = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 4,
        n_kv_heads: 2,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim: 64,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: kd,
            v_data: vd,
            k_scales_f16: ks,
            v_scales_f16: vs,
        }],
    };
    let reject_page = MongrelPage {
        format: PageFormat::Mkkv,
        page_sha256: "a".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "a".repeat(64)),
        pos_offset: 0,
        captured_origin: 0,
        n_tokens: 4,
        rope_base: None,
        rope_dim: None,
        rope_style: None,
        swa_policy: SwaPolicy::Reject,
        manifest: None,
        payload: MongrelPayload::Mkkv(mkkv),
    };
    assert!(mk_eng.hydrate_mongrel(0, &reject_page).is_err());
    let ok_page = MongrelPage {
        swa_policy: SwaPolicy::CompactSkip,
        ..reject_page
    };
    let rep = mk_eng.hydrate_mongrel(0, &ok_page).unwrap();
    assert_eq!((rep.attn_layers, rep.skipped_swa), (vec![1], vec![0]));
    let (logits, _) = mk_eng
        .last_logits(&[row(0, cont[0], 4), row(0, cont[1], 5)])
        .unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
    let l0 = plan.attn.iter().find(|l| l.layer_id == 0).unwrap();
    let swa = read_kv_rows(&mut mk_eng, l0.k_kept, 0, 6);
    let sw = l0.kv_heads * l0.k_head_dim;
    assert!(swa[..2 * sw].iter().any(|&v| v != 0.0) && swa[4 * sw..].iter().all(|&v| v == 0.0));
    let paged = Recipe {
        kept: &layout::PAGED16,
        kept_rows: Some(64),
        ..Recipe::default()
    };
    let mut batch_eng = Engine::open_mongrel(g, 32, &paged, &s).unwrap();
    batch_eng.load(&w).unwrap();
    let mut batch = Batch::new(&mut batch_eng, Box::new(Fair));
    batch.reuse();
    let mut mk_req = req(&cont, 2);
    mk_req.mongrel = Some(Arc::new(ok_page));
    batch.submit(mk_req, Box::new(|_| true));
    while batch.step().unwrap() {}
    let ev_box = Arc::new(Mutex::new(Vec::new()));
    let ev_c = ev_box.clone();
    batch.submit(
        req(&cont, 1),
        Box::new(move |e| {
            ev_c.lock().unwrap().push(e);
            true
        }),
    );
    while batch.step().unwrap() {}
    assert_eq!(kept_k(&ev_box.lock().unwrap()), None);
}

#[test]
fn qwen35_mhsp_parity() {
    let mut cfg = qwen35::small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 16);
    let (g, s, r) = (qwen35::stepper(&cfg), host_settings(), Recipe::default());
    let w = float_weights(&g, 101);
    let mut ref_eng = Engine::open(g.clone(), 16, &r, &s).unwrap();
    ref_eng.load(&w).unwrap();
    let (prefix, next_tok) = ([2u32, 5, 9, 13], 17u32);
    ref_eng
        .fill(
            &prefix
                .iter()
                .enumerate()
                .map(|(p, &t)| row(0, t, p as u32))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let plan = ref_eng.mongrel_plan().unwrap();
    let (dl, al) = (&plan.delta[0], &plan.attn[0]);
    let conv_wire = join_conv(
        &mut ref_eng,
        dl.conv_kept,
        dl.hist_len,
        [
            dl.key_heads * dl.key_dim,
            dl.key_heads * dl.key_dim,
            dl.value_heads * dl.value_dim,
        ],
    );
    let st_wire = transpose_3d(
        &read_slot_state(&mut ref_eng, dl.state_kept, 0),
        dl.value_heads,
        dl.key_dim,
        dl.value_dim,
    );
    let (k_ref, v_ref) = (
        read_kv_rows(&mut ref_eng, al.k_kept, 0, 4),
        read_kv_rows(&mut ref_eng, al.v_kept, 0, 4),
    );
    let (want_logits, _) = ref_eng.last_logits(&[row(0, next_tok, 4)]).unwrap();
    let tok_hist: Vec<i32> = prefix.iter().map(|&t| t as i32).collect();
    let p_sha = sha256_bytes(
        &tok_hist
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let dir = scratch("mhsp");
    let cfg_mk = MongrelConfig {
        allowed_dirs: vec![dir.clone()],
        ..MongrelConfig::default()
    };
    for (label, quant, kv_type, tol) in [
        (
            "v1_fp32",
            HybridRecurrentQuant::Fp32,
            Qwen4KvType::F16,
            5e-2,
        ),
        (
            "v2_q8",
            HybridRecurrentQuant::Int8Group32,
            Qwen4KvType::Q8_0,
            2e-1,
        ),
        (
            "v2_bf16",
            HybridRecurrentQuant::Bf16,
            Qwen4KvType::F16,
            1e-1,
        ),
    ] {
        let (kb, vb) = match kv_type {
            Qwen4KvType::F16 => (
                quantize_f32_to_f16_bytes(&k_ref, "k").unwrap(),
                quantize_f32_to_f16_bytes(&v_ref, "v").unwrap(),
            ),
            Qwen4KvType::Q8_0 => (
                quantize_f32_to_q8_0_bytes(&k_ref, "k").unwrap(),
                quantize_f32_to_q8_0_bytes(&v_ref, "v").unwrap(),
            ),
        };
        let mut page = Qwen4StatePage {
            envelope: HybridEnvelope::new_with_quant(
                HybridFamily::Qwen4,
                4,
                cfg.stack.hidden as u32,
                [0x11; 32],
                [0x22; 32],
                [0x33; 32],
                p_sha,
                quant,
            ),
            header: Qwen4Header {
                hidden: cfg.stack.hidden as u32,
                n_layers: 2,
                n_qsa: 1,
                n_gdn: 1,
                n_kv_heads: al.kv_heads as u32,
                head_dim: al.k_head_dim as u32,
                idx_hd: 0,
                idx_kpool: 0,
                ple_index: 0,
                hc: if label == "v2_q8" { 1 } else { 0 },
                gdn_nk: dl.key_heads as u32,
                gdn_nv: dl.value_heads as u32,
                gdn_dk: dl.key_dim as u32,
                gdn_dv: dl.value_dim as u32,
                gdn_dconv: (dl.hist_len + 1) as u32,
                ple_conv_k: 1,
                ple_ngram: 1,
                vocab: cfg.stack.vocab as u32,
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
                        n_pool: 4,
                        reserved: 0,
                    },
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some(conv_wire.clone()),
                        state: Some(st_wire.clone()),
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
                    k_bytes: Some(kb),
                    v_bytes: Some(vb),
                    indexer: None,
                    gdn: None,
                },
            ],
            ple_conv: Vec::new(),
            tok_hist: tok_hist.clone(),
            last_h_nextn: if label == "v2_q8" {
                vec![0.0f32; cfg.stack.hidden as usize]
            } else {
                Vec::new()
            },
        };
        if label == "v2_bf16" {
            page.layers.reverse();
        }
        let path = dir.join(format!("{label}.mhsp"));
        fs::write(&path, page.encode().unwrap()).unwrap();
        let loaded = load_page(
            &MongrelRequest {
                page_path: path,
                ..MongrelRequest::default()
            },
            &cfg_mk,
        )
        .unwrap();
        let mut fresh = Engine::open_mongrel(g.clone(), 16, &r, &s).unwrap();
        fresh.load(&w).unwrap();
        let rep = fresh.hydrate_mongrel(0, &loaded).unwrap();
        assert_eq!((rep.delta_layers, rep.attn_layers), (vec![0], vec![1]));
        assert!(
            max_err(
                &want_logits,
                &fresh.last_logits(&[row(0, next_tok, 4)]).unwrap().0
            ) < tol
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nemotron_chsp_parity() {
    let mut cfg = nemotron_h::Config::small();
    (
        cfg.stack.max_seqs,
        cfg.stack.max_context,
        cfg.mamba.head_dim,
        cfg.mamba.state_size,
    ) = (2, 16, 8, 8);
    let (g, s, r) = (
        nemotron_h::stepper(&cfg),
        host_settings(),
        Recipe::default(),
    );
    let w = float_weights(&g, 202);
    let mut ref_eng = Engine::open(g.clone(), 16, &r, &s).unwrap();
    ref_eng.load(&w).unwrap();
    let (prefix, next_tok) = ([1u32, 4, 8, 12], 19u32);
    ref_eng
        .fill(
            &prefix
                .iter()
                .enumerate()
                .map(|(p, &t)| row(0, t, p as u32))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let plan = ref_eng.mongrel_plan().unwrap();
    let (sl, al) = (&plan.ssm[0], &plan.attn[0]);
    assert!(al.rope.is_none());
    let conv_wire = join_conv(
        &mut ref_eng,
        sl.conv_kept,
        sl.hist_len,
        [
            sl.heads * sl.head_dim,
            sl.groups * sl.state_size,
            sl.groups * sl.state_size,
        ],
    );
    let st_wire = transpose_3d(
        &read_slot_state(&mut ref_eng, sl.state_kept, 0),
        sl.heads,
        sl.state_size,
        sl.head_dim,
    );
    let (k_ref, v_ref) = (
        read_kv_rows(&mut ref_eng, al.k_kept, 0, 4),
        read_kv_rows(&mut ref_eng, al.v_kept, 0, 4),
    );
    let (want_logits, _) = ref_eng.last_logits(&[row(0, next_tok, 4)]).unwrap();
    let dir = scratch("chsp");
    let cfg_mk = MongrelConfig {
        allowed_dirs: vec![dir.clone()],
        ..MongrelConfig::default()
    };
    for (label, quant, tol) in [
        ("v1_fp32", HybridRecurrentQuant::Fp32, 5e-2),
        ("v2_q8", HybridRecurrentQuant::Int8Group32, 2e-1),
        ("v2_bf16", HybridRecurrentQuant::Bf16, 1e-1),
    ] {
        let page = CascadeStatePage {
            envelope: HybridEnvelope::new_with_quant(
                HybridFamily::Cascade,
                4,
                cfg.stack.hidden as u32,
                [0x44; 32],
                [0x55; 32],
                [0x66; 32],
                [0x77; 32],
                quant,
            ),
            header: CascadeHeader {
                hidden: cfg.stack.hidden as u32,
                n_mamba: 1,
                n_attn: 1,
                n_heads: cfg.stack.heads as u32,
                n_kv_heads: al.kv_heads as u32,
                head_dim: al.k_head_dim as u32,
                rope_dim: 0,
                ssm_conv_kernel: (sl.hist_len + 1) as u32,
                ssm_inner_size: (sl.heads * sl.head_dim) as u32,
                ssm_n_groups: sl.groups as u32,
                ssm_state_size: sl.state_size as u32,
                ssm_n_heads: sl.heads as u32,
                ssm_head_dim: sl.head_dim as u32,
                kv_type: CascadeKvType::F16,
                last_hidden_valid: 1,
                position_contract: b"nope_mamba2".to_vec(),
                layer_pattern: b"ME*-".to_vec(),
            },
            mamba_layers: vec![CascadeMambaLayer {
                conv_state: conv_wire.clone(),
                ssm_state: st_wire.clone(),
            }],
            attn_layers: vec![CascadeAttnLayer {
                k_bytes: quantize_f32_to_f16_bytes(&k_ref, "k").unwrap(),
                v_bytes: quantize_f32_to_f16_bytes(&v_ref, "v").unwrap(),
            }],
            last_hidden: vec![0.0f32; cfg.stack.hidden as usize],
        };
        let path = dir.join(format!("{label}.chsp"));
        fs::write(&path, page.encode().unwrap()).unwrap();
        let loaded = load_page(
            &MongrelRequest {
                page_path: path,
                ..MongrelRequest::default()
            },
            &cfg_mk,
        )
        .unwrap();
        let mut fresh = Engine::open_mongrel(g.clone(), 16, &r, &s).unwrap();
        fresh.load(&w).unwrap();
        let rep = fresh.hydrate_mongrel(0, &loaded).unwrap();
        assert_eq!((rep.ssm_layers, rep.attn_layers), (vec![0], vec![1]));
        assert!(
            max_err(
                &want_logits,
                &fresh.last_logits(&[row(0, next_tok, 4)]).unwrap().0
            ) < tol
        );
        let mut gemma =
            Engine::open_mongrel(gemma4::stepper::<Linear>(&gemma_cfg()), 32, &r, &s).unwrap();
        assert!(
            gemma
                .hydrate_mongrel(0, &loaded)
                .unwrap_err()
                .to_string()
                .contains("unsupported architecture")
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
