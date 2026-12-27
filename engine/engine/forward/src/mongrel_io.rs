//! Two-phase staging and upload for MongrelKV hydration.

use crate::bounded_io::{encode_row, kv_slot, phys_row, read_table};
use crate::mongrel::{AttnLayer, MixerKind, MongrelPlan, RebasePlan, check_page, resolve_rebase};
use mongrelkv::{
    MkkvLayer, PageFormat, PartialRopeDeltaTable, dequantize_hybrid_kv_to_f32,
    dequantize_mkkv_layer_to_f32,
};
use std::collections::BTreeMap;
use tessera_engine_hooks::{Error, MongrelError, MongrelPage, MongrelPayload, MongrelReport};
use tessera_graph::DType;
use tessera_lower::Slot;
use tessera_run::{KvBulkOp, Run};

struct WriteOp {
    slot: Slot,
    off: usize,
    bytes: Vec<u8>,
}

fn check_finite(vals: &[f32], label: &str) -> Result<(), MongrelError> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(MongrelError::Validation(format!(
            "{label} contains non-finite value"
        )));
    }
    Ok(())
}

fn stage_kv(
    runner: &dyn Run,
    table: Option<&[u32]>,
    seq_slot: usize,
    (kept_id, pos0, n_tokens): (u32, usize, usize),
    f32_rows: &[f32],
    width: usize,
    ops: &mut Vec<WriteOp>,
) -> Result<(), MongrelError> {
    let (slot, info, fmt) = kv_slot(runner, kept_id).map_err(|_| {
        MongrelError::Unsupported(format!("kept {kept_id} requires float KV storage"))
    })?;
    if seq_slot >= info.slots as usize
        || pos0 + n_tokens > info.context as usize
        || info.width as usize != width
    {
        return Err(MongrelError::Geometry(format!(
            "kept {kept_id} buffer bounds mismatch"
        )));
    }
    let rb = width * fmt.bytes();
    let span = runner.held().span(slot);
    let paged = table.is_some() && !info.interleaved && info.page_rows < info.context;
    if let Some(tbl) = table.filter(|_| paged) {
        let pps = (info.context as usize).div_ceil(info.page_rows as usize);
        if (seq_slot + 1) * pps > tbl.len() {
            return Err(MongrelError::Runtime("page table out of bounds".into()));
        }
    }
    let mut t = 0usize;
    while t < n_tokens {
        let p0 = phys_row(seq_slot, pos0 + t, &info, table);
        let mut run = 1usize;
        while t + run < n_tokens && phys_row(seq_slot, pos0 + t + run, &info, table) == p0 + run {
            run += 1;
        }
        let off = p0
            .checked_mul(rb)
            .ok_or_else(|| MongrelError::Runtime("KV byte offset overflow".into()))?;
        let byte_len = run * rb;
        if off.checked_add(byte_len).is_none_or(|e| e > span) {
            return Err(MongrelError::Runtime(format!(
                "kept {kept_id} write exceeds buffer span"
            )));
        }
        let mut buf = vec![0u8; byte_len];
        for r in 0..run {
            let row_src = &f32_rows[(t + r) * width..(t + r + 1) * width];
            encode_row(row_src, fmt, &mut buf[r * rb..(r + 1) * rb]);
        }
        ops.push(WriteOp {
            slot,
            off,
            bytes: buf,
        });
        t += run;
    }
    Ok(())
}

fn stage_state(
    runner: &dyn Run,
    seq_slot: usize,
    kept_id: u32,
    vals: &[f32],
    ops: &mut Vec<WriteOp>,
) -> Result<(), MongrelError> {
    let (slot, info, fmt) = kv_slot(runner, kept_id).map_err(|_| {
        MongrelError::Unsupported(format!("kept {kept_id} requires F32 state storage"))
    })?;
    if fmt != DType::F32
        || info.context != 1
        || info.interleaved
        || seq_slot >= info.slots as usize
        || info.width as usize != vals.len()
    {
        return Err(MongrelError::Geometry(format!(
            "state kept {kept_id} layout mismatch (expected {} f32s)",
            vals.len()
        )));
    }
    let byte_len = vals.len() * 4;
    let off = seq_slot
        .checked_mul(byte_len)
        .ok_or_else(|| MongrelError::Runtime("state offset overflow".into()))?;
    if off
        .checked_add(byte_len)
        .is_none_or(|e| e > runner.held().span(slot))
    {
        return Err(MongrelError::Runtime(format!(
            "state kept {kept_id} write exceeds buffer span"
        )));
    }
    let mut bytes = vec![0u8; byte_len];
    encode_row(vals, DType::F32, &mut bytes);
    ops.push(WriteOp { slot, off, bytes });
    Ok(())
}

fn rebase_keys(
    k: &mut [f32],
    head_dim: usize,
    rebase: &RebasePlan,
    delta_pos: i128,
) -> Result<(), MongrelError> {
    let table = PartialRopeDeltaTable::new_with_options(
        delta_pos,
        rebase.slice_width,
        rebase.rope_dim,
        rebase.rope_base,
        rebase.rope_style,
        1.0,
        None,
    )?;
    for head in k.chunks_exact_mut(head_dim) {
        let slice = &mut head[rebase.offset..rebase.offset + rebase.slice_width];
        table.apply_in_place(slice)?;
    }
    Ok(())
}

fn split_conv(
    src: &[f32],
    hist_len: usize,
    widths: [usize; 3],
    label: &str,
) -> Result<[Vec<f32>; 3], MongrelError> {
    let total = widths[0] + widths[1] + widths[2];
    if src.len() != hist_len * total {
        return Err(MongrelError::Geometry(format!(
            "{label} conv len {} != {}",
            src.len(),
            hist_len * total
        )));
    }
    check_finite(src, label)?;
    let mut a = Vec::with_capacity(hist_len * widths[0]);
    let mut b = Vec::with_capacity(hist_len * widths[1]);
    let mut c = Vec::with_capacity(hist_len * widths[2]);
    for tap in 0..hist_len {
        let row = &src[tap * total..(tap + 1) * total];
        a.extend_from_slice(&row[..widths[0]]);
        b.extend_from_slice(&row[widths[0]..widths[0] + widths[1]]);
        c.extend_from_slice(&row[widths[0] + widths[1]..]);
    }
    Ok([a, b, c])
}

/// Transposes `[H, A, B]` wire state to `[H, B, A]`.
pub fn transpose_state(
    src: &[f32],
    heads: usize,
    a: usize,
    b: usize,
    label: &str,
) -> Result<Vec<f32>, MongrelError> {
    let expect = heads * a * b;
    if src.len() != expect {
        return Err(MongrelError::Geometry(format!(
            "{label} len {} != {expect}",
            src.len()
        )));
    }
    check_finite(src, label)?;
    let mut dst = vec![0.0f32; expect];
    for h in 0..heads {
        let base = h * a * b;
        for ia in 0..a {
            for ib in 0..b {
                dst[base + ib * a + ia] = src[base + ia * b + ib];
            }
        }
    }
    Ok(dst)
}

/// Hydrates `page` atomically into `seq_slot` on `runner`.
pub fn hydrate_slot(
    runner: &mut dyn Run,
    plan: &MongrelPlan,
    seq_slot: usize,
    context: usize,
    page: &MongrelPage,
) -> Result<MongrelReport, Error> {
    check_page(plan, page, context)?;
    let table = read_table(runner)?;
    let mut ops = Vec::new();
    let mut attn_layers = Vec::new();
    let mut skipped_swa = Vec::new();
    let mut delta_layers = Vec::new();
    let mut ssm_layers = Vec::new();

    match &page.payload {
        MongrelPayload::Mkkv(mkkv) => {
            let delta_pos = i128::from(page.pos_offset) - i128::from(page.captured_origin);
            let by_id: BTreeMap<u32, &MkkvLayer> = mkkv
                .layers
                .iter()
                .map(|l| (u32::from(l.layer_id), l))
                .collect();
            for ml in &plan.attn {
                if ml.shared_from.is_some() {
                    continue;
                }
                let Some(&pl) = by_id.get(&ml.layer_id) else {
                    skipped_swa.push(ml.layer_id);
                    continue;
                };
                let (mut k, v) =
                    dequantize_mkkv_layer_to_f32(pl, mkkv.quant, mkkv.n_tokens, mkkv.n_kv_heads)
                        .map_err(MongrelError::from)?;
                check_finite(&k, "MKKV K")?;
                check_finite(&v, "MKKV V")?;
                if delta_pos != 0 {
                    let rb = resolve_rebase(ml, page)?;
                    rebase_keys(&mut k, ml.k_head_dim, &rb, delta_pos)?;
                }
                let width = ml.kv_heads * ml.k_head_dim;
                let pos0 = page.pos_offset as usize;
                let nt = page.n_tokens as usize;
                stage_kv(
                    runner,
                    table.as_deref(),
                    seq_slot,
                    (ml.k_kept, pos0, nt),
                    &k,
                    width,
                    &mut ops,
                )?;
                stage_kv(
                    runner,
                    table.as_deref(),
                    seq_slot,
                    (ml.v_kept, pos0, nt),
                    &v,
                    width,
                    &mut ops,
                )?;
                attn_layers.push(ml.layer_id);
            }
        }
        MongrelPayload::Mhsp(mhsp) => {
            let n_pos = mhsp.envelope.n_pos as usize;
            let is_q8 = mhsp.header.kv_type.is_q8_0();
            for layer in &mhsp.layers {
                let lid = u32::from(layer.row.layer_id);
                match plan.mixers[lid as usize] {
                    MixerKind::Delta(di) => {
                        let dl = &plan.delta[di];
                        let gdn = layer.gdn.as_ref().expect("checked gdn");
                        let conv_raw = gdn.conv_state.as_ref().expect("checked conv");
                        let st_raw = gdn.state.as_ref().expect("checked state");
                        let k_w = dl.key_heads * dl.key_dim;
                        let v_w = dl.value_heads * dl.value_dim;
                        let parts = split_conv(conv_raw, dl.hist_len, [k_w, k_w, v_w], "MHSP")?;
                        for (kept_id, part) in dl.conv_kept.into_iter().zip(&parts) {
                            stage_state(runner, seq_slot, kept_id, part, &mut ops)?;
                        }
                        let tr = transpose_state(
                            st_raw,
                            dl.value_heads,
                            dl.value_dim,
                            dl.key_dim,
                            "MHSP GDN state",
                        )?;
                        stage_state(runner, seq_slot, dl.state_kept, &tr, &mut ops)?;
                        delta_layers.push(lid);
                    }
                    MixerKind::Attn(ai) => {
                        let al = &plan.attn[ai];
                        let k_raw = layer.k_bytes.as_ref().expect("checked k");
                        let v_raw = layer.v_bytes.as_ref().expect("checked v");
                        let k = dequantize_hybrid_kv_to_f32(
                            k_raw,
                            is_q8,
                            mhsp.envelope.n_pos,
                            mhsp.header.n_kv_heads,
                            mhsp.header.head_dim,
                            "MHSP QSA K",
                        )
                        .map_err(MongrelError::from)?;
                        let v = dequantize_hybrid_kv_to_f32(
                            v_raw,
                            is_q8,
                            mhsp.envelope.n_pos,
                            mhsp.header.n_kv_heads,
                            mhsp.header.head_dim,
                            "MHSP QSA V",
                        )
                        .map_err(MongrelError::from)?;
                        check_finite(&k, "MHSP QSA K")?;
                        check_finite(&v, "MHSP QSA V")?;
                        let width = al.kv_heads * al.k_head_dim;
                        stage_kv(
                            runner,
                            table.as_deref(),
                            seq_slot,
                            (al.k_kept, 0, n_pos),
                            &k,
                            width,
                            &mut ops,
                        )?;
                        stage_kv(
                            runner,
                            table.as_deref(),
                            seq_slot,
                            (al.v_kept, 0, n_pos),
                            &v,
                            width,
                            &mut ops,
                        )?;
                        attn_layers.push(lid);
                    }
                    MixerKind::Ssm(_) => unreachable!("checked in check_mhsp"),
                }
            }
        }
        MongrelPayload::Chsp(chsp) => {
            let n_pos = chsp.envelope.n_pos as usize;
            let is_q8 = chsp.header.kv_type.is_q8_0();
            for (sl, ml) in plan.ssm.iter().zip(&chsp.mamba_layers) {
                let x_w = sl.heads * sl.head_dim;
                let g_w = sl.groups * sl.state_size;
                let parts = split_conv(&ml.conv_state, sl.hist_len, [x_w, g_w, g_w], "CHSP")?;
                for (kept_id, part) in sl.conv_kept.into_iter().zip(&parts) {
                    stage_state(runner, seq_slot, kept_id, part, &mut ops)?;
                }
                let tr = transpose_state(
                    &ml.ssm_state,
                    sl.heads,
                    sl.head_dim,
                    sl.state_size,
                    "CHSP SSM state",
                )?;
                stage_state(runner, seq_slot, sl.state_kept, &tr, &mut ops)?;
                ssm_layers.push(sl.layer_id);
            }
            let own_attn: Vec<&AttnLayer> = plan
                .attn
                .iter()
                .filter(|l| l.shared_from.is_none())
                .collect();
            for (al, pl) in own_attn.into_iter().zip(&chsp.attn_layers) {
                let k = dequantize_hybrid_kv_to_f32(
                    &pl.k_bytes,
                    is_q8,
                    chsp.envelope.n_pos,
                    chsp.header.n_kv_heads,
                    chsp.header.head_dim,
                    "CHSP attn K",
                )
                .map_err(MongrelError::from)?;
                let v = dequantize_hybrid_kv_to_f32(
                    &pl.v_bytes,
                    is_q8,
                    chsp.envelope.n_pos,
                    chsp.header.n_kv_heads,
                    chsp.header.head_dim,
                    "CHSP attn V",
                )
                .map_err(MongrelError::from)?;
                check_finite(&k, "CHSP attn K")?;
                check_finite(&v, "CHSP attn V")?;
                let width = al.kv_heads * al.k_head_dim;
                stage_kv(
                    runner,
                    table.as_deref(),
                    seq_slot,
                    (al.k_kept, 0, n_pos),
                    &k,
                    width,
                    &mut ops,
                )?;
                stage_kv(
                    runner,
                    table.as_deref(),
                    seq_slot,
                    (al.v_kept, 0, n_pos),
                    &v,
                    width,
                    &mut ops,
                )?;
                attn_layers.push(al.layer_id);
            }
        }
    }

    // Commit all validated writes atomically.
    let spans: Vec<(Slot, usize, &[u8])> = ops
        .iter()
        .map(|w| (w.slot, w.off, w.bytes.as_slice()))
        .collect();
    if !runner.kv_bulk(KvBulkOp::Upload(&spans))? {
        for w in &ops {
            runner.held_mut().upload_at(w.slot, w.off, &w.bytes)?;
        }
    }
    let format = page.format;
    debug_assert!(matches!(
        format,
        PageFormat::Mkkv | PageFormat::Mhsp | PageFormat::Chsp
    ));
    Ok(MongrelReport {
        format,
        n_tokens: page.n_tokens,
        pos_offset: page.pos_offset,
        attn_layers,
        skipped_swa,
        delta_layers,
        ssm_layers,
    })
}
