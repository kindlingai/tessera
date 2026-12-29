//! Plan-level remote KV layer grouping and sparse site discovery.

use crate::{Arg, Extent, KeptInfo, Launch, Plan, Slot};
use std::collections::HashMap;

const HOST_ALIGN: usize = 256;

/// Per-kept-index byte offset and page byte stride in host RAM.
pub type HostSpans = HashMap<u32, (usize, usize)>;

/// Computes host offsets, total size, and whether entries are replicated.
pub fn host_layout(
    plan: &Plan,
    pages: usize,
    page_rows: usize,
) -> Option<(HostSpans, usize, bool)> {
    if pages == 0 || page_rows == 0 {
        return None;
    }
    let paged = |i: &KeptInfo| i.context > 1 && i.page_rows as usize == page_rows;
    let has_sparse = plan.kept_info.iter().any(|i| i.sparse && paged(i));
    let (mut by_index, mut total, mut shareable) = (HashMap::new(), 0usize, true);
    for (&(index, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
        if !paged(info) || (has_sparse && !info.sparse) {
            continue;
        }
        let elems = page_rows.checked_mul(info.width as usize)?;
        let pbytes = slot.form.bytes(elems);
        if pbytes > 0 {
            let page_bytes = pages.checked_mul(pbytes)?;
            let rounded = page_bytes
                .checked_add(HOST_ALIGN - 1)
                .and_then(|n| n.checked_div(HOST_ALIGN))
                .and_then(|n| n.checked_mul(HOST_ALIGN))?;
            let next = total.checked_add(rounded)?;
            by_index.insert(index, (total, pbytes));
            total = next;
            shareable &= info.replicated;
        }
    }
    (!by_index.is_empty() && total > 0).then_some((by_index, total, shareable))
}

/// Sparse indexed MLA launch site eligible for row-granular remote fetch.
#[derive(Clone, Debug)]
pub struct SparseSite {
    pub step_idx: usize,
    pub ki: u32,
    pub kv_key: (u32, usize),
    pub tree: bool,
    pub ids: (Slot, usize),
    pub slots: (Slot, usize),
    pub positions: (Slot, usize),
    pub meta: Option<(Slot, usize)>,
    pub rows: usize,
    pub picks: usize,
    pub keys: Extent,
    pub before: u32,
    pub after: u32,
}

/// One layer group of steps reading remote KV staging buffers.
#[derive(Clone, Debug)]
pub struct RemoteGroup {
    pub first_at: usize,
    pub last_at: usize,
    pub tensors: Vec<(u32, (u32, usize), usize, usize)>,
    pub stage_bytes: usize,
    pub sparse: Option<SparseSite>,
}

fn arg_u32(arg: &Arg) -> Option<u32> {
    match arg {
        Arg::Value(b) if b.len() == 4 => Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        _ => None,
    }
}

fn arg_buf(arg: &Arg) -> Option<(Slot, usize)> {
    match arg {
        Arg::Buffer(slot, Extent::Fixed(skip)) => Some((*slot, *skip)),
        _ => None,
    }
}

fn arg_extent(arg: &Arg) -> Option<Extent> {
    match arg {
        Arg::Size(e) => Some(*e),
        _ => arg_u32(arg).map(|v| Extent::Fixed(v as usize)),
    }
}

fn parse_sparse(
    step_idx: usize,
    name: &str,
    launch: &Launch,
    by_slot: &HashMap<(u32, usize), u32>,
) -> Option<SparseSite> {
    let a = &launch.args;
    let mla = matches!(name, "fast_mla_attend" | "fast_mla_attend_64");
    let tree = matches!(
        name,
        "cuda_tree_mla_attend"
            | "cuda_tree_mla16_attend"
            | "cuda_tree_mla32_attend"
            | "cuda_tree_mla64_attend"
    );
    if !mla && !tree {
        return None;
    }
    let (kv_i, fl_i, ids_i, sl_i, pos_i, rows_i, keys_i, picks_i, bef_i) = if mla {
        (20, 13, 2, 3, 4, 8, 9, 12, 14)
    } else {
        (2, 15, 3, 4, 5, 10, 11, 14, 16)
    };
    if a.len() <= kv_i.max(bef_i) || arg_u32(&a[fl_i]) != Some(1) {
        return None;
    }
    let Arg::KeptHost(kv_slot) = a[kv_i] else {
        return None;
    };
    let kv_key = (kv_slot.buffer, kv_slot.offset);
    let ki = *by_slot.get(&kv_key)?;
    let meta = if tree { Some(arg_buf(&a[7])?) } else { None };
    Some(SparseSite {
        step_idx,
        ki,
        kv_key,
        tree,
        ids: arg_buf(&a[ids_i])?,
        slots: arg_buf(&a[sl_i])?,
        positions: arg_buf(&a[pos_i])?,
        meta,
        rows: arg_u32(&a[rows_i])? as usize,
        picks: arg_u32(&a[picks_i])? as usize,
        keys: arg_extent(&a[keys_i])?,
        before: arg_u32(&a[bef_i])?,
        after: if mla { arg_u32(&a[15])? } else { 0 },
    })
}

/// Groups `plan` steps taking `Arg::KeptHost` per layer.
pub fn remote_groups(
    plan: &Plan,
    by_slot: &HashMap<(u32, usize), u32>,
    pbytes_of: impl Fn(u32) -> Option<usize>,
) -> Vec<RemoteGroup> {
    let mut out: Vec<RemoteGroup> = Vec::new();
    for (at, step) in plan.steps.iter().enumerate() {
        let (mut seen, mut site, name) = (Vec::new(), None, step.kernel.name());
        for launch in &step.launches() {
            if site.is_none() {
                site = parse_sparse(at, name, launch, by_slot);
            }
            for arg in &launch.args {
                if let Arg::KeptHost(slot) = arg {
                    let key = (slot.buffer, slot.offset);
                    if let Some(&ki) = by_slot.get(&key)
                        && !seen.iter().any(|&(_, k)| k == key)
                    {
                        seen.push((ki, key));
                    }
                }
            }
        }
        if seen.is_empty() {
            continue;
        }
        if let Some(last) = out.last_mut()
            && seen
                .iter()
                .all(|&(_, k)| last.tensors.iter().any(|t| t.1 == k))
        {
            last.last_at = at;
            last.sparse = site.or(last.sparse.take());
            continue;
        }
        let (mut tensors, mut off) = (Vec::with_capacity(seen.len()), 0usize);
        for (ki, key) in seen {
            let pb = pbytes_of(ki).unwrap_or(0);
            if pb > 0 {
                tensors.push((ki, key, off, pb));
                off = off.saturating_add(pb.next_multiple_of(HOST_ALIGN));
            }
        }
        if !tensors.is_empty() {
            out.push(RemoteGroup {
                first_at: at,
                last_at: at,
                tensors,
                stage_bytes: off,
                sparse: site,
            });
        }
    }
    out
}

/// One paged KV layer prepared for bulk page copy.
pub struct CopyLayer {
    pub index: u32,
    pub slot: Slot,
    pub elems: usize,
    pub pbytes: usize,
    pub dev_base: u64,
    pub span: usize,
}

/// Collects paged KV layers and total page bytes.
pub fn copy_layers(
    plan: &Plan,
    page_rows: usize,
    pbytes_of: impl Fn(u32) -> Option<usize>,
    dev_ptr: impl Fn(Slot) -> u64,
    span_of: impl Fn(Slot) -> usize,
) -> (Vec<CopyLayer>, usize) {
    let (mut layers, mut sum) = (Vec::new(), 0usize);
    for (&(index, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
        if let Some(pbytes) = pbytes_of(index) {
            layers.push(CopyLayer {
                index,
                slot,
                elems: page_rows * info.width as usize,
                pbytes,
                dev_base: dev_ptr(slot) + slot.start() as u64,
                span: span_of(slot),
            });
            sum += pbytes;
        }
    }
    (layers, sum)
}

/// GPU `(dev_ptr, host_ptr, len)` spans and per-layer `(off, page)` pairs.
pub type CopyChunk = (Vec<(u64, *mut u8, usize)>, Vec<(u32, Vec<(usize, u32)>)>);

/// Builds GPU spans and per-layer `(off, remote_page)` lists for `chunk`.
pub fn chunk_spans(
    layers: &[CopyLayer],
    chunk: &[(u32, u32)],
    xfer_host: u64,
) -> Option<CopyChunk> {
    let (mut spans, mut per_layer, mut off) =
        (Vec::new(), Vec::with_capacity(layers.len()), 0usize);
    for l in layers {
        let mut lp = Vec::with_capacity(chunk.len());
        for &(v, h) in chunk {
            let vo = l.slot.form.offset(v as usize * l.elems);
            if vo + l.pbytes > l.span {
                return None;
            }
            spans.push((
                l.dev_base + vo as u64,
                (xfer_host as usize + off) as *mut u8,
                l.pbytes,
            ));
            lp.push((off, h));
            off += l.pbytes;
        }
        per_layer.push((l.index, lp));
    }
    Some((spans, per_layer))
}
