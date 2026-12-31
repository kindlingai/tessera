//! Graph inspection, SWA position rewrite, and MongrelKV validation.

use crate::bounded_kv::{RopeSpec, cfg_err, fixed_dim, named_intact, node_owners};
use crate::bounded_rope::{find_rope, has_unbounded_rope_use, has_unsupported_pos, hca_flags};
use mongrelkv::{
    CascadeStatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MkkvPage, Qwen4StatePage, RopeStyle,
};
use std::collections::{BTreeSet, HashMap, HashSet};
use tessera_engine_hooks::entries::step_entries;
use tessera_engine_hooks::{MongrelError, MongrelPage, MongrelPageMeta, MongrelPayload, SwaPolicy};
use tessera_graph::{
    DType, DimName, EntryKind, Graph, Mask, Node, NodeId, Op, Pairs, Port, Role, Stage, TensorType,
    VerifyError, infer, verify,
};

pub use crate::mongrel_io::{
    MongrelHydratedCache, MongrelHydratedCacheStats, hydrate_slot, hydrate_slot_from,
    transpose_state, warmup_mongrel_runner,
};

/// Attention layer geometry discovered from a step graph.
#[derive(Clone, Debug, PartialEq)]
pub struct AttnLayer {
    pub layer_id: u32,
    pub k_kept: u32,
    pub v_kept: u32,
    pub shared_from: Option<u32>,
    pub is_global: bool,
    pub swa_window: Option<u64>,
    pub kv_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub rope: Option<RopeSpec>,
}

/// Gated DeltaNet recurrent layer discovered from a step graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaLayer {
    pub layer_id: u32,
    pub state_kept: u32,
    pub conv_kept: [u32; 3],
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub hist_len: usize,
}

/// Mamba-2 SSM recurrent layer discovered from a step graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsmLayer {
    pub layer_id: u32,
    pub state_kept: u32,
    pub conv_kept: [u32; 3],
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
    pub state_size: usize,
    pub hist_len: usize,
}

/// Ordered mixer layer slot inside a step graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    Attn(usize),
    Delta(usize),
    Ssm(usize),
}

/// Immutable graph topology used for pre-flight checks and hydration.
#[derive(Clone, Debug, PartialEq)]
pub struct MongrelPlan {
    pub mixers: Vec<MixerKind>,
    pub attn: Vec<AttnLayer>,
    pub delta: Vec<DeltaLayer>,
    pub ssm: Vec<SsmLayer>,
    pub swa_rewritten: bool,
    pub has_qsa: bool,
    pub has_other_state: bool,
    pub context: usize,
}

impl MongrelPlan {
    /// Whether the step graph contains any sliding-window attention layer.
    pub fn has_swa(&self) -> bool {
        self.attn.iter().any(|l| !l.is_global)
    }
}

pub(crate) struct RebasePlan {
    pub(crate) offset: usize,
    pub(crate) slice_width: usize,
    pub(crate) rope_dim: usize,
    pub(crate) rope_base: f64,
    pub(crate) rope_style: RopeStyle,
}

fn find_conv(graph: &Graph, start: NodeId) -> Option<u32> {
    let mut stack = vec![start];
    let mut seen = HashSet::new();
    let mut hit = None;
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = graph.node(id);
        match &node.op {
            Op::Conv(c) => {
                let k = c.state?;
                if hit.is_some_and(|prev| prev != k) {
                    return None;
                }
                hit = Some(k);
            }
            Op::Matmul
            | Op::Attend(_)
            | Op::Delta(_)
            | Op::Ssm(_)
            | Op::Input { .. }
            | Op::Weight(_) => {}
            _ => {
                for &a in &node.args {
                    stack.push(a);
                }
            }
        }
    }
    hit
}

fn kept_dim(graph: &Graph, kept: u32, axis: usize) -> Result<usize, MongrelError> {
    let ty = graph
        .kept
        .get(kept as usize)
        .ok_or_else(|| MongrelError::Runtime(format!("kept {kept} out of range")))?;
    let expr = ty
        .shape
        .0
        .get(axis)
        .ok_or_else(|| MongrelError::Runtime(format!("kept {kept} missing axis {axis}")))?;
    fixed_dim(graph, expr).map_err(|e| MongrelError::Runtime(e.to_string()))
}

/// Inspects the main step entry of `graph` for MongrelKV hydration.
pub fn inspect_graph(
    graph: &Graph,
    context: usize,
    swa_rewritten: bool,
) -> Result<MongrelPlan, MongrelError> {
    let found = step_entries(graph).map_err(|e| MongrelError::Runtime(e.to_string()))?;
    let full = found
        .full
        .ok_or_else(|| MongrelError::Unsupported("graph has no full step entry".into()))?
        as u32;
    let owners = node_owners(graph);
    let mut mixers = Vec::new();
    let mut attn = Vec::new();
    let mut delta = Vec::new();
    let mut ssm = Vec::new();
    let mut seen_kv: HashMap<(u32, u32), u32> = HashMap::new();
    let mut claimed_conv = HashSet::new();
    let mut has_qsa = false;
    let mut has_other_state = false;

    for (i, node) in graph.nodes.iter().enumerate() {
        if owners[i] != Some(full) {
            continue;
        }
        match &node.op {
            Op::Attend(a) if a.ragged && !a.tree => {
                let (k_app, v_app) = (node.args[1], node.args[2]);
                let (Op::Append(k_kept), Op::Append(v_kept)) =
                    (graph.node(k_app).op.clone(), graph.node(v_app).op.clone())
                else {
                    has_other_state = true;
                    continue;
                };
                let (is_global, swa_window) = match a.mask {
                    Mask::Causal => (true, None),
                    Mask::Back(back) => (false, Some(back.saturating_add(1))),
                    _ => {
                        has_other_state = true;
                        continue;
                    }
                };
                let layer_id = mixers.len() as u32;
                let shared_from = seen_kv.get(&(k_kept, v_kept)).copied();
                seen_kv.entry((k_kept, v_kept)).or_insert(layer_id);
                let kv_heads = kept_dim(graph, k_kept, 2)?;
                let k_head_dim = kept_dim(graph, k_kept, 3)?;
                let v_head_dim = kept_dim(graph, v_kept, 3)?;
                let k_in = graph.node(k_app).args[0];
                let rope = find_rope(graph, k_in).ok().flatten().map(|hit| hit.spec);
                let idx = attn.len();
                attn.push(AttnLayer {
                    layer_id,
                    k_kept,
                    v_kept,
                    shared_from,
                    is_global,
                    swa_window,
                    kv_heads,
                    k_head_dim,
                    v_head_dim,
                    rope,
                });
                mixers.push(MixerKind::Attn(idx));
            }
            Op::Delta(d) => {
                let Some(state_kept) = d.state else {
                    has_other_state = true;
                    continue;
                };
                let (Some(cq), Some(ck), Some(cv)) = (
                    find_conv(graph, node.args[0]),
                    find_conv(graph, node.args[1]),
                    find_conv(graph, node.args[2]),
                ) else {
                    has_other_state = true;
                    continue;
                };
                claimed_conv.extend([cq, ck, cv]);
                let value_heads = kept_dim(graph, state_kept, 1)?;
                let key_dim = kept_dim(graph, state_kept, 2)?;
                let value_dim = kept_dim(graph, state_kept, 3)?;
                let (hq, hk, hv) = (
                    kept_dim(graph, cq, 1)?,
                    kept_dim(graph, ck, 1)?,
                    kept_dim(graph, cv, 1)?,
                );
                let (wq, wk, wv) = (
                    kept_dim(graph, cq, 2)?,
                    kept_dim(graph, ck, 2)?,
                    kept_dim(graph, cv, 2)?,
                );
                if hq != hk
                    || hq != hv
                    || wq != wk
                    || key_dim == 0
                    || !wq.is_multiple_of(key_dim)
                    || wv != value_heads * value_dim
                {
                    has_other_state = true;
                    continue;
                }
                let layer_id = mixers.len() as u32;
                let idx = delta.len();
                delta.push(DeltaLayer {
                    layer_id,
                    state_kept,
                    conv_kept: [cq, ck, cv],
                    key_heads: wq / key_dim,
                    value_heads,
                    key_dim,
                    value_dim,
                    hist_len: hq,
                });
                mixers.push(MixerKind::Delta(idx));
            }
            Op::Ssm(s) => {
                let Some(state_kept) = s.state else {
                    has_other_state = true;
                    continue;
                };
                let (Some(cx), Some(cb), Some(cc)) = (
                    find_conv(graph, node.args[0]),
                    find_conv(graph, node.args[1]),
                    find_conv(graph, node.args[2]),
                ) else {
                    has_other_state = true;
                    continue;
                };
                claimed_conv.extend([cx, cb, cc]);
                let heads = kept_dim(graph, state_kept, 1)?;
                let state_size = kept_dim(graph, state_kept, 2)?;
                let head_dim = kept_dim(graph, state_kept, 3)?;
                let (hx, hb, hc) = (
                    kept_dim(graph, cx, 1)?,
                    kept_dim(graph, cb, 1)?,
                    kept_dim(graph, cc, 1)?,
                );
                let (wx, wb, wc) = (
                    kept_dim(graph, cx, 2)?,
                    kept_dim(graph, cb, 2)?,
                    kept_dim(graph, cc, 2)?,
                );
                if hx != hb
                    || hx != hc
                    || wx != heads * head_dim
                    || wb != wc
                    || state_size == 0
                    || !wb.is_multiple_of(state_size)
                {
                    has_other_state = true;
                    continue;
                }
                let layer_id = mixers.len() as u32;
                let idx = ssm.len();
                ssm.push(SsmLayer {
                    layer_id,
                    state_kept,
                    conv_kept: [cx, cb, cc],
                    heads,
                    head_dim,
                    groups: wb / state_size,
                    state_size,
                    hist_len: hx,
                });
                mixers.push(MixerKind::Ssm(idx));
            }
            Op::Qsa(_) => has_qsa = true,
            Op::GroupIndex(_) | Op::Hca(_) | Op::PoolKv(_) | Op::CacheComp(_) => {
                has_other_state = true;
            }
            _ => {}
        }
    }

    for (i, node) in graph.nodes.iter().enumerate() {
        if owners[i] == Some(full)
            && let Op::Conv(c) = &node.op
            && c.state.is_some_and(|k| !claimed_conv.contains(&k))
        {
            has_other_state = true;
        }
    }

    Ok(MongrelPlan {
        mixers,
        attn,
        delta,
        ssm,
        swa_rewritten,
        has_qsa,
        has_other_state,
        context,
    })
}

fn swa_reader(graph: &Graph, node: &Node, owner: Option<u32>) -> Option<(u32, u32, u32)> {
    let Op::Attend(a) = &node.op else {
        return None;
    };
    if !a.ragged || !matches!(a.mask, Mask::Back(_)) || a.tree || a.slot_bias {
        return None;
    }
    let entry = owner?;
    if graph.entries[entry as usize].kind != EntryKind::Step {
        return None;
    }
    let kept = |id| match graph.node(id).op {
        Op::Append(k) if graph.kept[k as usize].rank() == 4 => Some(k),
        _ => None,
    };
    Some((entry, kept(node.args[1])?, kept(node.args[2])?))
}

/// Rewrites SWA layers to read shifted `Role::FramePositions`.
pub fn rewrite_swa(graph: &mut Graph) -> Result<bool, VerifyError> {
    let owners = node_owners(graph);
    let hca = hca_flags(graph);
    let mut readers = Vec::new();
    let mut entries = Vec::new();
    let mut swa_kept = HashSet::new();
    let mut swa_appends = HashSet::new();
    let mut swa_k_appends = HashSet::new();
    let mut swa_ropes = HashSet::new();

    for (i, n) in graph.nodes.iter().enumerate() {
        let Some((entry, k_kept, v_kept)) = swa_reader(graph, n, owners[i]) else {
            continue;
        };
        if graph.entries[entry as usize]
            .inputs
            .iter()
            .any(|p| p.role == Role::FramePositions)
        {
            return Err(cfg_err(
                "mongrel kv: entry already declares FramePositions".into(),
            ));
        }
        if !entries.contains(&entry) {
            entries.push(entry);
        }
        let (k_app, v_app) = (n.args[1], n.args[2]);
        swa_kept.extend([k_kept, v_kept]);
        swa_appends.extend([k_app, v_app]);
        swa_k_appends.insert(k_app);
        let k_in = graph.node(k_app).args[0];
        let (k_rope, q_rope) = (find_rope(graph, k_in)?, find_rope(graph, n.args[0])?);
        if has_unsupported_pos(graph, k_in, k_rope.map(|h| h.node), false, &hca)
            || has_unsupported_pos(graph, n.args[0], q_rope.map(|h| h.node), true, &hca)
        {
            return Err(cfg_err(
                "mongrel kv: unsupported position use in SWA layer".into(),
            ));
        }
        for hit in [q_rope, k_rope].into_iter().flatten() {
            if hit.spec.mrope.is_some() {
                return Err(cfg_err("mongrel kv: M-RoPE on SWA unsupported".into()));
            }
            swa_ropes.insert(hit.node);
        }
        readers.push((NodeId(i as u32), entry));
    }
    if readers.is_empty() {
        return Ok(false);
    }

    let reader_ids: HashSet<NodeId> = readers.iter().map(|&(id, _)| id).collect();
    for (i, n) in graph.nodes.iter().enumerate() {
        let id = NodeId(i as u32);
        if let Op::Append(k) = n.op
            && swa_kept.contains(&k)
            && !swa_appends.contains(&id)
        {
            return Err(cfg_err("mongrel kv: non-SWA append to SWA kept".into()));
        }
        if !reader_ids.contains(&id) && n.args.iter().any(|a| swa_appends.contains(a)) {
            return Err(cfg_err("mongrel kv: non-SWA reader uses SWA kept".into()));
        }
    }
    let no_mrope = HashSet::new();
    if has_unbounded_rope_use(
        graph,
        &swa_ropes,
        &no_mrope,
        &swa_k_appends,
        &reader_ids,
        &entries,
    ) {
        return Err(cfg_err(
            "mongrel kv: SWA rotary node shared with non-SWA consumer".into(),
        ));
    }

    let mut prefix = Vec::new();
    let mut fp_by_entry = HashMap::new();
    for &entry in &entries {
        let e = &mut graph.entries[entry as usize];
        let port = e.inputs.len() as u32;
        let ty = TensorType::new([DimName::Rows], DType::U32);
        e.inputs.push(Port {
            role: Role::FramePositions,
            ty: ty.clone(),
        });
        let id = NodeId(prefix.len() as u32);
        prefix.push(Node {
            op: Op::Input { entry, port },
            args: Vec::new(),
            ty,
            numerics: None,
        });
        fp_by_entry.insert(entry, id);
    }

    let shift = prefix.len() as u32;
    let map = |id: NodeId| NodeId(id.0 + shift);
    let mut nodes = Vec::with_capacity(prefix.len() + graph.nodes.len());
    nodes.extend(prefix);
    for n in &graph.nodes {
        let mut node = n.clone();
        for a in &mut node.args {
            *a = map(*a);
        }
        nodes.push(node);
    }
    graph.nodes = nodes;
    for e in &mut graph.entries {
        for o in &mut e.outputs {
            o.node = map(o.node);
        }
    }
    for r in &mut graph.regions {
        r.start = map(r.start);
        r.end = map(r.end);
        for o in &mut r.outputs {
            *o = map(*o);
        }
    }

    for &(att_old, entry) in &readers {
        graph.nodes[map(att_old).0 as usize].args[4] = fp_by_entry[&entry];
    }
    for &app_old in &swa_appends {
        let entry = owners[app_old.0 as usize].expect("append owner");
        graph.nodes[map(app_old).0 as usize].args[2] = fp_by_entry[&entry];
    }
    for &rope_old in &swa_ropes {
        let entry = owners[rope_old.0 as usize].expect("rope owner");
        let fp = fp_by_entry[&entry];
        let node = &mut graph.nodes[map(rope_old).0 as usize];
        if let Op::Row(row) = &node.op {
            let mut arg_idx = 1usize;
            for stage in &row.0 {
                if matches!(stage, Stage::Rope { .. }) {
                    node.args[arg_idx] = fp;
                }
                arg_idx += stage.operands();
            }
        }
    }

    let mut regions = std::mem::take(&mut graph.regions);
    regions.retain_mut(|r| {
        r.inputs = graph.reads(r.start, r.end);
        named_intact(graph, r)
    });
    graph.regions = regions;
    for i in 0..graph.nodes.len() {
        let args: Vec<TensorType> = graph.nodes[i]
            .args
            .iter()
            .map(|a| graph.nodes[a.0 as usize].ty.clone())
            .collect();
        let refs: Vec<&TensorType> = args.iter().collect();
        graph.nodes[i].ty =
            infer(graph, &graph.nodes[i].op, &refs).map_err(|error| VerifyError {
                node: Some(i as u32),
                error,
            })?;
    }
    verify(graph)?;
    Ok(true)
}

pub(crate) fn resolve_rebase(
    layer: &AttnLayer,
    page: &MongrelPage,
) -> Result<RebasePlan, MongrelError> {
    if !layer.is_global {
        return Err(MongrelError::Validation(format!(
            "layer {} is SWA and cannot be RoPE-rebased",
            layer.layer_id
        )));
    }
    if let Some(spec) = layer.rope {
        if spec.mrope.is_some() {
            return Err(MongrelError::Validation(format!(
                "layer {} uses M-RoPE and cannot be scalar-rebased",
                layer.layer_id
            )));
        }
        let default_dim = spec.turned * 2;
        let default_style = match (spec.pairs, default_dim < spec.width) {
            (Pairs::Halves, true) => RopeStyle::Gemma4Proportional,
            (Pairs::Halves, false) => RopeStyle::NeoX,
            (Pairs::Adjacent, _) => RopeStyle::Norm,
        };
        let rope_base = page.rope_base.unwrap_or(f64::from(spec.theta));
        let rope_dim = page.rope_dim.map_or(default_dim, |d| d as usize);
        let rope_style = page.rope_style.unwrap_or(default_style);
        let slice_width = if spec.width < layer.k_head_dim {
            if rope_dim != spec.width && rope_style != RopeStyle::Gemma4Proportional {
                return Err(MongrelError::Validation(format!(
                    "layer {} partial RoPE slice {} disagrees with rope_dim {rope_dim}",
                    layer.layer_id, spec.width
                )));
            }
            spec.width
        } else {
            layer.k_head_dim
        };
        check_rebase_nums(layer.layer_id, slice_width, rope_dim, rope_base)?;
        return Ok(RebasePlan {
            offset: spec.offset,
            slice_width,
            rope_dim,
            rope_base,
            rope_style,
        });
    }
    let (Some(rope_base), Some(rope_dim)) = (page.rope_base, page.rope_dim) else {
        return Err(MongrelError::Validation(format!(
            "layer {} has no rotary stage for RoPE rebasing",
            layer.layer_id
        )));
    };
    let rope_dim = rope_dim as usize;
    let rope_style = page.rope_style.unwrap_or(RopeStyle::NeoX);
    check_rebase_nums(layer.layer_id, layer.k_head_dim, rope_dim, rope_base)?;
    Ok(RebasePlan {
        offset: 0,
        slice_width: layer.k_head_dim,
        rope_dim,
        rope_base,
        rope_style,
    })
}

fn check_rebase_nums(
    layer_id: u32,
    slice_width: usize,
    rope_dim: usize,
    rope_base: f64,
) -> Result<(), MongrelError> {
    if !rope_base.is_finite() || rope_base <= 1.0 {
        return Err(MongrelError::Validation(format!(
            "layer {layer_id} invalid rope_base {rope_base}"
        )));
    }
    if rope_dim == 0 || !rope_dim.is_multiple_of(2) || rope_dim > slice_width {
        return Err(MongrelError::Validation(format!(
            "layer {layer_id} invalid rope_dim {rope_dim} for width {slice_width}"
        )));
    }
    Ok(())
}

/// Validates `page` against `plan` without mutating engine state.
pub fn check_page(
    plan: &MongrelPlan,
    page: &MongrelPage,
    context: usize,
) -> Result<(), MongrelError> {
    if let Some(base) = page.rope_base
        && (!base.is_finite() || base <= 1.0)
    {
        return Err(MongrelError::Validation(format!(
            "invalid rope_base {base}"
        )));
    }
    if let Some(dim) = page.rope_dim
        && (dim == 0 || !dim.is_multiple_of(2))
    {
        return Err(MongrelError::Validation(format!("invalid rope_dim {dim}")));
    }
    let end = (page.pos_offset as usize)
        .checked_add(page.n_tokens as usize)
        .ok_or_else(|| MongrelError::Validation("pos_offset + n_tokens overflow".into()))?;
    if end == 0 || end > context || end > plan.context {
        return Err(MongrelError::Geometry(format!(
            "page end {end} exceeds model context {}",
            context.min(plan.context)
        )));
    }
    if plan.has_other_state {
        return Err(MongrelError::Unsupported(
            "model has stateful ops unsupported by MongrelKV".into(),
        ));
    }
    match &*page.payload {
        MongrelPayload::Mkkv(mkkv) => check_mkkv(plan, page, mkkv),
        MongrelPayload::Mhsp(mhsp) => check_mhsp(plan, mhsp),
        MongrelPayload::Chsp(chsp) => check_chsp(plan, chsp),
    }
}

/// Zero-copy metadata-only preflight validation against `plan` (`I6`).
/// Rejects out-of-range context, layer mismatches, SWA policy violations, and unsupported
/// hybrid flags without allocating or decoding tensor payloads.
pub fn check_page_meta(
    plan: &MongrelPlan,
    meta: &MongrelPageMeta,
    pos_offset: u32,
    captured_origin: u32,
    swa_policy: SwaPolicy,
    context: usize,
) -> Result<(), MongrelError> {
    let end = (pos_offset as usize)
        .checked_add(meta.n_tokens as usize)
        .ok_or_else(|| MongrelError::Validation("pos_offset + n_tokens overflow".into()))?;
    if end == 0 || end > context || end > plan.context {
        return Err(MongrelError::Geometry(format!(
            "page end {end} exceeds model context {}",
            context.min(plan.context)
        )));
    }
    if plan.has_other_state {
        return Err(MongrelError::Unsupported(
            "model has stateful ops unsupported by MongrelKV".into(),
        ));
    }
    match meta.format {
        mongrelkv::PageFormat::Mkkv => {
            if !plan.delta.is_empty() || !plan.ssm.is_empty() || plan.has_qsa {
                return Err(MongrelError::Unsupported(
                    "MKKV requires pure attention model without recurrent/QSA ops".into(),
                ));
            }
            let by_id: HashMap<u32, &AttnLayer> =
                plan.attn.iter().map(|l| (l.layer_id, l)).collect();
            let mut seen = BTreeSet::new();
            let mut covered_swa = 0usize;
            let mut omitted_swa = 0usize;
            for pl in &meta.mkkv_layers {
                let lid = u32::from(pl.layer_id);
                let Some(&ml) = by_id.get(&lid) else {
                    return Err(MongrelError::Geometry(format!(
                        "MKKV layer {lid} out of model range"
                    )));
                };
                if ml.shared_from.is_some() {
                    return Err(MongrelError::Geometry(format!(
                        "MKKV layer {lid} targets KV-shared layer"
                    )));
                }
                if !seen.insert(lid) {
                    return Err(MongrelError::Geometry(format!(
                        "MKKV duplicate layer {lid}"
                    )));
                }
                if pl.is_global != ml.is_global {
                    return Err(MongrelError::Geometry(format!(
                        "MKKV layer {lid} is_global={} disagrees with model {}",
                        pl.is_global, ml.is_global
                    )));
                }
                if !ml.is_global {
                    covered_swa += 1;
                }
                if meta.n_kv_heads as usize != ml.kv_heads {
                    return Err(MongrelError::Geometry(format!(
                        "MKKV layer {lid} kv_heads {} != model {}",
                        meta.n_kv_heads, ml.kv_heads
                    )));
                }
                let hd = usize::from(pl.head_dim);
                if hd != ml.k_head_dim || hd != ml.v_head_dim {
                    return Err(MongrelError::Geometry(format!(
                        "MKKV layer {lid} head_dim {hd} != model ({}, {})",
                        ml.k_head_dim, ml.v_head_dim
                    )));
                }
            }
            for ml in &plan.attn {
                if ml.shared_from.is_some() || seen.contains(&ml.layer_id) {
                    continue;
                }
                if ml.is_global {
                    return Err(MongrelError::Geometry(format!(
                        "MKKV omits global layer {}",
                        ml.layer_id
                    )));
                }
                omitted_swa += 1;
                if swa_policy == SwaPolicy::Reject {
                    return Err(MongrelError::Geometry(format!(
                        "MKKV omits SWA layer {} under Reject policy",
                        ml.layer_id
                    )));
                }
                if !plan.swa_rewritten {
                    return Err(MongrelError::Runtime(
                        "sparse MKKV requires SWA FramePositions rewrite".into(),
                    ));
                }
                if pos_offset != 0 {
                    return Err(MongrelError::Validation(
                        "sparse empty-SWA MKKV requires pos_offset == 0".into(),
                    ));
                }
            }
            if covered_swa > 0 && omitted_swa > 0 {
                return Err(MongrelError::Geometry(
                    "MKKV partial SWA layer coverage is unsupported".into(),
                ));
            }
            let _ = captured_origin;
            Ok(())
        }
        mongrelkv::PageFormat::Mhsp => {
            if pos_offset != 0 || captured_origin != 0 {
                return Err(MongrelError::Validation(
                    "MHSP requires pos_offset == 0 and captured_token_origin == 0".into(),
                ));
            }
            if meta.has_mtp != 0 {
                return Err(MongrelError::Unsupported(
                    "MHSP carries MTP next-n state unsupported here".into(),
                ));
            }
            if meta.hc > 1 {
                return Err(MongrelError::Unsupported(format!(
                    "MHSP hyper-connections hc={} unsupported here",
                    meta.hc
                )));
            }
            if meta.enable_thinking != 0 {
                return Err(MongrelError::Validation(
                    "MHSP enable_thinking must be 0".into(),
                ));
            }
            if meta.n_attn as usize != plan.attn.len()
                || meta.n_recurrent as usize != plan.delta.len()
            {
                return Err(MongrelError::Geometry(
                    "MHSP layer counts disagree with model topology".into(),
                ));
            }
            Ok(())
        }
        mongrelkv::PageFormat::Chsp => {
            if pos_offset != 0 || captured_origin != 0 {
                return Err(MongrelError::Validation(
                    "CHSP requires pos_offset == 0 and captured_token_origin == 0".into(),
                ));
            }
            if meta.n_recurrent as usize != plan.ssm.len()
                || meta.n_attn as usize
                    != plan.attn.iter().filter(|l| l.shared_from.is_none()).count()
            {
                return Err(MongrelError::Geometry(
                    "CHSP layer counts disagree with model topology".into(),
                ));
            }
            Ok(())
        }
    }
}

fn check_mkkv(plan: &MongrelPlan, page: &MongrelPage, mkkv: &MkkvPage) -> Result<(), MongrelError> {
    if !plan.delta.is_empty() || !plan.ssm.is_empty() || plan.has_qsa {
        return Err(MongrelError::Unsupported(
            "MKKV requires pure attention model without recurrent/QSA ops".into(),
        ));
    }
    let delta_pos = i128::from(page.pos_offset) - i128::from(page.captured_origin);
    let by_id: HashMap<u32, &AttnLayer> = plan.attn.iter().map(|l| (l.layer_id, l)).collect();
    let mut seen = BTreeSet::new();
    let mut covered_swa = 0usize;
    let mut omitted_swa = 0usize;
    for pl in &mkkv.layers {
        let lid = u32::from(pl.layer_id);
        let Some(&ml) = by_id.get(&lid) else {
            return Err(MongrelError::Geometry(format!(
                "MKKV layer {lid} out of model range"
            )));
        };
        if ml.shared_from.is_some() {
            return Err(MongrelError::Geometry(format!(
                "MKKV layer {lid} targets KV-shared layer"
            )));
        }
        if !seen.insert(lid) {
            return Err(MongrelError::Geometry(format!(
                "MKKV duplicate layer {lid}"
            )));
        }
        if pl.is_global != ml.is_global {
            return Err(MongrelError::Geometry(format!(
                "MKKV layer {lid} is_global={} disagrees with model {}",
                pl.is_global, ml.is_global
            )));
        }
        if !ml.is_global {
            covered_swa += 1;
        }
        if usize::from(mkkv.n_kv_heads) != ml.kv_heads {
            return Err(MongrelError::Geometry(format!(
                "MKKV layer {lid} kv_heads {} != model {}",
                mkkv.n_kv_heads, ml.kv_heads
            )));
        }
        let hd = usize::from(pl.head_dim);
        if hd != ml.k_head_dim || hd != ml.v_head_dim {
            return Err(MongrelError::Geometry(format!(
                "MKKV layer {lid} head_dim {hd} != model ({}, {})",
                ml.k_head_dim, ml.v_head_dim
            )));
        }
        if delta_pos != 0 {
            resolve_rebase(ml, page)?;
        }
    }
    for ml in &plan.attn {
        if ml.shared_from.is_some() || seen.contains(&ml.layer_id) {
            continue;
        }
        if ml.is_global {
            return Err(MongrelError::Geometry(format!(
                "MKKV omits global layer {}",
                ml.layer_id
            )));
        }
        omitted_swa += 1;
        if page.swa_policy == SwaPolicy::Reject {
            return Err(MongrelError::Geometry(format!(
                "MKKV omits SWA layer {} under Reject policy",
                ml.layer_id
            )));
        }
        if !plan.swa_rewritten {
            return Err(MongrelError::Runtime(
                "sparse MKKV requires SWA FramePositions rewrite".into(),
            ));
        }
        if page.pos_offset != 0 {
            return Err(MongrelError::Validation(
                "sparse empty-SWA MKKV requires pos_offset == 0".into(),
            ));
        }
    }
    if covered_swa > 0 && omitted_swa > 0 {
        return Err(MongrelError::Geometry(
            "MKKV partial SWA layer coverage is unsupported".into(),
        ));
    }
    Ok(())
}

fn check_mhsp(plan: &MongrelPlan, mhsp: &Qwen4StatePage) -> Result<(), MongrelError> {
    if mhsp.header.has_mtp != 0 {
        return Err(MongrelError::Unsupported(
            "MHSP carries MTP next-n state unsupported here".into(),
        ));
    }
    if mhsp.header.hc > 1 {
        return Err(MongrelError::Unsupported(format!(
            "MHSP hyper-connections hc={} unsupported here",
            mhsp.header.hc
        )));
    }
    if mhsp.header.enable_thinking != 0 {
        return Err(MongrelError::Validation(
            "MHSP enable_thinking must be 0".into(),
        ));
    }
    if !mhsp.ple_conv.is_empty() {
        return Err(MongrelError::Unsupported(
            "MHSP carries stateful PLE conv unsupported here".into(),
        ));
    }
    if mhsp.header.idx_hd != 0
        || mhsp.header.idx_kpool != 0
        || mhsp.layers.iter().any(|l| l.indexer.is_some())
        || plan.has_qsa
    {
        return Err(MongrelError::Unsupported(
            "MHSP QSA indexer ring hydration is not supported".into(),
        ));
    }
    if !plan.ssm.is_empty() || plan.delta.is_empty() {
        return Err(MongrelError::Unsupported(
            "MHSP requires a GDN DeltaNet hybrid model".into(),
        ));
    }
    let mut covered_attn = BTreeSet::new();
    let mut covered_delta = BTreeSet::new();
    for layer in &mhsp.layers {
        let lid = u32::from(layer.row.layer_id);
        let Some(&kind) = plan.mixers.get(lid as usize) else {
            return Err(MongrelError::Geometry(format!(
                "MHSP layer {lid} exceeds model mixers {}",
                plan.mixers.len()
            )));
        };
        match (layer.row.layer_type, kind) {
            (MHSP_LAYER_TYPE_GDN, MixerKind::Delta(di)) => {
                let dl = &plan.delta[di];
                let Some(gdn) = &layer.gdn else {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP GDN layer {lid} missing gdn payload"
                    )));
                };
                if gdn.conv_state.is_none() || gdn.state.is_none() {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP GDN layer {lid} missing conv or state"
                    )));
                }
                if mhsp.header.gdn_nk as usize != dl.key_heads
                    || mhsp.header.gdn_nv as usize != dl.value_heads
                    || mhsp.header.gdn_dk as usize != dl.key_dim
                    || mhsp.header.gdn_dv as usize != dl.value_dim
                    || mhsp.header.gdn_dconv.saturating_sub(1) as usize != dl.hist_len
                {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP GDN layer {lid} geometry mismatch"
                    )));
                }
                if !covered_delta.insert(lid) {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP duplicate GDN layer {lid}"
                    )));
                }
            }
            (MHSP_LAYER_TYPE_QSA, MixerKind::Attn(ai)) => {
                let al = &plan.attn[ai];
                if !al.is_global || al.shared_from.is_some() {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP QSA layer {lid} must target unshared global attn"
                    )));
                }
                if layer.k_bytes.is_none() || layer.v_bytes.is_none() {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP QSA layer {lid} missing KV bytes"
                    )));
                }
                if mhsp.header.n_kv_heads as usize != al.kv_heads
                    || mhsp.header.head_dim as usize != al.k_head_dim
                    || mhsp.header.head_dim as usize != al.v_head_dim
                {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP QSA layer {lid} KV geometry mismatch"
                    )));
                }
                if !covered_attn.insert(lid) {
                    return Err(MongrelError::Geometry(format!(
                        "MHSP duplicate QSA layer {lid}"
                    )));
                }
            }
            _ => {
                return Err(MongrelError::Geometry(format!(
                    "MHSP layer {lid} type {} mismatches model mixer",
                    layer.row.layer_type
                )));
            }
        }
    }
    let own_attn = plan.attn.iter().filter(|l| l.shared_from.is_none()).count();
    if covered_delta.len() != plan.delta.len()
        || covered_attn.len() != own_attn
        || mhsp.header.n_gdn as usize != plan.delta.len()
        || mhsp.header.n_qsa as usize != own_attn
    {
        return Err(MongrelError::Geometry(
            "MHSP does not cover all model hybrid layers".into(),
        ));
    }
    Ok(())
}

fn check_chsp(plan: &MongrelPlan, chsp: &CascadeStatePage) -> Result<(), MongrelError> {
    if plan.ssm.is_empty() || !plan.delta.is_empty() || plan.has_qsa {
        return Err(MongrelError::Unsupported(
            "CHSP requires a Mamba-2 hybrid model".into(),
        ));
    }
    let own_attn: Vec<&AttnLayer> = plan
        .attn
        .iter()
        .filter(|l| l.shared_from.is_none())
        .collect();
    let h = &chsp.header;
    if h.n_mamba as usize != plan.ssm.len() || h.n_attn as usize != own_attn.len() {
        return Err(MongrelError::Geometry(format!(
            "CHSP layer counts (mamba={}, attn={}) != model ({}, {})",
            h.n_mamba,
            h.n_attn,
            plan.ssm.len(),
            own_attn.len()
        )));
    }
    if !h.layer_pattern.is_empty() {
        let pat: Vec<bool> = h
            .layer_pattern
            .iter()
            .filter_map(|&b| match b {
                b'M' => Some(false),
                b'A' | b'*' => Some(true),
                _ => None,
            })
            .collect();
        let actual: Vec<bool> = plan
            .mixers
            .iter()
            .filter_map(|&k| match k {
                MixerKind::Ssm(_) => Some(false),
                MixerKind::Attn(ai) if plan.attn[ai].shared_from.is_none() => Some(true),
                _ => None,
            })
            .collect();
        if pat != actual {
            return Err(MongrelError::Geometry(
                "CHSP layer_pattern disagrees with model mixer schedule".into(),
            ));
        }
    }
    for sl in &plan.ssm {
        if h.ssm_n_heads as usize != sl.heads
            || h.ssm_head_dim as usize != sl.head_dim
            || h.ssm_n_groups as usize != sl.groups
            || h.ssm_state_size as usize != sl.state_size
            || h.ssm_conv_kernel.saturating_sub(1) as usize != sl.hist_len
            || h.ssm_inner_size as usize != sl.heads * sl.head_dim
        {
            return Err(MongrelError::Geometry(format!(
                "CHSP Mamba layer {} geometry mismatch",
                sl.layer_id
            )));
        }
    }
    for al in own_attn {
        if !al.is_global {
            return Err(MongrelError::Geometry(format!(
                "CHSP attention layer {} must be global",
                al.layer_id
            )));
        }
        if h.n_kv_heads as usize != al.kv_heads
            || h.head_dim as usize != al.k_head_dim
            || h.head_dim as usize != al.v_head_dim
        {
            return Err(MongrelError::Geometry(format!(
                "CHSP attention layer {} KV geometry mismatch",
                al.layer_id
            )));
        }
        if h.rope_dim == 0 && al.rope.is_some() {
            return Err(MongrelError::Geometry(format!(
                "CHSP NoPE page targets RoPE layer {}",
                al.layer_id
            )));
        }
        if h.rope_dim > 0 {
            let Some(spec) = al.rope else {
                return Err(MongrelError::Geometry(format!(
                    "CHSP RoPE page targets NoPE layer {}",
                    al.layer_id
                )));
            };
            if h.rope_dim as usize != spec.turned * 2 {
                return Err(MongrelError::Geometry(format!(
                    "CHSP rope_dim {} disagrees with layer {}",
                    h.rope_dim, al.layer_id
                )));
            }
        }
    }
    Ok(())
}
