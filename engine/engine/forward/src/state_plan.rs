//! Step-graph stateful-mixer inventory and SWA position rewrite.

use crate::bounded_kv::{RopeSpec, cfg_err, fixed_dim, named_intact, node_owners};
use crate::bounded_rope::{find_rope, has_unbounded_rope_use, has_unsupported_pos, hca_flags};
use std::collections::{HashMap, HashSet};
use tessera_engine_hooks::entries::step_entries;
use tessera_graph::{
    DType, DimName, EntryKind, Graph, Mask, Node, NodeId, Op, Port, Role, Stage, TensorType,
    VerifyError, infer, verify,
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

/// Immutable graph state topology for external hydration.
#[derive(Clone, Debug, PartialEq)]
pub struct StatePlan {
    pub mixers: Vec<MixerKind>,
    pub attn: Vec<AttnLayer>,
    pub delta: Vec<DeltaLayer>,
    pub ssm: Vec<SsmLayer>,
    pub swa_rewritten: bool,
    pub has_qsa: bool,
    pub has_other_state: bool,
    pub context: usize,
}

impl StatePlan {
    /// Whether the step graph has any sliding-window attention layer.
    pub fn has_swa(&self) -> bool {
        self.attn.iter().any(|l| !l.is_global)
    }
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

fn kept_dim(graph: &Graph, kept: u32, axis: usize) -> Result<usize, VerifyError> {
    let ty = graph
        .kept
        .get(kept as usize)
        .ok_or_else(|| cfg_err(format!("kept {kept} out of range")))?;
    let expr = ty
        .shape
        .0
        .get(axis)
        .ok_or_else(|| cfg_err(format!("kept {kept} missing axis {axis}")))?;
    fixed_dim(graph, expr)
}

/// Inspects the main step entry of `graph` for stateful mixers.
pub fn inspect_graph(
    graph: &Graph,
    context: usize,
    swa_rewritten: bool,
) -> Result<StatePlan, VerifyError> {
    let found = step_entries(graph).map_err(|e| cfg_err(e.to_string()))?;
    let full = found
        .full
        .ok_or_else(|| cfg_err("graph has no full step entry".into()))? as u32;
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

    Ok(StatePlan {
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
                "swa rewrite: entry already declares FramePositions".into(),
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
                "swa rewrite: unsupported position use in SWA layer".into(),
            ));
        }
        for hit in [q_rope, k_rope].into_iter().flatten() {
            if hit.spec.mrope.is_some() {
                return Err(cfg_err("swa rewrite: M-RoPE on SWA unsupported".into()));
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
            return Err(cfg_err("swa rewrite: non-SWA append to SWA kept".into()));
        }
        if !reader_ids.contains(&id) && n.args.iter().any(|a| swa_appends.contains(a)) {
            return Err(cfg_err("swa rewrite: non-SWA reader uses SWA kept".into()));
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
            "swa rewrite: SWA rotary node shared with non-SWA consumer".into(),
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
