//! PLE input unsharding and row-ownership slicing.

use super::{compact, insert_own, weight_of};
use tessera_graph::{DimExpr, DimName, Graph, NodeId, Op, Placement, Role, Row, Stage, View};

/// Replicates gathered column-sharded matmuls and drops gathers.
pub(super) fn unshard_ple_matmuls(g: &mut Graph, owned_attn: &mut Vec<bool>, cap: usize) {
    let mut from_ple = vec![false; g.nodes.len()];
    let mut readers = vec![Vec::new(); g.nodes.len()];
    let mut w_nodes = vec![Vec::new(); g.weights.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        for &a in &n.args {
            readers[a.0 as usize].push(i);
        }
        if let Some(w) = weight_of(g, NodeId(i as u32)) {
            w_nodes[w as usize].push(i);
        }
        if let Op::Input { entry, port } = n.op {
            let p = &g.entries[entry as usize].inputs[port as usize];
            from_ple[i] = p.role == Role::Ple
                && n.ty.placement == Placement::Replicated
                && n.ty.dtype.is_float()
                && n.ty.rank() == 2;
        } else if matches!(n.op, Op::View(_)) {
            from_ple[i] = n.args.first().is_some_and(|a| from_ple[a.0 as usize]);
        }
    }
    let join = Op::Row(Row(vec![Stage::AllGather]));
    let mut is_out = vec![false; g.nodes.len()];
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        is_out[o.node.0 as usize] = true;
    }
    let (mut drop, mut dropped) = (vec![false; g.nodes.len()], false);
    let rep = Placement::Replicated;
    let dim = |a: usize, d: &DimExpr| a.checked_mul(d.value(&g.dims, &|_| None)? as usize);
    for (w, wns) in w_nodes.iter().enumerate() {
        let wt = &g.weights[w];
        if wt.ty.placement != Placement::split(0) || wns.is_empty() {
            continue;
        }
        let head = matches!(wt.path.as_slice(), [tessera_graph::PathSeg::Field(f)] if f == "head");
        let elems = wt.ty.shape.0.iter().try_fold(1, dim);
        let small = cap > 0 && !head && elems.is_some_and(|e| e <= cap);
        let (mut gathers, mut ok) = (Vec::new(), true);
        'w: for &wn in wns {
            for &u in &readers[wn] {
                if weight_of(g, NodeId(u as u32)) == Some(w as u32) {
                    continue;
                }
                let n = &g.nodes[u];
                let ok_mm = n.op == Op::Matmul && n.args[1].0 as usize == wn && !is_out[u];
                let rs = &readers[u];
                let ok_x = ok_mm
                    && (from_ple[n.args[0].0 as usize]
                        || (small && g.node(n.args[0]).ty.placement == rep));
                if !ok_x || rs.len() != 1 || g.nodes[rs[0]].op != join {
                    ok = false;
                    break 'w;
                }
                gathers.push(rs[0]);
            }
        }
        if ok && !gathers.is_empty() {
            g.weights[w].ty.placement = Placement::Replicated;
            wns.iter()
                .for_each(|&wn| g.nodes[wn].ty.placement = Placement::Replicated);
            gathers.into_iter().for_each(|ag| drop[ag] = true);
            dropped = true;
        }
    }
    if dropped {
        compact(g, &drop, owned_attn);
    }
}

/// Whether `root` can be row-owned past `first_rs`.
fn can_own_ple(g: &Graph, root: usize, first_rs: usize) -> bool {
    let ty = &g.nodes[root].ty;
    if ty.placement != Placement::Replicated
        || !ty.dtype.is_float()
        || ty.rank() != 2
        || matches!(
            ty.shape.0[0],
            DimExpr::Const(_) | DimExpr::Dim(DimName::Picks)
        )
    {
        return false;
    }
    let id = NodeId(root as u32);
    let first = g.nodes[root + 1..]
        .iter()
        .position(|n| n.args.contains(&id));
    if !first.is_some_and(|off| root + 1 + off > first_rs) {
        return false;
    }
    let mut from = vec![false; g.nodes.len()];
    from[root] = true;
    for (u, n) in g.nodes.iter().enumerate().skip(root + 1) {
        if matches!(n.op, Op::View(_)) && from[n.args[0].0 as usize] {
            from[u] = true;
        } else if n.op == Op::Matmul
            && from[n.args[0].0 as usize]
            && g.node(n.args[1]).ty.placement != Placement::Replicated
        {
            return false;
        }
    }
    true
}

/// Slices `Role::Ple` inputs after `ReduceScatter` when weights replicate.
pub(super) fn own_ple_inputs(g: &mut Graph) {
    let Some(mut first_rs) = g
        .nodes
        .iter()
        .position(|n| matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::ReduceScatter)))
    else {
        return;
    };
    let mut i = 0;
    while i < g.nodes.len() {
        let Op::Input { entry, port } = g.nodes[i].op else {
            i += 1;
            continue;
        };
        let ple = g
            .entries
            .get(entry as usize)
            .and_then(|e| e.inputs.get(port as usize))
            .is_some_and(|p| p.role == Role::Ple);
        if !ple {
            i += 1;
            continue;
        }
        let id = NodeId(i as u32);
        let is_out = g
            .entries
            .iter()
            .flat_map(|e| &e.outputs)
            .any(|o| o.node == id);
        let targets = if can_own_ple(g, i, first_rs) {
            vec![i]
        } else if !is_out {
            let us: Vec<usize> = g.nodes[i + 1..]
                .iter()
                .enumerate()
                .filter_map(|(o, n)| n.args.contains(&id).then_some(i + 1 + o))
                .collect();
            let ok = |&u: &usize| {
                matches!(g.nodes[u].op, Op::View(View::Slice { axis: 0, .. }))
                    && can_own_ple(g, u, first_rs)
            };
            if !us.is_empty() && us.iter().all(ok) {
                us
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        for &t in targets.iter().rev() {
            insert_own(g, t + 1, NodeId(t as u32));
            if t < first_rs {
                first_rs += 1;
            }
        }
        i += 1;
    }
}
