//! QSA certificate activation and `Wants` bitset helpers.

use super::own::kept_flags;
use crate::tree::{T, Term, Tree, Wants};
use tessera_graph::{DimExpr, Graph, Op, Role};

impl Wants {
    pub const ALL: Self = Self(u32::MAX);
    /// No outputs: the launch only appends kept rows and state.
    pub const NONE: Self = Self(0);

    /// The outputs of `entry` with `role`.
    pub fn role(g: &Graph, entry: usize, role: Role) -> Self {
        Self::roles(g, entry, &[role])
    }

    /// The outputs of `entry` matching any of `roles`.
    pub fn roles(g: &Graph, entry: usize, roles: &[Role]) -> Self {
        let outputs = g.entries.get(entry).map_or(&[][..], |e| &e.outputs);
        let at = outputs
            .iter()
            .enumerate()
            .filter(|(_, o)| roles.contains(&o.role));
        let (n, bits) = at.fold((0, 0), |(n, bits), (i, _)| (n + 1, bits | 1 << i.min(31)));
        // Wide entries take all or none, `upto` refuses the rest.
        let some = outputs.len() > 32 && n > 0 && n < outputs.len();
        Self(if some { 1 } else { bits })
    }

    /// Whether the launch reads output `output`.
    pub fn has(self, output: usize) -> bool {
        self.0 >> output.min(31) & 1 == 1
    }
}

fn fixed_dim(g: &Graph, e: Option<&DimExpr>, w: u64) -> bool {
    e.and_then(|e| e.poly(&g.dims).ok())
        .and_then(|p| p.as_const())
        == Some(w)
}

/// Sparse KV and dense index kept row widths.
pub fn kept_row_widths(g: &Graph) -> (usize, usize) {
    let (sparse, rings) = kept_flags(g);
    let dim_max = |e: &DimExpr| {
        let f = |n| g.dims.iter().find(|d| d.name == n).map(|d| d.size.max());
        e.value(&g.dims, &f).unwrap_or(0) as usize
    };
    let mut cert_bk = vec![false; g.kept.len()];
    for n in &g.nodes {
        if let Op::Qsa(q) = &n.op
            && let Some(bk) = q.block_cache
            && (q.ragged, q.compress) == (true, 4)
            && (1..=512).contains(&(q.budget / 4))
            && fixed_dim(g, g.node(n.args[0]).ty.shape.0.get(1), 4)
            && let Some(slot) = cert_bk.get_mut(bk as usize)
        {
            *slot = true;
        }
    }
    let (mut kv_w, mut idx_w) = (0usize, 0usize);
    for (i, ((k, is_sparse), ring)) in g.kept.iter().zip(sparse).zip(rings).enumerate() {
        if ring.is_some() || k.shape.0.len() < 2 || !matches!(k.shape.0[1], DimExpr::Dim(_)) {
            continue;
        }
        let w: usize = k.shape.0[2..].iter().map(dim_max).product();
        if is_sparse {
            kv_w = kv_w.saturating_add(w);
        } else {
            idx_w = idx_w.saturating_add(w + if cert_bk[i] && w == 32 { 25 } else { 0 });
        }
    }
    (kv_w, idx_w)
}

impl<'a> Tree<'a> {
    /// Whether `fast_qsa_cert` owns `at` across all buckets.
    pub fn qsa_cert_active(&self, at: T) -> bool {
        let node = self.node(at);
        let Term::Op(Op::Qsa(op)) = node.term else {
            return false;
        };
        let Some((_, lay, raw_ctx)) = op.block_cache.and_then(|bk| self.kept_layout(bk)) else {
            return false;
        };
        let (mut sf, mut pk, mut sb) = (None, None, Vec::new());
        if let Some(lbl) = self.labels.get(node.from.0 as usize) {
            for s in self
                .scoped
                .iter()
                .filter(|s| crate::form::in_scope(&s.at, lbl))
            {
                (sf, pk) = (s.favor.as_deref().or(sf), s.pick.as_deref().or(pk));
                sb.extend(s.barred.iter().map(String::as_str));
            }
        }
        let bar = |n: &str| {
            n.starts_with("fast_qsa_cert") || matches!(n, "fast_qsa_batch" | "fast_qsa_keys_inc")
        };
        let b_any = self.barred.iter().any(|b| bar(b)) || sb.iter().any(|&b| bar(b));
        let pk_c = pk.is_some_and(|p| p.starts_with("fast_qsa_cert"));
        let pk_o = matches!(
            pk,
            Some("qsa_keys" | "qsa_score" | "qsa_top" | "qsa_expand")
                | Some("fast_qsa_batch" | "fast_qsa_keys_inc")
        );
        let fav_o = matches!(self.favored.as_deref(), Some("fast_qsa" | "qsa"))
            || matches!(sf, Some("fast_qsa" | "qsa"));
        let off = !self.is_cuda
            || self.compute_at(at) != crate::Compute::Bf16
            || self.group_bytes < 33_840;
        if off || b_any || pk_o || (!pk_c && fav_o) {
            return false;
        }
        let (q, k, kn) = (node.args[0], node.args[1], node.args[2]);
        let fixed = |n: T, ax: usize, w: u64| {
            fixed_dim(self.g, self.g.node(self.node(n).from).ty.shape.0.get(ax), w)
        };
        let max_pos = (self.node(k).extents[1].most().max(raw_ctx) / 4).saturating_sub(1) * 4;
        let freq = if op.theta < 1.0 && op.rotary >= 2 {
            (op.theta as f64).powf(-((op.rotary - 2) as f64) / op.rotary as f64)
        } else {
            1.0
        };
        let rope_ok = op.rotary <= 128
            && op.rotary.is_multiple_of(2)
            && (op.mrope.is_some()
                || op.rotary == 0
                || (op.theta > 0.0
                    && op.theta.is_finite()
                    && (max_pos as f64 * freq) <= 1_048_576.0));
        let (qf, kf, knf) = (
            self.node(q).form.name(),
            self.node(k).form.name(),
            self.node(kn).form.name(),
        );
        op.ragged
            && rope_ok
            && self.node(q).shape.first().copied().unwrap_or(0) > 0
            && op.compress == 4
            && (1..=512).contains(&(op.budget / 4))
            && matches!(&self.node(k).term, Term::Op(Op::Append(_)))
            && self.node(k).args[1..3] == node.args[3..5]
            && matches!(&self.node(kn).term, Term::Leaf(crate::Home::Weight(_)))
            && fixed(k, 2, 128)
            && fixed(q, 1, 4)
            && fixed(q, 2, 128)
            && matches!(qf, "f32" | "bf16")
            && matches!(knf, "f32" | "bf16")
            && matches!(kf, "fp8" | "bf16")
            && lay.run(raw_ctx) >= 4
            && lay.page().is_none_or(|p| p >= 4 && p.is_multiple_of(4))
            && (lay.page().is_some() || raw_ctx.is_multiple_of(4))
            && crate::rules().iter().any(|r| r.name == "fast_qsa_cert")
    }
}
