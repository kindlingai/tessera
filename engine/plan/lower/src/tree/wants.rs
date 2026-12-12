//! Entry output masks and screened-head queries.

use super::Wants;
use tessera_graph::{DimExpr, Graph, Op, Role, Select, View};

impl Wants {
    pub const ALL: Self = Self(u32::MAX, false);
    /// No outputs: the launch only appends kept rows and state.
    pub const NONE: Self = Self(0, false);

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
        Self(if some { 1 } else { bits }, false)
    }

    /// Marks logits outputs to emit screened bounds instead.
    pub fn screened(self) -> Self {
        Self(self.0, true)
    }

    /// Marks screened bounds when `on` is true.
    pub fn screen_if(self, on: bool) -> Self {
        if on { self.screened() } else { self }
    }

    /// Whether this launch requests screened head bounds.
    pub fn is_screened(self) -> bool {
        self.1
    }

    /// Whether the launch reads output `output`.
    pub fn has(self, output: usize) -> bool {
        self.0 >> output.min(31) & 1 == 1
    }

    /// Whether `entry`'s token output is its logits' top 1.
    pub fn top_of_logits(g: &Graph, entry: usize) -> bool {
        let outputs = &g.entries[entry].outputs;
        let of = |role| {
            let all: Vec<_> = outputs.iter().filter(|o| o.role == role).collect();
            (all.len() == 1).then(|| all[0].node)
        };
        let (Some(mut at), Some(logits)) = (of(Role::Tokens), of(Role::Logits)) else {
            return false;
        };
        while let Op::View(View::Reshape(_)) = g.node(at).op {
            at = g.node(at).args[0];
        }
        let top = g.node(at);
        let Op::Select(Select::TopK { k }) = &top.op else {
            return false;
        };
        *k == DimExpr::Const(1) && top.args == [logits]
    }

    /// Whether `entry`'s logits output uses a screened weight.
    pub fn has_screen(g: &Graph, entry: usize, pins: &crate::form::Pins) -> bool {
        let Some(e) = g.entries.get(entry).filter(|e| e.outputs.len() <= 32) else {
            return false;
        };
        let mut logits = e.outputs.iter().filter(|o| o.role == Role::Logits);
        let (Some(out), None) = (logits.next(), logits.next()) else {
            return false;
        };
        let n = g.node(out.node);
        let Some(&w_id) = n.args.get(1).filter(|_| n.op == Op::Matmul) else {
            return false;
        };
        let Op::Weight(w) = g.node(w_id).op else {
            return false;
        };
        pins.form(&g.weights[w as usize].path).screen().is_some()
    }
}
