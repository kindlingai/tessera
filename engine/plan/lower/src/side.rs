//! The MoE router on a lane beside compute.

use crate::Knobs;
use crate::module::Target;
use crate::select::{Selected, Val};

/// The lane the MoE router runs on beside compute.
pub(crate) const SIDE_LANE: u8 = 3;

crate::knob_table! {
    kernel "lanes" as LaneKnobs;
    // 1 moves the router beside compute. Unset: rows 1, sm_121.
    router, knob 0..=1, unset;
}

/// Whether `rows` plans on `chip` move the router aside.
pub(crate) fn router_side(knobs: &Knobs, chip: &str, rows: u64) -> bool {
    let tune = LaneKnobs::at(knobs, Target { rows, chip });
    tune.router()
        .map_or(rows == 1 && chip == "sm_121", |on| on == 1)
}

/// Each route step, its router and its picks' reader.
pub(crate) fn router_steps(s: &Selected, order: &[usize]) -> Vec<([usize; 2], usize)> {
    let mut found = Vec::new();
    for (at, &i) in order.iter().enumerate() {
        let op = &s.ops[i];
        let Some(&scores) = op
            .reads
            .first()
            .filter(|_| op.kernel.name() == "cuda_moe_route")
        else {
            continue;
        };
        let reads = |j: &&usize| s.ops[**j].reads.contains(&scores);
        let router = order[..at].iter().rposition(|&j| s.ops[j].write == scores);
        let picks: Vec<Val> = std::iter::once(op.write)
            .chain(op.also.iter().copied())
            .collect();
        let join = order[at + 1..]
            .iter()
            .position(|&j| s.ops[j].reads.iter().any(|v| picks.contains(v)));
        // Lane zero must have work to overlap before the join.
        match (router, join) {
            (Some(r), Some(d)) if d > 0 && order.iter().filter(reads).count() == 1 => {
                found.push(([r, at], at + 1 + d));
            }
            _ => {}
        }
    }
    found
}
