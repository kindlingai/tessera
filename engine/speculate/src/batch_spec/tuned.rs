//! Runtime knobs a speculative batch reads as it opens.

use super::admit::Headroom;
use super::mode::Lone;
use super::{BatchCore, BatchMtp};

// Admit headroom rows, then solo mode thresholds.
tessera_lower::knob!("spec", "headroom_rows", 0, 1_048_576);
tessera_lower::knob!("spec", "solo_least", 1, 65_536);
tessera_lower::knob!("spec", "tail_answers", 0, 4_096);

/// Reads `kernel:name` from the recipe of the target.
pub(crate) type Knob<'k> = &'k dyn Fn(&str, &str) -> Option<usize>;

impl BatchCore<'_> {
    /// Takes the prefill chunk, KV pool and admit knobs.
    pub(crate) fn tune(&mut self, knob: Knob) {
        if let Some(rows) = knob("batch", "rows") {
            self.prefill_chunk = rows.max(1);
        }
        let percent = |name| knob("kv", name).unwrap_or(200);
        self.pool = [percent("grow_percent"), percent("keep_percent")];
        if let Some(rows) = knob("spec", "headroom_rows") {
            self.admit = Box::new(Headroom { rows });
        }
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(crate) fn grown(&self, pages: usize) -> usize {
        pages * self.pool[0] / 100
    }
}

/// `Lone` with `spec:solo_least` and `spec:tail_answers`.
pub(crate) fn lone(knob: Knob) -> Lone {
    let unset = Lone::default();
    Lone {
        least: knob("spec", "solo_least").unwrap_or(unset.least),
        near: knob("spec", "tail_answers").unwrap_or(unset.near),
    }
}

impl BatchMtp<'_> {
    /// Takes runtime knobs. `--max-batch-rows` goes after.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.core.tune(&knob);
        self.mode = Box::new(lone(&knob));
        self
    }
}
