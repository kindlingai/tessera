//! Runs the rules on the simulated chip.

use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Parity, bf16_pins};
use tessera_graph::DimName::{Context, HeadDim, Heads, Rows};
use tessera_graph::{Dim, Pairs};
use tessera_interp::Tensor;
use tessera_lower::Pins;
use tessera_testkit::graphs::{floats, gqa_attend_rows, ids};
use tessera_trace::{EntryKind, Model, Norm, Role, Weights};

/// Steps of 9, 5 and 1 rows over 3 slots.
fn steps(mut parity: Parity, start: u32, port: usize, rules: &[&str]) {
    for (first, rows) in [(start, 9), (start + 9, 5), (start + 14, 1)] {
        let sizes = [(Rows, rows.into()), (Context, 128)];
        let mut x = parity.inputs(&sizes);
        let ids = |f: fn(u32) -> u32| {
            Tensor::u32(vec![rows as usize], (first..first + rows).map(f).collect())
        };
        x[port - 1] = ids(|r| r % 3);
        x[port] = ids(|r| r / 3);
        let error = parity.step(&sizes, &x, rules);
        assert!(error < 0.005, "{rows} rows: {error}");
    }
}

#[test]
fn turns_normed_heads() {
    let dims = [(Heads, 5), (HeadDim, 80)].map(|(name, n)| Dim::fixed(name, n));
    let m = Model::new([&[Dim::bounded(Rows, 64)][..], &dims].concat());
    let norm = Norm::declare(&m, &mut Vec::new(), &[HeadDim.into()]);
    let ports = [floats([Rows, Heads, HeadDim]), ids([Rows]), ids([Rows])];
    let [x, _, at] = m.entry(EntryKind::Step, ports);
    let y = x.rms_norm(&norm, 1e-6).rope(&at, 1e6, Pairs::Halves);
    let g = m.finish([(Role::Logits, &y)]);
    let parity = Parity::new(&g, Pins::default());
    steps(parity, 600_000, 2, &["ax8860_rope"]);
}

#[test]
fn attends_kept_rows() {
    let g = gqa_attend_rows(&[Dim::bounded(Rows, 64)], [4, 1, 400], 128, 8);
    let rules = ["ax8860_append", "ax8860_append", "ax8860_attention"];
    for pins in [Pins::default(), bf16_pins()] {
        steps(Parity::new(&g, pins), 0, 4, &rules);
    }
}
