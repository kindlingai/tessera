use tessera_ax8860_axk::testutil::Parity;
use tessera_ax8860_experts as _;
use tessera_ax8860_linear as _;
use tessera_ax8860_rows as _;
use tessera_graph::{Dim, DimName::Rows, Graph, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::{Compute, Pins, form::BF16_FORM, form::named};
use tessera_testkit::graphs::{
    Bias, Gates, PickKind, PickedRows, Route, moe_layer, picked_rows, route,
};

fn check(g: &Graph, form: &str, rows: [u64; 2], rules: &[&str]) {
    let mut parity = Parity::new(g, Pins::all(named(form).unwrap()).activations(BF16_FORM));
    for m in rows {
        let x = parity.inputs(&[(Rows, m)]);
        let error = parity.step(&[(Rows, m)], &x, rules);
        assert!(error < 1e-2, "{form}, {m} rows: {error}");
    }
}

#[test]
fn routed_experts_match() {
    let rules = ["ax8860_matmul", "ax8860_experts", "ax8860_matmul"];
    for (sizes, rows) in [([12, 8, 400, 272], [1, 5]), ([9, 3, 528, 80], [1, 9])] {
        let g = moe_layer(&[Dim::bounded(Rows, 64)], sizes);
        check(&g, "bf16", rows, &rules);
    }
}

#[test]
fn single_products_match() {
    for (form, kind, k, n) in [
        ("bf16", PickKind::Plain, 528, 144),
        ("mxfp4p", PickKind::Mix, 1088, 80),
        ("mxfp8p", PickKind::Gated, 1280, 80),
    ] {
        let mut g = picked_rows(&PickedRows {
            kind,
            experts: 9,
            top_k: 6,
            k,
            n,
            max_rows: 64,
        });
        // The matmul needs its inputs without scales of one.
        for at in 0..g.nodes.len() {
            if g.nodes[at].op == Op::Row(Row(vec![Stage::Scale(1.0)])) {
                let from = g.nodes[at].args[0];
                let used = g.nodes.iter_mut().flat_map(|n| &mut n.args);
                used.filter(|a| a.0 as usize == at).for_each(|a| *a = from);
            }
        }
        check(&g, form, [1, 9], &["ax8860_experts"]);
    }
}

#[test]
fn routers_match() {
    // Rounded scores have ties.
    for (width, top_k, bias, gates) in [
        (100, 7, Bias::None, Gates::None),
        (128, 8, Bias::Input, Gates::Sum),
        (264, 6, Bias::Input, Gates::Picked),
        (40, 4, Bias::None, Gates::Softmax),
    ] {
        let [wide, narrow] = [false, true].map(|bf16| {
            route(&Route {
                width,
                top_k,
                max_rows: 64,
                bf16,
                bias,
                gates,
                scale: 1.0,
            })
        });
        for (m, planned) in [(1, &narrow), (9, &wide), (64, &narrow)] {
            let mut parity = Parity::new(&wide, Pins::all(BF16_FORM));
            (parity.planned, parity.device.compute) = (planned, Compute::Bf16);
            let mut x = parity.inputs(&[(Rows, m)]);
            for t in &mut x {
                let ties = t.floats().unwrap().iter().map(|v| (v * 4.0).round());
                *t = Tensor::f32(t.shape.clone(), ties.collect());
            }
            assert!(parity.step(&[(Rows, m)], &x, &["ax8860_route"]) < 1e-6);
        }
    }
}
