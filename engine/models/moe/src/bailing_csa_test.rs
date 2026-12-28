use crate::bailing_csa::{Attention, Cache, Config, attention};
use tessera_interp::{Store, Tensor as T, run, run_kept};
use tessera_models_core::shared::port;
use tessera_testkit::csa::{assert_close, assert_picks, fixture, reference};
use tessera_trace::DimName::*;
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Role};

fn graph(c: &crate::bailing::Config, step: bool) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.base.stack.max_context));
    let m = Model::new(dims);
    let w: Attention = tessera_trace::declare(&m);
    let gate: Linear = tessera_trace::part(&m, &mut vec![], "gate", &[Hidden.into(), Heads.into()]);
    let out = if step {
        let [x, p, s] = m.entry(
            EntryKind::Step,
            [
                port(Role::Taps, [Rows, Hidden], DType::F32),
                port(Role::Positions, [Rows], DType::U32),
                port(Role::Slots, [Rows], DType::U32),
            ],
        );
        attention(&m, c, (&w, &gate), &x, &p, Some((&s, &Cache::new(&m))))
    } else {
        let [x, p] = m.entry(
            EntryKind::Forward,
            [
                port(Role::Taps, [Seqs, Context, Hidden], DType::F32),
                port(Role::Positions, [Seqs, Context], DType::U32),
            ],
        );
        attention(&m, c, (&w, &gate), &x, &p, None)
    };
    let mut g = m.finish([(Role::Logits, &out)]);
    let at = g
        .nodes
        .iter()
        .position(|n| matches!(n.op, tessera_graph::Op::GroupIndex(_)))
        .unwrap();
    g.entries[0].outputs.push(tessera_graph::Output {
        role: Role::Taps,
        node: tessera_graph::NodeId(at as u32),
    });
    g
}

fn check(n: usize) {
    let mut c = crate::bailing::Config::small_csa();
    (
        c.base.stack.hidden,
        c.base.stack.head_dim,
        c.base.stack.max_context,
    ) = (8, 4, n as u64);
    (c.base.nope, c.base.rope, c.base.latent, c.base.q_latent) = (4, 4, 4, 8);
    c.index = Some(Config {
        heads: 2,
        dim: 8,
        ratio: 4,
        budget: 512,
        eps: 1e-6,
    });
    let fwd = graph(&c, false);
    let st = graph(&c, true);
    let (ws, params, x) = fixture(&fwd, n);
    let (want, picked) = reference(&x, &params, n);
    let out = run(
        &fwd,
        &ws,
        0,
        &[
            T::f32(vec![1, n, 8], x.clone()),
            T::u32(vec![1, n], (0..n as u32).collect()),
        ],
    )
    .unwrap();
    assert_picks(&out[1], &picked, n);
    assert_close(out[0].floats().unwrap(), &want, n);
    let mut store = Store::default();
    for p in 0..n {
        let out = run_kept(
            &st,
            &ws,
            &mut store,
            0,
            &[
                T::f32(vec![1, 8], x[p * 8..p * 8 + 8].to_vec()),
                T::u32(vec![1], vec![p as u32]),
                T::u32(vec![1], vec![0]),
            ],
        )
        .unwrap();
        assert_close(out[0].floats().unwrap(), &want[p * 8..p * 8 + 8], p);
    }
}

#[test]
fn csa_reference_lengths() {
    for n in [16, 2055, 2056, 4096] {
        check(n);
    }
}
