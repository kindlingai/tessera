//! Seeded sampling and packed prefill on a stateful qwen4_exp target.

mod common;

use common::{kept_count, open_drafter, open_engine, open_mtp, req, target_spec};
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{collect_ids, gen_ids, open_target, ple_table};
use tessera_engine::{Event, PleStore, Recipe, Request, Sampling};
use tessera_models::dflash;
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchDFlash, BatchMtp};
use tessera_testkit::{Noise, weights};

/// Seeded sampling across `BatchDFlash` slots completes deterministically.
#[test]
fn stateful_batch_sampled() {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 32);
    let spec = target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, c.tied);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 4, 32);
    c.stack.taps = d_cfg.tap_layers();
    let (g, d_graph, ple) = (
        stepper::<Moe>(&c),
        dflash::stepper::<()>(&d_cfg),
        ple_table().1,
    );
    let (tw, dw) = (
        weights(&g, &mut Noise(13)),
        weights(&d_graph, &mut Noise(29)),
    );
    let prompts: &[(&[u32], usize)] = &[(&[1, 3, 5, 2], 7), (&[4, 2, 6, 1, 7], 9), (&[7, 5, 3], 6)];
    let sampled = Sampling {
        temperature: 0.7,
        top_k: 4,
        seed: Some(19),
        ..Default::default()
    };
    for settings in runs() {
        let run_sampled = || {
            let mut te = open_engine(&g, &tw, 32, &Recipe::default(), &settings);
            te.set_ple(PleStore::open(ple.clone()).unwrap());
            let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
            let mut rxs = Vec::new();
            for &(p, max) in prompts {
                let (tx, rx) = std::sync::mpsc::channel();
                let r = Request {
                    sampling: sampled,
                    ..req(p, max)
                };
                batch.submit(r, Box::new(move |ev| tx.send(ev).is_ok()));
                rxs.push(rx);
            }
            while batch.step().unwrap() {}
            rxs.into_iter()
                .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
                .collect::<Vec<_>>()
        };
        let a = run_sampled();
        assert_eq!(a, run_sampled());
        assert!(a.iter().zip(prompts).all(|(g, &(_, m))| g.len() == m));
    }
}

/// One round prefills several prompts, as each would alone.
#[test]
fn qwen4_mtp_packs_prefill() {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 32);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let (tg, mg) = (stepper::<Moe>(&c), mtp_stepper::<Moe>(&mtp_config(&c)));
    let (tw, mw) = (weights(&tg, &mut Noise(51)), weights(&mg, &mut Noise(53)));
    let s = common::host_settings();
    let prompts: [&[u32]; 4] = [&[1, 3, 5, 2, 7], &[4, 2, 6], &[9, 8, 7, 6, 5, 4, 3], &[9]];
    let run = |ids: &[usize], pack: usize| {
        let mut target = open_target(&tg, &tw, 32, &s);
        target.set_ple(PleStore::open(ple_table().1).unwrap());
        let mut drafter = open_mtp(&mg, &mw, 32, &s);
        let knob = move |k: &str, n: &str| (k, n) == ("spec", "pack_prefill");
        let batch = BatchMtp::new(&mut target, &mut drafter, 2).unwrap();
        let mut batch = batch.with_knobs(move |k, n| knob(k, n).then_some(pack));
        let rxs: Vec<_> = ids
            .iter()
            .map(|&i| {
                let (tx, rx) = std::sync::mpsc::channel();
                let mut r = req(prompts[i], if i == 3 { 1 } else { 6 });
                // Only the anchor, which the host samples inside the pack.
                if i == 3 {
                    (r.sampling.temperature, r.sampling.top_k, r.sampling.seed) = (0.7, 4, Some(3));
                }
                batch.submit(r, Box::new(move |e| tx.send(e).is_ok()));
                rx
            })
            .collect();
        assert!(batch.step().unwrap());
        let mut got: Vec<Vec<u32>> = rxs
            .iter()
            .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
            .collect();
        // With packing off only the oldest prompt starts.
        let started = got.iter().filter(|g| !g.is_empty()).count();
        let want = if pack > 0 { ids.len() } else { 1 };
        assert_eq!(started, want, "one round: {got:?}");
        while batch.step().unwrap() {}
        for (g, r) in got.iter_mut().zip(&rxs) {
            g.extend(collect_ids(&r.try_iter().collect::<Vec<_>>()));
        }
        got
    };
    let alone: Vec<Vec<u32>> = (0..4).flat_map(|i| run(&[i], 1)).collect();
    assert_eq!(run(&[0, 1, 2, 3], 1), alone);
    assert_eq!(run(&[0, 1, 2, 3], 0), alone);
}

/// Packed chunks under exact reuse restore as a cold prefill.
#[test]
fn qwen4_mtp_packs_reuse() {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 48);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let (tg, mg) = (stepper::<Moe>(&c), mtp_stepper::<Moe>(&mtp_config(&c)));
    let (tw, mw) = (weights(&tg, &mut Noise(61)), weights(&mg, &mut Noise(67)));
    let s = common::host_settings();
    let open_t = || {
        let mut target = open_target(&tg, &tw, 48, &s);
        target.set_ple(PleStore::open(ple_table().1).unwrap());
        target
    };
    let (mut target, mut drafter) = (open_t(), open_mtp(&mg, &mw, 48, &s));
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(3);
    batch.reuse();
    // All prompts prefill together, three rows a round.
    let mut turn = |prompts: &[Vec<u32>]| {
        let rxs: Vec<_> = prompts
            .iter()
            .map(|p| {
                let (tx, rx) = std::sync::mpsc::channel();
                batch.submit(req(p, 4), Box::new(move |e| tx.send(e).is_ok()));
                rx
            })
            .collect();
        while batch.step().unwrap() {}
        rxs.iter()
            .map(|r| r.try_iter().collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let firsts = [
        vec![1, 3, 5, 2, 7, 4, 6, 8, 2],
        vec![4, 2, 6, 8, 1, 3, 5, 7],
        vec![9, 8, 7, 6, 5, 4, 3, 2, 1, 6],
    ];
    let cold = |ps: &[Vec<u32>]| {
        let one = |p: &Vec<u32>| gen_ids(&mut open_t(), req(p, 4));
        ps.iter().map(one).collect::<Vec<_>>()
    };
    let ids = |got: &[Vec<Event>]| got.iter().map(|e| collect_ids(e)).collect::<Vec<_>>();
    assert_eq!(ids(&turn(&firsts)), cold(&firsts));
    // Each prompt leaves its first turn one token early.
    let seconds: Vec<Vec<u32>> = (firsts.iter())
        .map(|p| [&p[..p.len() - 1], &[5, 9]].concat())
        .collect();
    let got = turn(&seconds);
    assert!(got.iter().all(|e| kept_count(e) > 0), "no reuse: {got:?}");
    assert_eq!(ids(&got), cold(&seconds));
}
