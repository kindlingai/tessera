//! Ling DSpark slot and prefix reuse against autoregressive decoding.

use tessera_engine::ds41::dspark::ling;
use tessera_engine::testing::{host_settings, ling_draft, open_target};
use tessera_engine::{Recipe, bailing, mla};
use tessera_speculate::{Drafter, Speculate};
use tessera_speculate_cases::testing::spec_events;
use tessera_testkit::{Noise, weights};

#[test]
fn ling_speculative_prefix() {
    use tessera_engine::testing::{collect_ids, float_weights, gen_ids, kept_k, req};
    let mut c = bailing::Config::small_csa();
    c.base.stack.max_context = 40;
    c.base.stack.taps = vec![1, 2, 4];
    let mut d = ling_draft(&c, 63, 8, 8);
    d.base.experts = 8;
    let dg = ling::stepper::<mla::Moe>(&d, false);
    let dw = float_weights(&dg, 43);
    let host = host_settings();
    let mut dr = Drafter::open(dg, 40, 5, 63, &Recipe::default(), &host).unwrap();
    dr.set_causal(false);
    dr.load(&dw).unwrap();
    assert!(dr.has_conf() && dr.has_ctx_pre());
    check_replay(&mut dr);
    let tg = bailing::stepper::<bailing::Moe>(&c);
    let tw = weights(&tg, &mut Noise(29));
    let open = || open_target(&tg, &tw, 40, &host);
    let mut target = open();
    let mut sp = Speculate::new(&mut target, &mut dr).unwrap();
    assert!(sp.reuse());
    let mut run = |prompt: &[u32]| {
        let (events, stats) = spec_events(|emit| sp.generate(req(prompt, 8), emit));
        assert!(stats.steps > 0);
        let ids = collect_ids(&events);
        assert_eq!(ids, gen_ids(&mut open(), req(prompt, 8)));
        (ids, kept_k(&events))
    };
    let p = [3, 7, 11, 13, 2, 8, 17, 5, 6, 9];
    let (first, _) = run(&p);
    assert_eq!(run(&p).0, first);
    let longer = [&p[..], &first, &[31]].concat();
    assert_eq!(run(&longer).1, Some(p.len() + first.len() - 1));
}

// Reuse a slot after unrelated, longer context.
fn check_replay(dr: &mut Drafter) {
    use tessera_run::TapsIn;
    let mut rng = Noise(12);
    let width = dr.tap_width();
    let taps: Vec<_> = (0..25 * width).map(|_| rng.draw()).collect();
    let joint = |dr: &mut Drafter, h: &[f32]| {
        let q = dr
            .run_taps(0, 7, h.len() / width, 0, TapsIn::Host(h), dr.draft_wants())
            .unwrap();
        dr.read_draft(&q).unwrap()
    };
    let short = &taps[..3 * width];
    let cold = joint(dr, short);
    assert_eq!(cold.1.as_ref().unwrap().len(), dr.draft_k());
    assert_ne!(joint(dr, &taps[3 * width..]), cold);
    assert_eq!(joint(dr, short), cold);
    dr.ingest_prefill_taps(0, 7, 3, 0, TapsIn::Host(short))
        .unwrap();
    let q = dr
        .run_cached_query(0, 7, 3, dr.cached_wants_for(false, true))
        .unwrap();
    assert_eq!(dr.read_draft(&q).unwrap(), cold);
}
