use super::BatchDFlash;
use crate::spec_len::{CostModel, SpecLen};
use tessera_engine::testing::{float_weights, host_settings, open_target, req};
use tessera_engine::{Penalties, Recipe, Request, Steps};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate_cases::testing::target_spec;
use tessera_speculate_draft::Drafter;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn run_guided_case(reqs: Vec<Request>) -> (bool, u64) {
    let mut cfg = Config::toy(3, 48);
    (cfg.tied, cfg.stack.steps, cfg.stack.taps) = (false, Steps::Masked, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 3, 48);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let settings = host_settings();
    let mut te = open_target(&tg, &weights(&tg, &mut Noise(197)), 48, &settings);
    let mut dr = Drafter::open(dg.clone(), 48, 4, 0, &Recipe::default(), &settings).unwrap();
    dr.load(&float_weights(&dg, 199)).unwrap();
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(SpecLen::adaptive(3, CostModel::dual_dflash()));
    for r in reqs {
        batch.submit(r, Box::new(|_| true));
    }
    while batch.step().unwrap() {}
    (
        batch.draft.timing.has_measurements(),
        batch.cfg.adaptive.cost_observations(),
    )
}

#[test]
fn guided_records_timing() {
    let (p0, p1) = ([2u32, 5, 1, 4, 3], [4u32, 1, 6, 2, 7]);
    let pen = Penalties {
        presence: 1.5,
        ..Default::default()
    };
    let guided = || {
        let mut g = req(&p0, 20);
        (g.guide, g.min_tokens) = (pen.guide(&p0), 16);
        g
    };
    // Lone guided slot, then guided beside plain.
    let (has_solo, obs_solo) = run_guided_case(vec![guided()]);
    assert!(has_solo, "single guided slot must populate StepTiming");
    assert!(obs_solo > 0, "single guided slot must observe step cost");
    let (_, obs_mixed) = run_guided_case(vec![guided(), req(&p1, 20)]);
    assert!(obs_mixed > 0, "mixed guided batch must observe step cost");
}

#[test]
fn chain_conf_modes() {
    use super::guided::chain_conf_ok;

    // Two 6-token blocks at p=0.90 separate modes 0, 1, 2.
    let lp90 = vec![0.90_f32.ln(); 12];
    assert!(!chain_conf_ok(&lp90, 6, 0.50, 0) && chain_conf_ok(&lp90, 6, 0.50, 1));
    assert!(!chain_conf_ok(&lp90, 6, 0.85, 1) && chain_conf_ok(&lp90, 6, 0.85, 2));
    assert!(!chain_conf_ok(&lp90, 6, 0.95, 2));
    // Low-confidence tail stops modes 1 and 2.
    let mut mixed = vec![0.99_f32.ln(); 6];
    mixed.extend([0.60_f32.ln(); 6]);
    assert!(!chain_conf_ok(&mixed, 6, 0.70, 1) && !chain_conf_ok(&mixed, 6, 0.70, 2));
    // Threshold 0 passes, empty tail and NaN fail closed.
    assert!(chain_conf_ok(&[], 0, 0.0, 2));
    assert!(!chain_conf_ok(&lp90, 0, 0.50, 1) && !chain_conf_ok(&lp90, 0, 0.50, 2));
    assert!(!chain_conf_ok(&[f32::NAN; 6], 6, 0.50, 2) && !chain_conf_ok(&lp90, 6, 0.50, 3));
}

#[test]
fn dspark_spec_checks() {
    tessera_speculate_cases::testing::run_dspark_spec_checks();
}

#[test]
fn chained_batch_knobs_parity() {
    use std::sync::mpsc;
    use tessera_engine::testing::{collect_ids, gen_ids};

    let mut cfg = Config::toy(4, 96);
    (cfg.tied, cfg.stack.steps, cfg.stack.taps) = (false, Steps::Plain, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 4, 96);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let s = host_settings();
    let mut te = open_target(&tg, &weights(&tg, &mut Noise(211)), 96, &s);
    let ps: [&[u32]; 4] = [
        &[2, 5, 1, 4, 3],
        &[4, 1, 6, 2, 7],
        &[1, 3, 5, 7, 2],
        &[6, 2, 4, 1, 5],
    ];
    let want: Vec<Vec<u32>> = ps.iter().map(|p| gen_ids(&mut te, req(p, 16))).collect();
    let mut dr = Drafter::open(dg.clone(), 96, 4, 0, &Recipe::default(), &s).unwrap();
    dr.load(&float_weights(&dg, 223)).unwrap();
    let mut knobs = tessera_lower::Knobs::default();
    for kv in [
        "spec:draft_mode=4",
        "spec:draft_chain=5",
        "spec:chain_conf=0",
        "spec:chain_conf_mode=2",
        "spec:max_k=20",
        "spec:marginal_lambda=500",
        "spec:auction_fair=0",
        "spec:auction_max_rows=48",
    ] {
        knobs.parse(kv).unwrap();
    }
    let mut b = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_knobs(|c, n| knobs.get(c, n));
    assert_eq!(
        (
            b.cfg.spec_len.max_k(),
            b.draft.chain_cfg.blocks,
            b.draft.chain_cfg.conf_mode
        ),
        (15, 5, 2)
    );
    let rxs: Vec<_> = ps
        .iter()
        .map(|p| {
            let (tx, rx) = mpsc::channel();
            b.submit(req(p, 16), Box::new(move |e| tx.send(e).is_ok()));
            rx
        })
        .collect();
    while b.step().unwrap() {}
    let got: Vec<Vec<u32>> = rxs
        .into_iter()
        .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
        .collect();
    assert_eq!(got, want);
}

#[test]
fn wide_chain_live_ekf() {
    // Wide Pass-1 blocks with narrow chain steps avoid clipping.
    for (first_k, chain, want) in [
        (7, 1, 7),
        (7, 2, 12),
        (7, 3, 17),
        (9, 2, 14),
        (11, 1, 11),
        (11, 2, 16),
        (11, 3, 21),
    ] {
        let boot = SpecLen::adaptive(first_k, CostModel::dual_dflash_metal_sparse())
            .with_block_draft()
            .with_fine_levels();
        let kb = move |c: &str, n: &str| match (c, n) {
            ("spec", "draft_chain") => Some(chain),
            ("spec", "max_k") => Some(28),
            _ => None,
        };
        assert_eq!(
            boot.tuned_with_wide_cap(&kb, Some(first_k), Some(5))
                .max_k(),
            want,
            "first_k={first_k} chain={chain}"
        );
    }

    // Live apply_knobs preserves learned BatchAdaptive EKF observations.
    let mut cfg = Config::toy(2, 48);
    (cfg.tied, cfg.stack.steps, cfg.stack.taps) = (false, Steps::Plain, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 2, 48);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let s = host_settings();
    let mut te = open_target(&tg, &weights(&tg, &mut Noise(229)), 48, &s);
    let mut dr = Drafter::open(dg.clone(), 48, 4, 0, &Recipe::default(), &s).unwrap();
    dr.load(&float_weights(&dg, 233)).unwrap();
    let mut b = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(SpecLen::adaptive(3, CostModel::dual_dflash_metal_sparse()));
    b.submit(req(&[2, 5, 1, 4, 3], 16), Box::new(|_| true));
    while b.step().unwrap() {}
    let obs_before = b.cfg.adaptive.cost_observations();
    assert!(obs_before > 0);
    let mut knobs = tessera_lower::Knobs::default();
    knobs.parse("spec:marginal_lambda=750").unwrap();
    knobs.parse("spec:draft_mode=4").unwrap();
    b.apply_knobs(&knobs, None);
    assert_eq!(b.cfg.adaptive.cost_observations(), obs_before);
    assert_eq!(b.cfg.spec_len.marginal_lambda_milli(), 750);
}
