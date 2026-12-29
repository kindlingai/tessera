//! Tests for deterministic SpecLen and dual-drafter decoding.

use crate::testing::{asks, ids_of, open_drafter, open_mtp, run_all, target_spec};
use tessera_engine::qwen4_exp;
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, open_target, ple_table, req, row, step_feeds,
};
use tessera_engine::{Event, PleStore, Reason, Request, Sampling};
use tessera_interp::{Store, run_kept};
use tessera_models::decoder::{Config as DecConfig, stepper as dec_stepper};
use tessera_models::dflash;
use tessera_models::mla;
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchMtp, CostModel, DualSelector, SpecLen};
use tessera_speculate_flash::BatchDFlash;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Runs SpecLen policy and dual-drafter streaming checks.
pub fn run_spec_len_checks() {
    spec_len_policy();
    dual_selector_switching();
    batch_dual_prefill();
    stateful_batch_sampled();
    tapped_step_matches();
}

fn spec_len_policy() {
    assert_eq!(SpecLen::bucket(f32::NAN), 0);
    assert_eq!(SpecLen::bucket(f32::NEG_INFINITY), 0);
    assert_eq!(SpecLen::bucket(0.0), 7);
    assert_eq!(SpecLen::bucket((0.5f64).ln() as f32), 2);
    let mut high = SpecLen::adaptive(7, CostModel::dflash());
    assert_eq!(high.levels(), &[1, 2, 3, 5, 7]);
    assert_eq!(
        SpecLen::adaptive(15, CostModel::dflash()).levels(),
        &[1, 2, 3, 5, 7, 11, 15]
    );
    let (mut low, mut rank_b) = (
        SpecLen::adaptive(7, CostModel::dflash()),
        SpecLen::adaptive(7, CostModel::dflash()),
    );
    let lps = [-0.01f32; 7];
    for _ in 0..40 {
        high.observe(7, 7, Some(&lps));
        rank_b.observe(7, 7, Some(&lps));
        low.observe(7, 0, None);
    }
    let kh = high.choose(Some(&lps), 7, 7);
    assert_eq!(
        (kh, kh, low.choose(None, 7, 7)),
        (rank_b.choose(Some(&lps), 7, 7), 7, 1)
    );
    let trunc = SpecLen::fixed(3);
    assert_eq!((trunc.choose(None, 7, 7), trunc.choose(None, 2, 7)), (3, 2));
    let mut mtp_low = SpecLen::adaptive(3, CostModel::mtp()).with_mtp_seeds();
    for _ in 0..30 {
        mtp_low.observe(2, 0, None);
    }
    assert!(!mtp_low.more(None, 1));
    let metal = SpecLen::adaptive(5, CostModel::mtp_metal())
        .with_mtp_seeds()
        .with_levels(&[1, 2, 3, 4, 5])
        .with_conf_prior()
        .with_allow_zero();
    assert!(metal.is_adaptive() && metal.levels() == [1, 2, 3, 4, 5]);
    assert_eq!(metal.choose(Some(&[-3.0f32; 5]), 5, 1), 0);
    assert!(metal.choose(Some(&[-0.01f32; 5]), 5, 5) >= 3);
}

fn dual_selector_switching() {
    let d = SpecLen::adaptive(7, CostModel::dual_dflash());
    let m = SpecLen::adaptive(3, CostModel::dual_mtp()).with_mtp_seeds();
    let mut sel = DualSelector::new(d, m).with_dwell(3).with_probe(2);
    // Prose regime: DFlash rejects, MTP accepts pos 1.
    for _ in 0..8 {
        if !sel.decide_next(true).0 {
            sel.observe_dflash(7, 0, None, Some(9), 9);
        } else {
            sel.observe_mtp(3, 2, None, &[9, 9, 9]);
        }
    }
    assert!(sel.use_mtp(), "expected switch to MTP on prose");
    // Code regime: MTP drops while DFlash probes match all 7.
    let mut probed = false;
    for _ in 0..24 {
        if sel.decide_next(true).0 {
            if sel.should_probe(true) {
                sel.start_probe(vec![7; 7], None);
                probed = true;
            }
            sel.observe_mtp(3, 0, None, &[7]);
        } else {
            sel.observe_dflash(7, 7, None, Some(1), 7);
        }
    }
    assert!(
        probed && !sel.use_mtp(),
        "expected switch back to DFlash on code"
    );
}

fn batch_dual_prefill() {
    let settings = host_settings();
    let (t_graph, d_graph, m_graph) = super::tp_kv_proto::dual_graphs(2, 1, 32);
    let t_w = weights(&t_graph, &mut Noise(67));
    let d_w = weights(&d_graph, &mut Noise(71));
    let m_w = weights(&m_graph, &mut Noise(73));
    let prompt: &[u32] = &[2, 6, 1, 4, 7, 3, 5, 2, 6];
    let want = gen_ids(
        &mut open_target(&t_graph, &t_w, 32, &settings),
        req(prompt, 4),
    );
    let (mut target, mut dr, mut mtp_dr) = (
        open_target(&t_graph, &t_w, 32, &settings),
        open_drafter(&d_graph, &d_w, 32, 4, 0, &settings),
        open_mtp(&m_graph, &m_w, 32, &settings),
    );
    let _rx = {
        let mut batch = BatchMtp::new_dual(
            &mut target,
            &mut dr,
            &mut mtp_dr,
            2,
            super::drive::selector(2),
        )
        .unwrap()
        .with_prefill_chunk(3);
        let rx = super::submit_all(&mut batch, vec![req(prompt, 4)]).remove(0);
        // Non-final chunks stream into DFlash before final prefill.
        assert!(batch.step().unwrap() && batch.step().unwrap());
        rx
    };
    assert_eq!(dr.launches(), 2);
    let (mut target, mut dr, mut mtp_dr) = (
        open_target(&t_graph, &t_w, 32, &settings),
        open_drafter(&d_graph, &d_w, 32, 4, 0, &settings),
        open_mtp(&m_graph, &m_w, 32, &settings),
    );
    let mut batch = BatchMtp::new_dual(
        &mut target,
        &mut dr,
        &mut mtp_dr,
        2,
        super::drive::selector(2),
    )
    .unwrap()
    .with_prefill_chunk(3);
    let evs = run_all(&mut batch, vec![req(prompt, 4)]).remove(0);
    assert_eq!(collect_ids(&evs), want);
    assert_eq!(evs.last(), Some(&Event::Done(Reason::Length)));
}

fn stateful_batch_sampled() {
    let mut c = qwen4_exp::Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 32);
    let spec = target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, c.tied);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 4, 32);
    c.stack.taps = d_cfg.tap_layers();
    let (g, d_graph, ple) = (
        qwen4_exp::stepper::<qwen4_exp::Moe>(&c),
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
            let mut te = open_target(&g, &tw, 32, &settings);
            te.set_ple(PleStore::open(ple.clone()).unwrap());
            let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
            let reqs = asks(prompts).into_iter().map(|r| Request {
                sampling: sampled,
                ..r
            });
            ids_of(&run_all(&mut batch, reqs.collect()))
        };
        let a = run_sampled();
        assert_eq!(a, run_sampled());
        assert!(a.iter().zip(prompts).all(|(g, &(_, m))| g.len() == m));
    }
}

fn tapped_step_matches() {
    let mut dec_cfg = DecConfig::toy(1, 16);
    dec_cfg.stack.taps = vec![1, 2];
    let mut mla_cfg = mla::Config::deepseek_small();
    mla_cfg.stack.vocab = 600;
    mla_cfg.stack.max_seqs = 1;
    mla_cfg.stack.max_context = 16;
    mla_cfg.stack.taps = vec![1, 2];
    let graphs = [
        dec_stepper::<Norm, Swiglu>(&dec_cfg),
        mla::stepper::<mla::Moe>(&mla_cfg),
    ];
    let launches = [
        vec![row(0, 3, 0), row(0, 9, 1), row(0, 4, 2)],
        vec![row(0, 7, 3), row(0, 2, 4)],
        // Overwrites position 4 to verify KV rewind.
        vec![row(0, 5, 4), row(0, 1, 5)],
    ];
    for settings in runs() {
        for g in &graphs {
            let w = weights(g, &mut Noise(7));
            let mut engine = open_target(g, &w, 16, &settings);
            let mut store = Store::default();
            for rows in &launches {
                let want = run_kept(g, &w, &mut store, 0, &step_feeds(rows)).unwrap();
                let want_ids: Vec<u32> = want[0]
                    .indices()
                    .unwrap()
                    .iter()
                    .map(|&i| i as u32)
                    .collect();
                let want_taps = want[2].floats().unwrap();
                let (got_ids, got_taps) = engine.step_taps(rows).unwrap();
                assert_eq!(got_ids, want_ids);
                assert_eq!(got_taps.len(), want_taps.len());
                for (a, b) in got_taps.iter().zip(want_taps) {
                    assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} vs {b}");
                }
            }
        }
    }
}

/// Runs pure-CPU checks for DSpark Metal pruning, shift, and caps.
pub fn run_dspark_spec_checks() {
    use std::collections::HashMap;
    use tessera_engine::comm::{Reader, Writer};
    use tessera_graph::{DimName, PathSeg, Role, verify};
    use tessera_interp::{Store, Tensor as IT, run_kept};
    use tessera_lower::form::BF16_FORM;
    use tessera_lower::{Compute, Device, Pins, Platform, Slot, Wants, lower_upto};
    use tessera_models::ds41::{self, Moe, dspark};
    use tessera_speculate_core::admit::mode::Lone;
    use tessera_speculate_core::pool::{ChainCfg, Policy};
    use tessera_speculate_core::suffix::SuffixCfg;

    let dspark_cfg = |shortlist, shift| {
        let mut tc = ds41::Config::ds41_small();
        (tc.stack.vocab, tc.stack.max_seqs, tc.stack.max_context) = (128, 2, 32);
        let mut c = dspark::Config::small(&tc);
        (
            c.block_size,
            c.markov_rank,
            c.markov_shortlist,
            c.markov_shift,
        ) = (4, 32, shortlist, shift);
        c
    };

    // Metal shortlist lowering prunes corrected matmul unless Logits wanted.
    let plat = Platform::preset("metal", "applegpu_g15s").unwrap();
    let dev = Device::default()
        .on(plat)
        .pinned(
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
        )
        .with_compute(Compute::Bf16);
    let sizes = [
        (DimName::Seqs, 2),
        (DimName::Context, 16),
        (DimName::Rows, 4),
        (DimName::Picks, 1),
    ];
    for shift in [false, true] {
        let g = dspark::stepper::<Moe>(&dspark_cfg(32, shift));
        verify(&g).unwrap();
        let w2_id = g
            .weights
            .iter()
            .position(|w| PathSeg::dotted(&w.path) == "markov_head.markov_w2")
            .unwrap() as u32;
        let count_mm = |wants| {
            let p = lower_upto(&g, 0, wants, &sizes, &[], &dev).unwrap();
            let walk = p
                .steps
                .iter()
                .any(|s| s.kernel.name() == "metal_dspark_shortlist_walk");
            let conf = p
                .steps
                .iter()
                .any(|s| s.kernel.name() == "metal_dspark_shortlist_conf");
            let w2 = p.weights.iter().find(|l| l.weight == w2_id).unwrap().slot;
            let hit = |r: &Slot| (r.buffer, r.offset) == (w2.buffer, w2.offset);
            let mm = p
                .steps
                .iter()
                .filter(|s| {
                    s.rule != "gather"
                        && s.rule != "metal_dspark_shortlist"
                        && s.reads.iter().any(hit)
                })
                .count();
            (walk, conf, mm)
        };
        assert_eq!(
            count_mm(Wants::roles(&g, 0, &[Role::Tokens, Role::Taps])),
            (true, true, 0)
        );
        let (_, _, mm_l) = count_mm(Wants::roles(
            &g,
            0,
            &[Role::Tokens, Role::Taps, Role::Logits],
        ));
        assert!(mm_l >= 1);
    }

    // Shifted shortlist recovers exact unshifted ids, conf, and logits.
    let (ce, cs) = (dspark_cfg(0, false), dspark_cfg(64, true));
    let (ge, gs) = (dspark::stepper::<Moe>(&ce), dspark::stepper::<Moe>(&cs));
    let [pc, ps] = ce.plain_rope();
    let mut base_ws = weights(&ge, &mut Noise(41));
    for (w, t) in ge.weights.iter().zip(&mut base_ws) {
        match PathSeg::dotted(&w.path).as_str() {
            "plain_cos" => *t = IT::f32(t.shape.clone(), pc.clone()),
            "plain_sin" => *t = IT::f32(t.shape.clone(), ps.clone()),
            nm if nm.ends_with(".scale") => *t = IT::f32(t.shape.clone(), vec![0.1; t.len()]),
            _ => {}
        }
    }
    let by_name: HashMap<String, IT> = ge
        .weights
        .iter()
        .zip(&base_ws)
        .map(|(w, t)| (PathSeg::dotted(&w.path), t.clone()))
        .collect();
    let v = ce.stack.vocab as usize;
    let bias: Vec<f32> = (0..v).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let shift_ws: Vec<IT> = gs
        .weights
        .iter()
        .map(|w| match PathSeg::dotted(&w.path).as_str() {
            "markov_head.w2_bias" => IT::f32(vec![v], bias.clone()),
            "markov_head.w2_bias_rep" => IT::f32(vec![v, 1], bias.clone()),
            nm => by_name[nm].clone(),
        })
        .collect();
    let ins = [
        IT::u32(vec![8], vec![7, 127, 127, 127, 19, 127, 127, 127]),
        IT::u32(vec![8], vec![0, 1, 2, 3, 0, 1, 2, 3]),
        IT::u32(vec![8], vec![0, 0, 0, 0, 1, 1, 1, 1]),
        IT::u32(vec![8], vec![3, 3, 3, 3, 3, 3, 3, 3]),
        IT::u32(vec![8], vec![0, 1, 2, 3, 0, 1, 2, 3]),
        IT::u32(vec![8], vec![0, 0, 0, 0, 1, 1, 1, 1]),
    ];
    let oe = run_kept(&ge, &base_ws, &mut Store::default(), 1, &ins).unwrap();
    let os = run_kept(&gs, &shift_ws, &mut Store::default(), 1, &ins).unwrap();
    assert_eq!(oe[0].indices().unwrap(), os[0].indices().unwrap());
    let max_d = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    assert!(max_d(oe[1].floats().unwrap(), os[1].floats().unwrap()) < 1e-5);
    assert!(max_d(oe[2].floats().unwrap(), os[2].floats().unwrap()) < 1e-5);

    // Raised caps, live knobs, and Policy wire round-trips.
    assert_eq!((SpecLen::MAX_K, SpecLen::MAX_DRAFT_CHAIN), (32, 6));
    let mut s32 = SpecLen::adaptive(32, CostModel::dual_dflash_metal_sparse())
        .with_block_draft()
        .with_fine_levels();
    assert!(s32.levels().contains(&23) && s32.levels().contains(&31) && s32.levels().contains(&32));
    for &(r, ms) in &[(1, 18.0), (24, 52.0), (32, 60.0), (40, 68.0), (128, 120.0)] {
        assert!(!s32.observe_verify(r, ms) && s32.observe_verify(r, ms));
    }
    assert!(s32.verify_ms(1) < s32.verify_ms(24) && s32.verify_ms(24) < s32.verify_ms(32));
    assert!(s32.verify_ms(32) < s32.verify_ms(40) && s32.verify_ms(40) < s32.verify_ms(128));
    s32.observe(32, 28, None);
    assert!(s32.rate(24) > 0.5 && s32.rate(32) > 0.0);

    let boot6 = SpecLen::adaptive(6, CostModel::dual_dflash_metal_sparse())
        .with_block_draft()
        .with_fine_levels();
    let k_ch4 = |c: &str, n: &str| match (c, n) {
        ("spec", "draft_mode") => Some(4),
        ("spec", "draft_chain") => Some(4),
        ("spec", "max_k") => Some(24),
        ("spec", "marginal_lambda") => Some(500),
        ("spec", "auction_fair") => Some(0),
        ("spec", "auction_max_rows") => Some(64),
        _ => None,
    };
    let t24 = boot6.tuned_with_cap(&k_ch4, Some(6));
    assert_eq!(
        (
            t24.max_k(),
            t24.marginal_lambda_milli(),
            t24.auction_fair_milli(),
            t24.auction_max_rows()
        ),
        (24, 500, 0, 64)
    );
    let mut w = Writer(Vec::new());
    t24.encode(&mut w);
    assert_eq!(SpecLen::decode(&mut Reader(&w.0)), Some(t24.fresh()));

    for (dk, cap, want) in [(4, 30, 24), (5, 30, 30), (6, 32, 32)] {
        let k = move |c: &str, n: &str| match (c, n) {
            ("spec", "draft_chain") => Some(6),
            ("spec", "max_k") => Some(cap),
            _ => None,
        };
        assert_eq!(boot6.tuned_with_cap(&k, Some(dk)).max_k(), want);
    }
    let boot12 = SpecLen::adaptive(12, CostModel::dual_dflash_metal_sparse()).with_block_draft();
    let k_ch2 = |c: &str, n: &str| (c == "spec" && n == "draft_chain").then_some(2);
    assert_eq!(boot12.tuned_with_cap(&k_ch2, Some(6)).max_k(), 12);

    let lps = [0.72_f32.ln(); 12];
    let k_lam = |lam: usize| {
        let kb = move |c: &str, n: &str| match (c, n) {
            ("spec", "draft_mode") => Some(4),
            ("spec", "marginal_lambda") => Some(lam),
            _ => None,
        };
        boot12.tuned(&kb).choose(Some(&lps), 12, 12)
    };
    assert!(k_lam(400) > k_lam(2000));

    let low = [0.15_f32.ln(); 6];
    let mk_rs = |mode: usize| {
        let kb = move |c: &str, n: &str| match (c, n) {
            ("spec", "draft_mode") => Some(mode),
            ("spec", "root_skip_conf") => Some(600),
            _ => None,
        };
        boot6.tuned(&kb)
    };
    assert!(mk_rs(3).choose(Some(&low), 6, 6) == 0 && mk_rs(4).choose(Some(&low), 6, 6) >= 1);

    let base_pol = |chain_cfg| Policy {
        chunk: 512,
        prefill_rows: 0,
        pool: [200, 200],
        lone: Lone::default(),
        probe: 0,
        suffix: SuffixCfg::default(),
        gumbel: false,
        residual: true,
        draft_temp_cap_milli: 0,
        draft_off: false,
        headroom: 64,
        chain_cfg,
        wide_conf: tessera_speculate_core::suffix::DEFAULT_WIDE_CONF,
    };
    for mode in 0..=2 {
        let pol = base_pol(ChainCfg {
            blocks: 6,
            conf_pct: 75,
            refill: mode == 1,
            max_batch: 8,
            conf_mode: mode,
            batch_conf_pct: if mode == 2 { 90 } else { 0 },
            row_cap: if mode == 2 { 48 } else { 0 },
        });
        let mut pw = Writer(Vec::new());
        pol.encode(&mut pw);
        assert_eq!(Policy::decode(&mut Reader(&pw.0)), Some(pol));
    }
    let mut bad = Writer(Vec::new());
    base_pol(ChainCfg::default()).encode(&mut bad);
    let len = bad.0.len();
    bad.0[len - 4..].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(Policy::decode(&mut Reader(&bad.0)), None);
    let bad_mode = 2u32 | (50u32 << 8) | ((3u32 << 1) << 16);
    bad.0[len - 4..].copy_from_slice(&bad_mode.to_le_bytes());
    assert_eq!(Policy::decode(&mut Reader(&bad.0)), None);
    ple_chain_checks();
}

fn ple_chain_checks() {
    use std::collections::HashMap;
    use tessera_engine::{Allowed as A, Engine, Steps};
    use tessera_engine_hooks::{Error as E, Head, Hooks, Pick, Row, TapsBuf as T, VerifyOut as V};
    struct W<'a> {
        inner: &'a mut Engine,
        st: (HashMap<u32, (u32, u32)>, [usize; 3]),
    }
    impl Hooks for W<'_> {
        crate::fwd_hooks_common!(@base);
        crate::fwd_hooks_common! { @m
            fn lanes(&self) -> Option<&tessera_engine_hooks::Lanes>;
            fn fill_local(&mut self, r: &[Row]) -> Result<(), E>;
            fn step_taps_only(&mut self, r: &[Row]) -> Result<T, E>;
            fn launch_local(&mut self, r: &[Row], p: &[u32], h: Head, t: bool, k: bool) -> Result<(Vec<u32>, Option<T>), E>;
            fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, k: bool) -> Result<(Vec<f32>, usize, Option<T>), E>;
        }
        fn warm_ple(&mut self, rows: Vec<Row>) {
            let (seen, n) = &mut self.st;
            n[0] += 1;
            let mut grew = false;
            let mut i = 0;
            while i < rows.len() {
                let (slot, start) = (rows[i].slot, rows[i].position);
                let mut end = start;
                while i + 1 < rows.len() && rows[i + 1].slot == slot {
                    i += 1;
                    assert_eq!(rows[i].position, end + 1);
                    end = rows[i].position;
                }
                if let Some(&(anc, hi)) = seen.get(&slot) {
                    if start != anc {
                        n[1] += 1;
                    }
                    if end > hi {
                        seen.insert(slot, (anc, end));
                        grew = true;
                    }
                } else {
                    seen.insert(slot, (start, end));
                    grew = true;
                }
                i += 1;
            }
            if !grew {
                n[2] += 1;
            }
        }
        fn step_verify_rows(&mut self, r: &[Row], p: &[Pick]) -> Result<(V, T), E> {
            self.st.0.clear();
            self.inner.step_verify_rows(r, p)
        }
    }
    let (s, mut cfg) = (host_settings(), DecConfig::toy(4, 64));
    (cfg.tied, cfg.stack.steps, cfg.stack.taps) = (false, Steps::Scored, vec![1, 2]);
    let tg = dec_stepper::<Norm, Swiglu>(&cfg);
    let tw = weights(&tg, &mut Noise(251));
    let ps = [&[2, 5, 1, 4, 3][..], &[4, 1, 6, 2, 7]];
    let mut te = open_target(&tg, &tw, 64, &s);
    let rows = [0, 1, 2, 3].map(|i| row(i, i + 1, 0));
    let (lg, v) = te.last_logits(&rows).unwrap();
    let best = |r: &[f32], ban: usize| {
        let f = |b: (u32, f32), (i, &x)| [b, (i as u32, x)][usize::from(i != ban && x > b.1)];
        r.iter().enumerate().fold((0, f32::NEG_INFINITY), f).0
    };
    let top: Vec<_> = lg.chunks(v).map(|r| best(r, v)).collect();
    let ex = |t| A::Except(vec![t]);
    let bans = [v, top[1] as usize, v, top[3] as usize];
    let alt: Vec<_> = lg.chunks(v).zip(bans).map(|(r, x)| best(r, x)).collect();
    let s2 = [A::Any, ex(top[1]), A::Any, ex(top[3])];
    assert_eq!(te.last_guided(&rows, &[const { A::Any }; 4]).unwrap(), top);
    assert_eq!(te.last_guided(&rows, &s2).unwrap(), alt);
    let w = |p| gen_ids(&mut open_target(&tg, &tw, 64, &s), req(p, 12));
    let want = [w(ps[0]), w(ps[1])];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let dg = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 4, 64));
    let dw = weights(&dg, &mut Noise(257));
    let mut dr = open_drafter(&dg, &dw, 64, 4, 0, &s);
    let mut k = tessera_lower::Knobs::default();
    let ks = "draft_chain=3 chain_conf=0 chain_batch_conf=0 chain_row_cap=11 max_k=12";
    ks.split(' ')
        .for_each(|x| k.parse(&format!("spec:{x}")).unwrap());
    let (_pt, pl) = ple_table();
    te.set_ple(PleStore::open(pl).unwrap());
    let (st, q) = (
        (HashMap::new(), [0, 0, 0]),
        asks(&[(ps[0], 12), (ps[1], 12)]),
    );
    let mut spy = W { inner: &mut te, st };
    let bd = BatchDFlash::new(&mut spy, &mut dr).unwrap();
    let mut bd = bd.with_knobs(|c, n| k.get(c, n));
    assert_eq!(ids_of(&run_all(&mut bd, q)), want);
    assert!(
        spy.st.1[0] > 0 && spy.st.1[1] == 0 && spy.st.1[2] == 0,
        "{:?}",
        spy.st.1
    );
}
