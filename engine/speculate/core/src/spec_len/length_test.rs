use super::{CostModel, DraftAction, LoadDepth, SkipEvent, SkipState, SpecLen};

#[test]
fn skip_state_steps() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal()).with_allow_zero();
    let (z, r) = (
        SkipEvent::Verified(&spec, 4, 0, 0),
        SkipEvent::Ready(&spec, 4),
    );
    let (h, t) = (SkipEvent::Hold, SkipEvent::Throttle(true));
    let rows: [(&[SkipEvent], DraftAction); 5] = [
        (&[], DraftAction::Run),
        (&[h], DraftAction::Skip),
        (&[z, z, z, z, z, r], DraftAction::Skip),
        (&[t, z, z, z, z, z, r], DraftAction::Run),
        (&[h, z, z, z, z, z, r], DraftAction::Run),
    ];
    for (i, (events, want)) in rows.into_iter().enumerate() {
        let mut state = SkipState::default();
        let got = events.iter().fold(DraftAction::Run, |_, &e| state.step(e));
        assert_eq!(got, want, "row {i}");
    }
}

#[test]
fn stale_regime() {
    let mut spec = SpecLen::adaptive(7, CostModel::dflash());
    for _ in 0..4 {
        (1..=8).for_each(|r| _ = spec.observe_verify(r, 2.0 * (90.0 + 10.0 * r as f64)));
    }
    (0..60).for_each(|_| _ = spec.observe_verify(8, 170.0));
    let (v4, v8) = (spec.verify_ms(4), spec.verify_ms(8));
    assert!(v4 < v8, "v4={v4} v8={v8}");
}

#[test]
fn high_m_suffix_timing() {
    use crate::suffix::{SuffixCfg, SuffixState};
    use tessera_engine_comm::{Reader, Writer};

    let mut spec = SpecLen::fixed(5).with_cost(CostModel::dflash());
    for &(r, ms) in &[(6, 35.0), (32, 55.0), (128, 88.0)] {
        assert!(!spec.observe_verify(r, ms));
        assert!(spec.observe_verify(r, ms));
    }
    assert!((spec.verify_ms(128) - 88.0).abs() < 1e-6);
    assert!(spec.verify_ms(64) > 55.0 && spec.verify_ms(64) < 88.0);
    let mut w = Writer::default();
    spec.encode(&mut w);
    let dec = SpecLen::decode(&mut Reader(&w.0)).expect("decode high-M");
    assert_eq!(dec.verify_ms(128), spec.verify_ms(128));
    let mut hist: Vec<u32> = (10..260).collect();
    let cfg = SuffixCfg {
        max_k: 128,
        ..SuffixCfg::default()
    };
    let mut st = SuffixState::new(cfg, &hist);
    hist.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);
    let mut last_k = 0usize;
    for _ in 0..8 {
        let Some(byp) = st.peek_bypass(&hist, &[], &dec, 128) else {
            break;
        };
        last_k = byp.len();
        st.set_direct(last_k);
        assert_eq!(st.observe(last_k, last_k), (0, 0));
        hist.extend_from_slice(&byp);
    }
    assert!(last_k >= 120, "calibrated high-M suffix k={last_k}");
}

#[test]
fn auto_depth_pick() {
    let spec = SpecLen::fixed(SpecLen::MAX_K)
        .with_cost(CostModel::mtp_metal())
        .with_mtp_seeds();
    let mut load = LoadDepth::new(64);
    let mut seen = Vec::new();
    for _ in 0..10 {
        let d = load.pick([&spec].into_iter(), SpecLen::MAX_K);
        seen.push(d);
        let ms = 35.0 + 3.5 * d as f64 + 3.5 + 2.5 * (d.saturating_sub(1)) as f64;
        load.time(1, d, ms);
        let sent = load.take().unwrap();
        load.observe(sent);
    }
    assert!(seen.iter().all(|&d| d <= 5), "swept 15..1: {seen:?}");
    assert_eq!(seen[6..], [3, 3, 3, 3]);
    let mut m = SpecLen::adaptive(SpecLen::MAX_K, CostModel::mtp_metal()).with_mtp_seeds();
    let d3 = m.cost.draft_ms(3);
    assert!(!m.observe_draft_steps(3, d3 * 2.0) && m.observe_draft_steps(3, d3 * 2.0));
    assert!((m.draft_ms(3) - d3 * 2.0).abs() < 1e-6);
}

#[test]
fn prose_skip_recovery() {
    use super::SkipCooldown;

    let mut spec = SpecLen::adaptive(7, CostModel::dflash())
        .with_block_draft()
        .with_fine_levels()
        .with_allow_zero();
    for r in 1..=8 {
        let ms = 15.0 + 3.2 * (r - 1) as f64;
        assert!(!spec.observe_verify(r, ms) && spec.observe_verify(r, ms));
    }
    assert!(!spec.observe_draft(2.9) && spec.observe_draft(2.9));
    // High-entropy prose (~28% accept) converges unbiased and skips K=0.
    (0..24).for_each(|i| spec.observe(4, usize::from(i % 4 == 0), None));
    assert!(spec.rate(1) < 0.35 && spec.rate(4) < 0.35 && spec.choose(None, 7, 0) == 0);
    let mut cd = SkipCooldown::default();
    assert!((0..4).all(|_| cd.decide(&spec, 7) == DraftAction::Skip));
    assert_eq!(cd.decide(&spec, 7), DraftAction::Probe);
    // Multi-token positive-EV probe wakes drafting immediately.
    spec.observe(5, 5, None);
    cd.on_step_result(&spec, 7, DraftAction::Probe, 5, 5);
    assert_eq!(cd.decide(&spec, 7), DraftAction::Run);
    // Code regime converges above 0.90 without downward prior drag.
    (0..20).for_each(|_| spec.observe(7, 7, None));
    assert!(spec.rate(1) > 0.90 && spec.choose(None, 7, 0) == 7);
}

fn mk_ms(k: usize, pts: &[(usize, f64)]) -> SpecLen {
    let mut s = SpecLen::adaptive(k, CostModel::dual_dflash_for(true, true)).with_block_draft();
    pts.iter()
        .for_each(|&(r, m)| assert!(!s.observe_verify(r, m) && s.observe_verify(r, m)));
    s
}

#[test]
fn upper_tail_linear() {
    let s = mk_ms(15, &[(1, 20.0), (2, 29.0), (3, 36.5), (4, 43.0), (5, 49.0)]);
    let [v5, v6, v8, v16] = [5, 6, 8, 16].map(|r| s.verify_ms(r));
    assert!(s.has_verify_bucket(5) && !s.has_verify_bucket(6) && (v5 - 49.0).abs() < 1e-6);
    assert!(v6 >= 55.0 - 1e-6 && v8 >= 67.0 - 1e-6 && v16 >= 115.0 - 1e-6);
    assert!(((v8 - v5) / 3.0 - (v16 - v5) / 11.0).abs() < 1e-6);
}

#[test]
fn two_point_secant() {
    let s = mk_ms(15, &[(1, 20.0), (5, 50.0)]);
    for (r, w) in [(2, 27.5), (3, 35.0), (4, 42.5), (8, 72.5), (12, 102.5)] {
        assert!((s.verify_ms(r) - w).abs() < 1e-6, "r={r}");
    }
}

#[test]
fn reseed_evicts_stale() {
    let mut rs = mk_ms(7, &[(1, 180.0), (4, 230.0), (8, 300.0)]);
    (0..36).for_each(|_| _ = rs.observe_verify(1, 180.0));
    (0..2).for_each(|_| assert!(!rs.observe_verify(1, 20.0)));
    assert!(rs.observe_verify(1, 20.0) && rs.has_verify_bucket(1));
    assert!(!rs.has_verify_bucket(4) && !rs.has_verify_bucket(8));
    let mut mo = mk_ms(7, &[(1, 180.0), (5, 240.0), (8, 310.0)]);
    (0..40).for_each(|_| _ = mo.observe_verify(5, 50.0));
    assert!(mo.has_verify_bucket(5) && !mo.has_verify_bucket(8) && mo.verify_ms(8) < 160.0);
}

#[test]
fn metal_sparse_probe() {
    let (f, d) = (CostModel::dual_dflash_for, CostModel::dual_dflash());
    assert!(f(true, true) == CostModel::dual_dflash_metal_sparse() && f(false, true) == d);
    assert_eq!(f(true, false), d);
    let mut s = mk_ms(7, &[(1, 18.0), (5, 54.0)]);
    assert!(!s.observe_draft(4.0) && s.observe_draft(4.0));
    assert!(!s.probe_beats_zero(4, 2) && s.probe_beats_zero(4, 3));
}
