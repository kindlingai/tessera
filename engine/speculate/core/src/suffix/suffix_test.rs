use super::{SuffixCfg, SuffixState};
use crate::spec_len::{CostModel, SpecLen, SpecStats};

#[test]
fn suffix_promotes_direct() {
    let mut hist: Vec<u32> = (1..=13).map(|i| i * 10).chain([10, 20]).collect();
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut drafts = vec![30, 40];
    assert!(st.extend(&hist, &mut drafts, 15));
    assert_eq!(drafts, vec![30, 40, 50, 60, 70]);
    assert_eq!(st.observe(5, 5), (2, 2));
    assert!(st.is_hot());
    hist.extend_from_slice(&[30, 40, 50, 60, 70, 80]);
    let direct = st.peek_direct(&hist, 15).expect("hot direct match");
    assert_eq!(direct[..5], [90, 100, 110, 120, 130]);
    st.set_direct(direct.len());
    assert_eq!(st.observe(direct.len(), 4), (0, 0));
    assert!(st.is_hot());
}

#[test]
fn suffix_backs_off() {
    let hist = vec![1, 2, 3, 4, 99, 1, 2];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut drafts = vec![3, 4];
    assert!(st.extend(&hist, &mut drafts, 15));
    assert_eq!(st.observe(drafts.len(), 2), (2, 2));
    assert!(!st.is_hot());
    let mut next = vec![3, 4];
    assert!(!st.extend(&hist, &mut next, 15));
    assert_eq!(next, vec![3, 4]);
}

#[test]
fn suffix_disabled_noop() {
    let hist = vec![1, 2, 3, 4, 5, 6, 1, 2];
    let mut st = SuffixState::new(SuffixCfg::OFF, &hist);
    let mut drafts = vec![3, 4];
    assert!(!st.extend(&hist, &mut drafts, 15));
    assert_eq!(drafts, vec![3, 4]);
    assert_eq!(st.observe(2, 2), (2, 2));
}

#[test]
fn suffix_self_stricter() {
    let mut hist = vec![99];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 1, 2]);
    let mut short = vec![3, 4];
    assert!(!st.extend(&hist, &mut short, 15));
    hist.extend_from_slice(&[3, 4]);
    let mut long = vec![5, 6];
    assert!(st.extend(&hist, &mut long, 15));
    assert_eq!(long[2], 7);
    assert!(st.trim(&mut long));
    assert_eq!(long, vec![5, 6]);
    st.reset_round();
    assert!(!st.is_hot());
}

#[test]
fn suffix_dflash_modes() {
    let custom = SuffixCfg::from_knob(|k, n| match (k, n) {
        ("spec", "suffix_min") => Some(3),
        ("spec", "suffix_max") => Some(32),
        ("spec", "suffix_bypass") => Some(8),
        _ => None,
    });
    assert_eq!(
        (custom.min_len, custom.max_k, custom.bypass_min),
        (3, 32, 8)
    );
    assert_eq!(SuffixCfg::from_knob(|_, _| None), SuffixCfg::default());
    let mut hist: Vec<u32> = (10..30).collect();
    hist.extend_from_slice(&[10, 11, 12, 13, 14, 15]);
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut flat_cost = CostModel::dflash();
    (flat_cost.base_ms, flat_cost.per_row_ms) = (40.0, 0.5);
    let spec_flat = SpecLen::fixed(6).with_cost(flat_cost);
    let bypass = st
        .peek_bypass(&hist, &[], &spec_flat, 15)
        .expect("cold bypass");
    assert!(bypass.len() >= 6 && bypass[..4] == [16, 17, 18, 19]);
    st.set_direct(bypass.len());
    assert_eq!(st.observe(bypass.len(), bypass.len()), (0, 0));
    assert!(st.is_hot());
    // Steep MoE verify slope prevents wasteful over-stitching.
    let mut steep = CostModel::dflash();
    (steep.base_ms, steep.per_row_ms) = (10.0, 25.0);
    let spec_steep = SpecLen::fixed(6).with_cost(steep);
    let mut drafts = vec![16, 17, 18, 19, 20, 21];
    assert!(!st.stitch((&hist, &[]), &mut drafts, (&spec_steep, None, 15)));
    assert_eq!(drafts.len(), 6);
    // Flat verify curve stitches past DSpark block_size=7.
    assert!(st.stitch((&hist, &[]), &mut drafts, (&spec_flat, None, 15)));
    assert!(drafts.len() > 6, "stitched len={}", drafts.len());
    assert_eq!(&drafts[6..9], &[22, 23, 24]);
    assert_eq!(st.observe(drafts.len(), drafts.len()), (6, 6));
    let ad = SpecLen::adaptive(7, CostModel::dflash()).with_conf_prior();
    let mut d: Vec<u32> = (16..23).collect();
    let m = crate::adaptive::BatchAdaptive::new(7, (20.0, 5.0, 12.0), Some((512, 16)));
    let fl = crate::adaptive::BatchAdaptive::new(7, (40.0, 0.25, 12.0), None);
    let h = (&hist[..], &[][..]);
    let lo = (&ad, Some(&[-0.25f32; 7][..]), 15);
    let hi = (&ad, Some(&[-0.02f32; 7][..]), 15);
    assert!(st.stitch_batch(h, &mut d, lo, (&m, 64, 28.0)).is_none());
    assert!(st.stitch_batch(h, &mut d, hi, (&fl, 48, 20.0)).is_some());
}

fn counter_val(name: &str) -> u64 {
    tessera_engine_settings::metrics::text()
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
        .unwrap_or(0)
}

#[test]
fn suffix_split_metrics() {
    let hist = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20];

    let off = SuffixState::new(SuffixCfg::OFF, &hist);
    assert_eq!(off.split_counts(4, 3), ((4, 3), (0, 0)));

    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    assert_eq!(st.split_counts(4, 2), ((4, 2), (0, 0)));

    // Mode A bypass: all tokens attributed to suffix.
    st.set_direct(6);
    assert_eq!(st.split_counts(6, 4), ((0, 0), (6, 4)));
    assert_eq!(st.split_counts(5, 7), ((0, 0), (5, 5)));
    assert_eq!(st.observe(6, 4), (0, 0));

    // Mode B stitch: drafter prefix + suffix tail.
    let mut drafts = vec![30, 40];
    assert!(st.extend(&hist, &mut drafts, 15));
    let total = drafts.len();
    assert!(total > 2);
    assert_eq!(st.split_counts(total, 1), ((2, 1), (total - 2, 0)));
    assert_eq!(st.split_counts(total, 2), ((2, 2), (total - 2, 0)));
    assert_eq!(st.split_counts(total, 4), ((2, 2), (total - 2, 2)));
    assert_eq!(st.split_counts(2, 2), ((2, 2), (0, 0)));
    assert_eq!(st.split_counts(3, 3), ((2, 2), (1, 1)));

    let snap = || {
        [
            "tessera:spec_drafter_steps_total",
            "tessera:spec_drafter_draft_tokens_total",
            "tessera:spec_drafter_accepted_tokens_total",
            "tessera:spec_suffix_steps_total",
            "tessera:spec_suffix_bypass_steps_total",
            "tessera:spec_suffix_draft_tokens_total",
            "tessera:spec_suffix_accepted_tokens_total",
        ]
        .map(counter_val)
    };
    let b = snap();
    for (d, s) in [
        ((0, 0), (0, 0)),
        ((4, 3), (0, 0)),
        ((0, 0), (8, 6)),
        ((3, 3), (5, 2)),
    ] {
        SpecStats::record_source_metrics(d, s);
    }
    let d: Vec<u64> = snap().iter().zip(b).map(|(x, y)| x - y).collect();
    assert_eq!(d, [2, 7, 6, 2, 1, 13, 8]);
}

#[test]
fn suffix_cursor_boilerplate() {
    let prompt: Vec<u32> = (0u32..40)
        .flat_map(|i| [1, 2, 3, 4, 5, 6, 1000 + i, 7, 8, 9, 10, 11])
        .collect();
    let mut hist = prompt.clone();
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let flat = SpecLen::fixed(5).with_cost(CostModel::default());
    hist.extend_from_slice(&prompt[6..18]);
    let d0 = st.peek_bypass(&hist, &[], &flat, 64).unwrap();
    assert_eq!(&d0[..4], &prompt[18..22]);
    st.set_direct(d0.len());
    st.observe(d0.len(), d0.len());
    hist.extend_from_slice(&prompt[18..30]);
    assert_eq!(st.peek_bypass(&hist, &[], &flat, 64).unwrap()[0], 1002);
    hist.extend_from_slice(&[9999, 9998]);
    hist.extend_from_slice(&prompt[30..36]);
    assert_eq!(
        st.peek_bypass(&hist, &[], &flat, 64).unwrap()[0],
        prompt[36]
    );
}

#[test]
fn sam_long_recovery() {
    // Repeated 4-grams never evict earlier SAM matches.
    let mut prompt: Vec<u32> = (500..512).chain([1, 2, 3, 4, 777, 778, 779, 780]).collect();
    (0..20u32).for_each(|i| prompt.extend([2000 + i, 1, 2, 3, 4, 3000 + i]));
    let hist: Vec<u32> = prompt.into_iter().chain(500..512).chain(1..=4).collect();
    let flat = SpecLen::fixed(6).with_cost(CostModel::default());
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let hit = st.peek_bypass(&hist, &[], &flat, 15).expect("sam match");
    assert_eq!(&hit[..4], &[777, 778, 779, 780]);

    // High-M SAM prefers 48-token over 36-token matches.
    let long_p: Vec<u32> = (600..612)
        .chain(100..136)
        .chain(900..910)
        .chain(700..712)
        .chain(100..136)
        .chain(800..810)
        .collect();
    let mut long_h = long_p;
    long_h.extend((600..612).chain(100..136));
    let cfg64 = SuffixCfg {
        max_k: 64,
        ..SuffixCfg::default()
    };
    let mut st64 = SuffixState::new(cfg64, &long_h);
    let r = st64.peek_bypass(&long_h, &[], &flat, 64).expect("48>36");
    assert_eq!(&r[..4], &[900, 901, 902, 903]);

    // After one miss + cooldown, weak 6-tok stays blocked, 10-tok recovers.
    let mut rec_h: Vec<u32> = (10..50).collect();
    rec_h.extend_from_slice(&[10, 11, 12, 13, 14, 15]);
    let mut st_r = SuffixState::new(SuffixCfg::default(), &rec_h);
    let fp = st_r.peek_bypass(&rec_h, &[], &flat, 15).expect("cold hit");
    st_r.set_direct(fp.len());
    assert_eq!(st_r.observe(fp.len(), 0), (0, 0));
    let mut dummy = vec![9999];
    assert!(!st_r.stitch((&rec_h, &[]), &mut dummy, (&flat, None, 15)));
    assert!(st_r.peek_bypass(&rec_h, &[], &flat, 15).is_none());
    rec_h.extend_from_slice(&[16, 17, 18, 19]);
    let rec = st_r
        .peek_bypass(&rec_h, &[], &flat, 15)
        .expect("strong match recovers bypass");
    assert_eq!(&rec[..2], &[20, 21]);

    // Unbounded long history scales linearly in states.
    let mut big: Vec<u32> = (0..4096u32).collect();
    big.extend(20..32u32);
    let mut st_big = SuffixState::new(cfg64, &big);
    assert!(st_big.table_len() <= 2 * big.len());
    let b = st_big.peek_bypass(&big, &[], &flat, 64).expect("4k match");
    assert_eq!(&b[..3], &[32, 33, 34]);
}

#[test]
fn sam_long_min_len() {
    let flat = SpecLen::fixed(6).with_cost(CostModel::default());
    // Cold `suffix_min >= 17` match in default `max_k <= 15` mode.
    let cfg = SuffixCfg {
        min_len: 18,
        ..SuffixCfg::default()
    };
    let mut h: Vec<u32> = (100..140).collect();
    let mut st = SuffixState::new(cfg, &h);
    h.extend(100..117u32);
    assert!(st.peek_bypass(&h, &[], &flat, 15).is_none());
    let mut d = vec![117u32];
    assert!(st.extend(&h, &mut d, 15) && d[1..4] == [118, 119, 120]);
    st.reset_round();
    h.push(117);
    let hit = st.peek_bypass(&h, &[], &flat, 15).expect("min_len=18");
    assert_eq!(&hit[..4], &[118, 119, 120, 121]);
    // Bypass recovers after 6 misses (need = 18 > 16).
    let mut h2: Vec<u32> = (200..260).collect();
    let mut st2 = SuffixState::new(SuffixCfg::default(), &h2);
    for m in 0..6usize {
        h2.push(90_000 + m as u32);
        h2.extend(200..(200 + (6 + 2 * m) as u32));
        let prop = st2.peek_bypass(&h2, &[], &flat, 15).expect("bypass");
        st2.set_direct(prop.len());
        assert_eq!(st2.observe(prop.len(), 0), (0, 0));
        for _ in 0..8 {
            let _ = st2.stitch((&h2, &[]), &mut vec![99_999], (&flat, None, 15));
        }
    }
    h2.push(95_000);
    h2.extend(200..217u32);
    assert!(st2.peek_bypass(&h2, &[], &flat, 15).is_none());
    h2.push(217);
    let rec = st2.peek_bypass(&h2, &[], &flat, 15).expect("6-miss rec");
    assert!(rec.len() >= 2 && rec[..2] == [218, 219]);
}

#[test]
fn suffix_metal_hysteresis() {
    let st = SuffixState::new(SuffixCfg::default(), &[1, 2, 3, 4, 5, 6]);
    let ms = SpecLen::adaptive(7, CostModel::dual_dflash_for(true, true)).with_block_draft();
    assert_eq!(st.budget_stitch(&ms, 4, None, 8, 0.85), 0);
    let mut c = CostModel::dual_dflash_metal_sparse();
    c.per_row_ms = 4.5;
    let mut s = SpecLen::adaptive(7, c).with_block_draft();
    (s.seed, s.seed[0]) = ([0.9; SpecLen::MAX_K + 1], 0.0);
    for &(r, t) in &[(1, 20.0), (5, 38.0)] {
        assert!(!s.observe_verify(r, t) && s.observe_verify(r, t));
    }
    assert!(!s.observe_draft(4.0) && s.observe_draft(4.0));
    assert!(s.has_verify_bucket(5) && !s.has_verify_bucket(6));
    assert_eq!(st.budget_stitch(&s, 4, None, 4, 0.75), 0);
    assert!(!s.observe_verify(6, 42.5) && s.observe_verify(6, 42.5));
    assert_eq!(st.budget_stitch(&s, 4, None, 4, 0.75), 1);
}

#[test]
fn sam_template_guard() {
    use tessera_engine_comm::{Reader, Writer};
    // Guard variable slots and match deterministic self-generated templates.
    let mut h = vec![999u32];
    let mut st = SuffixState::new(SuffixCfg::default(), &h);
    (0..4u32).for_each(|r| h.extend([10, 11, 12, 13, 14, 15, 500 + r, 20, 21, 22, 23, 24, 25]));
    let sp = SpecLen::fixed(5).with_cost(CostModel::default());
    h.extend([10, 11]);
    assert!(!st.stitch((&h, &[]), &mut vec![12, 13, 14, 15], (&sp, None, 32)));
    h.extend([12, 13, 14, 15, 599]);
    let mut det = vec![20, 21, 22, 23];
    assert!(st.stitch((&h, &[]), &mut det, (&sp, None, 32)) && det[4..6] == [24, 25]);
    // Bounded span stops at agreement and self_gap codec round-trips.
    let cfg = SuffixCfg {
        min_len: 4,
        max_k: 64,
        bypass_min: 5,
        self_gap: 0,
    };
    let mut hs = vec![999u32];
    let mut sts = SuffixState::new(cfg, &hs);
    (0..3u32).for_each(|r| hs.extend([30, 31, 32, 33, 34, 40, 41, 42, 800 + r, 90, 91]));
    hs.extend([30, 31, 32, 33, 34]);
    assert_eq!(sts.peek_bypass(&hs, &[], &sp, 32), Some(vec![40, 41, 42]));
    let (mut w, mut bad, mut bw) = (Writer(Vec::new()), Writer(Vec::new()), Writer(Vec::new()));
    cfg.encode(&mut w);
    bad.u64s(&[4, 64, 5, 9]);
    cfg.encode_batch(&mut bw, [64, 200, 200, 3, 3, 7], 1, 500, false, 32);
    assert_eq!(SuffixCfg::decode(&mut Reader(&w.0)), Some(cfg));
    assert!(SuffixCfg::decode(&mut Reader(&bad.0)).is_none());
    assert_eq!(SuffixCfg::decode_batch(&mut Reader(&bw.0)).unwrap().1, cfg);
}

#[test]
fn mtp_policy_wide_codec() {
    use super::{DEFAULT_WIDE_CONF, MtpPolicy};
    use tessera_engine_comm::{Reader, Writer};

    for wc in [0usize, 25, DEFAULT_WIDE_CONF, 100] {
        let pol = MtpPolicy {
            spec: SpecLen::fixed(4),
            suffix: SuffixCfg::default(),
            draft_off: wc == 0,
            residual: wc != 25,
            wide_conf: wc,
        };
        let mut w = Writer(Vec::new());
        pol.encode(&mut w);
        assert_eq!(MtpPolicy::decode(&mut Reader(&w.0)), Some(pol));
    }
    let mut bad = Writer(Vec::new());
    SpecLen::fixed(4).encode(&mut bad);
    SuffixCfg::default().encode(&mut bad);
    bad.u32(4u32 | (101u32 << 8));
    assert_eq!(MtpPolicy::decode(&mut Reader(&bad.0)), None);
}
