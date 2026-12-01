//! BatchMtp preemption and tiered SSD KV restore tests.

mod common;

use common::{
    collect_ids, float_weights, greedy_answers, host_settings, kept_count, loopback_links, mla_cfg,
    open_target, req, two_place,
};
use tessera_engine::{Engine, Recipe};
use tessera_graph::Graph;
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter};
use tessera_testkit::{Noise, weights};

#[test]
fn batch_mtp_preempts() {
    let mut paged = Recipe::default();
    paged.share_kept(1);
    let page = paged.kept.page().expect("paged layout");
    let ctx = page * 3;
    // Pool holds two pages, smaller than two active runs.
    paged.share_kept(page * 2);
    let mut t_cfg = mla_cfg(true, 16);
    t_cfg.stack.max_seqs = 3;
    t_cfg.stack.max_context = ctx as u64;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let t_weights = weights(&t_graph, &mut Noise(211));
    let (t_stored, m_stored) = (float_weights(&t_graph, 211), float_weights(&m_graph, 223));
    let settings = host_settings();
    let mut baseline = open_target(&t_graph, &t_weights, ctx, &settings);

    // Two prompts admit at headroom=0 then preempt during decode.
    let p0: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 3 + 1) % 16).collect();
    let p1: Vec<u32> = (0..(page - 2) as u32).map(|i| (i * 5 + 2) % 16).collect();
    let p2: Vec<u32> = (0..(page + 2) as u32).map(|i| (i * 7 + 4) % 16).collect();
    let prompts = [(p0, 10usize), (p1, 10), (p2, 8)];
    let expected = greedy_answers(&mut baseline, &prompts);

    for headroom in [0usize, 2048] {
        let mut target = Engine::open(t_graph.clone(), ctx, &paged, &settings).unwrap();
        target.load(&t_stored).unwrap();
        let mut drafter = MtpDrafter::open(m_graph.clone(), ctx, &paged, &settings).unwrap();
        drafter.load(&m_stored).unwrap();
        let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
            .unwrap()
            .with_prefill_chunk(page / 2 + 1)
            .with_admit_headroom(headroom);
        batch.reuse();
        let mut rxs = Vec::new();
        for (toks, max_tokens) in &prompts {
            let (tx, rx) = std::sync::mpsc::channel();
            batch.submit(
                req(toks, *max_tokens),
                Box::new(move |e| tx.send(e).is_ok()),
            );
            rxs.push(rx);
        }
        while batch.step().unwrap() {}
        for (i, (rx, want)) in rxs.into_iter().zip(&expected).enumerate() {
            let evs: Vec<_> = rx.try_iter().collect();
            assert_eq!(
                &collect_ids(&evs),
                want,
                "headroom={headroom} req {i} mismatch"
            );
        }
    }
}

#[test]
fn batch_mtp_ssd_restore() {
    let mut paged = Recipe::default();
    paged.share_kept(1);
    let page = paged.kept.page().expect("paged layout");
    let ctx = page * 3;
    paged.share_kept(page * 3);
    let mut t_cfg = mla_cfg(true, 512);
    t_cfg.stack.vocab = 128;
    t_cfg.stack.max_seqs = 2;
    t_cfg.stack.max_context = ctx as u64;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    let settings = host_settings();

    let tmp = tessera_testkit::scratch(&format!("{}-mtp-ssd", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mk_cfg = |sub: &str| {
        let dir = tmp.join(sub);
        let spec = format!("ssd:{},size=64M,persist=off,keep=all", dir.display());
        tessera_kv::KvConfig::parse_all(&[spec], None).unwrap()
    };
    let (t_kv, m_kv) = (mk_cfg("target"), mk_cfg("mtp"));

    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, mg_f, s_f, r_f, tk_f, mk_f) = (
        t_graph.clone(),
        m_graph.clone(),
        settings.clone(),
        paged.clone(),
        t_kv.clone(),
        m_kv.clone(),
    );
    let open_pair = move |tg: Graph,
                          mg: Graph,
                          r: &Recipe,
                          s: &tessera_lower::Settings,
                          tk: &tessera_kv::KvConfig,
                          mk: &tessera_kv::KvConfig,
                          sum,
                          ctl| {
        let [ts, ms] = Drafter::share_transport(sum);
        let (tw, mw) = (float_weights(&tg, 227), float_weights(&mg, 229));
        let mut te = Engine::open_ranked(tg, ctx, (r, s), two_place(true), ts, ctl).unwrap();
        te.load(&tw).unwrap();
        te.set_kv_store(tk).unwrap();
        let mut dr = MtpDrafter::open_ranked(mg, ctx, (r, s), two_place(true), ms).unwrap();
        dr.load(&mw).unwrap();
        dr.set_kv_store(mk).unwrap();
        (te, dr)
    };
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = open_pair(
            tg_f,
            mg_f,
            &r_f,
            &s_f,
            &tk_f,
            &mk_f,
            Box::new(s1),
            Box::new(c1),
        );
        let mut batch = BatchMtp::new(&mut te, &mut dr, 2)
            .unwrap()
            .with_prefill_chunk(page + 3);
        batch.reuse();
        batch.follow().unwrap();
    });
    let (mut target, mut drafter) = open_pair(
        t_graph.clone(),
        m_graph,
        &paged,
        &settings,
        &t_kv,
        &m_kv,
        Box::new(s0),
        Box::new(c0),
    );
    let t_weights = weights(&t_graph, &mut Noise(227));
    let mut baseline = open_target(&t_graph, &t_weights, ctx, &settings);

    // A spills to SSD, B evicts RAM, A2 restores.
    let a: Vec<u32> = (0..(page * 2 + 3) as u32)
        .map(|i| (i * 5 + 1) % 64)
        .collect();
    let b: Vec<u32> = (0..(page * 2 + 5) as u32)
        .map(|i| (i * 11 + 65) % 128)
        .collect();
    let mut a2 = a.clone();
    a2.extend_from_slice(&[9, 13, 17]);
    let prompts = [(a, 4usize), (b, 4), (a2, 6)];
    let expected = greedy_answers(&mut baseline, &prompts);

    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(page + 3);
    batch.reuse();
    let mut kepts = Vec::new();
    for ((toks, max_tokens), want) in prompts.iter().zip(&expected) {
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(
            req(toks, *max_tokens),
            Box::new(move |e| tx.send(e).is_ok()),
        );
        while batch.step().unwrap() {}
        let evs: Vec<_> = rx.try_iter().collect();
        kepts.push(kept_count(&evs));
        assert_eq!(&collect_ids(&evs), want);
    }
    assert_eq!(kepts[0], 0);
    assert_eq!(kepts[1], 0);
    assert_eq!(
        kepts[2],
        page * 2,
        "expected SSD KV restore of 2 full pages after RAM eviction"
    );
    drop(batch);
    target.dismiss().unwrap();
    follower.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
}
