use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{float_weights, loopback_links, ple_table, two_place};
use tessera_engine::{Drafter, Engine, MtpDrafter, PleStore, Recipe, Row, Settings};
use tessera_engine_hooks::Hooks;
use tessera_engine_settings::Backend;
use tessera_run_device::testing::runs;

/// A tiny PLE target and MTP drafter, ranked over `links`.
fn pair(s: &Settings, links: Option<[Sockets; 2]>) -> (Engine, MtpDrafter) {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (1, 24);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let (g, mg) = (stepper::<Moe>(&c), mtp_stepper::<Moe>(&mtp_config(&c)));
    let (at, (gc, mc)) = ((&Recipe::default(), s), (g.clone(), mg.clone()));
    let (mut e, mut d) = match links {
        Some([sums, ctl]) => {
            let [t, m] = Drafter::share_transport(Box::new(sums));
            (
                Engine::open_ranked(gc, 24, at, two_place(true), t, Box::new(ctl)).unwrap(),
                MtpDrafter::open_ranked(mc, 24, at, two_place(true), m).unwrap(),
            )
        }
        None => (
            Engine::open(gc, 24, at.0, s).unwrap(),
            MtpDrafter::open(mc, 24, at.0, s).unwrap(),
        ),
    };
    e.load(&float_weights(&g, 31)).unwrap();
    d.load(&float_weights(&mg, 37)).unwrap();
    e.set_ple(PleStore::open(ple_table().1).unwrap());
    (e, d)
}

/// Deterministic input vector of length `n` for draft steps.
fn draft_hidden(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect()
}

/// Raw bits of floats for exact tensor equality checks.
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Target and draft tensor bits, plus side lane flags.
fn probe(s: &Settings, tp: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>, bool, bool) {
    let tokens = [1u32, 3, 5, 2];
    let [[s0, s1], [c0, c1]] = loopback_links();
    let s_f = s.clone();
    let follower = tp.then(|| {
        std::thread::spawn(move || {
            let (mut t, mut d) = pair(&s_f, Some([s1, c1]));
            t.follow().unwrap();
            let hid = draft_hidden(d.hidden());
            for (pos, &tok) in tokens.iter().enumerate() {
                d.step_taps(&mut t, pos as u32, &[tok], &hid).unwrap();
            }
        })
    });
    let (mut t, mut d) = pair(s, tp.then_some([s0, c0]));
    let (mut t_logits, mut t_taps) = (Vec::new(), Vec::new());
    for (pos, &token) in tokens.iter().enumerate() {
        let row = Row {
            slot: 0,
            token,
            position: pos as u32,
        };
        let (logits, taps) = t.step_logits(&[row]).unwrap();
        t_logits.extend(bits(&logits));
        t_taps.extend(bits(&taps));
    }
    let side = t.runner().plan().steps.iter().any(|st| st.lane == 3);
    if tp {
        t.dismiss().unwrap();
    }
    let (hid, mut d_taps) = (draft_hidden(d.hidden()), Vec::new());
    for (pos, &tok) in tokens.iter().enumerate() {
        let outs = d.step_taps(&mut t, pos as u32, &[tok], &hid).unwrap();
        assert!(outs.len() >= 2);
        for out in outs {
            d_taps.extend(bits(&out));
        }
    }
    let draft = d.has_lane(3);
    if let Some(f) = follower {
        f.join().unwrap();
    }
    (t_logits, t_taps, d_taps, side, draft)
}

#[test]
fn router_lane_outputs() {
    for base in runs()
        .into_iter()
        .filter(|s| s.gpu() == Some(Backend::Cuda))
    {
        for tp in [false, true] {
            let run = |router: u64| {
                let knobs = vec![("lanes:router".into(), router)];
                probe(
                    &Settings {
                        legacy_knobs: knobs,
                        ..base.clone()
                    },
                    tp,
                )
            };
            let off = run(0);
            assert!(!off.3 && !off.4, "tp={tp}");
            for _ in 0..3 {
                assert_eq!(
                    run(1),
                    (off.0.clone(), off.1.clone(), off.2.clone(), true, true),
                    "tp={tp}"
                );
            }
        }
    }
}
