use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::two_place;
use tessera_engine::testing::{collect_ids, float_weights, loopback_links, ple_table, req};
use tessera_engine::{Drafter, Engine, MtpDrafter, MtpSpeculate, PleStore, Recipe, Settings};
use tessera_engine_hooks::Hooks;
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

/// Ids, then side lane use in target and draft plans.
fn decode(s: &Settings, tp: bool) -> (Vec<u32>, bool, bool) {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let s_f = s.clone();
    let follower = tp.then(|| {
        std::thread::spawn(move || {
            let (mut t, mut d) = pair(&s_f, Some([s1, c1]));
            MtpSpeculate::new(&mut t, &mut d, 2)
                .unwrap()
                .follow()
                .unwrap();
        })
    });
    let (mut t, mut d) = pair(s, tp.then_some([s0, c0]));
    let (draft, mut events) = (d.has_lane(3), Vec::new());
    let mut spec = MtpSpeculate::new(&mut t, &mut d, 2).unwrap();
    spec.generate(req(&[1, 3, 5, 2], 12), &mut |e| {
        events.push(e);
        true
    })
    .unwrap();
    drop(spec);
    let side = t.runner().plan().steps.iter().any(|st| st.lane == 3);
    if let Some(f) = follower {
        t.dismiss().unwrap();
        f.join().unwrap();
    }
    (collect_ids(&events), side, draft)
}

#[test]
fn router_lane_outputs() {
    for base in runs().into_iter().filter(|s| s.gpu().is_some()) {
        for tp in [false, true] {
            let run = |router: u64| {
                let knobs = vec![("lanes:router".into(), router)];
                decode(
                    &Settings {
                        legacy_knobs: knobs,
                        ..base.clone()
                    },
                    tp,
                )
            };
            let off = run(0);
            assert!(!off.1 && !off.2, "tp={tp}");
            for _ in 0..3 {
                assert_eq!(run(1), (off.0.clone(), true, true), "tp={tp}");
            }
        }
    }
}
