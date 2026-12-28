use crate::ranks_test::{both, finish, joined, pair, toy};
use tessera_engine::Recipe;
use tessera_engine::testing::{float_weights, host_settings, row};

#[test]
fn steering_ranks() {
    let dir = tessera_testkit::Scratch::new("steer-ranks");
    let path = dir.join("demo.safetensors");
    let (h, l) = tessera_engine::steer::dimensions(&toy()).unwrap();
    tessera_testkit::steer_fixture(&path, "demo", "full", "add", h, l);
    let (settings, path) = (host_settings(), path.display().to_string());
    for disagree in [true, false] {
        both(pair(), |rank, ranks| {
            let links = joined(&ranks, &settings);
            let mut o = crate::start::Options {
                ranks,
                max_model_len: 16,
                ..Default::default()
            };
            o.flag("--steering-profile", path.clone()).unwrap();
            if disagree && rank == 1 {
                o.flag("--steering-force", "1".into()).unwrap();
            }
            let result = o.open_target(links, toy(), (&Recipe::default(), &settings), None);
            if disagree {
                assert!(result.err().unwrap().contains("steering profile mismatch"));
                return;
            }
            let mut e = result.unwrap();
            e.load(&float_weights(&toy(), 3)).unwrap();
            e.ready().unwrap();
            if rank == 0 {
                e.step(&[row(0, 5, 0), row(1, 7, 0)]).unwrap();
            }
            finish(&mut e, rank);
        });
    }
}
