#[test]
fn host_embed_drafter_parity() {
    use crate::speculate::{Drafter, TapJob};
    use tessera_engine::form::{BF16_FORM, F32_FORM, FP8_FORM};
    use tessera_engine::{PleConfig, PleRowFormat, PleStore, Recipe};
    use tessera_engine_hooks::{Error, PleShard, PleTable, TapsIn};
    use tessera_graph::Role;
    use tessera_interp::Tensor;
    use tessera_lower::{Pins, Weight, form::Spot};
    use tessera_models::dflash::{self, MarkovConfig, TargetSpec};
    use tessera_testkit::{Noise, weights};
    use tessera_trace::Norm;

    let spec = TargetSpec {
        vocab: 32,
        hidden: 16,
        layers: 2,
        tied: false,
    };
    let mut cfg = dflash::Config::toy(&spec, 7, 31, 2, 32);
    (cfg.causal, cfg.sample_from_anchor, cfg.sliding_window) = (true, true, Some(4));
    cfg.markov = Some(MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let (gd, gh) = (
        dflash::stepper::<Norm>(&cfg),
        dflash::stepper_host_embed::<Norm>(&cfg),
    );
    let mut raw = weights(&gd, &mut Noise(41));
    // Non-BF16-exact F32 values and signed NaNs verify activation rounding parity.
    let mut emb_f32 = raw[0].floats().unwrap().to_vec();
    for (i, v) in emb_f32.iter_mut().enumerate() {
        *v += if i % 2 == 0 {
            257.0 / 256.0
        } else {
            -1.0 / 3.0
        };
    }
    (emb_f32[6 * 16], emb_f32[6 * 16 + 1]) = (f32::from_bits(0x7fff_ffff), -f32::NAN);
    raw[0] = Tensor::f32(raw[0].shape.clone(), emb_f32.clone());
    let emb_bytes: Vec<u8> = emb_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f32_path = tessera_testkit::stage("dflash-ple-f32.bin", &emb_bytes);
    let short_path = tessera_testkit::stage("dflash-ple-short.bin", &emb_bytes[..32]);
    let ple_f32 = PleConfig::direct(f32_path.clone(), 0, PleRowFormat::F32, 32, 16, 16);
    let wd: Vec<Weight> = raw.into_iter().map(Weight::Floats).collect();
    let mut scoped = Pins::all(F32_FORM);
    scoped.spots.push(Spot {
        at: "head".into(),
        activations: Some(BF16_FORM),
        kept: None,
        sites: Default::default(),
    });
    let recipes = [
        (Pins::all(F32_FORM).activations(BF16_FORM), 5u32),
        (scoped, 5u32),
        (Pins::all(F32_FORM).activations(FP8_FORM), 6u32),
    ];
    for settings in tessera_run_device::testing::runs() {
        for (ri, (pins, anchor)) in recipes.iter().enumerate() {
            let recipe = Recipe {
                pins: pins.clone(),
                ..Recipe::default()
            };
            let mut d_dev = Drafter::open(gd.clone(), 32, 7, 31, &recipe, &settings).unwrap();
            let mut d_host = Drafter::open(gh.clone(), 32, 7, 31, &recipe, &settings).unwrap();
            d_dev.set_causal(true);
            d_host.set_causal(true);
            if ri == 0 {
                assert!(!d_dev.has_ple() && d_host.has_ple());
                assert!(
                    d_dev
                        .set_ple(PleStore::open(ple_f32.clone()).unwrap())
                        .is_err()
                );
                let mk = |p: &std::path::PathBuf, v, h| {
                    PleConfig::direct(p.clone(), 0, PleRowFormat::F32, v, h, 16)
                };
                let tbl = PleTable {
                    shards: vec![PleShard::new(f32_path.clone(), 0, 32)],
                    format: PleRowFormat::F32,
                    multipliers: vec![3, 5],
                    offsets: vec![0],
                    vocab_sizes: vec![32],
                    token_map: None,
                };
                let mut mapped = ple_f32.clone();
                mapped.tables[0].token_map = Some(vec![0; 32]);
                for bad in [
                    mk(&f32_path, 31, 16),
                    mk(&f32_path, 32, 8),
                    mk(&short_path, 32, 16),
                    PleConfig::single(tbl, 0, 16, 16),
                    mapped,
                ] {
                    assert!(d_host.set_ple(PleStore::open(bad).unwrap()).is_err());
                }
            }
            d_dev.load(&wd).unwrap();
            d_host.load(&wd[1..]).unwrap();
            let (w, wants) = (d_dev.tap_width(), d_dev.draft_wants());
            let taps = vec![0.15f32; 8 * w];
            if ri == 0 {
                let err = d_host.run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants);
                assert!(matches!(
                    err,
                    Err(Error::Port {
                        entry: 0,
                        role: Role::Ple
                    })
                ));
            }
            let mut store = PleStore::open(ple_f32.clone()).unwrap();
            store.prewarm_direct().unwrap();
            d_host.set_ple(store).unwrap();
            if ri == 0 {
                d_host.warm(8).unwrap();
            }
            let od = d_dev
                .run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants)
                .unwrap();
            let oh = d_host
                .run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants)
                .unwrap();
            let (id_h, lp_h) = d_host.read_draft(&oh).unwrap();
            let (id_d, lp_d) = d_dev.read_draft(&od).unwrap();
            assert_eq!(id_h, id_d);
            match (&lp_h, &lp_d) {
                (Some(a), Some(b)) => assert!(
                    a.iter()
                        .zip(b)
                        .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
                ),
                _ => assert_eq!(lp_h, lp_d),
            }
            if ri == 0 {
                let jobs = [
                    TapJob {
                        slot: 0,
                        anchor: 9,
                        start: 10,
                        ctx_pos: 8,
                        taps: TapsIn::Host(&taps[..2 * w]),
                    },
                    TapJob {
                        slot: 1,
                        anchor: 32,
                        start: 6,
                        ctx_pos: 0,
                        taps: TapsIn::Host(&taps[..6 * w]),
                    },
                ];
                let bd = d_dev.run_taps_batch(&jobs, wants).unwrap();
                let bh = d_host.run_taps_batch(&jobs, wants).unwrap();
                assert_eq!(
                    d_host.read_draft_batch(&bh, 2).unwrap(),
                    d_dev.read_draft_batch(&bd, 2).unwrap()
                );
            }
        }
    }
}
