//! DS4.1 TP4 screened LM head lowering and fallback tests.

use tessera_graph::{DType, DimName, Parts, Role};
use tessera_graph_passes::{MoeShard, own_rows, own_rows_attn, shard_with};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cache, Cluster, Device, Knobs, Pins, Platform, Source, Wants, ZoneKind};
use tessera_models_ds41::ds41::{Config, Moe, stepper};
use tessera_rules as _;

#[test]
fn tp4_screened_head() {
    let form = named("int4_g32_bf16").unwrap();
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .pin("head", form);
    let fl = stepper::<Moe>(&Config::ds41_flash(16, 2048));
    let sh = shard_with(
        &fl,
        &Parts::even(4),
        &pins.shares(&fl),
        MoeShard::Tp,
        200_000_000,
    )
    .unwrap()
    .graph
    .wired(DType::Fp8);
    let (ow, owa) = (own_rows(&sh).unwrap(), own_rows_attn(&sh).unwrap());
    let has = |p: &tessera_lower::Plan, k| p.steps.iter().any(|s| s.kernel.name() == k);
    let has_entry = |p: &tessera_lower::Plan, e| {
        p.steps
            .iter()
            .any(|s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == e))
    };
    let mut cache = Cache::default();
    for arch in ["sm_120", "sm_121"] {
        let dev = Device::default()
            .on(Platform::preset("cuda", arch).unwrap())
            .pinned(pins.clone())
            .zoned(Cluster::mesh(4, ZoneKind::Gpu))
            .ranked(vec![0, 1, 2, 3]);
        let sz = |r| {
            [
                (DimName::Seqs, 16),
                (DimName::Context, 2048),
                (DimName::Rows, r),
            ]
        };
        for gr in [&sh, &ow, &owa] {
            let tok = Wants::role(gr, 0, Role::Tokens);
            let cases: &[(u64, Option<&str>)] = if arch == "sm_121" {
                &[
                    (4, Some("dh_screen")),
                    (16, Some("dh_screen_mma")),
                    (32, Some("dh_screen_mma2")),
                    (64, Some("dh_screen_mma4")),
                    (2048, None),
                ]
            } else {
                &[
                    (4, Some("dh_screen_mma")),
                    (16, Some("dh_screen_mma")),
                    (32, Some("dh_screen_mma2")),
                    (64, None),
                    (2048, None),
                ]
            };
            for &(r, want) in cases {
                let p = cache.wanting(gr, 0, tok, &sz(r), &[], &dev).unwrap().0;
                assert_eq!(has(p, "cuda_dh_screen"), want.is_some(), "{arch} r={r}");
                if let Some(entry) = want {
                    assert!(has_entry(p, entry), "{arch} r={r} {entry}");
                }
            }
            let log = Wants::role(gr, 0, Role::Logits);
            let pl = cache.wanting(gr, 0, log, &sz(64), &[], &dev).unwrap().0;
            assert!(!has(pl, "cuda_dh_screen_ab"), "{arch} sampled tp4");
        }
        let mut kn = Knobs::default();
        kn.parse("dualhead:global_floor=1").unwrap();
        let mut fast = Cluster::mesh(4, ZoneKind::Gpu);
        fast.links
            .iter_mut()
            .for_each(|l| (l.latency, l.rate) = (5e-6, 5e10));
        let mut dgf = dev.clone().zoned(fast);
        if arch == "sm_120" {
            dgf = dgf.favoring("cuda_screened_head");
        }
        dgf.set_knobs(&kn);
        let tok = Wants::role(&owa, 0, Role::Tokens);
        for rk in 0..4u32 {
            let p = cache
                .wanting(&owa, 0, tok, &sz(64), &[], &dgf.clone().as_rank(rk))
                .unwrap()
                .0;
            let ks: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
            let sd = ks.iter().position(|&k| k == "cuda_dh_seed").unwrap();
            let rs = ks.iter().position(|&k| k == "cuda_dh_rescore").unwrap();
            assert!(
                has(p, "cuda_dh_screen")
                    && has_entry(p, "dh_screen_mma4")
                    && ks[sd..rs].contains(&"all_gather")
            );
        }
    }
}
