//! DFlash next-mix tap requests and settling.

use super::{Config, MixAsk, TargetSpec};
use tessera_models_core::keys::{Keys, Offered};

const BASE: &str = r#"{"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_hidden_layers":1,"rms_norm_eps":1e-6,"rope_theta":1e6,"num_target_layers":null,"dflash_config":{"mask_token_id":9,"target_layer_ids":[1,IDS]}TOP}"#;
const TARGET: TargetSpec = TargetSpec {
    vocab: 256,
    hidden: 64,
    layers: 8,
    tied: false,
};
const SGLANG: &str = r#","specforge_artifact":{"format":"sglang"}"#;

/// Config for `ids` and `top`, with its key check.
fn read(ids: &str, top: &str) -> (Config, bool) {
    let text = BASE.replace("IDS", ids).replace("TOP", top);
    let offer = Offered::parse("config.json", &text).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&offer));
    let cfg = Config::read(&mut keys, &TARGET, 1, 64);
    (cfg, keys.finish().is_ok())
}

/// Settled tap ids, or `None` for ids past the target.
fn settled(ids: &str, top: &str, streams: u64, veto: &str) -> Option<Vec<u64>> {
    let mut cfg = read(ids, top).0;
    cfg.kfly_tap_ffn = (veto == "kfly").then_some(8);
    let settled = cfg.settle_taps(TARGET.layers, streams, veto == "meld");
    settled.ok().map(|()| cfg.tap_layers())
}

#[test]
fn next_mix_request() {
    let source = r#","feature_source":"post_next_hc_mix""#;
    assert_eq!(settled("5", "", 4, ""), Some(vec![2, 6]));
    assert_eq!(settled("5", SGLANG, 4, ""), Some(vec![3002, 3006]));
    assert_eq!(settled("5", source, 4, ""), Some(vec![3002, 3006]));
    assert_eq!(settled("5", SGLANG, 4, "kfly"), Some(vec![2, 6]));
    assert_eq!(settled("5", SGLANG, 4, "meld"), Some(vec![2, 6]));
    assert_eq!(settled("5", source, 4, "meld"), Some(vec![3002, 3006]));
    assert_eq!(settled("8", SGLANG, 1, ""), Some(vec![2, 9]));
    assert_eq!(settled("8", SGLANG, 4, ""), None);
    let (unsettled, fits) = read("5", SGLANG);
    assert!(fits && unsettled.mix_ask == MixAsk::Sglang);
    assert_eq!(unsettled.tap_layers(), vec![2, 6]);
    assert!(!read("5", r#","feature_source":"pre""#).1);
}
