use super::mongrel::{build_config, forbid};
use crate::start::Options;
use std::fs;
use std::path::PathBuf;
use tessera_engine::SwaPolicy;

#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tessera-cli-mk-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cli_mongrel_policy() {
    let dir = scratch("opts");
    let model_dir = scratch("model");

    // Disabled by default returns None.
    let o = Options {
        model: model_dir.clone(),
        ..Options::default()
    };
    assert!(build_config(&o, false, false, false).unwrap().is_none());

    // Policy flag without --enable-mongrel-kv-dir fails closed.
    let mut bad = Options::default();
    assert!(bad.switch("--mongrel-kv-require-manifest"));
    assert!(build_config(&bad, false, false, false).is_err());

    // Incompatible modes fail closed.
    let mut o = Options {
        model: model_dir.clone(),
        ..Options::default()
    };
    assert!(
        o.flag("--enable-mongrel-kv-dir", dir.display().to_string())
            .is_some()
    );
    assert!(build_config(&o, true, false, false).is_err());
    assert!(build_config(&o, false, true, false).is_err());
    assert!(build_config(&o, false, false, true).is_err());
    assert!(forbid(&o, "--draft").is_err());
    assert!(forbid(&o, "--mtp").is_err());
    let mut steered = Options {
        model: model_dir.clone(),
        ..Options::default()
    };
    assert!(
        steered
            .flag("--enable-mongrel-kv-dir", dir.display().to_string())
            .is_some()
    );
    assert!(steered.flag("--steering-profile", "demo".into()).is_some());
    assert!(build_config(&steered, false, false, false).is_err());

    // Auto-loads model mindfall_base_fingerprint.json and parses HMAC key file.
    let vo = "c".repeat(64);
    let fp_json = format!(
        r#"{{"schema":"mindfall.base_vo_fingerprint.v1","vo_basis_sha256":"{vo}","is_oscar_rv_folded":true}}"#
    );
    fs::write(model_dir.join("mindfall_base_fingerprint.json"), fp_json).unwrap();
    let key_file = dir.join("hmac.hex");
    fs::write(&key_file, "00112233445566778899aabbccddeeff\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&key_file, fs::Permissions::from_mode(0o644)).unwrap();
        let mut bad_perm = Options {
            model: model_dir.clone(),
            ..Options::default()
        };
        assert!(
            bad_perm
                .flag("--enable-mongrel-kv-dir", dir.display().to_string())
                .is_some()
        );
        assert!(
            bad_perm
                .flag("--mongrel-kv-hmac-key-file", key_file.display().to_string())
                .is_some()
        );
        assert!(build_config(&bad_perm, false, false, false).is_err());
        fs::set_permissions(&key_file, fs::Permissions::from_mode(0o600)).unwrap();
    }
    assert!(o.switch("--mongrel-kv-require-manifest"));
    assert!(o.switch("--mongrel-kv-require-checksum"));
    assert!(
        o.flag("--mongrel-kv-hmac-key-file", key_file.display().to_string())
            .is_some()
    );
    assert!(o.flag("--mongrel-kv-swa-policy", "reject".into()).is_some());
    let cfg = build_config(&o, false, false, false).unwrap().unwrap();
    assert_eq!(cfg.swa_policy, SwaPolicy::Reject);
    assert_eq!(
        cfg.policy.expected_base_fingerprint.as_deref(),
        Some(vo.as_str())
    );
    assert_eq!(cfg.policy.expected_is_oscar_rv_folded, Some(true));
    assert_eq!(
        cfg.policy.manifest_hmac_key.as_ref().map(Vec::len),
        Some(16)
    );

    // Conflicting fold flag fails closed.
    assert!(o.switch("--mongrel-kv-require-unfolded-rv"));
    assert!(build_config(&o, false, false, false).is_err());

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&model_dir);
}
