use super::mongrel::{build_config, forbid};
use crate::start::Options;
use std::fs;
use std::path::{Path, PathBuf};
use tessera_engine::SwaPolicy;

#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tessera-cli-mk-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn opts(model: &Path) -> Options {
    Options {
        model: model.to_path_buf(),
        ..Options::default()
    }
}

#[test]
fn cli_mongrel_policy() {
    let (dir, model_dir) = (scratch("opts"), scratch("model"));
    let d = dir.display().to_string();

    // Disabled by default returns None.
    assert!(
        build_config(&opts(&model_dir), false, false, false)
            .unwrap()
            .is_none()
    );

    // Policy flag without --enable-mongrel-kv-dir fails closed.
    let mut bad = Options::default();
    assert!(bad.switch("--mongrel-kv-require-manifest"));
    assert!(build_config(&bad, false, false, false).is_err());

    // Incompatible modes fail closed.
    let mut o = opts(&model_dir);
    assert!(o.flag("--enable-mongrel-kv-dir", d.clone()).is_some());
    assert!(build_config(&o, true, false, false).is_err());
    assert!(build_config(&o, false, true, false).is_err());
    assert!(build_config(&o, false, false, true).is_err());
    assert!(forbid(&o, "--draft").is_err());
    assert!(forbid(&o, "--mtp").is_err());
    let mut steered = opts(&model_dir);
    assert!(steered.flag("--enable-mongrel-kv-dir", d.clone()).is_some());
    assert!(steered.flag("--steering-profile", "demo".into()).is_some());
    assert!(build_config(&steered, false, false, false).is_err());

    // Auto-loads model mindfall_base_fingerprint.json and parses HMAC key file.
    let vo = "c".repeat(64);
    let fp = format!(
        r#"{{"schema":"mindfall.base_vo_fingerprint.v1","vo_basis_sha256":"{vo}","is_oscar_rv_folded":true}}"#
    );
    fs::write(model_dir.join("mindfall_base_fingerprint.json"), fp).unwrap();
    let key_file = dir.join("hmac.hex");
    let k = key_file.display().to_string();
    fs::write(&key_file, "00112233445566778899aabbccddeeff\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&key_file, fs::Permissions::from_mode(0o644)).unwrap();
        let mut bad_perm = opts(&model_dir);
        assert!(bad_perm.flag("--enable-mongrel-kv-dir", d).is_some());
        assert!(
            bad_perm
                .flag("--mongrel-kv-hmac-key-file", k.clone())
                .is_some()
        );
        assert!(build_config(&bad_perm, false, false, false).is_err());
        fs::set_permissions(&key_file, fs::Permissions::from_mode(0o600)).unwrap();
    }
    assert!(o.switch("--mongrel-kv-require-manifest"));
    assert!(o.switch("--mongrel-kv-require-checksum"));
    assert!(o.flag("--mongrel-kv-hmac-key-file", k).is_some());
    assert!(o.flag("--mongrel-kv-swa-policy", "reject".into()).is_some());
    let cfg = build_config(&o, false, false, false).unwrap().unwrap();
    assert!(
        !cfg.immutable_page_cache,
        "immutable_page_cache must default to false"
    );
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

    // Opt-in --mongrel-kv-immutable-page-cache sets immutable_page_cache = true.
    let mut o_imm = opts(&model_dir);
    assert!(
        o_imm
            .flag("--enable-mongrel-kv-dir", dir.display().to_string())
            .is_some()
    );
    assert!(o_imm.switch("--mongrel-kv-immutable-page-cache"));
    let cfg_imm = build_config(&o_imm, false, false, false).unwrap().unwrap();
    assert!(cfg_imm.immutable_page_cache);

    // Conflicting fold flag fails closed.
    assert!(o.switch("--mongrel-kv-require-unfolded-rv"));
    assert!(build_config(&o, false, false, false).is_err());

    // Symlink allowlist root fails closed.
    #[cfg(unix)]
    {
        let link = model_dir.join("dir_link");
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        let mut sym = opts(&model_dir);
        assert!(
            sym.flag("--enable-mongrel-kv-dir", link.display().to_string())
                .is_some()
        );
        assert!(build_config(&sym, false, false, false).is_err());
    }

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&model_dir);
}
