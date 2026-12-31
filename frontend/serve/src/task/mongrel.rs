//! CLI flags and startup policy builder for MongrelKV serving.

use super::Flag;
use crate::start::Options;
use std::path::{Path, PathBuf};
use tessera_engine::mongrelkv::security::{
    BASE_FINGERPRINT_FILENAME, parse_hex_32, read_base_fingerprint_file,
};
use tessera_engine::{MongrelConfig, SwaPolicy, decode_hex, parse_rope, read_key_file};

pub(super) const ENABLE_DIR: Flag = Flag {
    name: "--enable-mongrel-kv-dir",
    value: "<dir>",
    check: |v| !v.is_empty(),
    repeat: true,
};
pub(super) const REQ_MANIFEST: Flag = Flag::switch("--mongrel-kv-require-manifest");
pub(super) const REQ_CHECKSUM: Flag = Flag::switch("--mongrel-kv-require-checksum");
pub(super) const REQ_SYS_SHA: Flag = Flag::switch("--mongrel-kv-require-system-prompt-sha256");
pub(super) const EXP_SYS_SHA: Flag =
    Flag::text("--mongrel-kv-expected-system-prompt-sha256", "<hex>");
pub(super) const EXP_BASE_FP: Flag =
    Flag::text("--mongrel-kv-expected-base-fingerprint", "<hex|path>");
pub(super) const EXP_MODEL_FP: Flag =
    Flag::text("--mongrel-kv-expected-model-fingerprint", "<hex>");
pub(super) const EXP_TOK_FP: Flag =
    Flag::text("--mongrel-kv-expected-tokenizer-fingerprint", "<hex>");
pub(super) const EXP_ADAPTER_FP: Flag =
    Flag::text("--mongrel-kv-expected-adapter-fingerprint", "<hex>");
pub(super) const REQ_FOLDED: Flag = Flag::switch("--mongrel-kv-require-folded-rv");
pub(super) const REQ_UNFOLDED: Flag = Flag::switch("--mongrel-kv-require-unfolded-rv");
pub(super) const HMAC_KEY_FILE: Flag = Flag::text("--mongrel-kv-hmac-key-file", "<path>");
pub(super) const SWA_POLICY: Flag = Flag::text("--mongrel-kv-swa-policy", "<compact_skip|reject>");
pub(super) const ROPE_BASE: Flag = Flag::text("--mongrel-kv-default-rope-base", "<theta>");
pub(super) const ROPE_DIM: Flag = Flag::text("--mongrel-kv-default-rope-dim", "<dim>");
pub(super) const ROPE_STYLE: Flag =
    Flag::text("--mongrel-kv-default-rope-style", "<gemma4|neox|norm>");
pub(super) const IMMUTABLE_CACHE: Flag = Flag::switch("--mongrel-kv-immutable-page-cache");

const POLICY_FLAGS: &[&str] = &[
    "--mongrel-kv-require-manifest",
    "--mongrel-kv-require-checksum",
    "--mongrel-kv-require-system-prompt-sha256",
    "--mongrel-kv-expected-system-prompt-sha256",
    "--mongrel-kv-expected-base-fingerprint",
    "--mongrel-kv-expected-model-fingerprint",
    "--mongrel-kv-expected-tokenizer-fingerprint",
    "--mongrel-kv-expected-adapter-fingerprint",
    "--mongrel-kv-require-folded-rv",
    "--mongrel-kv-require-unfolded-rv",
    "--mongrel-kv-hmac-key-file",
    "--mongrel-kv-swa-policy",
    "--mongrel-kv-default-rope-base",
    "--mongrel-kv-default-rope-dim",
    "--mongrel-kv-default-rope-style",
    "--mongrel-kv-immutable-page-cache",
];

fn last<'a>(o: &'a Options, flag: &str) -> Option<&'a str> {
    o.given.get(flag).and_then(|v| v.last()).map(String::as_str)
}

fn any_flag(o: &Options) -> bool {
    o.given.contains_key(ENABLE_DIR.name)
        || POLICY_FLAGS.iter().any(|f| o.given.contains_key(f))
        || tessera_frontend_settings::mongrel_hmac_key().is_some()
}

/// Refuses MongrelKV flags in incompatible serving modes.
pub(super) fn forbid(o: &Options, mode: &str) -> Result<(), String> {
    if any_flag(o) {
        return Err(format!("mongrel_kv cannot combine with {mode}"));
    }
    Ok(())
}

fn check_hex(val: &str, flag: &str) -> Result<String, String> {
    parse_hex_32(val, flag).map_err(|e| format!("{flag}: {e}"))?;
    Ok(val.trim().to_ascii_lowercase())
}

fn parse_base_fp(raw: &str) -> Result<(Option<String>, Option<bool>), String> {
    let trimmed = raw.trim();
    let path_like = trimmed.ends_with(".json")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || Path::new(trimmed).exists();
    if path_like {
        let fp = read_base_fingerprint_file(Path::new(trimmed))
            .map_err(|e| format!("--mongrel-kv-expected-base-fingerprint: {e}"))?;
        let vo = fp
            .vo_basis_sha256
            .ok_or("--mongrel-kv-expected-base-fingerprint file missing vo_basis_sha256")?;
        return Ok((Some(vo), fp.is_oscar_rv_folded));
    }
    Ok((
        Some(check_hex(
            trimmed,
            "--mongrel-kv-expected-base-fingerprint",
        )?),
        None,
    ))
}

fn read_hmac_key(o: &Options) -> Result<Option<Vec<u8>>, String> {
    let file_key = match last(o, HMAC_KEY_FILE.name) {
        Some(path) => {
            let k = read_key_file(Path::new(path), "--mongrel-kv-hmac-key-file")
                .map_err(|e| e.to_string())?;
            Some(k)
        }
        None => None,
    };
    let env_key = match tessera_frontend_settings::mongrel_hmac_key() {
        Some(val) => Some(decode_hex(&val, "MONGREL_KV_HMAC_KEY_HEX").map_err(|e| e.to_string())?),
        None => None,
    };
    match (file_key, env_key) {
        (Some(_), Some(_)) => {
            Err("set only one of --mongrel-kv-hmac-key-file or MONGREL_KV_HMAC_KEY_HEX".into())
        }
        (Some(k), None) | (None, Some(k)) => Ok(Some(k)),
        (None, None) => Ok(None),
    }
}

fn model_fp_path(model: &Path) -> PathBuf {
    let dir = if model.is_file() {
        model.parent().unwrap_or(model)
    } else {
        model
    };
    dir.join(BASE_FINGERPRINT_FILENAME)
}

/// Pairs an active `MongrelConfig` with the engine's immutable `MongrelPlan`.
pub(super) fn attach_plan(
    cfg: Option<MongrelConfig>,
    engine: &tessera_engine::Engine,
) -> Option<(
    std::sync::Arc<MongrelConfig>,
    Option<std::sync::Arc<tessera_engine::MongrelPlan>>,
)> {
    cfg.map(|c| (std::sync::Arc::new(c), engine.mongrel_plan().ok()))
}

/// Opens a standard or MongrelKV-enabled `Engine`.
pub(super) fn open_engine(
    o: &Options,
    links: Option<crate::ranks::Links>,
    graph: tessera_engine::Graph,
    at: (&tessera_engine::Recipe, &tessera_engine::Settings),
    bounded: Option<tessera_engine::BoundedKvConfig>,
    mongrel: bool,
) -> Result<tessera_engine::Engine, String> {
    if mongrel {
        tessera_engine::Engine::open_mongrel(graph, o.max_model_len, at.0, at.1)
            .map_err(|e| e.to_string())
    } else {
        o.open_target(links, graph, at, bounded)
    }
}

/// Validates CLI flags and builds optional `MongrelConfig`.
pub(crate) fn build_config(
    o: &Options,
    has_bounded: bool,
    is_live: bool,
    has_tune: bool,
) -> Result<Option<MongrelConfig>, String> {
    let dirs = o.given.get(ENABLE_DIR.name);
    let has_policy = POLICY_FLAGS.iter().any(|f| o.given.contains_key(f))
        || tessera_frontend_settings::mongrel_hmac_key().is_some();
    let Some(raw_dirs) = dirs.filter(|v| !v.is_empty()) else {
        if has_policy {
            return Err("mongrel_kv policy flags require --enable-mongrel-kv-dir".into());
        }
        return Ok(None);
    };
    if has_bounded {
        return Err("mongrel_kv cannot combine with --bounded-kv-*".into());
    }
    if is_live {
        return Err("mongrel_kv cannot combine with --task live".into());
    }
    if has_tune {
        return Err("mongrel_kv cannot combine with --tune".into());
    }
    if o.steers() {
        return Err("mongrel_kv cannot combine with --steering-profile".into());
    }
    if !o.ranks.alone() {
        return Err("mongrel_kv requires single-rank serving".into());
    }

    let mut allowed_dirs = Vec::with_capacity(raw_dirs.len());
    for raw in raw_dirs {
        let p = PathBuf::from(raw);
        let meta = std::fs::symlink_metadata(&p)
            .map_err(|e| format!("--enable-mongrel-kv-dir '{raw}': {e}"))?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(format!(
                "--enable-mongrel-kv-dir '{raw}' must be a real directory"
            ));
        }
        allowed_dirs.push(p);
    }

    let mut cfg = MongrelConfig {
        allowed_dirs,
        immutable_page_cache: o.given.contains_key(IMMUTABLE_CACHE.name),
        ..MongrelConfig::default()
    };
    cfg.policy.require_manifest = o.given.contains_key(REQ_MANIFEST.name);
    cfg.policy.require_checksum = o.given.contains_key(REQ_CHECKSUM.name);
    cfg.policy.require_system_prompt_sha256 = o.given.contains_key(REQ_SYS_SHA.name);

    if let Some(v) = last(o, EXP_SYS_SHA.name) {
        cfg.policy.expected_system_prompt_sha256 = Some(check_hex(v, EXP_SYS_SHA.name)?);
    }
    if let Some(v) = last(o, EXP_MODEL_FP.name) {
        cfg.policy.expected_model_fingerprint = Some(check_hex(v, EXP_MODEL_FP.name)?);
    }
    if let Some(v) = last(o, EXP_TOK_FP.name) {
        cfg.policy.expected_tokenizer_fingerprint = Some(check_hex(v, EXP_TOK_FP.name)?);
    }
    if let Some(v) = last(o, EXP_ADAPTER_FP.name) {
        cfg.policy.expected_adapter_fingerprint = Some(check_hex(v, EXP_ADAPTER_FP.name)?);
    }
    if o.given.contains_key(REQ_FOLDED.name) && o.given.contains_key(REQ_UNFOLDED.name) {
        return Err(
            "cannot set both --mongrel-kv-require-folded-rv and --mongrel-kv-require-unfolded-rv"
                .into(),
        );
    }
    if o.given.contains_key(REQ_FOLDED.name) {
        cfg.policy.expected_is_oscar_rv_folded = Some(true);
    } else if o.given.contains_key(REQ_UNFOLDED.name) {
        cfg.policy.expected_is_oscar_rv_folded = Some(false);
    }
    if let Some(v) = last(o, EXP_BASE_FP.name) {
        let (vo, folded) = parse_base_fp(v)?;
        cfg.policy.expected_base_fingerprint = vo;
        if let Some(f) = folded {
            if cfg
                .policy
                .expected_is_oscar_rv_folded
                .is_some_and(|e| e != f)
            {
                return Err("base fingerprint fold state disagrees with CLI fold flag".into());
            }
            cfg.policy.expected_is_oscar_rv_folded = Some(f);
        }
    }
    let local_fp = model_fp_path(&o.model);
    if std::fs::symlink_metadata(&local_fp).is_ok() {
        let fp = read_base_fingerprint_file(&local_fp)
            .map_err(|e| format!("{}: {e}", local_fp.display()))?;
        if let Some(vo) = fp.vo_basis_sha256 {
            if cfg
                .policy
                .expected_base_fingerprint
                .as_deref()
                .is_some_and(|e| !e.eq_ignore_ascii_case(&vo))
            {
                return Err(
                    "CLI base fingerprint disagrees with model mindfall_base_fingerprint.json"
                        .into(),
                );
            }
            cfg.policy.expected_base_fingerprint = Some(vo);
        }
        if let Some(f) = fp.is_oscar_rv_folded {
            if cfg
                .policy
                .expected_is_oscar_rv_folded
                .is_some_and(|e| e != f)
            {
                return Err(
                    "CLI fold flag disagrees with model mindfall_base_fingerprint.json".into(),
                );
            }
            cfg.policy.expected_is_oscar_rv_folded = Some(f);
        }
    }
    cfg.policy.manifest_hmac_key = read_hmac_key(o)?;
    if let Some(v) = last(o, SWA_POLICY.name) {
        cfg.swa_policy = SwaPolicy::parse(v).map_err(|e| e.to_string())?;
    }
    if let Some(v) = last(o, ROPE_BASE.name) {
        let base: f64 = v
            .parse()
            .map_err(|_| format!("invalid --mongrel-kv-default-rope-base '{v}'"))?;
        if !base.is_finite() || base <= 1.0 {
            return Err("--mongrel-kv-default-rope-base must be finite and > 1.0".into());
        }
        cfg.rope_base = Some(base);
    }
    if let Some(v) = last(o, ROPE_DIM.name) {
        let dim: u32 = v
            .parse()
            .map_err(|_| format!("invalid --mongrel-kv-default-rope-dim '{v}'"))?;
        if dim == 0 || !dim.is_multiple_of(2) {
            return Err("--mongrel-kv-default-rope-dim must be positive even integer".into());
        }
        cfg.rope_dim = Some(dim);
    }
    if let Some(v) = last(o, ROPE_STYLE.name) {
        cfg.rope_style = Some(parse_rope(v).map_err(|e| e.to_string())?);
    }
    Ok(Some(cfg))
}
