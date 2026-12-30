//! MongrelKV v1/v2 binary page loading and security verification.

use mongrelkv::{
    CascadeStatePage, MAX_HYBRID_PAGE_BYTES, MAX_MKKV_BLOB_BYTES, MemoryPageManifest, MkkvPage,
    PageFormat, PageSecurityPolicy, Qwen4StatePage, RopeStyle, constant_time_eq, crc32_ieee,
    decode_mkkv, escape_standard_cache_salt, parse_manifest_json, read_confined_page_bundle,
    sha256_hex, try_compute_prefix_cache_isolation_salt, verify_page_security,
};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Policy for unpopulated sliding-window layers during sparse MKKV hydration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SwaPolicy {
    /// Keep unpopulated SWA layers empty and advance positions.
    #[default]
    CompactSkip,
    /// Fail closed when any SWA layer is omitted.
    Reject,
}

impl SwaPolicy {
    /// Parses `compact_skip` or `reject`.
    pub fn parse(raw: &str) -> Result<Self, MongrelError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "compact_skip" | "compact-skip" | "skip" => Ok(Self::CompactSkip),
            "reject" | "strict" => Ok(Self::Reject),
            other => Err(MongrelError::Validation(format!(
                "unknown mongrel_kv SWA policy '{other}'"
            ))),
        }
    }
}

/// Parses a rotary pairing style name.
pub fn parse_rope(raw: &str) -> Result<RopeStyle, MongrelError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "gemma4" | "gemma4_proportional" | "proportional" => Ok(RopeStyle::Gemma4Proportional),
        "neox" | "halves" => Ok(RopeStyle::NeoX),
        "norm" | "adjacent" | "interleaved" => Ok(RopeStyle::Norm),
        other => Err(MongrelError::Validation(format!(
            "unknown mongrel_kv rope_style '{other}'"
        ))),
    }
}

/// Decodes a non-empty even-length hexadecimal string.
pub fn decode_hex(hex: &str, label: &str) -> Result<Vec<u8>, MongrelError> {
    let s = hex.trim();
    if s.is_empty() || !s.len().is_multiple_of(2) {
        return Err(MongrelError::Security(format!(
            "{label} must be non-empty even-length hex"
        )));
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for pair in s.as_bytes().as_chunks::<2>().0 {
        let hi = nibble(pair[0])
            .ok_or_else(|| MongrelError::Security(format!("{label} has non-hex char")))?;
        let lo = nibble(pair[1])
            .ok_or_else(|| MongrelError::Security(format!("{label} has non-hex char")))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

const fn nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Escapes standard caller salts beginning with `mongrelkv:`.
pub fn escape_salt(salt: &str) -> String {
    escape_standard_cache_salt(salt)
}

/// Reads a hex secret file with owner-only `0600` checks.
pub fn read_key_file(path: &Path, label: &str) -> Result<Vec<u8>, MongrelError> {
    #[cfg(unix)]
    {
        use std::io::Read;
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
        let file = opts
            .open(path)
            .map_err(|e| MongrelError::Security(format!("{label}: {e}")))?;
        let meta = file
            .metadata()
            .map_err(|e| MongrelError::Security(format!("{label}: {e}")))?;
        if !meta.file_type().is_file() {
            return Err(MongrelError::Security(format!(
                "{label} must be a regular file"
            )));
        }
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid {
            return Err(MongrelError::Security(format!(
                "{label} must be owned by current user"
            )));
        }
        if (meta.mode() & 0o077) != 0 {
            return Err(MongrelError::Security(format!(
                "{label} permissions must not allow group/other access"
            )));
        }
        if meta.len() > 4096 {
            return Err(MongrelError::Security(format!(
                "{label} exceeds 4096-byte limit"
            )));
        }
        let mut text = String::new();
        file.take(4097)
            .read_to_string(&mut text)
            .map_err(|e| MongrelError::Security(format!("{label}: {e}")))?;
        if text.len() > 4096 {
            return Err(MongrelError::Security(format!(
                "{label} exceeds 4096-byte limit"
            )));
        }
        decode_hex(text.trim(), label)
    }
    #[cfg(not(unix))]
    {
        let text = std::fs::read_to_string(path)
            .map_err(|e| MongrelError::Security(format!("{label}: {e}")))?;
        decode_hex(text.trim(), label)
    }
}

/// Fail-closed error taxonomy for MongrelKV operations.
#[derive(Debug, Error)]
pub enum MongrelError {
    #[error("mongrel_kv disabled: no --enable-mongrel-kv-dir configured")]
    Disabled,
    #[error("mongrel_kv codec error: {0}")]
    Codec(#[from] mongrelkv::Error),
    #[error("mongrel_kv security error: {0}")]
    Security(String),
    #[error("mongrel_kv validation error: {0}")]
    Validation(String),
    #[error("mongrel_kv geometry mismatch: {0}")]
    Geometry(String),
    #[error("mongrel_kv unsupported architecture: {0}")]
    Unsupported(String),
    #[error("mongrel_kv runtime error: {0}")]
    Runtime(String),
}

/// Server-wide MongrelKV policy configuration (disabled by default).
#[derive(Clone, Debug)]
pub struct MongrelConfig {
    pub allowed_dirs: Vec<PathBuf>,
    pub policy: PageSecurityPolicy,
    pub swa_policy: SwaPolicy,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<u32>,
    pub rope_style: Option<RopeStyle>,
}

impl Default for MongrelConfig {
    fn default() -> Self {
        Self {
            allowed_dirs: Vec::new(),
            policy: PageSecurityPolicy::default(),
            swa_policy: SwaPolicy::CompactSkip,
            rope_base: None,
            rope_dim: None,
            rope_style: None,
        }
    }
}

impl MongrelConfig {
    /// True when at least one allowed directory is configured.
    pub fn enabled(&self) -> bool {
        !self.allowed_dirs.is_empty()
    }
}

/// Untrusted per-request MongrelKV hydration parameters.
#[derive(Clone, Debug, Default)]
pub struct MongrelRequest {
    pub page_path: PathBuf,
    pub pos_offset: u32,
    pub captured_origin: Option<u32>,
    pub expected_crc32: Option<u32>,
    pub expected_sha256: Option<String>,
    pub system_sha256: Option<String>,
    pub pin_system: bool,
    pub base_fp: Option<String>,
    pub tenant_id: Option<String>,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<u32>,
    pub rope_style: Option<RopeStyle>,
}

/// Decoded payload carried inside a verified page.
#[derive(Clone, Debug)]
pub enum MongrelPayload {
    Mkkv(MkkvPage),
    Mhsp(Qwen4StatePage),
    Chsp(CascadeStatePage),
}

/// Verified, immutable MongrelKV page ready for atomic hydration.
#[derive(Clone, Debug)]
pub struct MongrelPage {
    pub format: PageFormat,
    pub page_sha256: String,
    pub isolation_salt: String,
    pub pos_offset: u32,
    pub captured_origin: u32,
    pub n_tokens: u32,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<u32>,
    pub rope_style: Option<RopeStyle>,
    pub swa_policy: SwaPolicy,
    pub manifest: Option<MemoryPageManifest>,
    pub payload: MongrelPayload,
}

impl PartialEq for MongrelPage {
    fn eq(&self, other: &Self) -> bool {
        self.format == other.format
            && self.page_sha256 == other.page_sha256
            && self.isolation_salt == other.isolation_salt
            && self.pos_offset == other.pos_offset
            && self.captured_origin == other.captured_origin
            && self.n_tokens == other.n_tokens
            && self.swa_policy == other.swa_policy
    }
}

/// Summary of tensors hydrated into one engine slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MongrelReport {
    pub format: PageFormat,
    pub n_tokens: u32,
    pub pos_offset: u32,
    pub attn_layers: Vec<u32>,
    pub skipped_swa: Vec<u32>,
    pub delta_layers: Vec<u32>,
    pub ssm_layers: Vec<u32>,
}

fn eq_hex(a: &str, b: &str) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    constant_time_eq(a.as_bytes(), b.as_bytes())
}

fn merge_policy(
    base: &PageSecurityPolicy,
    req: &MongrelRequest,
) -> Result<PageSecurityPolicy, MongrelError> {
    let mut p = base.clone();
    if let Some(crc) = req.expected_crc32 {
        if p.expected_crc32.is_some_and(|cfg| cfg != crc) {
            return Err(MongrelError::Security(
                "request expected_crc32 conflicts with server policy".into(),
            ));
        }
        p.expected_crc32 = Some(crc);
    }
    if let Some(ref sha) = req.expected_sha256 {
        if p.expected_sha256
            .as_ref()
            .is_some_and(|cfg| !eq_hex(cfg, sha))
        {
            return Err(MongrelError::Security(
                "request expected_sha256 conflicts with server policy".into(),
            ));
        }
        p.expected_sha256 = Some(sha.clone());
    }
    if req.base_fp.is_some() {
        p.require_manifest = true;
        p.require_base_fingerprint = true;
    }
    if req.pin_system {
        p.require_manifest = true;
        p.require_system_prompt_sha256 = true;
    }
    Ok(p)
}

/// Loads and verifies a confined MongrelKV page from disk.
pub fn load_page(req: &MongrelRequest, cfg: &MongrelConfig) -> Result<MongrelPage, MongrelError> {
    if !cfg.enabled() {
        return Err(MongrelError::Disabled);
    }
    if req.page_path.as_os_str().is_empty() {
        return Err(MongrelError::Validation(
            "page_path must not be empty".into(),
        ));
    }
    let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let bundle = read_confined_page_bundle(&req.page_path, &cfg.allowed_dirs, max_blob)?;
    let manifest = bundle
        .manifest_json
        .as_deref()
        .map(parse_manifest_json)
        .transpose()?;
    let policy = merge_policy(&cfg.policy, req)?;
    verify_bytes(
        &bundle.page_bytes,
        manifest,
        bundle.raw_bytes.as_deref(),
        req,
        cfg,
        &policy,
    )
}

/// Verifies an in-memory MongrelKV page against `policy`.
pub fn verify_bytes(
    blob: &[u8],
    manifest: Option<MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    req: &MongrelRequest,
    cfg: &MongrelConfig,
    policy: &PageSecurityPolicy,
) -> Result<MongrelPage, MongrelError> {
    let format = PageFormat::detect(blob)?;
    if let Some(exp_crc) = policy.expected_crc32 {
        let actual_crc = crc32_ieee(blob);
        if actual_crc != exp_crc {
            return Err(mongrelkv::Error::Security(format!(
                "page CRC32 mismatch: actual 0x{actual_crc:08x} != expected 0x{exp_crc:08x}"
            ))
            .into());
        }
    }
    if req.base_fp.is_some()
        && manifest
            .as_ref()
            .and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_ref())
            .is_none()
    {
        return Err(MongrelError::Security(
            "base_fingerprint pin requires manifest with vo_basis_sha256".into(),
        ));
    }
    if req.pin_system
        && manifest
            .as_ref()
            .and_then(|m| m.system_prompt_sha256.as_ref())
            .is_none()
    {
        return Err(MongrelError::Security(
            "system_prompt_sha256 pin requires manifest with system_prompt_sha256".into(),
        ));
    }
    if manifest
        .as_ref()
        .and_then(|m| m.system_prompt_sha256.as_ref())
        .is_some()
        && req.system_sha256.is_none()
    {
        return Err(MongrelError::Security(
            "page manifest requires system_prompt_sha256 binding".into(),
        ));
    }
    let man_origin = manifest.as_ref().and_then(|m| m.captured_token_origin);
    if let (Some(r), Some(m)) = (req.captured_origin, man_origin)
        && r != m
    {
        return Err(MongrelError::Security(format!(
            "request captured_token_origin ({r}) disagrees with manifest ({m})"
        )));
    }
    let captured_origin = req.captured_origin.or(man_origin).unwrap_or(0);
    let eff_sys = req
        .system_sha256
        .as_deref()
        .or_else(|| {
            manifest
                .as_ref()
                .and_then(|m| m.system_prompt_sha256.as_deref())
        })
        .or(policy.expected_system_prompt_sha256.as_deref());
    let eff_bfp = req
        .base_fp
        .as_deref()
        .or_else(|| {
            manifest
                .as_ref()
                .and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_deref())
        })
        .or(policy.expected_base_fingerprint.as_deref());
    let rope_base = req.rope_base.or(cfg.rope_base);
    let rope_dim = req.rope_dim.or(cfg.rope_dim);
    let rope_style = req.rope_style.or(cfg.rope_style);
    let tenant = req.tenant_id.as_deref().unwrap_or("");

    // Strip already-checked CRC32 and SHA-256 from the policy handed to `verify_page_security`
    // so `blob` is hashed at most once for `page_sha256` instead of 2-3x.
    let mut delegated_policy = policy.clone();
    delegated_policy.expected_crc32 = None;
    delegated_policy.expected_sha256 = None;

    const PARALLEL_HASH_THRESHOLD: usize = 256 * 1024;
    let hash_and_decode = |decode: fn(&[u8]) -> Result<MongrelPayload, MongrelError>| -> Result<(String, MongrelPayload), MongrelError> {
        let (page_sha256, decoded) = if blob.len() >= PARALLEL_HASH_THRESHOLD {
            std::thread::scope(|s| {
                let hash_handle = s.spawn(|| sha256_hex(blob));
                let decoded = decode(blob);
                let sha = hash_handle
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e));
                (sha, decoded)
            })
        } else {
            let sha = sha256_hex(blob);
            let decoded = decode(blob);
            (sha, decoded)
        };
        if let Some(ref exp_sha) = policy.expected_sha256
            && !eq_hex(&page_sha256, exp_sha)
        {
            return Err(
                mongrelkv::Error::Security("page SHA-256 digest mismatch".into()).into(),
            );
        }
        Ok((page_sha256, decoded?))
    };

    match format {
        PageFormat::Mkkv => {
            let (page_sha256, payload) =
                hash_and_decode(|b| Ok(MongrelPayload::Mkkv(decode_mkkv(b)?)))?;
            let MongrelPayload::Mkkv(page) = payload else {
                unreachable!();
            };
            verify_page_security(
                blob,
                &delegated_policy,
                manifest.as_ref(),
                raw_sidecar,
                Some(&page),
                None,
                req.system_sha256.as_deref(),
                req.base_fp.as_deref(),
            )?;
            if page.n_tokens == 0 {
                return Err(MongrelError::Validation("MKKV n_tokens == 0".into()));
            }
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                tenant,
                &[page_sha256.as_str()],
                eff_sys,
                eff_bfp,
                req.pos_offset,
            )?;
            Ok(MongrelPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: req.pos_offset,
                captured_origin,
                n_tokens: page.n_tokens,
                rope_base,
                rope_dim,
                rope_style,
                swa_policy: cfg.swa_policy,
                manifest,
                payload: MongrelPayload::Mkkv(page),
            })
        }
        PageFormat::Mhsp => {
            let (page_sha256, payload) =
                hash_and_decode(|b| Ok(MongrelPayload::Mhsp(Qwen4StatePage::decode(b)?)))?;
            let MongrelPayload::Mhsp(page) = payload else {
                unreachable!();
            };
            verify_page_security(
                blob,
                &delegated_policy,
                manifest.as_ref(),
                raw_sidecar,
                None,
                Some(&page.envelope),
                req.system_sha256.as_deref(),
                req.base_fp.as_deref(),
            )?;
            check_hybrid_origin("MHSP", req.pos_offset, captured_origin)?;
            if page.envelope.n_pos == 0 {
                return Err(MongrelError::Validation("MHSP n_pos == 0".into()));
            }
            page.recurrent_quant()?;
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                tenant,
                &[page_sha256.as_str()],
                eff_sys,
                eff_bfp,
                0,
            )?;
            Ok(MongrelPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: 0,
                captured_origin: 0,
                n_tokens: page.envelope.n_pos,
                rope_base,
                rope_dim,
                rope_style,
                swa_policy: cfg.swa_policy,
                manifest,
                payload: MongrelPayload::Mhsp(page),
            })
        }
        PageFormat::Chsp => {
            let (page_sha256, payload) =
                hash_and_decode(|b| Ok(MongrelPayload::Chsp(CascadeStatePage::decode(b)?)))?;
            let MongrelPayload::Chsp(page) = payload else {
                unreachable!();
            };
            verify_page_security(
                blob,
                &delegated_policy,
                manifest.as_ref(),
                raw_sidecar,
                None,
                Some(&page.envelope),
                req.system_sha256.as_deref(),
                req.base_fp.as_deref(),
            )?;
            check_hybrid_origin("CHSP", req.pos_offset, captured_origin)?;
            if page.envelope.n_pos == 0 {
                return Err(MongrelError::Validation("CHSP n_pos == 0".into()));
            }
            page.recurrent_quant()?;
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                tenant,
                &[page_sha256.as_str()],
                eff_sys,
                eff_bfp,
                0,
            )?;
            Ok(MongrelPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: 0,
                captured_origin: 0,
                n_tokens: page.envelope.n_pos,
                rope_base,
                rope_dim,
                rope_style,
                swa_policy: cfg.swa_policy,
                manifest,
                payload: MongrelPayload::Chsp(page),
            })
        }
    }
}

fn check_hybrid_origin(kind: &str, pos_offset: u32, origin: u32) -> Result<(), MongrelError> {
    if pos_offset != 0 || origin != 0 {
        return Err(MongrelError::Validation(format!(
            "{kind} requires pos_offset == 0 and captured_token_origin == 0"
        )));
    }
    Ok(())
}
