//! Bounded true-LRU verification caches for MongrelKV pages (TOCTOU-safe digest cache +
//! opt-in immutable path cache, default disabled).

use crate::mongrel::{
    MongrelConfig, MongrelError, MongrelPage, MongrelPayload, MongrelRequest, SwaPolicy,
};
use mongrelkv::{
    MemoryPageManifest, PageFormat, PageSecurityPolicy, constant_time_eq,
    try_compute_prefix_cache_isolation_salt,
};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default maximum entries in the TOCTOU-safe verification digest LRU cache.
pub const DEFAULT_DIGEST_CACHE_MAX_ENTRIES: usize = 64;
/// Default maximum host bytes in the TOCTOU-safe verification digest LRU cache (`512 MiB`).
pub const DEFAULT_DIGEST_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Default maximum entries in the opt-in immutable path LRU cache.
pub const DEFAULT_IMMUTABLE_PATH_CACHE_MAX_ENTRIES: usize = 32;
/// Default maximum host bytes in the opt-in immutable path LRU cache (`512 MiB`).
pub const DEFAULT_IMMUTABLE_PATH_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;

/// Telemetry for MongrelKV verification caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MongrelCacheStats {
    pub digest_hits: u64,
    pub digest_misses: u64,
    pub immutable_path_hits: u64,
    pub immutable_path_misses: u64,
    pub digest_entries: usize,
    pub digest_bytes: usize,
    pub immutable_path_entries: usize,
    pub immutable_path_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DigestCacheKey {
    pub(crate) page_sha256: String,
    pub(crate) manifest_sha256: Option<String>,
    pub(crate) raw_sha256: Option<String>,
    pub(crate) policy_digest: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ImmutablePathKey {
    pub(crate) page_path: PathBuf,
    pub(crate) allowed_dirs_digest: [u8; 32],
    pub(crate) policy_digest: [u8; 32],
}

#[derive(Clone)]
pub(crate) struct CachedVerifiedPage {
    pub(crate) format: PageFormat,
    pub(crate) page_sha256: String,
    pub(crate) page_crc32: u32,
    pub(crate) n_tokens: u32,
    pub(crate) manifest: Option<MemoryPageManifest>,
    pub(crate) payload: Arc<MongrelPayload>,
    pub(crate) approx_bytes: usize,
}

struct BoundedLru<K, V> {
    max_entries: usize,
    max_bytes: usize,
    current_bytes: usize,
    order: VecDeque<K>,
    entries: HashMap<K, (V, usize)>,
}

impl<K: Clone + Eq + std::hash::Hash, V: Clone> BoundedLru<K, V> {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            current_bytes: 0,
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    fn get(&mut self, key: &K) -> Option<V> {
        let val = self.entries.get(key).map(|(v, _)| v.clone())?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key.clone());
        }
        Some(val)
    }

    fn insert(&mut self, key: K, val: V, bytes: usize) {
        if bytes > self.max_bytes {
            return;
        }
        if let Some((_, old_bytes)) = self.entries.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(old_bytes);
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
        }
        while self.entries.len() >= self.max_entries
            || self.current_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, evicted_bytes)) = self.entries.remove(&oldest) {
                self.current_bytes = self.current_bytes.saturating_sub(evicted_bytes);
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, (val, bytes));
        self.current_bytes = self.current_bytes.saturating_add(bytes);
    }

    fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
        self.current_bytes = 0;
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn bytes(&self) -> usize {
        self.current_bytes
    }
}

/// Opaque shared verification cache handle carried on [`MongrelConfig`].
#[derive(Clone, Default)]
pub struct MongrelCacheHandle(pub(crate) Arc<MongrelVerificationCaches>);

impl std::fmt::Debug for MongrelCacheHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MongrelCacheHandle")
            .field("stats", &self.0.stats())
            .finish()
    }
}

/// Shared bounded verification caches attached to [`MongrelConfig`].
pub(crate) struct MongrelVerificationCaches {
    digest: Mutex<BoundedLru<DigestCacheKey, CachedVerifiedPage>>,
    immutable_path: Mutex<BoundedLru<ImmutablePathKey, CachedVerifiedPage>>,
    digest_hits: AtomicU64,
    digest_misses: AtomicU64,
    immutable_path_hits: AtomicU64,
    immutable_path_misses: AtomicU64,
}

impl Default for MongrelVerificationCaches {
    fn default() -> Self {
        Self::new()
    }
}

impl MongrelVerificationCaches {
    pub(crate) fn new() -> Self {
        Self {
            digest: Mutex::new(BoundedLru::new(
                DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
                DEFAULT_DIGEST_CACHE_MAX_BYTES,
            )),
            immutable_path: Mutex::new(BoundedLru::new(
                DEFAULT_IMMUTABLE_PATH_CACHE_MAX_ENTRIES,
                DEFAULT_IMMUTABLE_PATH_CACHE_MAX_BYTES,
            )),
            digest_hits: AtomicU64::new(0),
            digest_misses: AtomicU64::new(0),
            immutable_path_hits: AtomicU64::new(0),
            immutable_path_misses: AtomicU64::new(0),
        }
    }

    pub(crate) fn get_digest(&self, key: &DigestCacheKey) -> Option<CachedVerifiedPage> {
        let hit = self
            .digest
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key);
        if hit.is_some() {
            self.digest_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.digest_misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    pub(crate) fn put_digest(&self, key: DigestCacheKey, entry: CachedVerifiedPage) {
        let bytes = entry.approx_bytes;
        self.digest
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, entry, bytes);
    }

    pub(crate) fn get_immutable_path(&self, key: &ImmutablePathKey) -> Option<CachedVerifiedPage> {
        let hit = self
            .immutable_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key);
        if hit.is_some() {
            self.immutable_path_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.immutable_path_misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    pub(crate) fn put_immutable_path(&self, key: ImmutablePathKey, entry: CachedVerifiedPage) {
        let bytes = entry.approx_bytes;
        self.immutable_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, entry, bytes);
    }

    pub(crate) fn invalidate_immutable_path(&self) {
        self.immutable_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub(crate) fn invalidate_digest(&self) {
        self.digest
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub(crate) fn stats(&self) -> MongrelCacheStats {
        let (digest_entries, digest_bytes) = {
            let g = self.digest.lock().unwrap_or_else(|e| e.into_inner());
            (g.len(), g.bytes())
        };
        let (immutable_path_entries, immutable_path_bytes) = {
            let g = self
                .immutable_path
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            (g.len(), g.bytes())
        };
        MongrelCacheStats {
            digest_hits: self.digest_hits.load(Ordering::Relaxed),
            digest_misses: self.digest_misses.load(Ordering::Relaxed),
            immutable_path_hits: self.immutable_path_hits.load(Ordering::Relaxed),
            immutable_path_misses: self.immutable_path_misses.load(Ordering::Relaxed),
            digest_entries,
            digest_bytes,
            immutable_path_entries,
            immutable_path_bytes,
        }
    }
}

/// Cryptographic digest binding all static server policy knobs that affect verification.
pub(crate) fn compute_policy_static_digest(
    policy: &PageSecurityPolicy,
    swa_policy: SwaPolicy,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"tessera-mongrelkv-policy-v1");
    h.update([
        u8::from(policy.require_manifest),
        u8::from(policy.require_checksum),
        u8::from(policy.require_system_prompt_sha256),
        u8::from(policy.require_base_fingerprint),
        u8::from(policy.require_complete_hybrid_contract),
        match swa_policy {
            SwaPolicy::CompactSkip => 0u8,
            SwaPolicy::Reject => 1u8,
        },
        match policy.expected_is_oscar_rv_folded {
            None => 0u8,
            Some(false) => 1u8,
            Some(true) => 2u8,
        },
    ]);
    let feed_opt = |h: &mut Sha256, tag: &[u8], val: Option<&str>| {
        h.update(tag);
        match val {
            Some(s) => {
                h.update([1u8]);
                h.update((s.len() as u64).to_le_bytes());
                h.update(s.as_bytes());
            }
            None => h.update([0u8]),
        }
    };
    feed_opt(
        &mut h,
        b"sys",
        policy.expected_system_prompt_sha256.as_deref(),
    );
    feed_opt(&mut h, b"bfp", policy.expected_base_fingerprint.as_deref());
    feed_opt(&mut h, b"mod", policy.expected_model_fingerprint.as_deref());
    feed_opt(
        &mut h,
        b"tok",
        policy.expected_tokenizer_fingerprint.as_deref(),
    );
    feed_opt(
        &mut h,
        b"adp",
        policy.expected_adapter_fingerprint.as_deref(),
    );
    feed_opt(
        &mut h,
        b"pfx",
        policy.expected_prefix_token_sha256.as_deref(),
    );
    h.update(b"pscope");
    match policy.expected_principal_scope {
        Some((a, b)) => {
            h.update([1u8]);
            h.update(a.to_le_bytes());
            h.update(b.to_le_bytes());
        }
        None => h.update([0u8]),
    }
    h.update(b"pgen");
    match policy.min_policy_generation {
        Some(v) => {
            h.update([1u8]);
            h.update(v.to_le_bytes());
        }
        None => h.update([0u8]),
    }
    h.update(b"tgen");
    match policy.min_transaction_generation {
        Some(v) => {
            h.update([1u8]);
            h.update(v.to_le_bytes());
        }
        None => h.update([0u8]),
    }
    h.update(b"hmac");
    match policy.manifest_hmac_key.as_deref() {
        Some(k) => {
            h.update([1u8]);
            // Hash the key itself so changing the key invalidates cached entries without
            // storing raw key material in cache keys.
            let key_hash = Sha256::digest(k);
            h.update(key_hash);
        }
        None => h.update([0u8]),
    }
    h.finalize().into()
}

pub(crate) fn compute_allowed_dirs_digest(dirs: &[PathBuf]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"tessera-mongrelkv-dirs-v1");
    h.update((dirs.len() as u64).to_le_bytes());
    for d in dirs {
        let s = d.as_os_str().as_encoded_bytes();
        h.update((s.len() as u64).to_le_bytes());
        h.update(s);
    }
    h.finalize().into()
}

pub(crate) fn estimate_payload_bytes(payload: &MongrelPayload) -> usize {
    match payload {
        MongrelPayload::Mkkv(m) => m
            .layers
            .iter()
            .map(|l| {
                l.k_data.len() + l.v_data.len() + l.k_scales_f16.len() + l.v_scales_f16.len() + 64
            })
            .sum::<usize>()
            .max(256),
        MongrelPayload::Mhsp(p) => p
            .layers
            .iter()
            .map(|l| {
                let kv =
                    l.k_bytes.as_ref().map_or(0, Vec::len) + l.v_bytes.as_ref().map_or(0, Vec::len);
                let gdn = l.gdn.as_ref().map_or(0, |g| {
                    g.state.as_ref().map_or(0, |v| v.len() * 4)
                        + g.conv_state.as_ref().map_or(0, |v| v.len() * 4)
                });
                kv + gdn + 128
            })
            .sum::<usize>()
            .max(256),
        MongrelPayload::Chsp(p) => {
            let mamba: usize = p
                .mamba_layers
                .iter()
                .map(|m| (m.conv_state.len() + m.ssm_state.len()) * 4 + 64)
                .sum();
            let attn: usize = p
                .attn_layers
                .iter()
                .map(|a| a.k_bytes.len() + a.v_bytes.len() + 64)
                .sum();
            (mamba + attn).max(256)
        }
    }
}

fn eq_hex(a: &str, b: &str) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    constant_time_eq(a.as_bytes(), b.as_bytes())
}

fn check_manifest_validity_now(
    manifest: &MemoryPageManifest,
    now_ns_override: Option<i64>,
) -> Result<(), MongrelError> {
    if manifest.valid_from_ts == 0
        && (manifest.valid_to_ts == 0 || manifest.valid_to_ts == i64::MAX)
    {
        return Ok(());
    }
    let now_ts = match now_ns_override {
        Some(ts) => ts,
        None => {
            let dur = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|e| MongrelError::Security(format!("system clock error: {e}")))?;
            // Match `mongrelkv::verify_page_security` unit convention (seconds vs nanos).
            if manifest.valid_from_ts > 10_000_000_000
                || (manifest.valid_to_ts > 10_000_000_000 && manifest.valid_to_ts != i64::MAX)
            {
                i64::try_from(dur.as_nanos()).unwrap_or(i64::MAX)
            } else {
                i64::try_from(dur.as_secs()).unwrap_or(i64::MAX)
            }
        }
    };
    if now_ts < manifest.valid_from_ts {
        return Err(MongrelError::Security(format!(
            "cached manifest not yet valid: now={now_ts} < valid_from_ts={}",
            manifest.valid_from_ts
        )));
    }
    if manifest.valid_to_ts != 0 && now_ts > manifest.valid_to_ts {
        return Err(MongrelError::Security(format!(
            "cached manifest expired: now={now_ts} > valid_to_ts={}",
            manifest.valid_to_ts
        )));
    }
    Ok(())
}

/// Re-enforces ALL per-request & wall-clock security constraints on a cached verified entry
/// and builds a fresh [`MongrelPage`] sharing `Arc<MongrelPayload>` with zero buffer copy.
pub(crate) fn materialize_cached_page(
    cached: &CachedVerifiedPage,
    req: &MongrelRequest,
    cfg: &MongrelConfig,
    policy: &PageSecurityPolicy,
) -> Result<MongrelPage, MongrelError> {
    if let Some(exp_crc) = policy.expected_crc32
        && cached.page_crc32 != exp_crc
    {
        return Err(mongrelkv::Error::Security(format!(
            "page CRC32 mismatch: actual 0x{:08x} != expected 0x{exp_crc:08x}",
            cached.page_crc32
        ))
        .into());
    }
    if let Some(ref exp_sha) = policy.expected_sha256
        && !eq_hex(&cached.page_sha256, exp_sha)
    {
        return Err(mongrelkv::Error::Security("page SHA-256 digest mismatch".into()).into());
    }
    if policy.require_manifest && cached.manifest.is_none() {
        return Err(MongrelError::Security(
            "manifest required by request/server policy".into(),
        ));
    }
    if let Some(ref m) = cached.manifest {
        check_manifest_validity_now(m, policy.current_unix_ts)?;
    }
    if req.base_fp.is_some()
        && cached
            .manifest
            .as_ref()
            .and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_ref())
            .is_none()
    {
        return Err(MongrelError::Security(
            "base_fingerprint pin requires manifest with vo_basis_sha256".into(),
        ));
    }
    if let (Some(req_bfp), Some(man_bfp)) = (
        req.base_fp.as_deref(),
        cached
            .manifest
            .as_ref()
            .and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_deref()),
    ) && !eq_hex(req_bfp, man_bfp)
    {
        return Err(MongrelError::Security(
            "request base_fingerprint disagrees with manifest vo_basis_sha256".into(),
        ));
    }
    if req.pin_system
        && cached
            .manifest
            .as_ref()
            .and_then(|m| m.system_prompt_sha256.as_ref())
            .is_none()
    {
        return Err(MongrelError::Security(
            "system_prompt_sha256 pin requires manifest with system_prompt_sha256".into(),
        ));
    }
    if let Some(man_sys) = cached
        .manifest
        .as_ref()
        .and_then(|m| m.system_prompt_sha256.as_deref())
    {
        let Some(req_sys) = req.system_sha256.as_deref() else {
            return Err(MongrelError::Security(
                "page manifest requires system_prompt_sha256 binding".into(),
            ));
        };
        if !eq_hex(req_sys, man_sys) {
            return Err(MongrelError::Security(
                "request system_prompt_sha256 disagrees with manifest".into(),
            ));
        }
    }
    let man_origin = cached
        .manifest
        .as_ref()
        .and_then(|m| m.captured_token_origin);
    if let (Some(r), Some(m)) = (req.captured_origin, man_origin)
        && r != m
    {
        return Err(MongrelError::Security(format!(
            "request captured_token_origin ({r}) disagrees with manifest ({m})"
        )));
    }
    let captured_origin = req.captured_origin.or(man_origin).unwrap_or(0);
    if matches!(cached.format, PageFormat::Mhsp | PageFormat::Chsp)
        && (req.pos_offset != 0 || captured_origin != 0)
    {
        return Err(MongrelError::Validation(format!(
            "{:?} requires pos_offset == 0 and captured_token_origin == 0",
            cached.format
        )));
    }
    let eff_sys = req
        .system_sha256
        .as_deref()
        .or_else(|| {
            cached
                .manifest
                .as_ref()
                .and_then(|m| m.system_prompt_sha256.as_deref())
        })
        .or(policy.expected_system_prompt_sha256.as_deref());
    let eff_bfp = req
        .base_fp
        .as_deref()
        .or_else(|| {
            cached
                .manifest
                .as_ref()
                .and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_deref())
        })
        .or(policy.expected_base_fingerprint.as_deref());
    let tenant = req.tenant_id.as_deref().unwrap_or("");
    let eff_pos_offset = if matches!(cached.format, PageFormat::Mkkv) {
        req.pos_offset
    } else {
        0
    };
    let eff_captured_origin = if matches!(cached.format, PageFormat::Mkkv) {
        captured_origin
    } else {
        0
    };
    let isolation_salt = try_compute_prefix_cache_isolation_salt(
        tenant,
        &[cached.page_sha256.as_str()],
        eff_sys,
        eff_bfp,
        eff_pos_offset,
    )?;

    Ok(MongrelPage {
        format: cached.format,
        page_sha256: cached.page_sha256.clone(),
        isolation_salt,
        pos_offset: eff_pos_offset,
        captured_origin: eff_captured_origin,
        n_tokens: cached.n_tokens,
        rope_base: req.rope_base.or(cfg.rope_base),
        rope_dim: req.rope_dim.or(cfg.rope_dim),
        rope_style: req.rope_style.or(cfg.rope_style),
        swa_policy: cfg.swa_policy,
        manifest: cached.manifest.clone(),
        payload: Arc::clone(&cached.payload),
    })
}
