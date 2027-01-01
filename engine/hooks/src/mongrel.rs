//! MongrelKV v1/v2 binary page loading and security verification.

use crate::mongrel_cache::{
    CachedVerifiedPage, DigestCacheKey, ImmutablePathKey, compute_allowed_dirs_digest,
    compute_policy_static_digest, estimate_payload_bytes, materialize_cached_page,
};
pub use crate::mongrel_cache::{MongrelCacheHandle, MongrelCacheStats};
use mongrelkv::{
    CascadeStatePage, KvQuantKind, MAX_HYBRID_PAGE_BYTES, MAX_MKKV_BLOB_BYTES, MemoryPageManifest,
    MkkvLayer, MkkvPage, MongrelKvScope, PageFormat, PageSecurityPolicy, Qwen4StatePage, RopeStyle,
    bf16_is_non_finite, constant_time_eq, crc32_ieee, decode_mkkv_with_options,
    escape_standard_cache_salt, f16_is_non_finite, parse_manifest_json, read_confined_page_bundle,
    sha256_hex, try_compute_prefix_cache_isolation_salt, verify_page_security,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use tessera_kv::SteerNamespace;

/// Canonical wire scope ID for architecture-agnostic global-only MKKV pages (`"generic_global"`).
pub const MKKV_SCOPE_ID_GENERIC_GLOBAL: u8 = 8;
const MKKV_GENERIC_GLOBAL_MAX_LAYERS: usize = 64;

/// Isolated `SteerNamespace` tag byte reserved exclusively for MongrelKV prefix cache entries
/// (strictly disjoint from standard `0` and steering `1`).
pub const MONGREL_NAMESPACE_TAG: u8 = 2;

/// Zero-copy layer metadata extracted during metadata-only MKKV header parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MkkvLayerMeta {
    pub layer_id: u16,
    pub head_dim: u16,
    pub is_global: bool,
    pub quant: KvQuantKind,
}

/// Zero-copy metadata parsed from a MongrelKV page header without allocating or copying
/// multi-megabyte tensor payloads (`I6` metadata-only fast path).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MongrelPageMeta {
    pub format: PageFormat,
    pub n_tokens: u32,
    pub scope_id: Option<u8>,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub is_mixed_v2: bool,
    pub quant: Option<KvQuantKind>,
    pub mkkv_layers: Vec<MkkvLayerMeta>,
    pub n_layers: u32,
    pub n_attn: u32,
    pub n_recurrent: u32,
    pub has_mtp: u8,
    pub hc: u32,
    pub enable_thinking: u8,
}

/// Validates one decoded MKKV layer's wire bytes in place without allocating a throwaway FP32
/// buffer (eliminates the `scope_id=8` double-dequantization overhead).
fn validate_mkkv_layer_in_place(layer: &MkkvLayer, quant: KvQuantKind) -> Result<(), MongrelError> {
    let validate_tensor = |data: &[u8], scales: &[u8], label: &str| -> Result<(), MongrelError> {
        match quant {
            KvQuantKind::Bf16 => {
                for c in data.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(*c);
                    if bf16_is_non_finite(bits) {
                        return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                            "{label} BF16 payload contains non-finite value (0x{bits:04x})"
                        ))));
                    }
                }
            }
            KvQuantKind::Int8Group32 => {
                for (grp, sb) in data
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(scales.as_chunks::<2>().0)
                {
                    let s_bits = u16::from_le_bytes(*sb);
                    if (s_bits & 0x8000) != 0 {
                        return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                            "{label} int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"
                        ))));
                    }
                    if f16_is_non_finite(s_bits) {
                        return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                            "{label} int8_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                        ))));
                    }
                    if grp.contains(&0x80u8) {
                        return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                            "{label} int8_g32 contains non-canonical quantized value -128"
                        ))));
                    }
                    if s_bits == 0 && grp.iter().any(|&b| b != 0) {
                        return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                            "{label} int8_g32 has zero scale with non-zero quantized element"
                        ))));
                    }
                }
            }
            KvQuantKind::Int4Group32 => {
                for sb in scales.as_chunks::<2>().0 {
                    let s_bits = u16::from_le_bytes(*sb);
                    if f16_is_non_finite(s_bits) {
                        return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                            "{label} int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                        ))));
                    }
                }
            }
        }
        Ok(())
    };
    validate_tensor(&layer.k_data, &layer.k_scales_f16, "MKKV K")?;
    validate_tensor(&layer.v_data, &layer.v_scales_f16, "MKKV V")?;
    Ok(())
}

fn resolve_mkkv_limit_env(
    var_name: &str,
    default_bytes: usize,
    hard_max: usize,
) -> Result<usize, MongrelError> {
    match std::env::var(var_name) {
        Ok(raw) => {
            if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                return Err(MongrelError::Validation(format!(
                    "{var_name} must be a positive base-10 integer byte count"
                )));
            }
            let parsed = raw.parse::<usize>().map_err(|_| {
                MongrelError::Validation(format!(
                    "{var_name} value '{raw}' exceeds supported integer range"
                ))
            })?;
            if parsed == 0 || parsed > hard_max {
                return Err(MongrelError::Validation(format!(
                    "{var_name} ({parsed}) must be in 1..={hard_max}"
                )));
            }
            Ok(parsed)
        }
        Err(std::env::VarError::NotPresent) => Ok(default_bytes),
        Err(std::env::VarError::NotUnicode(_)) => Err(MongrelError::Validation(format!(
            "{var_name} must be valid UTF-8 ASCII digits"
        ))),
    }
}

#[cfg(target_pointer_width = "64")]
const HARD_MKKV_MAX_BLOB_BYTES: usize = 4 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
const HARD_MKKV_MAX_BLOB_BYTES: usize = usize::MAX;
#[cfg(target_pointer_width = "64")]
const HARD_MKKV_MAX_DECODED_BYTES: usize = 16 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
const HARD_MKKV_MAX_DECODED_BYTES: usize = usize::MAX;

fn format_mkkv_cap_hint(var_name: &str, required: usize, hard_max: usize) -> String {
    if required > hard_max {
        format!("exceeds hard maximum {hard_max} bytes")
    } else {
        format!("set {var_name} to at least {required} to override")
    }
}

fn resolve_mkkv_byte_caps() -> Result<(usize, usize), MongrelError> {
    let default_blob = (1024usize * 1024 * 1024).max(MAX_MKKV_BLOB_BYTES);
    #[cfg(target_pointer_width = "64")]
    let default_decoded = 4usize * 1024 * 1024 * 1024;
    #[cfg(not(target_pointer_width = "64"))]
    let default_decoded = usize::MAX;
    Ok((
        resolve_mkkv_limit_env(
            "MONGRELKV_MAX_BLOB_BYTES",
            default_blob,
            HARD_MKKV_MAX_BLOB_BYTES,
        )?,
        resolve_mkkv_limit_env(
            "MONGRELKV_MAX_DECODED_BYTES",
            default_decoded,
            HARD_MKKV_MAX_DECODED_BYTES,
        )?,
    ))
}

/// Zero-copy metadata-only parse of `blob` (`MKKV` v1/v2 including `scope_id=8`, `MHSP` v1/v2,
/// or `CHSP` v1/v2). Validates header geometry, descriptor bounds, and size caps without copying
/// or dequantizing multi-MB tensor payloads.
pub fn inspect_page_metadata(blob: &[u8]) -> Result<MongrelPageMeta, MongrelError> {
    let format = PageFormat::detect(blob)?;
    match format {
        PageFormat::Mkkv => {
            let (max_blob_bytes, max_decoded_bytes) = resolve_mkkv_byte_caps()?;
            if blob.len() < mongrelkv::MKKV_HEADER_BYTES {
                return Err(MongrelError::Validation("MKKV header truncated".into()));
            }
            if blob.len() > max_blob_bytes {
                let hint = format_mkkv_cap_hint(
                    "MONGRELKV_MAX_BLOB_BYTES",
                    blob.len(),
                    HARD_MKKV_MAX_BLOB_BYTES,
                );
                return Err(MongrelError::Validation(format!(
                    "MKKV blob length {} exceeds limit {max_blob_bytes} ({hint})",
                    blob.len()
                )));
            }
            let version = u16::from_le_bytes([blob[4], blob[5]]);
            let scope_id = blob[6];
            let quant_byte = blob[7];
            let group_size = u16::from_le_bytes([blob[8], blob[9]]);
            let n_kv_heads = u16::from_le_bytes([blob[10], blob[11]]);
            let n_tokens = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]);
            let n_layers = usize::from(u16::from_le_bytes([blob[16], blob[17]]));
            let flags = u16::from_le_bytes([blob[18], blob[19]]);
            if flags != 0 {
                return Err(MongrelError::Validation(format!(
                    "unsupported non-zero MKKV flags 0x{flags:04x}"
                )));
            }
            if n_tokens == 0 || n_kv_heads == 0 {
                return Err(MongrelError::Validation(
                    "MKKV n_tokens and n_kv_heads must be >= 1".into(),
                ));
            }
            let is_generic = scope_id == MKKV_SCOPE_ID_GENERIC_GLOBAL;
            let legacy_scope = if is_generic {
                if n_layers == 0 || n_layers > MKKV_GENERIC_GLOBAL_MAX_LAYERS {
                    return Err(MongrelError::Validation(format!(
                        "MKKV generic_global n_layers ({n_layers}) must be in 1..={MKKV_GENERIC_GLOBAL_MAX_LAYERS}"
                    )));
                }
                None
            } else {
                let s = MongrelKvScope::from_wire_id(scope_id)?;
                if n_layers != s.layer_ids().len() {
                    return Err(MongrelError::Validation(format!(
                        "MKKV layer count ({n_layers}) does not match scope {} ({})",
                        s.as_str(),
                        s.layer_ids().len()
                    )));
                }
                Some(s)
            };
            let is_mixed_v2 = match version {
                1 => false,
                2 => {
                    if quant_byte != mongrelkv::MKKV_QUANT_MIXED_V2 || group_size != 0 {
                        return Err(MongrelError::Validation(
                            "MKKV v2 header quant_id/group_size invalid".into(),
                        ));
                    }
                    true
                }
                other => {
                    return Err(MongrelError::Validation(format!(
                        "unsupported MKKV version {other}"
                    )));
                }
            };
            let page_quant = if is_mixed_v2 {
                KvQuantKind::Bf16
            } else {
                let q = KvQuantKind::from_v1_u8(quant_byte).ok_or_else(|| {
                    MongrelError::Validation(format!("unknown MKKV v1 quant_id {quant_byte}"))
                })?;
                if group_size != q.group_size() {
                    return Err(MongrelError::Validation(
                        "MKKV v1 group_size mismatch".into(),
                    ));
                }
                q
            };

            let mut pos = mongrelkv::MKKV_HEADER_BYTES;
            let mut prev_lid: Option<u16> = None;
            let mut expanded_fp32_bytes = 0usize;
            let mut layers = Vec::with_capacity(n_layers);
            for idx in 0..n_layers {
                let (layer_id, head_dim, is_global, lq, k_len, v_len, ks_len, vs_len) =
                    if !is_mixed_v2 {
                        let end = pos
                            .checked_add(mongrelkv::MKKV_V1_LAYER_DESC_BYTES)
                            .ok_or_else(|| {
                                MongrelError::Validation("MKKV offset overflow".into())
                            })?;
                        let d = blob.get(pos..end).ok_or_else(|| {
                            MongrelError::Validation("MKKV truncated v1 descriptor".into())
                        })?;
                        pos = end;
                        let lid = u16::from_le_bytes([d[0], d[1]]);
                        let hd = u16::from_le_bytes([d[2], d[3]]);
                        if d[5] != 0 || (d[4] != 0 && d[4] != 1) {
                            return Err(MongrelError::Validation(format!(
                                "MKKV v1 layer {lid} invalid is_global/reserved flags"
                            )));
                        }
                        if is_generic && d[4] != 1 {
                            return Err(MongrelError::Validation(format!(
                                "MKKV v1 generic_global layer {lid} requires is_global=1"
                            )));
                        }
                        (
                            lid,
                            hd,
                            d[4] == 1,
                            page_quant,
                            u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize,
                            u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize,
                            u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize,
                            u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize,
                        )
                    } else {
                        let end = pos
                            .checked_add(mongrelkv::MKKV_V2_LAYER_DESC_BYTES)
                            .ok_or_else(|| {
                                MongrelError::Validation("MKKV offset overflow".into())
                            })?;
                        let d = blob.get(pos..end).ok_or_else(|| {
                            MongrelError::Validation("MKKV truncated v2 descriptor".into())
                        })?;
                        pos = end;
                        let lid = u16::from_le_bytes([d[0], d[1]]);
                        let hd = u16::from_le_bytes([d[2], d[3]]);
                        let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                            MongrelError::Validation(format!(
                                "MKKV v2 invalid layer_quant_id {}",
                                d[4]
                            ))
                        })?;
                        if usize::from(d[5]) != usize::from(lq.group_size())
                            || d[6] != 0
                            || d[7] != 0
                        {
                            return Err(MongrelError::Validation(format!(
                                "MKKV v2 layer {lid} invalid group_size or reserved bytes"
                            )));
                        }
                        let is_glob = if is_generic {
                            true
                        } else {
                            MongrelKvScope::is_global_layer(lid)
                        };
                        (
                            lid,
                            hd,
                            is_glob,
                            lq,
                            u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize,
                            u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize,
                            u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize,
                            u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize,
                        )
                    };
                if head_dim == 0 {
                    return Err(MongrelError::Validation(format!(
                        "MKKV layer {layer_id} head_dim must be >= 1"
                    )));
                }
                if is_generic {
                    if let Some(prev) = prev_lid
                        && layer_id <= prev
                    {
                        return Err(MongrelError::Validation(format!(
                            "MKKV generic_global layer[{idx}] id ({layer_id}) must be strictly ascending after {prev}"
                        )));
                    }
                    prev_lid = Some(layer_id);
                } else if let Some(s) = legacy_scope {
                    let exp_lid = s.layer_ids()[idx];
                    if layer_id != exp_lid {
                        return Err(MongrelError::Validation(format!(
                            "MKKV layer[{idx}] id ({layer_id}) != expected {exp_lid}"
                        )));
                    }
                    if is_global != MongrelKvScope::is_global_layer(exp_lid) {
                        return Err(MongrelError::Validation(format!(
                            "MKKV layer {layer_id} is_global mismatch"
                        )));
                    }
                }
                let (exp_dlen, exp_slen) =
                    mongrelkv::mkkv::expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim)?;
                if k_len != exp_dlen
                    || v_len != exp_dlen
                    || ks_len != exp_slen
                    || vs_len != exp_slen
                {
                    return Err(MongrelError::Validation(format!(
                        "MKKV layer {layer_id} payload/scale byte length mismatch"
                    )));
                }
                let n_el = (n_tokens as usize)
                    .checked_mul(usize::from(n_kv_heads))
                    .and_then(|v| v.checked_mul(usize::from(head_dim)))
                    .ok_or_else(|| {
                        MongrelError::Validation("MKKV element count overflow".into())
                    })?;
                let layer_fp32 = n_el
                    .checked_mul(8)
                    .ok_or_else(|| MongrelError::Validation("MKKV FP32 size overflow".into()))?;
                expanded_fp32_bytes =
                    expanded_fp32_bytes.checked_add(layer_fp32).ok_or_else(|| {
                        MongrelError::Validation("MKKV expanded FP32 overflow".into())
                    })?;
                let skip = k_len
                    .checked_add(v_len)
                    .and_then(|v| v.checked_add(ks_len))
                    .and_then(|v| v.checked_add(vs_len))
                    .ok_or_else(|| {
                        MongrelError::Validation("MKKV payload length overflow".into())
                    })?;
                let next_pos = pos
                    .checked_add(skip)
                    .ok_or_else(|| MongrelError::Validation("MKKV slice overflow".into()))?;
                if next_pos > blob.len() {
                    return Err(MongrelError::Validation("MKKV truncated payload".into()));
                }
                pos = next_pos;
                layers.push(MkkvLayerMeta {
                    layer_id,
                    head_dim,
                    is_global,
                    quant: lq,
                });
            }
            if pos != blob.len() {
                return Err(MongrelError::Validation(format!(
                    "MKKV trailing bytes after payload: {}",
                    blob.len() - pos
                )));
            }
            if expanded_fp32_bytes > max_decoded_bytes {
                let hint = format_mkkv_cap_hint(
                    "MONGRELKV_MAX_DECODED_BYTES",
                    expanded_fp32_bytes,
                    HARD_MKKV_MAX_DECODED_BYTES,
                );
                return Err(MongrelError::Validation(format!(
                    "MKKV expanded FP32 size {expanded_fp32_bytes} exceeds limit {max_decoded_bytes} ({hint})"
                )));
            }
            let first_hd = layers.first().map_or(0, |l| u32::from(l.head_dim));
            Ok(MongrelPageMeta {
                format,
                n_tokens,
                scope_id: Some(scope_id),
                n_kv_heads: u32::from(n_kv_heads),
                head_dim: first_hd,
                is_mixed_v2,
                quant: Some(page_quant),
                mkkv_layers: layers,
                n_layers: n_layers as u32,
                n_attn: n_layers as u32,
                n_recurrent: 0,
                has_mtp: 0,
                hc: 1,
                enable_thinking: 0,
            })
        }
        PageFormat::Mhsp => {
            if blob.len() > MAX_HYBRID_PAGE_BYTES {
                return Err(MongrelError::Validation(format!(
                    "MHSP length {} exceeds limit {MAX_HYBRID_PAGE_BYTES} bytes",
                    blob.len()
                )));
            }
            let env = mongrelkv::hybrid::HybridEnvelope::decode(
                blob.get(..mongrelkv::hybrid::HYBRID_ENVELOPE_BYTES)
                    .ok_or_else(|| MongrelError::Validation("MHSP envelope truncated".into()))?,
            )?;
            let hdr_start = mongrelkv::hybrid::HYBRID_ENVELOPE_BYTES;
            let hdr = blob
                .get(hdr_start..hdr_start + mongrelkv::mhsp::MHSP_FIXED_HEADER_BYTES)
                .ok_or_else(|| MongrelError::Validation("MHSP fixed header truncated".into()))?;
            let read_u32 = |off: usize| -> u32 {
                u32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
            };
            let n_layers = read_u32(4);
            let n_qsa = read_u32(8);
            let n_gdn = read_u32(12);
            let n_kv_heads = read_u32(16);
            let head_dim = read_u32(20);
            let hc = read_u32(36);
            let _kv_type = mongrelkv::mhsp::Qwen4KvType::from_u8(hdr[72])?;
            let has_mtp = hdr[73];
            let enable_thinking = hdr[74];
            if env.n_pos == 0 {
                return Err(MongrelError::Validation("MHSP n_pos == 0".into()));
            }
            Ok(MongrelPageMeta {
                format,
                n_tokens: env.n_pos,
                scope_id: None,
                n_kv_heads,
                head_dim,
                is_mixed_v2: false,
                quant: None,
                mkkv_layers: Vec::new(),
                n_layers,
                n_attn: n_qsa,
                n_recurrent: n_gdn,
                has_mtp,
                hc,
                enable_thinking,
            })
        }
        PageFormat::Chsp => {
            if blob.len() > MAX_HYBRID_PAGE_BYTES {
                return Err(MongrelError::Validation(format!(
                    "CHSP length {} exceeds limit {MAX_HYBRID_PAGE_BYTES} bytes",
                    blob.len()
                )));
            }
            let env = mongrelkv::hybrid::HybridEnvelope::decode(
                blob.get(..mongrelkv::hybrid::HYBRID_ENVELOPE_BYTES)
                    .ok_or_else(|| MongrelError::Validation("CHSP envelope truncated".into()))?,
            )?;
            let hdr_start = mongrelkv::hybrid::HYBRID_ENVELOPE_BYTES;
            let hdr = blob
                .get(hdr_start..hdr_start + mongrelkv::chsp::CHSP_FIXED_HEADER_BYTES)
                .ok_or_else(|| MongrelError::Validation("CHSP fixed header truncated".into()))?;
            let read_u32 = |off: usize| -> u32 {
                u32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
            };
            let n_mamba = read_u32(4);
            let n_attn = read_u32(8);
            let n_kv_heads = read_u32(16);
            let head_dim = read_u32(20);
            let _kv_type = mongrelkv::chsp::CascadeKvType::from_u8(hdr[52])?;
            if env.n_pos == 0 {
                return Err(MongrelError::Validation("CHSP n_pos == 0".into()));
            }
            Ok(MongrelPageMeta {
                format,
                n_tokens: env.n_pos,
                scope_id: None,
                n_kv_heads,
                head_dim,
                is_mixed_v2: false,
                quant: None,
                mkkv_layers: Vec::new(),
                n_layers: n_mamba.saturating_add(n_attn),
                n_attn,
                n_recurrent: n_mamba,
                has_mtp: 0,
                hc: 1,
                enable_thinking: 0,
            })
        }
    }
}

fn decode_mkkv_with_scope8(
    blob: &[u8],
    strict_bolt_geometry: bool,
) -> Result<(MkkvPage, u8), MongrelError> {
    if blob.len() < 20 || &blob[0..4] != b"MKKV" || blob[6] != MKKV_SCOPE_ID_GENERIC_GLOBAL {
        let page = decode_mkkv_with_options(blob, strict_bolt_geometry)?;
        let sid = page.scope.to_wire_id();
        return Ok((page, sid));
    }
    if strict_bolt_geometry {
        return Err(MongrelError::Validation(
            "MKKV scope_id 8 ('generic_global') is incompatible with strict Bolt geometry".into(),
        ));
    }
    let (max_blob_bytes, max_decoded_bytes) = resolve_mkkv_byte_caps()?;
    if blob.len() > max_blob_bytes {
        let hint = format_mkkv_cap_hint(
            "MONGRELKV_MAX_BLOB_BYTES",
            blob.len(),
            HARD_MKKV_MAX_BLOB_BYTES,
        );
        return Err(MongrelError::Validation(format!(
            "MKKV blob length {} exceeds limit {max_blob_bytes} ({hint})",
            blob.len()
        )));
    }
    let version = u16::from_le_bytes([blob[4], blob[5]]);
    let quant_byte = blob[7];
    let group_size = u16::from_le_bytes([blob[8], blob[9]]);
    let n_kv_heads = u16::from_le_bytes([blob[10], blob[11]]);
    let n_tokens = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]);
    let n_layers = usize::from(u16::from_le_bytes([blob[16], blob[17]]));
    let flags = u16::from_le_bytes([blob[18], blob[19]]);
    if flags != 0 {
        return Err(MongrelError::Validation(format!(
            "unsupported non-zero MKKV flags 0x{flags:04x}"
        )));
    }
    if n_tokens == 0 || n_kv_heads == 0 {
        return Err(MongrelError::Validation(
            "MKKV n_tokens and n_kv_heads must be >= 1".into(),
        ));
    }
    if n_layers == 0 || n_layers > MKKV_GENERIC_GLOBAL_MAX_LAYERS {
        return Err(MongrelError::Validation(format!(
            "MKKV generic_global n_layers ({n_layers}) must be in 1..={MKKV_GENERIC_GLOBAL_MAX_LAYERS}"
        )));
    }
    let is_mixed_v2 = match version {
        1 => false,
        2 => {
            if quant_byte != mongrelkv::MKKV_QUANT_MIXED_V2 || group_size != 0 {
                return Err(MongrelError::Validation(
                    "MKKV v2 header quant_id/group_size invalid".into(),
                ));
            }
            true
        }
        other => {
            return Err(MongrelError::Validation(format!(
                "unsupported MKKV version {other}"
            )));
        }
    };
    let page_quant = if is_mixed_v2 {
        KvQuantKind::Bf16
    } else {
        let q = KvQuantKind::from_v1_u8(quant_byte).ok_or_else(|| {
            MongrelError::Validation(format!("unknown MKKV v1 quant_id {quant_byte}"))
        })?;
        if group_size != q.group_size() {
            return Err(MongrelError::Validation(
                "MKKV v1 group_size mismatch".into(),
            ));
        }
        q
    };

    let mut pos = mongrelkv::MKKV_HEADER_BYTES;
    let mut prev_lid: Option<u16> = None;
    let mut expanded_fp32_bytes = 0usize;
    let mut layer_specs = Vec::with_capacity(n_layers);
    for idx in 0..n_layers {
        let (layer_id, head_dim, lq, k_len, v_len, ks_len, vs_len) = if !is_mixed_v2 {
            let end = pos
                .checked_add(mongrelkv::MKKV_V1_LAYER_DESC_BYTES)
                .ok_or_else(|| MongrelError::Validation("MKKV offset overflow".into()))?;
            let d = blob
                .get(pos..end)
                .ok_or_else(|| MongrelError::Validation("MKKV truncated v1 descriptor".into()))?;
            pos = end;
            let lid = u16::from_le_bytes([d[0], d[1]]);
            let hd = u16::from_le_bytes([d[2], d[3]]);
            if d[4] != 1 || d[5] != 0 {
                return Err(MongrelError::Validation(format!(
                    "MKKV v1 generic_global layer {lid} requires is_global=1 and reserved=0"
                )));
            }
            (
                lid,
                hd,
                page_quant,
                u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize,
                u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize,
                u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize,
                u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize,
            )
        } else {
            let end = pos
                .checked_add(mongrelkv::MKKV_V2_LAYER_DESC_BYTES)
                .ok_or_else(|| MongrelError::Validation("MKKV offset overflow".into()))?;
            let d = blob
                .get(pos..end)
                .ok_or_else(|| MongrelError::Validation("MKKV truncated v2 descriptor".into()))?;
            pos = end;
            let lid = u16::from_le_bytes([d[0], d[1]]);
            let hd = u16::from_le_bytes([d[2], d[3]]);
            let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                MongrelError::Validation(format!("MKKV v2 invalid layer_quant_id {}", d[4]))
            })?;
            if usize::from(d[5]) != usize::from(lq.group_size()) || d[6] != 0 || d[7] != 0 {
                return Err(MongrelError::Validation(format!(
                    "MKKV v2 layer {lid} invalid group_size or reserved bytes"
                )));
            }
            (
                lid,
                hd,
                lq,
                u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize,
                u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize,
                u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize,
                u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize,
            )
        };
        if head_dim == 0 {
            return Err(MongrelError::Validation(format!(
                "MKKV layer {layer_id} head_dim must be >= 1"
            )));
        }
        if let Some(prev) = prev_lid
            && layer_id <= prev
        {
            return Err(MongrelError::Validation(format!(
                "MKKV generic_global layer[{idx}] id ({layer_id}) must be strictly ascending after {prev}"
            )));
        }
        prev_lid = Some(layer_id);
        let (exp_dlen, exp_slen) =
            mongrelkv::mkkv::expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim)?;
        if k_len != exp_dlen || v_len != exp_dlen || ks_len != exp_slen || vs_len != exp_slen {
            return Err(MongrelError::Validation(format!(
                "MKKV layer {layer_id} payload/scale byte length mismatch"
            )));
        }
        let n_el = (n_tokens as usize)
            .checked_mul(usize::from(n_kv_heads))
            .and_then(|v| v.checked_mul(usize::from(head_dim)))
            .ok_or_else(|| MongrelError::Validation("MKKV element count overflow".into()))?;
        let layer_fp32 = n_el
            .checked_mul(8)
            .ok_or_else(|| MongrelError::Validation("MKKV FP32 size overflow".into()))?;
        expanded_fp32_bytes = expanded_fp32_bytes
            .checked_add(layer_fp32)
            .ok_or_else(|| MongrelError::Validation("MKKV expanded FP32 overflow".into()))?;
        let take_slice = |cursor: &mut usize, len: usize| -> Result<&[u8], MongrelError> {
            let end = cursor
                .checked_add(len)
                .ok_or_else(|| MongrelError::Validation("MKKV slice overflow".into()))?;
            let sl = blob
                .get(*cursor..end)
                .ok_or_else(|| MongrelError::Validation("MKKV truncated payload".into()))?;
            *cursor = end;
            Ok(sl)
        };
        let k_data = take_slice(&mut pos, k_len)?;
        let v_data = take_slice(&mut pos, v_len)?;
        let k_scales_f16 = take_slice(&mut pos, ks_len)?;
        let v_scales_f16 = take_slice(&mut pos, vs_len)?;
        layer_specs.push((
            layer_id,
            head_dim,
            lq,
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        ));
    }
    if pos != blob.len() {
        return Err(MongrelError::Validation(format!(
            "MKKV trailing bytes after payload: {}",
            blob.len() - pos
        )));
    }
    if expanded_fp32_bytes > max_decoded_bytes {
        let hint = format_mkkv_cap_hint(
            "MONGRELKV_MAX_DECODED_BYTES",
            expanded_fp32_bytes,
            HARD_MKKV_MAX_DECODED_BYTES,
        );
        return Err(MongrelError::Validation(format!(
            "MKKV expanded FP32 size {expanded_fp32_bytes} exceeds limit {max_decoded_bytes} ({hint})"
        )));
    }
    let mut layers = Vec::with_capacity(n_layers);
    for (layer_id, head_dim, lq, k_data, v_data, k_scales_f16, v_scales_f16) in layer_specs {
        let layer = MkkvLayer {
            layer_id,
            head_dim,
            is_global: true,
            quant: is_mixed_v2.then_some(lq),
            k_data: k_data.to_vec(),
            v_data: v_data.to_vec(),
            k_scales_f16: k_scales_f16.to_vec(),
            v_scales_f16: v_scales_f16.to_vec(),
        };
        validate_mkkv_layer_in_place(&layer, lq)?;
        layers.push(layer);
    }
    Ok((
        MkkvPage {
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: page_quant,
            group_size: if is_mixed_v2 { 0 } else { group_size },
            n_tokens,
            n_kv_heads,
            is_mixed_v2,
            layers,
        },
        MKKV_SCOPE_ID_GENERIC_GLOBAL,
    ))
}

fn verify_generic_global_manifest(
    page: &MkkvPage,
    manifest: Option<&MemoryPageManifest>,
) -> Result<(), MongrelError> {
    let Some(m) = manifest else {
        return Ok(());
    };
    if !m.layer_set.is_empty() {
        let expected: Vec<u16> = page.layers.iter().map(|l| l.layer_id).collect();
        if m.layer_set != expected {
            return Err(MongrelError::Security(format!(
                "manifest layer_set {:?} does not match generic_global MKKV layers {:?}",
                m.layer_set, expected
            )));
        }
    }
    if !m.quantization.is_empty() {
        let exp_q = if page.is_mixed_v2 {
            "mixed_v2"
        } else {
            page.quant.as_str()
        };
        let bf16_none_alias =
            !page.is_mixed_v2 && page.quant == KvQuantKind::Bf16 && m.quantization == "none";
        if m.quantization != exp_q && !bf16_none_alias {
            return Err(MongrelError::Security(format!(
                "manifest quantization '{}' does not match MKKV '{}'",
                m.quantization, exp_q
            )));
        }
    }
    Ok(())
}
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
#[derive(Clone)]
pub struct MongrelConfig {
    pub allowed_dirs: Vec<PathBuf>,
    pub policy: PageSecurityPolicy,
    pub swa_policy: SwaPolicy,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<u32>,
    pub rope_style: Option<RopeStyle>,
    /// Opt-in immutable path cache (default `false`). When `false`, every disk request reads and
    /// hashes the confined bundle (TOCTOU-safe digest cache). Enable ONLY when page files inside
    /// `allowed_dirs` are strictly immutable / content-addressed.
    pub immutable_page_cache: bool,
    /// Shared bounded verification caches (opaque handle; initialized by [`Default`]).
    #[doc(hidden)]
    pub caches: MongrelCacheHandle,
}

impl std::fmt::Debug for MongrelConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MongrelConfig")
            .field("allowed_dirs", &self.allowed_dirs)
            .field("policy", &self.policy)
            .field("swa_policy", &self.swa_policy)
            .field("rope_base", &self.rope_base)
            .field("rope_dim", &self.rope_dim)
            .field("rope_style", &self.rope_style)
            .field("immutable_page_cache", &self.immutable_page_cache)
            .finish()
    }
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
            immutable_page_cache: false,
            caches: MongrelCacheHandle::default(),
        }
    }
}

impl MongrelConfig {
    /// True when at least one allowed directory is configured.
    pub fn enabled(&self) -> bool {
        !self.allowed_dirs.is_empty()
    }

    /// Clears the opt-in immutable path cache immediately.
    pub fn invalidate_immutable_page_cache(&self) {
        self.caches.0.invalidate_immutable_path();
    }

    /// Clears the TOCTOU-safe verification digest cache immediately.
    pub fn invalidate_digest_cache(&self) {
        self.caches.0.invalidate_digest();
    }

    /// Returns live verification cache hit/miss and occupancy telemetry.
    pub fn cache_stats(&self) -> MongrelCacheStats {
        self.caches.0.stats()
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
    pub payload: Arc<MongrelPayload>,
}

impl MongrelPage {
    /// Whether this verified page uses the pure-attention `MKKV` wire format.
    pub fn is_mkkv(&self) -> bool {
        self.format == PageFormat::Mkkv
    }

    /// Cryptographically isolated 70-byte `Kept` prefix cache namespace (`bytes[0] = 2`),
    /// strictly disjoint from standard (`0`) and steering (`1`) namespaces and automatically
    /// excluded from shared disk KV persistence (`KvStore::accepts` requires `[0; 70]`).
    pub fn cache_namespace(&self) -> SteerNamespace {
        let mut bytes = [0u8; 70];
        bytes[0] = MONGREL_NAMESPACE_TAG;
        let salt_hash: [u8; 32] = Sha256::digest(self.isolation_salt.as_bytes()).into();
        bytes[1..33].copy_from_slice(&salt_hash);
        bytes[33..37].copy_from_slice(&self.pos_offset.to_le_bytes());
        bytes[37..41].copy_from_slice(&self.captured_origin.to_le_bytes());
        bytes[41..45].copy_from_slice(&self.n_tokens.to_le_bytes());
        bytes[45] = match self.format {
            PageFormat::Mkkv => 1,
            PageFormat::Mhsp => 2,
            PageFormat::Chsp => 3,
        };
        bytes[46] = match self.swa_policy {
            SwaPolicy::CompactSkip => 0,
            SwaPolicy::Reject => 1,
        };
        bytes[47] = match self.rope_style {
            None => 0,
            Some(RopeStyle::Gemma4Proportional) => 1,
            Some(RopeStyle::NeoX) => 2,
            Some(RopeStyle::Norm) => 3,
        };
        if let Some(dim) = self.rope_dim {
            bytes[48] = 1;
            bytes[49..53].copy_from_slice(&dim.to_le_bytes());
        }
        if let Some(base) = self.rope_base {
            bytes[53] = 1;
            bytes[54..62].copy_from_slice(&base.to_bits().to_le_bytes());
        }
        SteerNamespace(bytes)
    }

    /// Builds the isolated `Kept` prefix key for `[0..pos_offset + n_tokens)` followed by
    /// `suffix_tokens`. Prefix positions use high-bit synthetic sentinels (`bit 127 = 1`) bound
    /// to `isolation_salt` and `captured_origin` so they can never collide with `u32` text tokens.
    pub fn cache_key_tokens(&self, suffix_tokens: &[u32]) -> Vec<u128> {
        let prefix = (self.pos_offset as usize).saturating_add(self.n_tokens as usize);
        let mut h = Sha256::new();
        h.update(b"tessera-mongrel-key-v1");
        h.update(self.isolation_salt.as_bytes());
        h.update(self.captured_origin.to_le_bytes());
        let digest = h.finalize();
        let tag64 = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        let base: u128 = (1u128 << 127) | (u128::from(tag64) << 32);
        let mut key = Vec::with_capacity(prefix.saturating_add(suffix_tokens.len()));
        for p in 0..prefix {
            key.push(base | (p as u128));
        }
        key.extend(suffix_tokens.iter().copied().map(u128::from));
        key
    }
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
///
/// Uses a TOCTOU-safe digest cache by default (re-reading and hashing the confined bundle on
/// every call so in-place overwrites are always detected, while skipping redundant full-page
/// decode/validation/cloning on unchanged digests). When `cfg.immutable_page_cache` is
/// explicitly enabled, hits skip disk I/O while still re-enforcing all per-request security
/// bindings, wall-clock validity windows, and fresh tenant isolation salts.
pub fn load_page(req: &MongrelRequest, cfg: &MongrelConfig) -> Result<MongrelPage, MongrelError> {
    if !cfg.enabled() {
        return Err(MongrelError::Disabled);
    }
    if req.page_path.as_os_str().is_empty() {
        return Err(MongrelError::Validation(
            "page_path must not be empty".into(),
        ));
    }
    let policy = merge_policy(&cfg.policy, req)?;
    let policy_digest = compute_policy_static_digest(&cfg.policy, cfg.swa_policy);
    let immutable_key = if cfg.immutable_page_cache {
        let key = ImmutablePathKey {
            page_path: req.page_path.clone(),
            allowed_dirs_digest: compute_allowed_dirs_digest(&cfg.allowed_dirs),
            policy_digest,
        };
        if let Some(cached) = cfg.caches.0.get_immutable_path(&key) {
            return materialize_cached_page(&cached, req, cfg, &policy);
        }
        Some(key)
    } else {
        None
    };

    let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let bundle = read_confined_page_bundle(&req.page_path, &cfg.allowed_dirs, max_blob)?;

    // Compute fresh cryptographic digests over the bytes actually read from disk (TOCTOU-safe).
    let page_sha256 = sha256_hex(&bundle.page_bytes);
    let manifest_sha256 = bundle.manifest_json.as_deref().map(sha256_hex);
    let raw_sha256 = bundle.raw_bytes.as_deref().map(sha256_hex);
    let digest_key = DigestCacheKey {
        page_sha256: page_sha256.clone(),
        manifest_sha256,
        raw_sha256,
        policy_digest,
    };

    if let Some(cached) = cfg.caches.0.get_digest(&digest_key) {
        let page = materialize_cached_page(&cached, req, cfg, &policy)?;
        if let Some(imm_key) = immutable_key {
            cfg.caches.0.put_immutable_path(imm_key, cached);
        }
        return Ok(page);
    }

    let manifest = bundle
        .manifest_json
        .as_deref()
        .map(parse_manifest_json)
        .transpose()?;
    let page_crc32 = crc32_ieee(&bundle.page_bytes);
    let page = verify_bytes_with_prehashed(
        &bundle.page_bytes,
        Some((page_sha256, page_crc32)),
        manifest,
        bundle.raw_bytes.as_deref(),
        req,
        cfg,
        &policy,
    )?;

    let cached = CachedVerifiedPage {
        format: page.format,
        page_sha256: page.page_sha256.clone(),
        page_crc32,
        n_tokens: page.n_tokens,
        manifest: page.manifest.clone(),
        payload: Arc::clone(&page.payload),
        approx_bytes: estimate_payload_bytes(&page.payload),
    };
    cfg.caches.0.put_digest(digest_key, cached.clone());
    if let Some(imm_key) = immutable_key {
        cfg.caches.0.put_immutable_path(imm_key, cached);
    }
    Ok(page)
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
    verify_bytes_with_prehashed(blob, None, manifest, raw_sidecar, req, cfg, policy)
}

fn verify_bytes_with_prehashed(
    blob: &[u8],
    prehashed: Option<(String, u32)>,
    manifest: Option<MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    req: &MongrelRequest,
    cfg: &MongrelConfig,
    policy: &PageSecurityPolicy,
) -> Result<MongrelPage, MongrelError> {
    // Metadata-only parse runs first so malformed headers/origins/empty pages fail closed
    // before allocating or decoding multi-megabyte tensor payloads.
    let meta = inspect_page_metadata(blob)?;
    let format = meta.format;
    if let Some(exp_crc) = policy.expected_crc32 {
        let actual_crc = prehashed
            .as_ref()
            .map_or_else(|| crc32_ieee(blob), |&(_, c)| c);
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
    if matches!(format, PageFormat::Mhsp | PageFormat::Chsp) {
        check_hybrid_origin(
            match format {
                PageFormat::Mhsp => "MHSP",
                _ => "CHSP",
            },
            req.pos_offset,
            captured_origin,
        )?;
    }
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
        let (page_sha256, decoded) = if let Some((sha, _)) = prehashed.as_ref() {
            (sha.clone(), decode(blob))
        } else if blob.len() >= PARALLEL_HASH_THRESHOLD {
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
            let is_generic_global = meta.scope_id == Some(MKKV_SCOPE_ID_GENERIC_GLOBAL);
            let (page_sha256, payload) = hash_and_decode(|b| {
                let (page, _sid) = decode_mkkv_with_scope8(b, false)?;
                Ok(MongrelPayload::Mkkv(page))
            })?;
            let MongrelPayload::Mkkv(page) = payload else {
                unreachable!();
            };
            verify_page_security(
                blob,
                &delegated_policy,
                manifest.as_ref(),
                raw_sidecar,
                if is_generic_global { None } else { Some(&page) },
                None,
                req.system_sha256.as_deref(),
                req.base_fp.as_deref(),
            )?;
            if is_generic_global {
                verify_generic_global_manifest(&page, manifest.as_ref())?;
            }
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
                payload: Arc::new(MongrelPayload::Mkkv(page)),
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
                payload: Arc::new(MongrelPayload::Mhsp(page)),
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
                payload: Arc::new(MongrelPayload::Chsp(page)),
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
