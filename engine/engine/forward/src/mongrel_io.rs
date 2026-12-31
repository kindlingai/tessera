//! Two-phase staging and upload for MongrelKV hydration.

use crate::bounded_io::{encode_row, for_each_parallel, kv_slot, phys_row, read_table};
use crate::mongrel::{AttnLayer, MixerKind, MongrelPlan, RebasePlan, check_page, resolve_rebase};
use mongrelkv::{
    KvQuantKind, MkkvLayer, PageFormat, PartialRopeDeltaTable, bf16_is_non_finite, bf16_to_f32,
    f16_is_non_finite, f16_to_f32,
};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tessera_engine_hooks::{Error, MongrelError, MongrelPage, MongrelPayload, MongrelReport};
use tessera_graph::{Bf16, DType, E4M3, F16};
use tessera_lower::{KeptInfo, Slot};
use tessera_run::{KvBulkOp, Run};

/// Minimum estimated staging workload (bytes) before fanning out across worker threads.
const PARALLEL_WORK_THRESHOLD_BYTES: usize = 64 * 1024;
/// Minimum element count before parallelizing `transpose_state` across heads.
const PARALLEL_TRANSPOSE_MIN_ELEMS: usize = 16 * 1024;
/// Q8_0 block byte width (`2 B FP16 scale + 32 i8`).
const Q8_0_BLOCK_BYTES: usize = 34;
/// Default max entries in the bounded hydrated cache (`I7`).
pub const DEFAULT_HYDRATED_CACHE_MAX_ENTRIES: usize = 4;
/// Default max bytes in the bounded hydrated cache (`256 MiB`, `I7`).
pub const DEFAULT_HYDRATED_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
/// Maximum chunk size for fallback host zero-scrubbing (`F2`).
const ZERO_SCRUB_CHUNK_BYTES: usize = 1024 * 1024;

/// Telemetry for the bounded hydrated MongrelKV cache (`I7`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MongrelHydratedCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub device_hits: u64,
    pub host_hits: u64,
    pub entries: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug)]
struct CachedTensorLayout {
    kept_id: u32,
    byte_offset: usize,
    row_bytes: usize,
    width: usize,
    n_tokens: usize,
    is_state: bool,
}

#[derive(Clone)]
struct CachedHydratedEntry {
    format: PageFormat,
    n_tokens: u32,
    attn_layers: Vec<u32>,
    skipped_swa: Vec<u32>,
    delta_layers: Vec<u32>,
    ssm_layers: Vec<u32>,
    layouts: Vec<CachedTensorLayout>,
    total_bytes: usize,
    device_resident: bool,
    host_bytes: Option<Arc<[u8]>>,
}

/// Bounded true-LRU hydrated MongrelKV cache (`I7`).
///
/// On GPU runners (`Runner<D>`), cached pages are backed by on-device `DeviceBuffer<D>` via
/// `KvBulkOp::CachePut` / `KvBulkOp::CacheCopy` (GPU D2D copy, zero CPU dequant, zero RoPE,
/// zero H2D DMA). On CPU/mock runners that do not implement device caching, falls back cleanly
/// to bounded pre-encoded host staging bytes (zero re-dequant / zero re-RoPE).
pub struct MongrelHydratedCache {
    max_entries: usize,
    max_bytes: usize,
    current_bytes: usize,
    order: VecDeque<[u8; 32]>,
    entries: HashMap<[u8; 32], CachedHydratedEntry>,
    hits: u64,
    misses: u64,
    device_hits: u64,
    host_hits: u64,
}

impl Default for MongrelHydratedCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
            DEFAULT_HYDRATED_CACHE_MAX_BYTES,
        )
    }
}

impl MongrelHydratedCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            current_bytes: 0,
            order: VecDeque::new(),
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
            device_hits: 0,
            host_hits: 0,
        }
    }

    pub fn stats(&self) -> MongrelHydratedCacheStats {
        MongrelHydratedCacheStats {
            hits: self.hits,
            misses: self.misses,
            device_hits: self.device_hits,
            host_hits: self.host_hits,
            entries: self.entries.len(),
            bytes: self.current_bytes,
        }
    }

    pub fn clear(&mut self, runner: Option<&mut dyn Run>) {
        self.order.clear();
        self.entries.clear();
        self.current_bytes = 0;
        if let Some(r) = runner {
            let _ = r.kv_bulk(KvBulkOp::CacheClear);
        }
    }

    fn get_cloned(&mut self, key: &[u8; 32]) -> Option<CachedHydratedEntry> {
        let entry = self.entries.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(*key);
        }
        Some(entry)
    }

    fn remove(&mut self, key: &[u8; 32]) {
        if let Some(ev) = self.entries.remove(key) {
            self.current_bytes = self.current_bytes.saturating_sub(ev.total_bytes);
            if let Some(pos) = self.order.iter().position(|k| k == key) {
                self.order.remove(pos);
            }
        }
    }

    fn insert(&mut self, key: [u8; 32], entry: CachedHydratedEntry) {
        let bytes = entry.total_bytes;
        if bytes == 0 || bytes > self.max_bytes {
            return;
        }
        self.remove(&key);
        while self.entries.len() >= self.max_entries
            || self.current_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(ev) = self.entries.remove(&oldest) {
                self.current_bytes = self.current_bytes.saturating_sub(ev.total_bytes);
            }
        }
        self.order.push_back(key);
        self.entries.insert(key, entry);
        self.current_bytes = self.current_bytes.saturating_add(bytes);
    }
}

/// Startup warmup hook (`Issue 11`): pre-compiles runtime GPU kernels (`kv_shift` NVRTC/hiprtc)
/// and initializes pinned DMA staging so Request 0 incurs zero cold-start JIT latency.
pub fn warmup_mongrel_runner(runner: &mut dyn Run) -> Result<bool, Error> {
    Ok(runner.kv_bulk(KvBulkOp::Warmup)?)
}

/// Computes a 256-bit cache key binding `page_sha256`, format, RoPE `delta_pos`, SWA policy,
/// and exact target runner KV/state `DType`s.
fn compute_hydrated_cache_key(
    runner: &dyn Run,
    plan: &MongrelPlan,
    page: &MongrelPage,
    delta_pos: i128,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(b"tessera-hydrated-v1");
    buf.extend_from_slice(page.page_sha256.as_bytes());
    buf.push(match page.format {
        PageFormat::Mkkv => 1,
        PageFormat::Mhsp => 2,
        PageFormat::Chsp => 3,
    });
    buf.extend_from_slice(&delta_pos.to_le_bytes());
    buf.push(match page.swa_policy {
        tessera_engine_hooks::SwaPolicy::CompactSkip => 0,
        tessera_engine_hooks::SwaPolicy::Reject => 1,
    });
    if let Some(base) = page.rope_base {
        buf.push(1);
        buf.extend_from_slice(&base.to_bits().to_le_bytes());
    } else {
        buf.push(0);
    }
    if let Some(dim) = page.rope_dim {
        buf.push(1);
        buf.extend_from_slice(&dim.to_le_bytes());
    } else {
        buf.push(0);
    }
    buf.push(match page.rope_style {
        None => 0,
        Some(mongrelkv::RopeStyle::Gemma4Proportional) => 1,
        Some(mongrelkv::RopeStyle::NeoX) => 2,
        Some(mongrelkv::RopeStyle::Norm) => 3,
    });
    let dtype_tag = |dt: DType| -> u8 {
        match dt {
            DType::F32 => 1,
            DType::Bf16 => 2,
            DType::F16 => 3,
            DType::Fp8 => 4,
            _ => 255,
        }
    };
    for ml in &plan.attn {
        if ml.shared_from.is_some() {
            continue;
        }
        buf.extend_from_slice(&ml.layer_id.to_le_bytes());
        buf.push(kv_slot(runner, ml.k_kept).map_or(0, |(_, _, dt)| dtype_tag(dt)));
        buf.push(kv_slot(runner, ml.v_kept).map_or(0, |(_, _, dt)| dtype_tag(dt)));
    }
    mongrelkv::security::sha256_bytes(&buf)
}

/// Fail-closed zero-scrub of `(slot, off, len)` KV/state spans (`F2`).
fn zero_scrub_spans(runner: &mut dyn Run, spans: &[(Slot, usize, usize)]) {
    if spans.is_empty() {
        return;
    }
    if matches!(runner.kv_bulk(KvBulkOp::Zero(spans)), Ok(true)) {
        return;
    }
    let max_len = spans
        .iter()
        .map(|&(_, _, len)| len)
        .max()
        .unwrap_or(0)
        .min(ZERO_SCRUB_CHUNK_BYTES);
    if max_len == 0 {
        return;
    }
    let zeros = vec![0u8; max_len];
    for &(slot, off, len) in spans {
        let mut done = 0usize;
        while done < len {
            let step = (len - done).min(zeros.len());
            let _ = runner
                .held_mut()
                .upload_at(slot, off + done, &zeros[..step]);
            done += step;
        }
    }
}

/// Uploads `(slot, off, bytes)` spans atomically; on any mid-upload failure, zero-scrubs all
/// attempted spans so partial KV/recurrent state can never leak across slots (`F2`).
fn commit_spans_or_zero_scrub(
    runner: &mut dyn Run,
    spans: &[(Slot, usize, &[u8])],
) -> Result<(), Error> {
    if spans.is_empty() {
        return Ok(());
    }
    match runner.kv_bulk(KvBulkOp::Upload(spans)) {
        Ok(true) => Ok(()),
        Err(err) => {
            let to_zero: Vec<(Slot, usize, usize)> =
                spans.iter().map(|&(s, o, b)| (s, o, b.len())).collect();
            zero_scrub_spans(runner, &to_zero);
            Err(err.into())
        }
        Ok(false) => {
            for (idx, &(slot, off, bytes)) in spans.iter().enumerate() {
                if let Err(err) = runner.held_mut().upload_at(slot, off, bytes) {
                    let to_zero: Vec<(Slot, usize, usize)> = spans[..=idx]
                        .iter()
                        .map(|&(s, o, b)| (s, o, b.len()))
                        .collect();
                    zero_scrub_spans(runner, &to_zero);
                    return Err(err.into());
                }
            }
            Ok(())
        }
    }
}

/// Validates wire numerics for an unconsumed MKKV prefix slice `[elem_start..elem_start + elem_count)`
/// so partial-overlap slice-injection still fails closed on NaN/Inf/-128 outside the active slice.
fn validate_mkkv_span_numerics(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    elem_start: usize,
    elem_count: usize,
    label: &str,
) -> Result<(), MongrelError> {
    if elem_count == 0 {
        return Ok(());
    }
    match quant {
        KvQuantKind::Bf16 => {
            let src = &data[elem_start * 2..(elem_start + elem_count) * 2];
            check_bf16_slice_finite(src, label)
        }
        KvQuantKind::Int8Group32 => {
            let g_start = elem_start / 32;
            let g_count = elem_count / 32;
            let src_q = &data[elem_start..elem_start + elem_count];
            let src_s = &scales_f16[g_start * 2..(g_start + g_count) * 2];
            for (grp, sb) in src_q
                .as_chunks::<32>()
                .0
                .iter()
                .zip(src_s.as_chunks::<2>().0)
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
            Ok(())
        }
        KvQuantKind::Int4Group32 => {
            let g_start = elem_start / 32;
            let g_count = elem_count / 32;
            let src_s = &scales_f16[g_start * 2..(g_start + g_count) * 2];
            for sb in src_s.as_chunks::<2>().0 {
                let s_bits = u16::from_le_bytes(*sb);
                if f16_is_non_finite(s_bits) {
                    return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                        "{label} int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    ))));
                }
            }
            Ok(())
        }
    }
}

struct WriteOp {
    slot: Slot,
    off: usize,
    bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
struct KvSlotTarget {
    kept_id: u32,
    slot: Slot,
    info: KeptInfo,
    fmt: DType,
    span: usize,
    width: usize,
    pos0: usize,
    n_tokens: usize,
}

#[derive(Clone, Copy)]
struct StateSlotTarget {
    slot: Slot,
    off: usize,
    expected_f32s: usize,
}

fn host_threads(work_bytes: usize) -> usize {
    if work_bytes < PARALLEL_WORK_THRESHOLD_BYTES {
        return 1;
    }
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn resolve_kv_target(
    runner: &dyn Run,
    table: Option<&[u32]>,
    seq_slot: usize,
    (kept_id, pos0, n_tokens): (u32, usize, usize),
    width: usize,
) -> Result<KvSlotTarget, MongrelError> {
    let (slot, info, fmt) = kv_slot(runner, kept_id).map_err(|_| {
        MongrelError::Unsupported(format!("kept {kept_id} requires float KV storage"))
    })?;
    if seq_slot >= info.slots as usize
        || pos0 + n_tokens > info.context as usize
        || info.width as usize != width
    {
        return Err(MongrelError::Geometry(format!(
            "kept {kept_id} buffer bounds mismatch"
        )));
    }
    let span = runner.held().span(slot);
    let paged = table.is_some() && !info.interleaved && info.page_rows < info.context;
    if let Some(tbl) = table.filter(|_| paged) {
        let pps = (info.context as usize).div_ceil(info.page_rows as usize);
        if (seq_slot + 1) * pps > tbl.len() {
            return Err(MongrelError::Runtime("page table out of bounds".into()));
        }
    }
    let rb = width * fmt.bytes();
    let mut t = 0usize;
    while t < n_tokens {
        let p0 = phys_row(seq_slot, pos0 + t, &info, table);
        let mut run = 1usize;
        while t + run < n_tokens && phys_row(seq_slot, pos0 + t + run, &info, table) == p0 + run {
            run += 1;
        }
        let off = p0
            .checked_mul(rb)
            .ok_or_else(|| MongrelError::Runtime("KV byte offset overflow".into()))?;
        let byte_len = run * rb;
        if off.checked_add(byte_len).is_none_or(|e| e > span) {
            return Err(MongrelError::Runtime(format!(
                "kept {kept_id} write exceeds buffer span"
            )));
        }
        t += run;
    }
    Ok(KvSlotTarget {
        kept_id,
        slot,
        info,
        fmt,
        span,
        width,
        pos0,
        n_tokens,
    })
}

fn resolve_state_target(
    runner: &dyn Run,
    seq_slot: usize,
    kept_id: u32,
    expected_f32s: usize,
) -> Result<StateSlotTarget, MongrelError> {
    let (slot, info, fmt) = kv_slot(runner, kept_id).map_err(|_| {
        MongrelError::Unsupported(format!("kept {kept_id} requires F32 state storage"))
    })?;
    if fmt != DType::F32
        || info.context != 1
        || info.interleaved
        || seq_slot >= info.slots as usize
        || info.width as usize != expected_f32s
    {
        return Err(MongrelError::Geometry(format!(
            "state kept {kept_id} layout mismatch (expected {expected_f32s} f32s)"
        )));
    }
    let byte_len = expected_f32s
        .checked_mul(4)
        .ok_or_else(|| MongrelError::Runtime("state byte length overflow".into()))?;
    let off = seq_slot
        .checked_mul(byte_len)
        .ok_or_else(|| MongrelError::Runtime("state offset overflow".into()))?;
    if off
        .checked_add(byte_len)
        .is_none_or(|e| e > runner.held().span(slot))
    {
        return Err(MongrelError::Runtime(format!(
            "state kept {kept_id} write exceeds buffer span"
        )));
    }
    Ok(StateSlotTarget {
        slot,
        off,
        expected_f32s,
    })
}

#[inline]
fn check_bf16_slice_finite(data: &[u8], label: &str) -> Result<(), MongrelError> {
    for c in data.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*c);
        if bf16_is_non_finite(bits) {
            return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                "{label} BF16 payload contains non-finite value (0x{bits:04x})"
            ))));
        }
    }
    Ok(())
}

#[inline]
fn check_f16_slice_finite(data: &[u8], label: &str) -> Result<(), MongrelError> {
    for c in data.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*c);
        if f16_is_non_finite(bits) {
            return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                "{label} contains non-finite FP16 value (0x{bits:04x})"
            ))));
        }
    }
    Ok(())
}

fn validate_mkkv_tensor_bounds(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    n_elements: usize,
    width: usize,
) -> Result<(), MongrelError> {
    match quant {
        KvQuantKind::Bf16 => {
            let exp_bytes = n_elements.checked_mul(2).ok_or_else(|| {
                MongrelError::Codec(mongrelkv::Error::Validation(
                    "MKKV bf16 size overflow".into(),
                ))
            })?;
            if data.len() != exp_bytes || !scales_f16.is_empty() {
                return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                    "MKKV bf16 buffer length mismatch (data={}, scales={}, expected {exp_bytes}/0)",
                    data.len(),
                    scales_f16.len()
                ))));
            }
        }
        KvQuantKind::Int8Group32 => {
            if !n_elements.is_multiple_of(32) || !width.is_multiple_of(32) {
                return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                    "MKKV int8_g32 element count must be divisible by 32".into(),
                )));
            }
            let exp_scales = (n_elements / 32).checked_mul(2).ok_or_else(|| {
                MongrelError::Codec(mongrelkv::Error::Validation(
                    "MKKV int8_g32 scales overflow".into(),
                ))
            })?;
            if data.len() != n_elements || scales_f16.len() != exp_scales {
                return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                    "MKKV int8_g32 buffer length mismatch (data={}, scales={}, expected {n_elements}/{exp_scales})",
                    data.len(),
                    scales_f16.len()
                ))));
            }
        }
        KvQuantKind::Int4Group32 => {
            if !n_elements.is_multiple_of(32) || !width.is_multiple_of(32) {
                return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                    "MKKV int4_g32 element count must be divisible by 32".into(),
                )));
            }
            let exp_scales = (n_elements / 32).checked_mul(2).ok_or_else(|| {
                MongrelError::Codec(mongrelkv::Error::Validation(
                    "MKKV int4_g32 scales overflow".into(),
                ))
            })?;
            if data.len() != n_elements / 2 || scales_f16.len() != exp_scales {
                return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                    "MKKV int4_g32 buffer length mismatch (data={}, scales={}, expected {}/{exp_scales})",
                    data.len(),
                    scales_f16.len(),
                    n_elements / 2
                ))));
            }
        }
    }
    Ok(())
}

/// Fused single-pass MKKV dequantize + target-DType encode over `elem_start..elem_start + elem_count`.
/// Zero intermediate `Vec<f32>` allocation; bit-exact with `dequantize_mkkv_tensor_to_f32 -> encode_row`.
fn encode_mkkv_span(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    elem_start: usize,
    elem_count: usize,
    fmt: DType,
    label: &str,
) -> Result<Vec<u8>, MongrelError> {
    match quant {
        KvQuantKind::Bf16 => {
            let src = &data[elem_start * 2..(elem_start + elem_count) * 2];
            match fmt {
                DType::Bf16 => {
                    check_bf16_slice_finite(src, label)?;
                    Ok(src.to_vec())
                }
                DType::F32 => {
                    let mut out = vec![0u8; elem_count * 4];
                    for (c, d) in src
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(out.as_chunks_mut::<4>().0)
                    {
                        let bits = u16::from_le_bytes(*c);
                        if bf16_is_non_finite(bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!(
                                    "{label} BF16 payload contains non-finite value (0x{bits:04x})"
                                ),
                            )));
                        }
                        *d = bf16_to_f32(bits).to_le_bytes();
                    }
                    Ok(out)
                }
                DType::F16 => {
                    let mut out = vec![0u8; elem_count * 2];
                    for (c, d) in src
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(out.as_chunks_mut::<2>().0)
                    {
                        let bits = u16::from_le_bytes(*c);
                        if bf16_is_non_finite(bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!(
                                    "{label} BF16 payload contains non-finite value (0x{bits:04x})"
                                ),
                            )));
                        }
                        *d = F16::from(bf16_to_f32(bits)).0.to_le_bytes();
                    }
                    Ok(out)
                }
                DType::Fp8 => {
                    let mut out = vec![0u8; elem_count];
                    for (c, d) in src.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
                        let bits = u16::from_le_bytes(*c);
                        if bf16_is_non_finite(bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!(
                                    "{label} BF16 payload contains non-finite value (0x{bits:04x})"
                                ),
                            )));
                        }
                        *d = E4M3::from(bf16_to_f32(bits)).0;
                    }
                    Ok(out)
                }
                _ => unreachable!("KV slots require float storage"),
            }
        }
        KvQuantKind::Int8Group32 => {
            let g_start = elem_start / 32;
            let g_count = elem_count / 32;
            let src_q = &data[elem_start..elem_start + elem_count];
            let src_s = &scales_f16[g_start * 2..(g_start + g_count) * 2];
            macro_rules! encode_int8_loop {
                ($out:ident, $dst_chunks:expr, |$v:ident, $d:ident| $write:expr) => {{
                    for ((grp, sb), dst_grp) in src_q
                        .as_chunks::<32>()
                        .0
                        .iter()
                        .zip(src_s.as_chunks::<2>().0)
                        .zip($dst_chunks)
                    {
                        let s_bits = u16::from_le_bytes(*sb);
                        if (s_bits & 0x8000) != 0 {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!("{label} int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"),
                            )));
                        }
                        if f16_is_non_finite(s_bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!("{label} int8_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"),
                            )));
                        }
                        if grp.contains(&0x80u8) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!("{label} int8_g32 contains non-canonical quantized value -128"),
                            )));
                        }
                        if s_bits == 0 {
                            if grp.iter().any(|&b| b != 0) {
                                return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                    format!("{label} int8_g32 has zero scale with non-zero quantized element"),
                                )));
                            }
                            continue;
                        }
                        let scale = f16_to_f32(s_bits);
                        for (&b, $d) in grp.iter().zip(dst_grp.iter_mut()) {
                            let $v = (b as i8 as f32) * scale;
                            $write;
                        }
                    }
                    Ok($out)
                }};
            }
            match fmt {
                DType::F32 => {
                    let mut out = vec![0u8; elem_count * 4];
                    encode_int8_loop!(
                        out,
                        out.as_chunks_mut::<4>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = v.to_le_bytes();
                        }
                    )
                }
                DType::Bf16 => {
                    let mut out = vec![0u8; elem_count * 2];
                    encode_int8_loop!(
                        out,
                        out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = Bf16::from(v).0.to_le_bytes();
                        }
                    )
                }
                DType::F16 => {
                    let mut out = vec![0u8; elem_count * 2];
                    encode_int8_loop!(
                        out,
                        out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = F16::from(v).0.to_le_bytes();
                        }
                    )
                }
                DType::Fp8 => {
                    let mut out = vec![0u8; elem_count];
                    encode_int8_loop!(out, out.as_chunks_mut::<32>().0, |v, d| {
                        *d = E4M3::from(v).0;
                    })
                }
                _ => unreachable!("KV slots require float storage"),
            }
        }
        KvQuantKind::Int4Group32 => {
            let g_start = elem_start / 32;
            let g_count = elem_count / 32;
            let src_p = &data[elem_start / 2..(elem_start + elem_count) / 2];
            let src_s = &scales_f16[g_start * 2..(g_start + g_count) * 2];
            macro_rules! encode_int4_loop {
                ($out:ident, $dst_chunks:expr, |$v:ident, $d:ident| $write:expr) => {{
                    for ((grp, sb), dst_grp) in src_p
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .zip(src_s.as_chunks::<2>().0)
                        .zip($dst_chunks)
                    {
                        let s_bits = u16::from_le_bytes(*sb);
                        if f16_is_non_finite(s_bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!("{label} int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"),
                            )));
                        }
                        let scale = f16_to_f32(s_bits);
                        for (&packed, pair_dst) in grp.iter().zip(dst_grp.as_chunks_mut::<2>().0) {
                            let lo = ((packed as i8) << 4) >> 4;
                            let hi = (packed as i8) >> 4;
                            {
                                let $v = (lo as f32) * scale;
                                let $d = &mut pair_dst[0];
                                $write;
                            }
                            {
                                let $v = (hi as f32) * scale;
                                let $d = &mut pair_dst[1];
                                $write;
                            }
                        }
                    }
                    Ok($out)
                }};
            }
            match fmt {
                DType::F32 => {
                    let mut out = vec![0u8; elem_count * 4];
                    encode_int4_loop!(
                        out,
                        out.as_chunks_mut::<4>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = v.to_le_bytes();
                        }
                    )
                }
                DType::Bf16 => {
                    let mut out = vec![0u8; elem_count * 2];
                    encode_int4_loop!(
                        out,
                        out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = Bf16::from(v).0.to_le_bytes();
                        }
                    )
                }
                DType::F16 => {
                    let mut out = vec![0u8; elem_count * 2];
                    encode_int4_loop!(
                        out,
                        out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = F16::from(v).0.to_le_bytes();
                        }
                    )
                }
                DType::Fp8 => {
                    let mut out = vec![0u8; elem_count];
                    encode_int4_loop!(out, out.as_chunks_mut::<32>().0, |v, d| {
                        *d = E4M3::from(v).0;
                    })
                }
                _ => unreachable!("KV slots require float storage"),
            }
        }
    }
}

/// Dequantizes a single row of `width` elements from an MKKV tensor into `dst` (L1-resident scratch).
fn dequant_mkkv_row_to_f32(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    elem_start: usize,
    dst: &mut [f32],
    label: &str,
) -> Result<(), MongrelError> {
    let elem_count = dst.len();
    match quant {
        KvQuantKind::Bf16 => {
            let src = &data[elem_start * 2..(elem_start + elem_count) * 2];
            for (c, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                let bits = u16::from_le_bytes(*c);
                if bf16_is_non_finite(bits) {
                    return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                        "{label} BF16 payload contains non-finite value (0x{bits:04x})"
                    ))));
                }
                *d = bf16_to_f32(bits);
            }
        }
        KvQuantKind::Int8Group32 => {
            let g_start = elem_start / 32;
            let g_count = elem_count / 32;
            let src_q = &data[elem_start..elem_start + elem_count];
            let src_s = &scales_f16[g_start * 2..(g_start + g_count) * 2];
            for ((grp, sb), dst_grp) in src_q
                .as_chunks::<32>()
                .0
                .iter()
                .zip(src_s.as_chunks::<2>().0)
                .zip(dst.as_chunks_mut::<32>().0)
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
                if s_bits == 0 {
                    if grp.iter().any(|&b| b != 0) {
                        return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                            "{label} int8_g32 has zero scale with non-zero quantized element"
                        ))));
                    }
                    dst_grp.fill(0.0);
                    continue;
                }
                let scale = f16_to_f32(s_bits);
                for (&b, d) in grp.iter().zip(dst_grp.iter_mut()) {
                    *d = (b as i8 as f32) * scale;
                }
            }
        }
        KvQuantKind::Int4Group32 => {
            let g_start = elem_start / 32;
            let g_count = elem_count / 32;
            let src_p = &data[elem_start / 2..(elem_start + elem_count) / 2];
            let src_s = &scales_f16[g_start * 2..(g_start + g_count) * 2];
            for ((grp, sb), dst_grp) in src_p
                .as_chunks::<16>()
                .0
                .iter()
                .zip(src_s.as_chunks::<2>().0)
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let s_bits = u16::from_le_bytes(*sb);
                if f16_is_non_finite(s_bits) {
                    return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                        "{label} int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    ))));
                }
                let scale = f16_to_f32(s_bits);
                for (&packed, pair_dst) in grp.iter().zip(dst_grp.as_chunks_mut::<2>().0) {
                    let lo = ((packed as i8) << 4) >> 4;
                    let hi = (packed as i8) >> 4;
                    pair_dst[0] = (lo as f32) * scale;
                    pair_dst[1] = (hi as f32) * scale;
                }
            }
        }
    }
    Ok(())
}

/// Stages one MKKV K or V tensor slice `[src_start..src_start + target.n_tokens)` into
/// `WriteOp`s without full-layer `Vec<f32>` expansion. Still validates wire bounds and
/// out-of-slice `[0..src_start)` numerics fail-closed.
fn stage_mkkv_tensor_slice(
    target: KvSlotTarget,
    table: Option<&[u32]>,
    seq_slot: usize,
    (total_tokens, src_start): (usize, usize),
    (data, scales_f16, quant): (&[u8], &[u8], KvQuantKind),
    rebase: Option<(usize, &RebasePlan, i128)>,
    label: &str,
) -> Result<Vec<WriteOp>, MongrelError> {
    let n_elements = total_tokens
        .checked_mul(target.width)
        .ok_or_else(|| MongrelError::Runtime("MKKV element count overflow".into()))?;
    validate_mkkv_tensor_bounds(data, scales_f16, quant, n_elements, target.width)?;
    if src_start > 0 {
        validate_mkkv_span_numerics(data, scales_f16, quant, 0, src_start * target.width, label)?;
    }
    if target.n_tokens == 0 {
        return Ok(Vec::new());
    }

    let rb = target.width * target.fmt.bytes();
    let mut ops = Vec::new();
    if let Some((head_dim, rb_plan, delta_pos)) = rebase {
        let rope_tbl = PartialRopeDeltaTable::new_with_options(
            delta_pos,
            rb_plan.slice_width,
            rb_plan.rope_dim,
            rb_plan.rope_base,
            rb_plan.rope_style,
            1.0,
            None,
        )?;
        let mut row_f32 = vec![0.0f32; target.width];
        let mut t = 0usize;
        while t < target.n_tokens {
            let p0 = phys_row(seq_slot, target.pos0 + t, &target.info, table);
            let mut run = 1usize;
            while t + run < target.n_tokens
                && phys_row(seq_slot, target.pos0 + t + run, &target.info, table) == p0 + run
            {
                run += 1;
            }
            let off = p0 * rb;
            debug_assert!(off + run * rb <= target.span);
            let mut buf = vec![0u8; run * rb];
            for r in 0..run {
                dequant_mkkv_row_to_f32(
                    data,
                    scales_f16,
                    quant,
                    (src_start + t + r) * target.width,
                    &mut row_f32,
                    label,
                )?;
                for head in row_f32.chunks_exact_mut(head_dim) {
                    let slice = &mut head[rb_plan.offset..rb_plan.offset + rb_plan.slice_width];
                    rope_tbl.apply_in_place(slice)?;
                }
                encode_row(&row_f32, target.fmt, &mut buf[r * rb..(r + 1) * rb]);
            }
            ops.push(WriteOp {
                slot: target.slot,
                off,
                bytes: buf,
            });
            t += run;
        }
        return Ok(ops);
    }

    let mut t = 0usize;
    while t < target.n_tokens {
        let p0 = phys_row(seq_slot, target.pos0 + t, &target.info, table);
        let mut run = 1usize;
        while t + run < target.n_tokens
            && phys_row(seq_slot, target.pos0 + t + run, &target.info, table) == p0 + run
        {
            run += 1;
        }
        let off = p0 * rb;
        debug_assert!(off + run * rb <= target.span);
        let buf = encode_mkkv_span(
            data,
            scales_f16,
            quant,
            (src_start + t) * target.width,
            run * target.width,
            target.fmt,
            label,
        )?;
        ops.push(WriteOp {
            slot: target.slot,
            off,
            bytes: buf,
        });
        t += run;
    }
    let _ = target.kept_id;
    Ok(ops)
}

/// Validates and stages one hybrid (MHSP/CHSP) FP16 or Q8_0 K/V tensor directly to target `DType`.
fn stage_hybrid_kv_tensor(
    target: KvSlotTarget,
    table: Option<&[u32]>,
    seq_slot: usize,
    raw: &[u8],
    is_q8: bool,
    head_dim: u32,
    label: &str,
) -> Result<Vec<WriteOp>, MongrelError> {
    let n_elements = target
        .n_tokens
        .checked_mul(target.width)
        .ok_or_else(|| MongrelError::Runtime("hybrid KV element count overflow".into()))?;
    if !is_q8 {
        let exp_bytes = n_elements.checked_mul(2).ok_or_else(|| {
            MongrelError::Codec(mongrelkv::Error::Validation(format!(
                "{label} FP16 byte length overflow"
            )))
        })?;
        if raw.len() != exp_bytes {
            return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                "{label} FP16 byte length {} != expected {exp_bytes}",
                raw.len()
            ))));
        }
    } else {
        if !head_dim.is_multiple_of(32) || !target.width.is_multiple_of(32) {
            return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                "{label} Q8_0 head_dim ({head_dim}) must be a multiple of 32"
            ))));
        }
        let exp_bytes = (n_elements / 32)
            .checked_mul(Q8_0_BLOCK_BYTES)
            .ok_or_else(|| {
                MongrelError::Codec(mongrelkv::Error::Validation(format!(
                    "{label} Q8_0 byte length overflow"
                )))
            })?;
        if raw.len() != exp_bytes {
            return Err(MongrelError::Codec(mongrelkv::Error::Validation(format!(
                "{label} Q8_0 byte length {} != expected {exp_bytes}",
                raw.len()
            ))));
        }
    }

    let rb = target.width * target.fmt.bytes();
    let mut ops = Vec::new();
    let mut t = 0usize;
    while t < target.n_tokens {
        let p0 = phys_row(seq_slot, target.pos0 + t, &target.info, table);
        let mut run = 1usize;
        while t + run < target.n_tokens
            && phys_row(seq_slot, target.pos0 + t + run, &target.info, table) == p0 + run
        {
            run += 1;
        }
        let off = p0 * rb;
        debug_assert!(off + run * rb <= target.span);
        let elem_start = t * target.width;
        let elem_count = run * target.width;
        let bytes = if !is_q8 {
            let src = &raw[elem_start * 2..(elem_start + elem_count) * 2];
            match target.fmt {
                DType::F16 => {
                    check_f16_slice_finite(src, label)?;
                    src.to_vec()
                }
                DType::F32 => {
                    let mut out = vec![0u8; elem_count * 4];
                    for (c, d) in src
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(out.as_chunks_mut::<4>().0)
                    {
                        let bits = u16::from_le_bytes(*c);
                        if f16_is_non_finite(bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!("{label} contains non-finite FP16 value (0x{bits:04x})"),
                            )));
                        }
                        *d = f16_to_f32(bits).to_le_bytes();
                    }
                    out
                }
                DType::Bf16 => {
                    let mut out = vec![0u8; elem_count * 2];
                    for (c, d) in src
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(out.as_chunks_mut::<2>().0)
                    {
                        let bits = u16::from_le_bytes(*c);
                        if f16_is_non_finite(bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!("{label} contains non-finite FP16 value (0x{bits:04x})"),
                            )));
                        }
                        *d = Bf16::from(f16_to_f32(bits)).0.to_le_bytes();
                    }
                    out
                }
                DType::Fp8 => {
                    let mut out = vec![0u8; elem_count];
                    for (c, d) in src.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
                        let bits = u16::from_le_bytes(*c);
                        if f16_is_non_finite(bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!("{label} contains non-finite FP16 value (0x{bits:04x})"),
                            )));
                        }
                        *d = E4M3::from(f16_to_f32(bits)).0;
                    }
                    out
                }
                _ => unreachable!("KV slots require float storage"),
            }
        } else {
            let blk_start = elem_start / 32;
            let blk_count = elem_count / 32;
            let src =
                &raw[blk_start * Q8_0_BLOCK_BYTES..(blk_start + blk_count) * Q8_0_BLOCK_BYTES];
            macro_rules! encode_q8_loop {
                ($out:ident, $dst_chunks:expr, |$v:ident, $d:ident| $write:expr) => {{
                    for (blk, dst_grp) in src
                        .as_chunks::<Q8_0_BLOCK_BYTES>()
                        .0
                        .iter()
                        .zip($dst_chunks)
                    {
                        let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
                        if f16_is_non_finite(s_bits) {
                            return Err(MongrelError::Codec(mongrelkv::Error::Validation(
                                format!("{label} contains non-finite FP16 scale (0x{s_bits:04x})"),
                            )));
                        }
                        let scale = f16_to_f32(s_bits);
                        for (&raw_q, $d) in blk[2..].iter().zip(dst_grp.iter_mut()) {
                            let $v = (raw_q as i8 as f32) * scale;
                            $write;
                        }
                    }
                    $out
                }};
            }
            match target.fmt {
                DType::F32 => {
                    let mut out = vec![0u8; elem_count * 4];
                    encode_q8_loop!(
                        out,
                        out.as_chunks_mut::<4>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = v.to_le_bytes();
                        }
                    )
                }
                DType::Bf16 => {
                    let mut out = vec![0u8; elem_count * 2];
                    encode_q8_loop!(
                        out,
                        out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = Bf16::from(v).0.to_le_bytes();
                        }
                    )
                }
                DType::F16 => {
                    let mut out = vec![0u8; elem_count * 2];
                    encode_q8_loop!(
                        out,
                        out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0,
                        |v, d| {
                            *d = F16::from(v).0.to_le_bytes();
                        }
                    )
                }
                DType::Fp8 => {
                    let mut out = vec![0u8; elem_count];
                    encode_q8_loop!(out, out.as_chunks_mut::<32>().0, |v, d| {
                        *d = E4M3::from(v).0;
                    })
                }
                _ => unreachable!("KV slots require float storage"),
            }
        };
        ops.push(WriteOp {
            slot: target.slot,
            off,
            bytes,
        });
        t += run;
    }
    Ok(ops)
}

/// Fused single-pass `split_conv` validating finiteness directly into 3 LE F32 byte buffers.
fn split_conv_to_bytes(
    src: &[f32],
    hist_len: usize,
    widths: [usize; 3],
    label: &str,
) -> Result<[Vec<u8>; 3], MongrelError> {
    let total = widths[0] + widths[1] + widths[2];
    if src.len() != hist_len * total {
        return Err(MongrelError::Geometry(format!(
            "{label} conv len {} != {}",
            src.len(),
            hist_len * total
        )));
    }
    let mut a = vec![0u8; hist_len * widths[0] * 4];
    let mut b = vec![0u8; hist_len * widths[1] * 4];
    let mut c = vec![0u8; hist_len * widths[2] * 4];
    let a_chunks = a.as_chunks_mut::<4>().0;
    let b_chunks = b.as_chunks_mut::<4>().0;
    let c_chunks = c.as_chunks_mut::<4>().0;
    for tap in 0..hist_len {
        let row = &src[tap * total..(tap + 1) * total];
        let (s0, rest) = row.split_at(widths[0]);
        let (s1, s2) = rest.split_at(widths[1]);
        for (&v, d) in s0
            .iter()
            .zip(&mut a_chunks[tap * widths[0]..(tap + 1) * widths[0]])
        {
            if !v.is_finite() {
                return Err(MongrelError::Validation(format!(
                    "{label} contains non-finite value"
                )));
            }
            *d = v.to_le_bytes();
        }
        for (&v, d) in s1
            .iter()
            .zip(&mut b_chunks[tap * widths[1]..(tap + 1) * widths[1]])
        {
            if !v.is_finite() {
                return Err(MongrelError::Validation(format!(
                    "{label} contains non-finite value"
                )));
            }
            *d = v.to_le_bytes();
        }
        for (&v, d) in s2
            .iter()
            .zip(&mut c_chunks[tap * widths[2]..(tap + 1) * widths[2]])
        {
            if !v.is_finite() {
                return Err(MongrelError::Validation(format!(
                    "{label} contains non-finite value"
                )));
            }
            *d = v.to_le_bytes();
        }
    }
    Ok([a, b, c])
}

/// Fused single-pass `[H, A, B] -> [H, B, A]` transpose + finiteness validation directly to LE F32 bytes.
fn transpose_state_to_bytes(
    src: &[f32],
    heads: usize,
    a: usize,
    b: usize,
    label: &str,
    max_threads: usize,
) -> Result<Vec<u8>, MongrelError> {
    let expect = heads * a * b;
    if src.len() != expect {
        return Err(MongrelError::Geometry(format!(
            "{label} len {} != {expect}",
            src.len()
        )));
    }
    let mut dst = vec![0u8; expect * 4];
    let head_elems = a * b;
    if head_elems == 0 {
        return Ok(dst);
    }
    let non_finite = AtomicBool::new(false);
    if max_threads > 1 && heads > 1 && expect >= PARALLEL_TRANSPOSE_MIN_ELEMS {
        let mut head_jobs: Vec<(usize, &mut [[u8; 4]])> = dst
            .as_chunks_mut::<4>()
            .0
            .chunks_exact_mut(head_elems)
            .enumerate()
            .collect();
        for_each_parallel(&mut head_jobs, max_threads, |&mut (h, ref mut dst_h)| {
            let src_h = &src[h * head_elems..(h + 1) * head_elems];
            for ia in 0..a {
                if non_finite.load(Ordering::Relaxed) {
                    return;
                }
                let src_row = &src_h[ia * b..(ia + 1) * b];
                for (ib, &v) in src_row.iter().enumerate() {
                    if !v.is_finite() {
                        non_finite.store(true, Ordering::Relaxed);
                        return;
                    }
                    dst_h[ib * a + ia] = v.to_le_bytes();
                }
            }
        });
    } else {
        let dst_chunks = dst.as_chunks_mut::<4>().0;
        for h in 0..heads {
            let base = h * head_elems;
            let src_h = &src[base..base + head_elems];
            let dst_h = &mut dst_chunks[base..base + head_elems];
            for ia in 0..a {
                let src_row = &src_h[ia * b..(ia + 1) * b];
                for (ib, &v) in src_row.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(MongrelError::Validation(format!(
                            "{label} contains non-finite value"
                        )));
                    }
                    dst_h[ib * a + ia] = v.to_le_bytes();
                }
            }
        }
    }
    if non_finite.load(Ordering::Relaxed) {
        return Err(MongrelError::Validation(format!(
            "{label} contains non-finite value"
        )));
    }
    Ok(dst)
}

/// Transposes `[H, A, B]` wire state to `[H, B, A]`.
pub fn transpose_state(
    src: &[f32],
    heads: usize,
    a: usize,
    b: usize,
    label: &str,
) -> Result<Vec<f32>, MongrelError> {
    let expect = heads * a * b;
    if src.len() != expect {
        return Err(MongrelError::Geometry(format!(
            "{label} len {} != {expect}",
            src.len()
        )));
    }
    let mut dst = vec![0.0f32; expect];
    let head_elems = a * b;
    if head_elems == 0 {
        return Ok(dst);
    }
    let max_threads = host_threads(expect * 4);
    if max_threads > 1 && heads > 1 && expect >= PARALLEL_TRANSPOSE_MIN_ELEMS {
        let non_finite = AtomicBool::new(false);
        let mut head_jobs: Vec<(usize, &mut [f32])> =
            dst.chunks_exact_mut(head_elems).enumerate().collect();
        for_each_parallel(&mut head_jobs, max_threads, |&mut (h, ref mut dst_h)| {
            let src_h = &src[h * head_elems..(h + 1) * head_elems];
            for ia in 0..a {
                if non_finite.load(Ordering::Relaxed) {
                    return;
                }
                let src_row = &src_h[ia * b..(ia + 1) * b];
                for (ib, &v) in src_row.iter().enumerate() {
                    if !v.is_finite() {
                        non_finite.store(true, Ordering::Relaxed);
                        return;
                    }
                    dst_h[ib * a + ia] = v;
                }
            }
        });
        if non_finite.load(Ordering::Relaxed) {
            return Err(MongrelError::Validation(format!(
                "{label} contains non-finite value"
            )));
        }
    } else {
        for h in 0..heads {
            let base = h * head_elems;
            let src_h = &src[base..base + head_elems];
            let dst_h = &mut dst[base..base + head_elems];
            for ia in 0..a {
                let src_row = &src_h[ia * b..(ia + 1) * b];
                for (ib, &v) in src_row.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(MongrelError::Validation(format!(
                            "{label} contains non-finite value"
                        )));
                    }
                    dst_h[ib * a + ia] = v;
                }
            }
        }
    }
    Ok(dst)
}

/// Hydrates `page` atomically into `seq_slot` on `runner` starting at `page.pos_offset`.
pub fn hydrate_slot(
    runner: &mut dyn Run,
    plan: &MongrelPlan,
    seq_slot: usize,
    context: usize,
    page: &MongrelPage,
) -> Result<MongrelReport, Error> {
    hydrate_slot_from(
        runner,
        plan,
        seq_slot,
        context,
        page,
        page.pos_offset as usize,
        None,
    )
}

/// Hydrates `page` atomically into `seq_slot` on `runner` starting at logical `base_pos`.
///
/// Supports:
/// - **Full hydration** (`base_pos == page.pos_offset`): hydrates `[0..n_tokens)` into
///   `[pos_offset..pos_offset + n_tokens)` with RoPE `delta_pos = pos_offset - captured_origin`.
/// - **I4 partial-overlap slice-injection** on pure-GQA `MKKV` (`pos_offset < base_pos <= end`
///   and `!plan.has_swa()`): injects ONLY `[base_pos - pos_offset..n_tokens)` into
///   `[base_pos..end)` preserving the exact `delta_pos = pos_offset - captured_origin` (never
///   double-shifting by `base_pos - pos_offset`).
/// - **I7 bounded device hydrated cache** (optional `cache`): replays pre-encoded/rebased pages
///   via GPU D2D `KvBulkOp::CacheCopy` (or host fallback), supporting both full and sliced hits.
/// - **F2 fail-closed zero-scrub**: any mid-upload error scrubs all attempted KV/state spans back
///   to zero before returning.
pub fn hydrate_slot_from(
    runner: &mut dyn Run,
    plan: &MongrelPlan,
    seq_slot: usize,
    context: usize,
    page: &MongrelPage,
    base_pos: usize,
    mut cache: Option<&mut MongrelHydratedCache>,
) -> Result<MongrelReport, Error> {
    check_page(plan, page, context)?;
    let pos0 = page.pos_offset as usize;
    let total_tokens = page.n_tokens as usize;
    let end_pos = pos0
        .checked_add(total_tokens)
        .ok_or_else(|| MongrelError::Validation("pos_offset + n_tokens overflow".into()))?;
    let (src_start, load_tokens) = match page.format {
        PageFormat::Mkkv => {
            if base_pos < pos0 || base_pos > end_pos {
                return Err(MongrelError::Validation(format!(
                    "MKKV base_pos {base_pos} outside page span [{pos0}..={end_pos}]"
                ))
                .into());
            }
            let overlap = base_pos - pos0;
            if overlap > 0 && plan.has_swa() {
                return Err(MongrelError::Validation(
                    "partial-overlap MKKV slice-injection is unsupported on SWA/hybrid models"
                        .into(),
                )
                .into());
            }
            (overlap, total_tokens - overlap)
        }
        PageFormat::Mhsp | PageFormat::Chsp => {
            if base_pos != 0 {
                return Err(MongrelError::Validation(format!(
                    "{:?} requires base_pos == 0 (got {base_pos})",
                    page.format
                ))
                .into());
            }
            (0, total_tokens)
        }
    };

    let delta_pos = if page.format == PageFormat::Mkkv {
        i128::from(page.pos_offset) - i128::from(page.captured_origin)
    } else {
        0
    };
    let table = read_table(runner)?;
    let table_ref = table.as_deref();

    // Fast path: bounded device/host hydrated cache lookup (`I7`), supporting both full
    // hydration (`src_start == 0`) and partial-overlap slice-injection (`src_start > 0`).
    let cache_key = cache
        .as_ref()
        .map(|_| compute_hydrated_cache_key(runner, plan, page, delta_pos));
    if let (Some(c), Some(key)) = (cache.as_deref_mut(), cache_key)
        && let Some(entry) = c.get_cloned(&key)
    {
        if load_tokens == 0 && entry.delta_layers.is_empty() && entry.ssm_layers.is_empty() {
            c.hits += 1;
            if entry.device_resident {
                c.device_hits += 1;
            } else {
                c.host_hits += 1;
            }
            return Ok(MongrelReport {
                format: entry.format,
                n_tokens: entry.n_tokens,
                pos_offset: page.pos_offset,
                attn_layers: entry.attn_layers,
                skipped_swa: entry.skipped_swa,
                delta_layers: entry.delta_layers,
                ssm_layers: entry.ssm_layers,
            });
        }
        let mut runs: Vec<(usize, Slot, usize, usize)> = Vec::new();
        for layout in &entry.layouts {
            if layout.is_state {
                let tgt =
                    resolve_state_target(runner, seq_slot, layout.kept_id, layout.row_bytes / 4)?;
                runs.push((layout.byte_offset, tgt.slot, tgt.off, layout.row_bytes));
            } else {
                let (tgt_pos0, tgt_tokens, slice_off) = if entry.format == PageFormat::Mkkv {
                    (base_pos, load_tokens, src_start)
                } else {
                    (0, layout.n_tokens, 0)
                };
                if tgt_tokens == 0 {
                    continue;
                }
                let tgt = resolve_kv_target(
                    runner,
                    table_ref,
                    seq_slot,
                    (layout.kept_id, tgt_pos0, tgt_tokens),
                    layout.width,
                )?;
                let rb = layout.row_bytes;
                let mut t = 0usize;
                while t < tgt_tokens {
                    let p0 = phys_row(seq_slot, tgt_pos0 + t, &tgt.info, table_ref);
                    let mut run = 1usize;
                    while t + run < tgt_tokens
                        && phys_row(seq_slot, tgt_pos0 + t + run, &tgt.info, table_ref) == p0 + run
                    {
                        run += 1;
                    }
                    let src_off = layout.byte_offset + (slice_off + t) * rb;
                    runs.push((src_off, tgt.slot, p0 * rb, run * rb));
                    t += run;
                }
            }
        }
        if entry.device_resident {
            match runner.kv_bulk(KvBulkOp::CacheCopy { key, runs: &runs }) {
                Ok(true) => {
                    c.hits += 1;
                    c.device_hits += 1;
                    return Ok(MongrelReport {
                        format: entry.format,
                        n_tokens: entry.n_tokens,
                        pos_offset: page.pos_offset,
                        attn_layers: entry.attn_layers,
                        skipped_swa: entry.skipped_swa,
                        delta_layers: entry.delta_layers,
                        ssm_layers: entry.ssm_layers,
                    });
                }
                Ok(false) => {
                    // Device cache entry was evicted under VRAM trim; drop stale metadata and
                    // fall through to re-stage cleanly.
                    c.remove(&key);
                }
                Err(err) => {
                    let to_zero: Vec<(Slot, usize, usize)> =
                        runs.iter().map(|&(_, s, o, l)| (s, o, l)).collect();
                    zero_scrub_spans(runner, &to_zero);
                    return Err(err.into());
                }
            }
        } else if let Some(ref host_buf) = entry.host_bytes {
            let spans: Vec<(Slot, usize, &[u8])> = runs
                .iter()
                .map(|&(src_off, slot, dst_off, len)| {
                    (slot, dst_off, &host_buf[src_off..src_off + len])
                })
                .collect();
            commit_spans_or_zero_scrub(runner, &spans)?;
            c.hits += 1;
            c.host_hits += 1;
            return Ok(MongrelReport {
                format: entry.format,
                n_tokens: entry.n_tokens,
                pos_offset: page.pos_offset,
                attn_layers: entry.attn_layers,
                skipped_swa: entry.skipped_swa,
                delta_layers: entry.delta_layers,
                ssm_layers: entry.ssm_layers,
            });
        }
    }

    if let Some(c) = cache.as_deref_mut() {
        c.misses += 1;
    }

    let mut ops = Vec::new();
    let mut attn_layers = Vec::new();
    let mut skipped_swa = Vec::new();
    let mut delta_layers = Vec::new();
    let mut ssm_layers = Vec::new();
    // Contiguous logical tensor slices collected on full-page misses (`src_start == 0`) so we can
    // populate `MongrelHydratedCache` without running a second dequant/RoPE pass.
    let record_cache = cache.is_some() && src_start == 0;
    let mut cache_layouts: Vec<CachedTensorLayout> = Vec::new();
    let mut cache_chunks: Vec<Vec<u8>> = Vec::new();
    let mut cache_total_bytes = 0usize;

    match &*page.payload {
        MongrelPayload::Mkkv(mkkv) => {
            struct MkkvJob<'a> {
                target: KvSlotTarget,
                data: &'a [u8],
                scales: &'a [u8],
                quant: KvQuantKind,
                rebase: Option<(usize, RebasePlan)>,
                label: &'static str,
                result: Option<Result<Vec<WriteOp>, MongrelError>>,
            }

            let by_id: BTreeMap<u32, &MkkvLayer> = mkkv
                .layers
                .iter()
                .map(|l| (u32::from(l.layer_id), l))
                .collect();

            let mut jobs = Vec::with_capacity(mkkv.layers.len() * 2);
            let mut total_work_bytes = 0usize;
            for ml in &plan.attn {
                if ml.shared_from.is_some() {
                    continue;
                }
                let Some(&pl) = by_id.get(&ml.layer_id) else {
                    skipped_swa.push(ml.layer_id);
                    continue;
                };
                let eff_quant = pl.effective_quant(mkkv.quant);
                let width = ml.kv_heads * ml.k_head_dim;
                let k_target = resolve_kv_target(
                    runner,
                    table_ref,
                    seq_slot,
                    (ml.k_kept, base_pos, load_tokens),
                    width,
                )?;
                let v_target = resolve_kv_target(
                    runner,
                    table_ref,
                    seq_slot,
                    (ml.v_kept, base_pos, load_tokens),
                    width,
                )?;
                let rebase = if delta_pos != 0 {
                    Some((ml.k_head_dim, resolve_rebase(ml, page)?))
                } else {
                    None
                };
                total_work_bytes = total_work_bytes.saturating_add(
                    load_tokens * width * (k_target.fmt.bytes() + v_target.fmt.bytes()),
                );
                jobs.push(MkkvJob {
                    target: k_target,
                    data: &pl.k_data,
                    scales: &pl.k_scales_f16,
                    quant: eff_quant,
                    rebase,
                    label: "MKKV K",
                    result: None,
                });
                jobs.push(MkkvJob {
                    target: v_target,
                    data: &pl.v_data,
                    scales: &pl.v_scales_f16,
                    quant: eff_quant,
                    rebase: None,
                    label: "MKKV V",
                    result: None,
                });
                attn_layers.push(ml.layer_id);
            }

            let max_threads = host_threads(total_work_bytes);
            for_each_parallel(&mut jobs, max_threads, |job| {
                let rb = job.rebase.as_ref().map(|(hd, rp)| (*hd, rp, delta_pos));
                job.result = Some(stage_mkkv_tensor_slice(
                    job.target,
                    table_ref,
                    seq_slot,
                    (total_tokens, src_start),
                    (job.data, job.scales, job.quant),
                    rb,
                    job.label,
                ));
            });

            for job in jobs {
                let job_ops = job.result.expect("mkkv job ran")?;
                if record_cache && cache_total_bytes <= DEFAULT_HYDRATED_CACHE_MAX_BYTES {
                    let row_bytes = job.target.width * job.target.fmt.bytes();
                    let byte_offset = cache_total_bytes;
                    let mut len = 0usize;
                    for op in &job_ops {
                        len += op.bytes.len();
                        cache_chunks.push(op.bytes.clone());
                    }
                    cache_total_bytes = cache_total_bytes.saturating_add(len);
                    cache_layouts.push(CachedTensorLayout {
                        kept_id: job.target.kept_id,
                        byte_offset,
                        row_bytes,
                        width: job.target.width,
                        n_tokens: total_tokens,
                        is_state: false,
                    });
                }
                ops.extend(job_ops);
            }
        }
        MongrelPayload::Mhsp(mhsp) => {
            struct DeltaPayload<'a> {
                conv_raw: &'a [f32],
                st_raw: &'a [f32],
                hist_len: usize,
                conv_widths: [usize; 3],
                conv_kept: [u32; 3],
                state_kept: u32,
                conv_targets: [StateSlotTarget; 3],
                state_target: StateSlotTarget,
                value_heads: usize,
                value_dim: usize,
                key_dim: usize,
            }
            enum MhspTask<'a> {
                Delta(Box<DeltaPayload<'a>>),
                Kv {
                    target: KvSlotTarget,
                    raw: &'a [u8],
                    label: &'static str,
                },
            }
            struct MhspJob<'a> {
                task: MhspTask<'a>,
                result: Option<Result<Vec<WriteOp>, MongrelError>>,
            }

            let n_pos = mhsp.envelope.n_pos as usize;
            let is_q8 = mhsp.header.kv_type.is_q8_0();
            let head_dim = mhsp.header.head_dim;
            let mut jobs = Vec::with_capacity(mhsp.layers.len() * 2);
            let mut total_work_bytes = 0usize;
            for layer in &mhsp.layers {
                let lid = u32::from(layer.row.layer_id);
                match plan.mixers[lid as usize] {
                    MixerKind::Delta(di) => {
                        let dl = &plan.delta[di];
                        let gdn = layer.gdn.as_ref().expect("checked gdn");
                        let conv_raw = gdn.conv_state.as_ref().expect("checked conv");
                        let st_raw = gdn.state.as_ref().expect("checked state");
                        let k_w = dl.key_heads * dl.key_dim;
                        let v_w = dl.value_heads * dl.value_dim;
                        let conv_widths = [k_w, k_w, v_w];
                        let conv_targets = [
                            resolve_state_target(
                                runner,
                                seq_slot,
                                dl.conv_kept[0],
                                dl.hist_len * conv_widths[0],
                            )?,
                            resolve_state_target(
                                runner,
                                seq_slot,
                                dl.conv_kept[1],
                                dl.hist_len * conv_widths[1],
                            )?,
                            resolve_state_target(
                                runner,
                                seq_slot,
                                dl.conv_kept[2],
                                dl.hist_len * conv_widths[2],
                            )?,
                        ];
                        let state_target = resolve_state_target(
                            runner,
                            seq_slot,
                            dl.state_kept,
                            dl.value_heads * dl.value_dim * dl.key_dim,
                        )?;
                        total_work_bytes =
                            total_work_bytes.saturating_add((conv_raw.len() + st_raw.len()) * 4);
                        jobs.push(MhspJob {
                            task: MhspTask::Delta(Box::new(DeltaPayload {
                                conv_raw,
                                st_raw,
                                hist_len: dl.hist_len,
                                conv_widths,
                                conv_kept: dl.conv_kept,
                                state_kept: dl.state_kept,
                                conv_targets,
                                state_target,
                                value_heads: dl.value_heads,
                                value_dim: dl.value_dim,
                                key_dim: dl.key_dim,
                            })),
                            result: None,
                        });
                        delta_layers.push(lid);
                    }
                    MixerKind::Attn(ai) => {
                        let al = &plan.attn[ai];
                        let k_raw = layer.k_bytes.as_ref().expect("checked k");
                        let v_raw = layer.v_bytes.as_ref().expect("checked v");
                        let width = al.kv_heads * al.k_head_dim;
                        let k_target = resolve_kv_target(
                            runner,
                            table_ref,
                            seq_slot,
                            (al.k_kept, 0, n_pos),
                            width,
                        )?;
                        let v_target = resolve_kv_target(
                            runner,
                            table_ref,
                            seq_slot,
                            (al.v_kept, 0, n_pos),
                            width,
                        )?;
                        total_work_bytes = total_work_bytes.saturating_add(
                            n_pos * width * (k_target.fmt.bytes() + v_target.fmt.bytes()),
                        );
                        jobs.push(MhspJob {
                            task: MhspTask::Kv {
                                target: k_target,
                                raw: k_raw,
                                label: "MHSP QSA K",
                            },
                            result: None,
                        });
                        jobs.push(MhspJob {
                            task: MhspTask::Kv {
                                target: v_target,
                                raw: v_raw,
                                label: "MHSP QSA V",
                            },
                            result: None,
                        });
                        attn_layers.push(lid);
                    }
                    MixerKind::Ssm(_) => unreachable!("checked in check_mhsp"),
                }
            }

            let max_threads = host_threads(total_work_bytes);
            let inner_threads = if jobs.len() <= 1 { max_threads } else { 1 };
            for_each_parallel(&mut jobs, max_threads, |job| {
                job.result = Some(match &job.task {
                    MhspTask::Delta(d) => (|| -> Result<Vec<WriteOp>, MongrelError> {
                        let parts =
                            split_conv_to_bytes(d.conv_raw, d.hist_len, d.conv_widths, "MHSP")?;
                        let tr_bytes = transpose_state_to_bytes(
                            d.st_raw,
                            d.value_heads,
                            d.value_dim,
                            d.key_dim,
                            "MHSP GDN state",
                            inner_threads,
                        )?;
                        debug_assert_eq!(tr_bytes.len(), d.state_target.expected_f32s * 4);
                        let mut out = Vec::with_capacity(4);
                        for (tgt, bytes) in d.conv_targets.into_iter().zip(parts) {
                            debug_assert_eq!(bytes.len(), tgt.expected_f32s * 4);
                            out.push(WriteOp {
                                slot: tgt.slot,
                                off: tgt.off,
                                bytes,
                            });
                        }
                        out.push(WriteOp {
                            slot: d.state_target.slot,
                            off: d.state_target.off,
                            bytes: tr_bytes,
                        });
                        Ok(out)
                    })(),
                    &MhspTask::Kv { target, raw, label } => stage_hybrid_kv_tensor(
                        target, table_ref, seq_slot, raw, is_q8, head_dim, label,
                    ),
                });
            });

            for job in jobs {
                let job_ops = job.result.expect("mhsp job ran")?;
                if record_cache && cache_total_bytes <= DEFAULT_HYDRATED_CACHE_MAX_BYTES {
                    match &job.task {
                        MhspTask::Delta(d) => {
                            let kept_ids =
                                [d.conv_kept[0], d.conv_kept[1], d.conv_kept[2], d.state_kept];
                            for (op, kept_id) in job_ops.iter().zip(kept_ids) {
                                let byte_offset = cache_total_bytes;
                                let len = op.bytes.len();
                                cache_chunks.push(op.bytes.clone());
                                cache_total_bytes = cache_total_bytes.saturating_add(len);
                                cache_layouts.push(CachedTensorLayout {
                                    kept_id,
                                    byte_offset,
                                    row_bytes: len,
                                    width: len / 4,
                                    n_tokens: 1,
                                    is_state: true,
                                });
                            }
                        }
                        &MhspTask::Kv { target, .. } => {
                            let row_bytes = target.width * target.fmt.bytes();
                            let byte_offset = cache_total_bytes;
                            let mut len = 0usize;
                            for op in &job_ops {
                                len += op.bytes.len();
                                cache_chunks.push(op.bytes.clone());
                            }
                            cache_total_bytes = cache_total_bytes.saturating_add(len);
                            cache_layouts.push(CachedTensorLayout {
                                kept_id: target.kept_id,
                                byte_offset,
                                row_bytes,
                                width: target.width,
                                n_tokens: target.n_tokens,
                                is_state: false,
                            });
                        }
                    }
                }
                ops.extend(job_ops);
            }
        }
        MongrelPayload::Chsp(chsp) => {
            struct SsmPayload<'a> {
                conv_raw: &'a [f32],
                st_raw: &'a [f32],
                hist_len: usize,
                conv_widths: [usize; 3],
                conv_kept: [u32; 3],
                state_kept: u32,
                conv_targets: [StateSlotTarget; 3],
                state_target: StateSlotTarget,
                heads: usize,
                head_dim: usize,
                state_size: usize,
            }
            enum ChspTask<'a> {
                Ssm(Box<SsmPayload<'a>>),
                Kv {
                    target: KvSlotTarget,
                    raw: &'a [u8],
                    label: &'static str,
                },
            }
            struct ChspJob<'a> {
                task: ChspTask<'a>,
                result: Option<Result<Vec<WriteOp>, MongrelError>>,
            }

            let n_pos = chsp.envelope.n_pos as usize;
            let is_q8 = chsp.header.kv_type.is_q8_0();
            let head_dim = chsp.header.head_dim;
            let own_attn: Vec<&AttnLayer> = plan
                .attn
                .iter()
                .filter(|l| l.shared_from.is_none())
                .collect();
            let mut jobs = Vec::with_capacity(chsp.mamba_layers.len() + own_attn.len() * 2);
            let mut total_work_bytes = 0usize;

            for (sl, ml) in plan.ssm.iter().zip(&chsp.mamba_layers) {
                let x_w = sl.heads * sl.head_dim;
                let g_w = sl.groups * sl.state_size;
                let conv_widths = [x_w, g_w, g_w];
                let conv_targets = [
                    resolve_state_target(
                        runner,
                        seq_slot,
                        sl.conv_kept[0],
                        sl.hist_len * conv_widths[0],
                    )?,
                    resolve_state_target(
                        runner,
                        seq_slot,
                        sl.conv_kept[1],
                        sl.hist_len * conv_widths[1],
                    )?,
                    resolve_state_target(
                        runner,
                        seq_slot,
                        sl.conv_kept[2],
                        sl.hist_len * conv_widths[2],
                    )?,
                ];
                let state_target = resolve_state_target(
                    runner,
                    seq_slot,
                    sl.state_kept,
                    sl.heads * sl.head_dim * sl.state_size,
                )?;
                total_work_bytes =
                    total_work_bytes.saturating_add((ml.conv_state.len() + ml.ssm_state.len()) * 4);
                jobs.push(ChspJob {
                    task: ChspTask::Ssm(Box::new(SsmPayload {
                        conv_raw: &ml.conv_state,
                        st_raw: &ml.ssm_state,
                        hist_len: sl.hist_len,
                        conv_widths,
                        conv_kept: sl.conv_kept,
                        state_kept: sl.state_kept,
                        conv_targets,
                        state_target,
                        heads: sl.heads,
                        head_dim: sl.head_dim,
                        state_size: sl.state_size,
                    })),
                    result: None,
                });
                ssm_layers.push(sl.layer_id);
            }

            for (al, pl) in own_attn.into_iter().zip(&chsp.attn_layers) {
                let width = al.kv_heads * al.k_head_dim;
                let k_target =
                    resolve_kv_target(runner, table_ref, seq_slot, (al.k_kept, 0, n_pos), width)?;
                let v_target =
                    resolve_kv_target(runner, table_ref, seq_slot, (al.v_kept, 0, n_pos), width)?;
                total_work_bytes = total_work_bytes
                    .saturating_add(n_pos * width * (k_target.fmt.bytes() + v_target.fmt.bytes()));
                jobs.push(ChspJob {
                    task: ChspTask::Kv {
                        target: k_target,
                        raw: &pl.k_bytes,
                        label: "CHSP attn K",
                    },
                    result: None,
                });
                jobs.push(ChspJob {
                    task: ChspTask::Kv {
                        target: v_target,
                        raw: &pl.v_bytes,
                        label: "CHSP attn V",
                    },
                    result: None,
                });
                attn_layers.push(al.layer_id);
            }

            let max_threads = host_threads(total_work_bytes);
            let inner_threads = if jobs.len() <= 1 { max_threads } else { 1 };
            for_each_parallel(&mut jobs, max_threads, |job| {
                job.result = Some(match &job.task {
                    ChspTask::Ssm(s) => (|| -> Result<Vec<WriteOp>, MongrelError> {
                        let parts =
                            split_conv_to_bytes(s.conv_raw, s.hist_len, s.conv_widths, "CHSP")?;
                        let tr_bytes = transpose_state_to_bytes(
                            s.st_raw,
                            s.heads,
                            s.head_dim,
                            s.state_size,
                            "CHSP SSM state",
                            inner_threads,
                        )?;
                        debug_assert_eq!(tr_bytes.len(), s.state_target.expected_f32s * 4);
                        let mut out = Vec::with_capacity(4);
                        for (tgt, bytes) in s.conv_targets.into_iter().zip(parts) {
                            debug_assert_eq!(bytes.len(), tgt.expected_f32s * 4);
                            out.push(WriteOp {
                                slot: tgt.slot,
                                off: tgt.off,
                                bytes,
                            });
                        }
                        out.push(WriteOp {
                            slot: s.state_target.slot,
                            off: s.state_target.off,
                            bytes: tr_bytes,
                        });
                        Ok(out)
                    })(),
                    &ChspTask::Kv { target, raw, label } => stage_hybrid_kv_tensor(
                        target, table_ref, seq_slot, raw, is_q8, head_dim, label,
                    ),
                });
            });

            for job in jobs {
                let job_ops = job.result.expect("chsp job ran")?;
                if record_cache && cache_total_bytes <= DEFAULT_HYDRATED_CACHE_MAX_BYTES {
                    match &job.task {
                        ChspTask::Ssm(s) => {
                            let kept_ids =
                                [s.conv_kept[0], s.conv_kept[1], s.conv_kept[2], s.state_kept];
                            for (op, kept_id) in job_ops.iter().zip(kept_ids) {
                                let byte_offset = cache_total_bytes;
                                let len = op.bytes.len();
                                cache_chunks.push(op.bytes.clone());
                                cache_total_bytes = cache_total_bytes.saturating_add(len);
                                cache_layouts.push(CachedTensorLayout {
                                    kept_id,
                                    byte_offset,
                                    row_bytes: len,
                                    width: len / 4,
                                    n_tokens: 1,
                                    is_state: true,
                                });
                            }
                        }
                        &ChspTask::Kv { target, .. } => {
                            let row_bytes = target.width * target.fmt.bytes();
                            let byte_offset = cache_total_bytes;
                            let mut len = 0usize;
                            for op in &job_ops {
                                len += op.bytes.len();
                                cache_chunks.push(op.bytes.clone());
                            }
                            cache_total_bytes = cache_total_bytes.saturating_add(len);
                            cache_layouts.push(CachedTensorLayout {
                                kept_id: target.kept_id,
                                byte_offset,
                                row_bytes,
                                width: target.width,
                                n_tokens: target.n_tokens,
                                is_state: false,
                            });
                        }
                    }
                }
                ops.extend(job_ops);
            }
        }
    }

    // Commit all validated writes atomically, zero-scrubbing attempted spans on error (`F2`).
    let spans: Vec<(Slot, usize, &[u8])> = ops
        .iter()
        .map(|w| (w.slot, w.off, w.bytes.as_slice()))
        .collect();
    commit_spans_or_zero_scrub(runner, &spans)?;

    // Populate the bounded device/host hydrated cache on full-page miss (`I7`).
    if let (Some(c), Some(key)) = (cache, cache_key)
        && record_cache
        && cache_total_bytes > 0
        && cache_total_bytes <= c.max_bytes
    {
        let mut packed = Vec::with_capacity(cache_total_bytes);
        for chunk in cache_chunks {
            packed.extend_from_slice(&chunk);
        }
        let device_resident = matches!(
            runner.kv_bulk(KvBulkOp::CachePut {
                key,
                bytes: &packed,
            }),
            Ok(true)
        );
        let host_bytes = (!device_resident).then(|| Arc::<[u8]>::from(packed));
        c.insert(
            key,
            CachedHydratedEntry {
                format: page.format,
                n_tokens: page.n_tokens,
                attn_layers: attn_layers.clone(),
                skipped_swa: skipped_swa.clone(),
                delta_layers: delta_layers.clone(),
                ssm_layers: ssm_layers.clone(),
                layouts: cache_layouts,
                total_bytes: cache_total_bytes,
                device_resident,
                host_bytes,
            },
        );
    }

    let format = page.format;
    debug_assert!(matches!(
        format,
        PageFormat::Mkkv | PageFormat::Mhsp | PageFormat::Chsp
    ));
    Ok(MongrelReport {
        format,
        n_tokens: page.n_tokens,
        pos_offset: page.pos_offset,
        attn_layers,
        skipped_swa,
        delta_layers,
        ssm_layers,
    })
}
