//! On-disk row encodings and decoders for host PLE tables.

use std::io;
use tessera_graph::{Bf16, E4M3};
use tessera_kv::file_at::{FileExt, RangeCache, read_direct_at};
pub use tessera_kv::ple_io::PleShard;
pub(super) use tessera_kv::ple_io::pad_tail;
use tessera_mem::trellis::{self, Codebook};

/// Maximum launch rows eligible for decode head-sharding.
pub const HEAD_SHARD_MAX_ROWS: usize = 256;
pub(super) const DIRECT_MIN_BYTES: u64 = 1 << 30;
const SCALE_RAM_CAP: u64 = 2_684_354_560;
const FULL_SCALE_CAP: u64 = 8_589_934_592;

/// Column and row scales for a row-trellis PLE table.
#[derive(Clone, Debug)]
pub struct TrellisScales {
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
}

/// Standard QLoRA NF4 16-level quantization codebook.
pub(super) const NF4_LUT: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_036,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// On-disk row encoding for a PLE table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PleRowFormat {
    /// Unscaled little-endian F32 values (`row_dim * 4` bytes/row).
    F32,
    /// Unscaled little-endian BF16 values (`row_dim * 2` bytes/row).
    Bf16,
    /// FP8 E4M3 values (`row_dim` bytes/row) with one global scale.
    Fp8(f32),
    /// Per-row BF16-scaled FP8 E4M3 padded to `stride` bytes.
    Fp8RowScale { stride: usize },
    /// Per-row BF16-scaled NF4 nibbles padded to `stride` bytes.
    Nf4RowScale { stride: usize },
    /// Split FP8 E4M3 codes with per-32 E8M0 scales.
    Fp8E8m0Group32,
    /// Row-trellis codes with external `suh` and `svh` scales.
    RowTrellis { k: u32, codebook: Codebook },
}

impl PleRowFormat {
    /// On-disk byte stride per row for `row_dim` elements.
    pub fn disk_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::F32 => row_dim * 4,
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) | Self::Fp8E8m0Group32 => row_dim,
            Self::Fp8RowScale { stride } | Self::Nf4RowScale { stride } => stride,
            Self::RowTrellis { k, codebook } => {
                trellis::row_bytes(k, codebook, row_dim).unwrap_or(0)
            }
        }
    }

    /// On-disk scale byte stride per row when stored separately.
    pub fn scale_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::Fp8E8m0Group32 => row_dim / 32,
            _ => 0,
        }
    }

    pub(super) fn cache_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::Fp8RowScale { .. } => row_dim + 2,
            Self::Nf4RowScale { .. } => row_dim / 2 + 2,
            Self::Fp8E8m0Group32 => row_dim + row_dim / 32,
            _ => self.disk_bytes(row_dim),
        }
    }

    pub(super) fn validate(self, row_dim: usize) -> Option<String> {
        match self {
            Self::F32 | Self::Bf16 => None,
            Self::Fp8(s) => (!s.is_finite()).then(|| "FP8 scale must be finite".into()),
            Self::Fp8RowScale { stride } => {
                (stride < row_dim + 2).then(|| format!("row stride {stride} < {}", row_dim + 2))
            }
            Self::Nf4RowScale { stride } if !row_dim.is_multiple_of(2) => {
                let _ = stride;
                Some(format!("NF4 row_dim {row_dim} must be even"))
            }
            Self::Nf4RowScale { stride } => (stride < row_dim / 2 + 2)
                .then(|| format!("NF4 stride {stride} < {}", row_dim / 2 + 2)),
            Self::Fp8E8m0Group32 => (!row_dim.is_multiple_of(32))
                .then(|| format!("FP8 E8M0 row_dim {row_dim} must divide by 32")),
            Self::RowTrellis { k, codebook } => trellis::row_bytes(k, codebook, row_dim)
                .is_none()
                .then(|| format!("invalid row-trellis K{k} {codebook:?} width {row_dim}")),
        }
    }

    pub(super) fn decode(self, row_dim: usize, raw: &[u8], fp8_scale: f32, dst: &mut [f32]) {
        match self {
            Self::F32 => {
                let (quads, _) = raw[..row_dim * 4].as_chunks::<4>();
                for (o, b) in dst.iter_mut().zip(quads) {
                    *o = f32::from_le_bytes(*b);
                }
            }
            Self::Bf16 => {
                let (pairs, _) = raw[..row_dim * 2].as_chunks::<2>();
                for (o, b) in dst.iter_mut().zip(pairs) {
                    *o = f32::from(Bf16(u16::from_le_bytes(*b)));
                }
            }
            Self::Fp8(_) | Self::Fp8RowScale { .. } => {
                let scale = match self {
                    Self::Fp8RowScale { .. } => {
                        f32::from(Bf16(u16::from_le_bytes([raw[row_dim], raw[row_dim + 1]])))
                    }
                    _ => fp8_scale,
                };
                for (o, &b) in dst.iter_mut().zip(&raw[..row_dim]) {
                    *o = f32::from(E4M3(b)) * scale;
                }
            }
            Self::Nf4RowScale { .. } => {
                // Little-endian BF16 scale sits at byte offset `row_dim / 2`.
                let half = row_dim / 2;
                let sb = [raw[half], raw[half + 1]];
                let scale = f32::from(Bf16(u16::from_le_bytes(sb)));
                let (pairs, _) = dst[..row_dim].as_chunks_mut::<2>();
                // Low nibble is even index, high nibble is odd index.
                for (pair, &byte) in pairs.iter_mut().zip(&raw[..half]) {
                    pair[0] = NF4_LUT[(byte & 0x0F) as usize] * scale;
                    pair[1] = NF4_LUT[(byte >> 4) as usize] * scale;
                }
            }
            Self::Fp8E8m0Group32 => {
                let (codes, scales) = raw.split_at(row_dim);
                decode_fp8_e8m0(codes, scales, &mut dst[..row_dim]);
            }
            Self::RowTrellis { .. } => unreachable!("row trellis needs scales"),
        }
    }
}

/// Decodes FP8 E4M3 codes with per-32 E8M0 scales.
pub(super) fn decode_fp8_e8m0(codes: &[u8], scales: &[u8], dst: &mut [f32]) {
    let ((out_blks, _), (code_blks, _)) = (dst.as_chunks_mut::<32>(), codes.as_chunks::<32>());
    for ((ob, cb), &sb) in out_blks.iter_mut().zip(code_blks).zip(scales) {
        let scale = match sb {
            255 => f32::NAN,
            0 => f32::from_bits(0x0040_0000),
            b => f32::from_bits((b as u32) << 23),
        };
        let norm = (10..255).contains(&sb);
        for (o, &c) in ob.iter_mut().zip(cb) {
            let v = f32::from(E4M3(c)) * scale;
            *o = if norm { v } else { f32::from(Bf16::from(v)) };
        }
    }
}

/// Minimum decoded floats before fanning out across worker threads.
pub(super) const PAR_DECODE_ELEMS: usize = 524_288;
const MAX_DECODE_THREADS: usize = 16;

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: Callers guarantee disjoint `[dst_off..dst_off + dim]` output slices.
unsafe impl Send for OutPtr {}
// SAFETY: Each item writes its own disjoint output slice.
unsafe impl Sync for OutPtr {}

fn decode_threads(items: usize, dim: usize) -> usize {
    if items.saturating_mul(dim) < PAR_DECODE_ELEMS {
        return 1;
    }
    let avail = std::thread::available_parallelism().map_or(1, usize::from);
    avail
        .min(MAX_DECODE_THREADS)
        .min(items.div_ceil(256))
        .max(1)
}

pub(super) fn decode_hits_par(
    t: &super::TableReader,
    hits: &[(u64, usize, usize)],
    out: &mut [f32],
) {
    let (dim, cb, nt) = (
        t.row_dim,
        t.cache_bytes,
        decode_threads(hits.len(), t.row_dim),
    );
    let one = |row_id: u64, off: usize, dst: &mut [f32]| {
        let sc = if t.has_shard_scales {
            t.shards[t.shard_for(row_id)].fp8_scale
        } else {
            t.uniform_scale
        };
        t.decode(row_id, &t.data[off..off + cb], sc, dst);
    };
    if nt <= 1 {
        for &(id, off, d) in hits {
            one(id, off, &mut out[d..d + dim]);
        }
        return;
    }
    for &(_, _, d) in hits {
        assert!(d + dim <= out.len(), "PLE hit output out of bounds");
    }
    let ptr = OutPtr(out.as_mut_ptr());
    std::thread::scope(|s| {
        for part in hits.chunks(hits.len().div_ceil(nt)) {
            s.spawn(move || {
                let p = ptr;
                for &(id, off, d) in part {
                    // SAFETY: Disjoint `d..d + dim` bounds-checked above.
                    one(id, off, unsafe {
                        std::slice::from_raw_parts_mut(p.0.add(d), dim)
                    });
                }
            });
        }
    });
}

pub(super) fn decode_misses_par(t: &super::TableReader, out: &mut [f32]) {
    let (dim, rb, sb) = (t.row_dim, t.disk_bytes as u64, t.scale_bytes as u64);
    let nt = decode_threads(t.misses.len(), dim);
    let one = |s: &super::ShardSpan, id: u64, rel: usize, dr: u64, sc: f32, dst: &mut [f32]| {
        if matches!(t.cfg.format, PleRowFormat::Fp8E8m0Group32) {
            let sp = if s.scale_bytes > 0 {
                let o = s.scale_buf_off + (dr * sb) as usize;
                &t.scale_buf[o..o + t.scale_bytes]
            } else {
                t.scale_cache
                    .as_ref()
                    .and_then(|c| c.get(id, t.scale_bytes))
                    .expect("PLE scale")
            };
            decode_fp8_e8m0(&t.read_buf[rel..rel + t.disk_bytes], sp, dst);
        } else {
            t.decode(id, &t.read_buf[rel..rel + t.cache_bytes], sc, dst);
        }
    };
    if nt <= 1 {
        for s in &t.spans {
            let (st, en, bo) = (s.span.start, s.span.end, s.span.buf_off);
            let (r0, sc) = (t.misses[st].0, t.shards[s.shard_idx].fp8_scale);
            for &(id, d) in &t.misses[st..en] {
                one(
                    s,
                    id,
                    bo + ((id - r0) * rb) as usize,
                    id - r0,
                    sc,
                    &mut out[d..d + dim],
                );
            }
        }
        return;
    }
    for &(_, d) in &t.misses {
        assert!(d + dim <= out.len(), "PLE miss output out of bounds");
    }
    let (ptr, per, mut cur, mut acc) =
        (OutPtr(out.as_mut_ptr()), t.misses.len().div_ceil(nt), 0, 0);
    let mut ranges = Vec::with_capacity(nt);
    for (si, s) in t.spans.iter().enumerate() {
        acc += s.span.end - s.span.start;
        if acc >= per || si + 1 == t.spans.len() {
            ranges.push(cur..si + 1);
            (cur, acc) = (si + 1, 0);
        }
    }
    std::thread::scope(|sc_t| {
        for range in ranges {
            sc_t.spawn(move || {
                let p = ptr;
                for s in &t.spans[range] {
                    let (st, en, bo) = (s.span.start, s.span.end, s.span.buf_off);
                    let (r0, sc) = (t.misses[st].0, t.shards[s.shard_idx].fp8_scale);
                    for &(id, d) in &t.misses[st..en] {
                        // SAFETY: Disjoint `d..d + dim` bounds-checked above.
                        let dst = unsafe { std::slice::from_raw_parts_mut(p.0.add(d), dim) };
                        one(s, id, bo + ((id - r0) * rb) as usize, id - r0, sc, dst);
                    }
                }
            });
        }
    });
}

/// Validates shard extents and returns required rows.
pub(super) fn check_shards(
    shards: &[PleShard],
    format: PleRowFormat,
    row_dim: usize,
    offsets: &[i64],
    vocab_sizes: &[i64],
) -> Result<u64, String> {
    let (disk, scale) = (
        format.disk_bytes(row_dim) as u64,
        format.scale_bytes(row_dim) as u64,
    );
    let is_fp8 = matches!(format, PleRowFormat::Fp8(_));
    tessera_kv::ple_io::check_shards(shards, disk, scale, is_fp8, offsets, vocab_sizes)
}

/// Writes a small single-table BF16 PLE fixture into `dir`.
pub fn ple_table_in(dir: &std::path::Path) -> (std::path::PathBuf, super::PleConfig) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!("ple-{id}.bin"));
    let rows = 128usize;
    let row_dim = 1usize;
    let mut bytes = Vec::with_capacity(rows * row_dim * 2);
    for r in 0..rows {
        let v = ((r as f32) * 0.037).sin() * 0.2;
        bytes.extend_from_slice(&Bf16::from(v).0.to_le_bytes());
    }
    std::fs::write(&path, &bytes).unwrap();
    let table = super::PleTable {
        shards: vec![PleShard::new(path.clone(), 0, rows as u64)],
        format: PleRowFormat::Bf16,
        multipliers: vec![100003, 200003, 300007],
        offsets: (0..16).map(|h| h * 8).collect(),
        vocab_sizes: vec![8; 16],
        token_map: None,
        row_dim: None,
        cache_rows: None,
        trellis: None,
    };
    (path, super::PleConfig::single(table, 15, row_dim, 64))
}

/// Writes `n_tables` Engram PLE tables into `dir`.
pub fn engram_tables(dir: &std::path::Path, n_tables: usize) -> super::PleConfig {
    std::fs::create_dir_all(dir).unwrap();
    let row_dim = 4usize;
    let stride = 128usize;
    let heads = 4usize;
    let vocab_sizes = vec![7i64, 11, 13, 17];
    let mut offsets = Vec::with_capacity(heads);
    let mut total_rows = 0i64;
    for &v in &vocab_sizes {
        offsets.push(total_rows);
        total_rows += v;
    }
    let mut tables = Vec::with_capacity(n_tables);
    for t in 0..n_tables {
        let path = dir.join(format!("engram_{t}.bin"));
        let mut raw = vec![0u8; total_rows as usize * stride];
        for r in 0..total_rows as usize {
            let off = r * stride;
            let scale = Bf16::from(0.05 + (r % 7) as f32 * 0.02 + t as f32 * 0.01);
            for d in 0..row_dim {
                let v = (((r * 13 + d * 5 + t * 3) % 29) as f32 - 14.0) * 0.25;
                raw[off + d] = E4M3::from(v).0;
            }
            raw[off + row_dim..off + row_dim + 2].copy_from_slice(&scale.0.to_le_bytes());
        }
        std::fs::write(&path, &raw).unwrap();
        let token_map: Vec<i32> = (0..32).map(|i| (i * 3 + t as i32) % 23).collect();
        tables.push(super::PleTable {
            shards: vec![PleShard::new(path, 0, total_rows as u64)],
            format: PleRowFormat::Fp8RowScale { stride },
            multipliers: vec![101 + t as i64 * 2, 211 + t as i64 * 2, 307 + t as i64 * 2],
            offsets: offsets.clone(),
            vocab_sizes: vocab_sizes.clone(),
            token_map: Some(token_map),
            row_dim: None,
            cache_rows: None,
            trellis: None,
        });
    }
    super::PleConfig {
        tables,
        pad_token: 31,
        stop_at_eos: false,
        row_dim,
        cache_rows: 16,
    }
}

/// Reads one span using `O_DIRECT` when attached, else buffered I/O.
pub(super) fn read_span(m: &super::pool::MultiSpan) -> io::Result<()> {
    // SAFETY: Caller keeps files alive and buffer slices disjoint.
    let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
    match m.direct {
        // SAFETY: Direct file handle outlives `read_multi`.
        Some(df) => read_direct_at(unsafe { &*df }, m.at, dst),
        // SAFETY: Buffered file handle outlives `read_multi`.
        None => unsafe { &*m.file }.read_exact_at(dst, m.at),
    }
}

impl super::PleStore {
    /// Configures rank-owned head sharding and loads owned scale tables.
    pub fn set_rank_shard(&mut self, rank: usize, world: usize) {
        let inner = self.state.reclaim(self.bg.as_ref());
        let ok = world > 1
            && rank < world
            && !inner.tables.is_empty()
            && inner
                .tables
                .iter()
                .all(|t| t.cfg.heads() >= world && t.cfg.heads().is_multiple_of(world));
        inner.shard = ok.then_some((rank, world));
        self.head_meta = inner
            .tables
            .iter()
            .map(|t| (t.cfg.heads(), t.row_dim))
            .collect();
        self.can_shard = ok;
        let sum = |r, w| {
            inner.tables.iter().try_fold(0u64, |a, t| {
                a.checked_add(RangeCache::strided_bytes(
                    &t.cfg.vocab_sizes,
                    t.scale_bytes,
                    r,
                    w,
                )?)
            })
        };
        let full = ok
            && sum(0, 1).is_some_and(|n| {
                n > 0
                    && n <= FULL_SCALE_CAP
                    && tessera_kv::mem_available().is_some_and(|m| m / 12 >= n)
            });
        let span = if full { (0, 1) } else { (rank, world) };
        if !ok || (!full && !sum(rank, world).is_some_and(|n| n > 0 && n <= SCALE_RAM_CAP)) {
            return;
        }
        for t in &mut inner.tables {
            if t.scale_bytes == 0 {
                continue;
            }
            let sh: Vec<_> = t
                .shards
                .iter()
                .map(|s| (s.row_start, s.row_end, s.file_idx, s.scale_offset))
                .collect();
            let heads = (t.cfg.offsets.as_slice(), t.cfg.vocab_sizes.as_slice());
            t.scale_cache =
                RangeCache::load_strided(&t.files, &sh, heads, t.scale_bytes, span).ok();
        }
    }

    /// Whether decode head-sharding is enabled across `world` ranks.
    pub fn can_head_shard(&self, world: usize) -> bool {
        self.can_shard
            && world > 1
            && self
                .head_meta
                .iter()
                .all(|&(h, _)| h >= world && h.is_multiple_of(world))
    }

    /// Per-table `(heads, row_dim)` metadata and total `embed_dim`.
    pub fn shard_layout(&self) -> (&[(usize, usize)], usize) {
        (&self.head_meta, self.embed_dim)
    }

    /// Fills this rank's owned head shard as `f32` values.
    pub fn fill_head_shard(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        rank: usize,
        world: usize,
    ) -> io::Result<Vec<f32>> {
        self.last_warm.clear();
        self.state
            .reclaim(self.bg.as_ref())
            .fill_vec(rows, filled, None, None, Some((rank, world)))
    }
}

pub(super) fn hash_all_tables<'a>(
    tables: impl IntoIterator<Item = &'a super::PleTable>,
    history: &[i32],
    pad_token: i32,
    stop_at_eos: bool,
    ids: &mut [u64],
) {
    let mut off = 0;
    for table in tables {
        let heads = table.heads();
        tessera_kv::ple_io::hash_token(
            &table.multipliers,
            &table.offsets,
            &table.vocab_sizes,
            table.token_map.as_deref(),
            history,
            (pad_token, stop_at_eos),
            &mut ids[off..off + heads],
        );
        off += heads;
    }
}
