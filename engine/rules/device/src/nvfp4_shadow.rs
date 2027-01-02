//! Shared Blackwell persistent NVFP4 large-M launch planning.

use crate::{Backend, cuda_source_with, needs};
use tessera_lower::{Load, Needs, Ops, Shape, Source};

/// Minimum token rows to engage large-M or small-tail kernels.
pub const LM_MIN_ROWS: usize = 65;
const SHADOW_LM_MIN_ROWS: usize = 257;
const LM_TAIL_MAX_ROWS: usize = 256;
/// Minimum output columns to amortize persistent warp-specialization.
pub const LM_MIN_N: usize = 512;
pub const LM_MIN_TILES: usize = 16;
const LM_MIN_TAIL_TILES: usize = 32;
/// Dynamic SMEM sizes matching `nvfp4_large_m.cu`.
const LM_SMEM_STD: usize = 90_752;
const LM_SMEM_STREAM: usize = 94_336;
const LM_SMEM_TAIL: usize = 47_232;
pub const LM_THREADS: usize = 384;
pub const LM_TAIL_THREADS: usize = 256;

/// Returns whether `chip` is a Blackwell `sm_120`/`sm_121` target.
pub fn is_blackwell(chip: &str) -> bool {
    matches!(chip, "sm_120" | "sm_120a" | "sm_121" | "sm_121a")
}

/// Counts 256x128 large-M output tiles.
pub fn tile_count(m: usize, n: usize) -> usize {
    m.div_ceil(256).saturating_mul(n.div_ceil(128))
}

fn tail_tile_count(m: usize, n: usize) -> usize {
    m.div_ceil(128).saturating_mul(n.div_ceil(64))
}

fn use_tail_128x64(m: usize) -> bool {
    (LM_MIN_ROWS..=LM_TAIL_MAX_ROWS).contains(&m)
}

/// Checks Blackwell large-M alignment and tile-count floors.
pub fn use_tiled_align(chip: &str, m: usize, k: usize, scale: Option<f32>, n: usize) -> bool {
    let (tiles, min_tiles) = if use_tail_128x64(m) {
        (tail_tile_count(m, n), LM_MIN_TAIL_TILES)
    } else {
        (tile_count(m, n), LM_MIN_TILES)
    };
    is_blackwell(chip)
        && scale.is_some()
        && m >= LM_MIN_ROWS
        && n >= LM_MIN_N
        && k.is_multiple_of(64)
        && tiles >= min_tiles
}

/// Streams weights on small-L2 parts so activations stay resident.
pub fn stream_weights(m: usize, k: usize, units: usize) -> bool {
    k >= 12_288 && m <= 2048 && units <= 64
}

/// Dynamic shared memory bytes for `tessera_nvfp4_pack_dyn`.
pub fn pack_dyn_smem(k: usize, x_bf16: bool, a4: bool) -> usize {
    if !a4 {
        return 0;
    }
    if x_bf16 {
        if (4097..=8192).contains(&k) {
            k.div_ceil(8) * 16
        } else {
            0
        }
    } else if (2049..=8192).contains(&k) {
        k.div_ceil(4) * 16
    } else {
        0
    }
}

/// Launch parameters for persistent NVFP4 large-M GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LargeMCfg {
    pub stream_w: bool,
    pub tail: bool,
    pub ctas: usize,
}

impl LargeMCfg {
    /// Plans a persistent large-M or small-tail launch when eligible.
    pub fn plan(
        chip: &str,
        units: usize,
        m: usize,
        n: usize,
        k: usize,
        scale: Option<f32>,
    ) -> Option<Self> {
        if !use_tiled_align(chip, m, k, scale, n) {
            return None;
        }
        let tail = use_tail_128x64(m);
        let tiles = if tail {
            tail_tile_count(m, n)
        } else {
            tile_count(m, n)
        };
        u32::try_from(tiles).ok()?;
        let sms = units.max(1);
        let ctas = if tail {
            tiles.min(sms.saturating_mul(2))
        } else {
            tiles.min(sms)
        };
        i32::try_from(ctas).ok()?;
        Some(Self {
            stream_w: tail || stream_weights(m, k, sms),
            tail,
            ctas,
        })
    }

    /// Plans dense FP4 shadow large-M or tail launches.
    pub fn plan_shadow(chip: &str, units: usize, m: usize, n: usize, k: usize) -> Option<Self> {
        if !is_blackwell(chip) || m < SHADOW_LM_MIN_ROWS || n < LM_MIN_N || !k.is_multiple_of(64) {
            return None;
        }
        let large_tiles = tile_count(m, n);
        if large_tiles < LM_MIN_TILES {
            return None;
        }
        let sms = units.max(1);
        let tail_tiles = tail_tile_count(m, n);
        let large_work = 4usize.saturating_mul(large_tiles.div_ceil(sms));
        let tail_work = 2usize.saturating_mul(tail_tiles.div_ceil(sms.saturating_mul(2)));
        let tail = large_tiles < sms.saturating_mul(2)
            && tail_work.saturating_mul(4) <= large_work.saturating_mul(3);
        let tiles = if tail { tail_tiles } else { large_tiles };
        u32::try_from(tiles).ok()?;
        let ctas = if tail {
            tail_tiles.min(sms.saturating_mul(2))
        } else {
            large_tiles.min(sms)
        };
        i32::try_from(ctas).ok()?;
        Some(Self {
            stream_w: !tail && stream_weights(m, k, sms),
            tail,
            ctas,
        })
    }

    /// CUDA kernel entry symbol for this configuration.
    pub fn entry(self) -> &'static str {
        if self.tail {
            "tessera_nvfp4_tail_128x64"
        } else {
            "tessera_nvfp4_large_m"
        }
    }

    /// Threads per CTA for this configuration.
    pub fn threads(self) -> usize {
        if self.tail {
            LM_TAIL_THREADS
        } else {
            LM_THREADS
        }
    }

    /// Dynamic shared memory bytes for this configuration.
    pub fn dyn_smem(self) -> usize {
        if self.tail {
            LM_SMEM_TAIL
        } else if self.stream_w {
            LM_SMEM_STREAM
        } else {
            LM_SMEM_STD
        }
    }

    /// Persistent 1D launch grid for this configuration.
    pub fn grid(self) -> Shape {
        Shape::grid((self.ctas, 1), self.threads())
    }

    /// Hardware capabilities and dynamic shared memory requirements.
    pub fn needs(self) -> Needs {
        Needs {
            bf16_tile: true,
            mxfp8_tile: true,
            dynamic_shared: self.dyn_smem(),
            ..needs(Backend::Cuda, 0, self.threads())
        }
    }

    /// Builds CUDA source for `text` with `NV4LM_*` specialization defines.
    pub fn source_from(self, text: &'static str, multi: bool) -> Source {
        let mut defs = vec![
            ("NV4LM_MULTI", usize::from(multi)),
            ("NV4LM_STREAM_W", usize::from(self.stream_w)),
        ];
        if self.tail {
            defs.push(("NV4LM_TAIL", 1));
        }
        cuda_source_with(text, self.entry(), defs)
    }

    /// Estimated memory and compute traffic for one launch.
    pub fn traffic(self, m: usize, n: usize, k: usize, y_bf16: bool, weight_bytes: usize) -> Load {
        let y = if y_bf16 { 2 } else { 4 };
        let tiles = if self.tail {
            tail_tile_count(m, n)
        } else {
            tile_count(m, n)
        };
        let stages = k.div_ceil(128);
        let trip = Ops {
            int: if self.tail { 12.0 } else { 24.0 },
            loads: if self.tail { 8.0 } else { 14.0 },
            fresh: 1.0,
            width: 16.0,
            bf16_flops: if self.tail { 8_192.0 } else { 16_384.0 },
            ..Ops::default()
        };
        let bytes_x = m * k / 16 * 9;
        Load {
            group: self.threads(),
            threads: self.ctas * self.threads(),
            group_bytes: self.dyn_smem() as f64,
            trips: (tiles.div_ceil(self.ctas) * stages) as f64,
            trip,
            reads: vec![weight_bytes as f64, bytes_x as f64],
            written: (y * m * n) as f64,
            flight: if self.tail { 128.0 } else { 224.0 },
        }
    }
}
