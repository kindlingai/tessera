//! AX8860P NeuLink chip-to-chip ring collectives.

use ax_tinyc::asm::{ChipAddress, Module, write_axmodel};
use ax_tinyc::compile::{Command, Source};
use ax_tinyc::link::CHANNELS;
use std::collections::BTreeSet;
use std::sync::OnceLock;
#[cfg(feature = "ax8860")]
use tessera_ax8860_rt::{
    driver::Driver,
    session::{Entry, Session, Stay},
};
use tessera_lower::{Knobs, Tree, module::Target};
use tessera_mem::DType;

#[cfg(test)]
mod c2c_test;

/// Lanes reported by AX8860P.
const AX8860_LANES: usize = 16;

/// Hardware limit for one NeuLink DMA line: 16 MiB.
const MAX_LINE_BYTES: usize = 1 << 24;

/// Minimum DMA transfer beat in bytes.
const BEAT_BYTES: usize = 32;

/// Bidirectional `all_reduce_ring` board-table latency in microseconds.
const BASE_LATENCY_US: f64 = 13.0;

/// Bidirectional `all_reduce_ring` board-table busbw in GB/s.
const BUSBW_GB_S: [f64; CHANNELS] = [12.1, 23.0];

const SYNC_AXK: &str = include_str!("sync.axk");
const ALLREDUCE_AXK: &str = include_str!("allreduce.axk");
const ALLGATHER_AXK: &str = include_str!("allgather.axk");
const REDUCE_SCATTER_AXK: &str = include_str!("reduce_scatter.axk");
const BROADCAST_AXK: &str = include_str!("broadcast.axk");

tessera_lower::knob_table! {
    kernel "ax8860_c2c" as C2cTune;
    // NeuLink channels per collective.
    channels = 2, knob 1..=2;
    // Max bytes per DMA line.
    chunk_bytes = 4 << 20, knob 32..=(1 << 24);
    // Minimum payload bytes for C2C collectives.
    min_bytes = 0, knob 0..=u32::MAX as u64;
}

/// Collective operation over AX8860P NeuLink channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CollectiveOp {
    AllReduce,
    AllGather,
    ReduceScatter,
    Broadcast { root: usize },
}

/// Parameters for one rank in a C2C ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingConfig {
    pub op: CollectiveOp,
    pub rank: usize,
    pub ranks: usize,
    pub elems: usize,
    pub dtype: DType,
    pub channels: usize,
    pub chunk_bytes: usize,
}

impl RingConfig {
    /// Builds a configuration from tuned `C2cTune` knobs.
    #[allow(clippy::too_many_arguments)]
    pub fn tuned(
        op: CollectiveOp,
        rank: usize,
        ranks: usize,
        elems: usize,
        dtype: DType,
        knobs: &Knobs,
        chip: &str,
        rows: usize,
    ) -> Self {
        let tune = C2cTune::at(
            knobs,
            Target {
                rows: rows as u64,
                chip,
            },
        );
        let elem_bytes = match dtype {
            DType::Bf16 => 2,
            _ => 4,
        };
        let shard = match op {
            CollectiveOp::Broadcast { .. } => elems,
            _ => elems / ranks.max(1),
        };
        let shard_bytes = shard * elem_bytes;
        let can_split =
            shard_bytes >= BEAT_BYTES * CHANNELS && shard_bytes.is_multiple_of(BEAT_BYTES);
        let channels = if can_split {
            tune.channels().clamp(1, CHANNELS)
        } else {
            1
        };
        Self {
            op,
            rank,
            ranks,
            elems,
            dtype,
            channels,
            chunk_bytes: tune.chunk_bytes(),
        }
    }

    /// Bytes per element for NeuLink types (`bf16`, `f32`).
    pub fn elem_bytes(self) -> Result<usize, String> {
        match self.dtype {
            DType::Bf16 => Ok(2),
            DType::F32 => Ok(4),
            other => Err(format!("NeuLink C2C does not support dtype {other:?}")),
        }
    }

    /// Validates hardware and shape invariants for this rank.
    pub fn validate(self) -> Result<(), String> {
        let elem_bytes = self.elem_bytes()?;
        if self.ranks < 2 {
            return Err(format!("ring needs at least 2 ranks, got {}", self.ranks));
        }
        if self.rank >= self.ranks {
            return Err(format!(
                "rank {} out of range for {} ranks",
                self.rank, self.ranks
            ));
        }
        if !(1..=CHANNELS).contains(&self.channels) {
            return Err(format!(
                "channels {} out of range 1..={CHANNELS}",
                self.channels
            ));
        }
        if self.elems == 0 {
            return Err("elems must be positive".into());
        }
        if self.chunk_bytes < elem_bytes || self.chunk_bytes > MAX_LINE_BYTES {
            return Err(format!(
                "chunk_bytes {} must be in {elem_bytes}..={MAX_LINE_BYTES}",
                self.chunk_bytes
            ));
        }
        if !self.chunk_bytes.is_multiple_of(elem_bytes) {
            return Err(format!(
                "chunk_bytes {} is not a multiple of {elem_bytes}",
                self.chunk_bytes
            ));
        }
        let span = match self.op {
            CollectiveOp::Broadcast { root } => {
                if root >= self.ranks {
                    return Err(format!(
                        "broadcast root {root} out of range for {} ranks",
                        self.ranks
                    ));
                }
                self.elems
            }
            CollectiveOp::AllReduce | CollectiveOp::AllGather | CollectiveOp::ReduceScatter => {
                if !self.elems.is_multiple_of(self.ranks) {
                    return Err(format!(
                        "elems {} must be divisible by ranks {}",
                        self.elems, self.ranks
                    ));
                }
                self.elems / self.ranks
            }
        };
        if self.channels > 1 {
            let span_bytes = span * elem_bytes;
            if !span_bytes.is_multiple_of(BEAT_BYTES) || span_bytes < BEAT_BYTES * self.channels {
                return Err(format!(
                    "multi-channel span {span_bytes} bytes needs 32B-aligned lines per channel"
                ));
            }
        }
        Ok(())
    }

    /// Total payload bytes for this collective.
    pub fn payload_bytes(self) -> Result<usize, String> {
        Ok(self.elems * self.elem_bytes()?)
    }

    fn chunk_elems(self) -> Result<usize, String> {
        Ok(self.chunk_bytes / self.elem_bytes()?)
    }
}

fn parsed_source(op: CollectiveOp) -> &'static Source {
    static ALLREDUCE: OnceLock<Source> = OnceLock::new();
    static ALLGATHER: OnceLock<Source> = OnceLock::new();
    static REDUCE_SCATTER: OnceLock<Source> = OnceLock::new();
    static BROADCAST: OnceLock<Source> = OnceLock::new();

    let (slot, text) = match op {
        CollectiveOp::AllReduce => (&ALLREDUCE, ALLREDUCE_AXK),
        CollectiveOp::AllGather => (&ALLGATHER, ALLGATHER_AXK),
        CollectiveOp::ReduceScatter => (&REDUCE_SCATTER, REDUCE_SCATTER_AXK),
        CollectiveOp::Broadcast { .. } => (&BROADCAST, BROADCAST_AXK),
    };
    slot.get_or_init(|| {
        Source::with_files(text, &|name| match name {
            "sync.axk" => Ok(SYNC_AXK.into()),
            other => Err(format!("unknown include {other}")),
        })
        .expect("embedded C2C .axk kernel parses")
    })
}

/// AX8860P NeuLink chip-to-chip collective compiler and binder.
pub struct Ax8860C2c;

impl Ax8860C2c {
    /// True only when `tree` targets AX8860P lanes.
    pub fn can_lower(tree: &Tree) -> bool {
        tree.lanes == AX8860_LANES
    }

    /// True when payload meets the tuned `min_bytes` threshold.
    pub fn eligible(
        cfg: RingConfig,
        knobs: &Knobs,
        chip: &str,
        rows: usize,
    ) -> Result<bool, String> {
        cfg.validate()?;
        let tune = C2cTune::at(
            knobs,
            Target {
                rows: rows as u64,
                chip,
            },
        );
        let bytes = cfg.payload_bytes()?;
        Ok(bytes >= tune.min_bytes() && bytes >= BEAT_BYTES)
    }

    /// Estimates duration in microseconds from board-table ring measurements.
    pub fn estimate_us(cfg: RingConfig) -> Result<f64, String> {
        cfg.validate()?;
        let payload = cfg.payload_bytes()? as f64;
        let r = cfg.ranks as f64;
        let factor = match cfg.op {
            CollectiveOp::AllReduce => 2.0 * (r - 1.0) / r,
            CollectiveOp::AllGather | CollectiveOp::ReduceScatter => (r - 1.0) / r,
            CollectiveOp::Broadcast { .. } => r - 1.0,
        };
        let busbw = BUSBW_GB_S[cfg.channels - 1];
        Ok(BASE_LATENCY_US + (payload * factor) / (busbw * 1e3))
    }

    /// Builds a uniform `RingConfig` list for ranks `0..ranks`.
    pub fn ring_configs(
        op: CollectiveOp,
        ranks: usize,
        elems: usize,
        dtype: DType,
        channels: usize,
        chunk_bytes: usize,
    ) -> Vec<RingConfig> {
        (0..ranks)
            .map(|rank| RingConfig {
                op,
                rank,
                ranks,
                elems,
                dtype,
                channels,
                chunk_bytes,
            })
            .collect()
    }

    /// Validates cross-rank collective agreement across all ranks.
    pub fn validate_ring(configs: &[RingConfig]) -> Result<(), String> {
        let first = configs.first().ok_or("ring configs must not be empty")?;
        first.validate()?;
        if configs.len() != first.ranks {
            return Err(format!(
                "expected {} rank configs, got {}",
                first.ranks,
                configs.len()
            ));
        }
        let mut seen = BTreeSet::new();
        for cfg in configs {
            cfg.validate()?;
            if cfg.op != first.op
                || cfg.ranks != first.ranks
                || cfg.elems != first.elems
                || cfg.dtype != first.dtype
                || cfg.channels != first.channels
                || cfg.chunk_bytes != first.chunk_bytes
            {
                return Err(format!(
                    "rank {} disagrees with rank {}: {cfg:?} vs {first:?}",
                    cfg.rank, first.rank
                ));
            }
            if !seen.insert(cfg.rank) {
                return Err(format!("duplicate rank {} in ring", cfg.rank));
            }
        }
        Ok(())
    }

    /// Compiles one rank's NeuLink C2C module.
    pub fn compile_rank(cfg: RingConfig) -> Result<Module, String> {
        cfg.validate()?;
        let fp32 = usize::from(cfg.dtype == DType::F32);
        let chunk = cfg.chunk_elems()?;
        let mut defs = vec![
            format!("rank={}", cfg.rank),
            format!("ranks={}", cfg.ranks),
            format!("elems={}", cfg.elems),
            format!("channels={}", cfg.channels),
            format!("fp32={fp32}"),
            format!("chunk={chunk}"),
        ];
        if let CollectiveOp::Broadcast { root } = cfg.op {
            defs.push(format!("root={root}"));
        }
        let refs: Vec<&str> = defs.iter().map(String::as_str).collect();
        parsed_source(cfg.op).module(&refs)
    }

    /// Compiles all ranks after verifying cross-rank agreement.
    pub fn compile_ring(configs: &[RingConfig]) -> Result<Vec<Module>, String> {
        Self::validate_ring(configs)?;
        let mut ordered = configs.to_vec();
        ordered.sort_by_key(|c| c.rank);
        let mut modules = Vec::with_capacity(ordered.len());
        for cfg in ordered {
            modules.push(Self::compile_rank(cfg)?);
        }
        Ok(modules)
    }

    /// Parses a resident `.axk` kernel that includes C2C collectives.
    pub fn resident_source(text: &str) -> Result<Source, String> {
        Source::with_files(text, &|name| match name {
            "sync.axk" => Ok(SYNC_AXK.into()),
            "allreduce.axk" => Ok(ALLREDUCE_AXK.into()),
            "allgather.axk" => Ok(ALLGATHER_AXK.into()),
            "reduce_scatter.axk" => Ok(REDUCE_SCATTER_AXK.into()),
            "broadcast.axk" => Ok(BROADCAST_AXK.into()),
            other => Err(format!("unknown include {other}")),
        })
    }

    /// Returns every distinct unresolved `ChipAddress` in `module`.
    pub fn unresolved_addresses(module: &Module) -> Vec<ChipAddress> {
        let Some(link) = &module.link else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for stmt in link.channels.iter().flat_map(|c| &c.insts) {
            if let Some(half) = &stmt.address
                && !out.contains(&half.of)
            {
                out.push(half.of.clone());
            }
        }
        out
    }

    /// Binds NeuLink addresses via `Link::bind`. Fails if unresolved.
    pub fn bind_module(
        module: &mut Module,
        find: impl Fn(&ChipAddress) -> Option<u64>,
    ) -> Result<(), String> {
        let link = module
            .link
            .as_mut()
            .ok_or_else(|| format!("module {} has no NeuLink program", module.name))?;
        link.bind(&find);
        let missing = Self::unresolved_addresses(module);
        if !missing.is_empty() {
            let names: Vec<String> = missing
                .iter()
                .map(|a| format!("{}@{}", a.name, a.chip))
                .collect();
            return Err(format!(
                "unresolved NeuLink addresses in {}: {}",
                module.name,
                names.join(", ")
            ));
        }
        Ok(())
    }

    /// Binds all ring modules and verifies `.axmodel` assembly.
    pub fn bind_ring(
        modules: &mut [Module],
        find: impl Fn(usize, &ChipAddress) -> Option<u64>,
    ) -> Result<Vec<Vec<u8>>, String> {
        if modules.len() < 2 {
            return Err(format!(
                "ring needs at least 2 modules, got {}",
                modules.len()
            ));
        }
        let mut models = Vec::with_capacity(modules.len());
        for (chip, module) in modules.iter_mut().enumerate() {
            Self::bind_module(module, |of| find(chip, of))?;
            models.push(write_axmodel(module)?);
        }
        Ok(models)
    }

    /// Builds launch addresses (`inputs`, `outputs`, `remote`) for a resident command.
    pub fn launch_tensors(
        cmd: &Command,
        inputs: &[u64],
        outputs: &[u64],
        remote: impl Fn(&ChipAddress) -> Option<u64>,
    ) -> Result<Vec<u64>, String> {
        if inputs.len() != cmd.inputs.len() || outputs.len() != cmd.outputs.len() {
            return Err(format!(
                "command {} expects ({}, {}) io tensors, got ({}, {})",
                cmd.name,
                cmd.inputs.len(),
                cmd.outputs.len(),
                inputs.len(),
                outputs.len()
            ));
        }
        let mut tensors = Vec::with_capacity(inputs.len() + outputs.len() + cmd.remote.len());
        for &addr in inputs.iter().chain(outputs) {
            if !addr.is_multiple_of(BEAT_BYTES as u64) {
                return Err(format!("{addr:#x} is not {BEAT_BYTES}-byte aligned"));
            }
            tensors.push(addr);
        }
        for peer in &cmd.remote {
            let addr = remote(peer).ok_or_else(|| {
                format!(
                    "missing peer address {}@{} for command {}",
                    peer.name, peer.chip, cmd.name
                )
            })?;
            if !addr.is_multiple_of(BEAT_BYTES as u64) {
                return Err(format!(
                    "peer address {}@{} ({addr:#x}) is not {BEAT_BYTES}-byte aligned",
                    peer.name, peer.chip
                ));
            }
            tensors.push(addr);
        }
        Ok(tensors)
    }

    /// Builds a resident `Entry` with inline local and peer addresses.
    #[cfg(feature = "ax8860")]
    pub fn resident_entry<'a>(
        cmd: &'a Command,
        inputs: &[u64],
        outputs: &[u64],
        flags: Vec<(&'a str, u32)>,
        remote: impl Fn(&ChipAddress) -> Option<u64>,
    ) -> Result<Entry<'a>, String> {
        let tensors = Self::launch_tensors(cmd, inputs, outputs, remote)?;
        Ok(Entry {
            name: &cmd.name,
            tensors,
            flags,
        })
    }

    /// Compiles, binds NeuLink addresses, and opens a resident `Session`.
    #[cfg(feature = "ax8860")]
    pub fn open_resident(
        driver: &Driver,
        source: &Source,
        defines: &[&str],
        stay: Stay,
        bind: impl Fn(&ChipAddress) -> Option<u64>,
    ) -> Result<Session, String> {
        let mut defs = defines.to_vec();
        if !defs.iter().any(|d| d.starts_with("command_chain=")) {
            defs.push("command_chain=1");
        }
        let mut module = source.module(&defs)?;
        if module.link.is_some() {
            Self::bind_module(&mut module, bind)?;
        }
        let commands = source.commands(&defs)?;
        driver.resident_module(&module, commands, stay)
    }
}
