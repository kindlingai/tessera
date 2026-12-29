//! OpenAI-compatible HTTP server for Qwen4-35B on AX8860P.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod chat;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod engine;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod gguf;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod http;

#[cfg(all(feature = "ax8860", target_os = "linux"))]
use crate::interpreter::{
    CompletionToken, InterpModel, InterpreterRuntime, NpuStream, PreparedTask, WaitMode,
};

/// Pre-resolved CMM buffer span avoiding per-step allocator lookups.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
#[derive(Clone, Copy)]
pub(super) struct BufSlot {
    pub(super) vir: u64,
    pub(super) phy: u64,
    pub(super) size: usize,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl BufSlot {
    pub(super) fn resolve(
        ctx: &tessera_gpukit::ax8860::Context,
        vir: u64,
        size: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let (phy, _) = ctx.resolve_span(vir, size)?;
        Ok(Self { vir, phy, size })
    }

    #[inline]
    pub(super) unsafe fn as_slice(&self, len: usize) -> &[u8] {
        let n = len.min(self.size);
        unsafe { std::slice::from_raw_parts(self.vir as *const u8, n) }
    }

    #[inline]
    pub(super) unsafe fn as_mut_slice(&self, len: usize) -> &mut [u8] {
        let n = len.min(self.size);
        unsafe { std::slice::from_raw_parts_mut(self.vir as *mut u8, n) }
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) struct StepSlots {
    pub(super) res_in: Option<BufSlot>,
    pub(super) ple_embd: Option<BufSlot>,
    pub(super) state_active: Option<BufSlot>,
    pub(super) positions: Option<BufSlot>,
    pub(super) prefix: Option<BufSlot>,
    pub(super) kv_length: Option<BufSlot>,
    pub(super) query_count: Option<BufSlot>,
    pub(super) valid_tokens: Option<BufSlot>,
    pub(super) q_cos: Option<BufSlot>,
    pub(super) q_sin: Option<BufSlot>,
    pub(super) gdn_state: Option<BufSlot>,
    pub(super) gdn_state_fold: Option<BufSlot>,
    pub(super) gdn_state_idx: Option<usize>,
    pub(super) gdn_state_fold_idx: Option<usize>,
    pub(super) gdn_accept: Option<BufSlot>,
    pub(super) gdn_conv: Option<BufSlot>,
    pub(super) ple_state: Option<BufSlot>,
    pub(super) gdn_state_sel: Option<BufSlot>,
    pub(super) gdn_conv_sel: Option<BufSlot>,
    pub(super) qsa_raw_tail: Option<BufSlot>,
    pub(super) qsa_tail_rows_out: Option<BufSlot>,
    pub(super) cos_block_base: Option<BufSlot>,
    pub(super) index_cos: Option<BufSlot>,
    pub(super) index_sin: Option<BufSlot>,
    pub(super) ple_tmp: Option<BufSlot>,
    pub(super) feat_out: Option<BufSlot>,
    pub(super) feat_rows_out: Option<BufSlot>,
    pub(super) ple_state_rows_out: Option<BufSlot>,
    pub(super) gdn_conv_rows: [Option<BufSlot>; 8],
    pub(super) gdn_rec_in: Option<BufSlot>,
    pub(super) gdn_rec_out: Option<BufSlot>,
    pub(super) gdn_rec_in_idx: Option<usize>,
    pub(super) gdn_rec_out_idx: Option<usize>,
    pub(super) cache_location: Option<BufSlot>,
}

/// Execution backend: async stream or sync engine.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) enum ExecBackend {
    AsyncInterp {
        rt: &'static InterpreterRuntime,
        stream: NpuStream,
        wait_mode: WaitMode,
        _loop_model: InterpModel,
        loop_task: PreparedTask,
        _head_model: InterpModel,
        head_task: PreparedTask,
        _dfl_model: Option<InterpModel>,
        dfl_task: Option<PreparedTask>,
        loop_done: CompletionToken,
        ver_done: CompletionToken,
        dfl_done: CompletionToken,
        loop_inflight_tid: Option<u32>,
        ver_inflight_tid: Option<u32>,
        dfl_inflight_tid: Option<u32>,
    },
    SyncEngine {
        loop_model: tessera_gpukit::ax8860::Kernel,
        head_model: tessera_gpukit::ax8860::Kernel,
        dfl_model: Option<tessera_gpukit::ax8860::Kernel>,
    },
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub(super) fn manifest_names(manifest: &serde_json::Value, key: &str) -> Vec<String> {
    manifest["kernels"][key]["in"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v["name"].as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(all(feature = "ax8860", target_os = "linux", target_arch = "aarch64"))]
#[inline]
pub(super) unsafe fn dc_cache_range<const INVALIDATE: bool>(addr: usize, len: usize) {
    let mut p = addr & !63;
    let end = (addr + len + 63) & !63;
    while p < end {
        unsafe {
            if INVALIDATE {
                std::arch::asm!(
                    "dc civac, {p}",
                    p = in(reg) p,
                    options(nostack, preserves_flags)
                );
            } else {
                std::arch::asm!(
                    "dc cvac, {p}",
                    p = in(reg) p,
                    options(nostack, preserves_flags)
                );
            }
        }
        p += 64;
    }
    unsafe {
        std::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// Starts the AX8860P HTTP server from CLI arguments.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    http::run()
}

/// Starts the AX8860P HTTP server from CLI arguments.
#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}
