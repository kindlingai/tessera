//! Speculative decoders that draft tokens for a target to verify.

mod batch_dual;
mod batch_spec;
mod dfly_draft;
mod dual;
mod mtp_draft;
mod mtp_headless;
#[cfg(test)]
mod mtp_headless_test;

pub use batch_dual::BatchDFlash;
pub use batch_spec::BatchMtp;
pub use dfly_draft::{DflyDrafter, DflySpeculate};
pub use dual::{DualSelector, DualSpeculate};
pub use mtp_draft::{MtpDrafter, MtpSpeculate};
pub use spec_len::{CostModel, SpecLen};
pub use tessera_engine_hooks::adaptive::ModeTokens;
use tessera_engine_hooks::{draft_vocab, spec_len, suffix};
use tessera_speculate_core::speculate;
pub use tessera_speculate_core::{Drafter, SpecStats, Speculate};
mod spec_loop {
    pub(crate) use tessera_engine_hooks::dfly::DflyCopy as D2dCopy;
    pub(crate) use tessera_engine_hooks::spec_wire::{
        FNV_SEED, SpecReq, fnv_u32, run_speculate, span,
    };
    pub(crate) use tessera_speculate_core::spec_entry;
}

#[doc(hidden)]
pub mod dfly_host {
    pub use crate::batch_dual::{
        DualCfg, admit_dual_queue, dual_ensure_pages, dual_ensure_slot_pages, pack_prefill,
        record_round_timing, run_prefill_taps, step_verified_seq, taps_slice,
    };
    pub use crate::batch_spec::{
        ActiveSeq, Admitted, BatchCore, RoundHost, drive_follow, drive_step, notify_kept,
        queue_request, retire_finished, retire_from, verify_rows,
    };
    pub use tessera_engine_hooks::interleave::Work;
}
