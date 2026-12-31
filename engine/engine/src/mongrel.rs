//! Engine adapter for MongrelKV hydration, device hydrated caching, warmup, and shifted SWA positions.

use crate::{Engine, Error, Row, Tensor};
use std::sync::Arc;
pub use tessera_engine_forward::{
    MongrelHydratedCache, MongrelHydratedCacheStats, MongrelPlan, check_page, check_page_meta,
};
use tessera_engine_forward::{
    hydrate_slot_from, inspect_graph, rewrite_swa, warmup_mongrel_runner,
};
pub use tessera_engine_hooks::{
    MkkvLayerMeta, MongrelCacheStats, MongrelConfig, MongrelPage, MongrelPageMeta, MongrelPayload,
    MongrelRequest, SwaPolicy, decode_hex, escape_salt, inspect_page_metadata, load_page,
    parse_rope, read_key_file,
};
use tessera_engine_hooks::{MongrelError, MongrelReport};
use tessera_graph::Graph;
use tessera_lower::{Recipe, Settings};
use tessera_run::open;

/// Per-engine MongrelKV plan, bounded device/host hydrated cache, and per-slot SWA skip state.
pub(crate) struct MongrelSlotState {
    pub(crate) plan: Option<Arc<MongrelPlan>>,
    pub(crate) swa_skip: Vec<u32>,
    pub(crate) hydrated_cache: MongrelHydratedCache,
}

impl MongrelSlotState {
    pub(crate) fn new(slots: usize) -> Self {
        Self {
            plan: None,
            swa_skip: vec![0; slots],
            hydrated_cache: MongrelHydratedCache::default(),
        }
    }
}

impl Engine {
    /// Opens an engine with SWA position rewrite and startup kernel/DMA warmup (`Issue 11`)
    /// for MongrelKV.
    pub fn open_mongrel(
        mut graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let mut plan = inspect_graph(&graph, context, false)?;
        if plan.has_swa() {
            plan.swa_rewritten = rewrite_swa(&mut graph)?;
        }
        let mut engine = Self::placed_with(graph, context, recipe, settings, None, None, |p| {
            Ok(open(p, settings)?)
        })?;
        plan.context = engine.context;
        engine.mongrel.plan = Some(Arc::new(plan));
        engine.mongrel.swa_skip = vec![0; engine.slots];
        // Issue 11: eagerly compile runtime NVRTC/hiprtc KV shift kernels and initialize
        // pinned DMA staging during engine startup so Request 0 never hits cold-start JIT.
        let _ = engine.warmup_mongrel();
        Ok(engine)
    }

    /// Startup warmup hook (`Issue 11`): pre-compiles runtime GPU kernels (`kv_shift` via
    /// NVRTC/hiprtc) and warms pinned DMA staging so Request 0 does not incur cold-start JIT.
    pub fn warmup_mongrel(&mut self) -> Result<bool, Error> {
        warmup_mongrel_runner(self.runner.as_mut())
    }

    /// Returns live statistics for the bounded device/host hydrated MongrelKV cache (`I7`).
    pub fn mongrel_hydrated_cache_stats(&self) -> MongrelHydratedCacheStats {
        self.mongrel.hydrated_cache.stats()
    }

    /// Evicts all entries from the bounded device/host hydrated MongrelKV cache.
    pub fn clear_mongrel_caches(&mut self) {
        self.mongrel
            .hydrated_cache
            .clear(Some(self.runner.as_mut()));
    }

    /// Returns the immutable graph plan for MongrelKV validation.
    pub fn mongrel_plan(&self) -> Result<Arc<MongrelPlan>, Error> {
        if let Some(plan) = &self.mongrel.plan {
            return Ok(Arc::clone(plan));
        }
        Ok(Arc::new(inspect_graph(&self.graph, self.context, false)?))
    }

    /// Hydrates a verified MongrelKV page atomically into `slot` starting at `page.pos_offset`.
    pub fn hydrate_mongrel(
        &mut self,
        slot: u32,
        page: &MongrelPage,
    ) -> Result<MongrelReport, Error> {
        self.hydrate_mongrel_from(slot, page, page.pos_offset as usize)
    }

    /// Hydrates a verified MongrelKV page atomically into `slot` starting at logical `base_pos`
    /// (supporting full hydration, `I4` partial-overlap slice-injection with RoPE `delta_pos`,
    /// `I7` bounded device hydrated cache, and `F2` zero-scrub on mid-upload error).
    pub fn hydrate_mongrel_from(
        &mut self,
        slot: u32,
        page: &MongrelPage,
        base_pos: usize,
    ) -> Result<MongrelReport, Error> {
        if self.control.is_some() {
            return Err(MongrelError::Unsupported(
                "multi-rank MongrelKV hydration is not supported".into(),
            )
            .into());
        }
        if self.bounded.is_some() {
            return Err(MongrelError::Unsupported(
                "bounded KV and MongrelKV cannot be combined".into(),
            )
            .into());
        }
        let seq_slot = slot as usize;
        if seq_slot >= self.slots {
            return Err(MongrelError::Validation(format!(
                "slot {slot} out of range {}",
                self.slots
            ))
            .into());
        }
        let plan = self.mongrel_plan()?;
        self.ensure_kept_plan()?;
        let report = hydrate_slot_from(
            self.runner.as_mut(),
            &plan,
            seq_slot,
            self.context,
            page,
            base_pos,
            Some(&mut self.mongrel.hydrated_cache),
        )?;
        if self.mongrel.swa_skip.len() < self.slots {
            self.mongrel.swa_skip.resize(self.slots, 0);
        }
        self.mongrel.swa_skip[seq_slot] = if report.skipped_swa.is_empty() {
            0
        } else {
            report.n_tokens
        };
        Ok(report)
    }

    /// Validates `page` and applies its shifted SWA skip state to `slot` when an isolated
    /// `Kept` prefix hit (`I4`) already covers `[0..pos_offset + n_tokens)` without re-hydrating.
    pub(crate) fn adopt_mongrel_skip(
        &mut self,
        slot: u32,
        page: &MongrelPage,
    ) -> Result<bool, Error> {
        if self.control.is_some() {
            return Err(MongrelError::Unsupported(
                "multi-rank MongrelKV hydration is not supported".into(),
            )
            .into());
        }
        if self.bounded.is_some() {
            return Err(MongrelError::Unsupported(
                "bounded KV and MongrelKV cannot be combined".into(),
            )
            .into());
        }
        let seq_slot = slot as usize;
        if seq_slot >= self.slots {
            return Err(MongrelError::Validation(format!(
                "slot {slot} out of range {}",
                self.slots
            ))
            .into());
        }
        let plan = self.mongrel_plan()?;
        check_page(&plan, page, self.context)?;
        let has_skipped_swa = match &*page.payload {
            MongrelPayload::Mkkv(mkkv) => {
                let present: std::collections::HashSet<u32> =
                    mkkv.layers.iter().map(|l| u32::from(l.layer_id)).collect();
                plan.attn.iter().any(|ml| {
                    ml.shared_from.is_none() && !ml.is_global && !present.contains(&ml.layer_id)
                })
            }
            _ => false,
        };
        if self.mongrel.swa_skip.len() < self.slots {
            self.mongrel.swa_skip.resize(self.slots, 0);
        }
        self.mongrel.swa_skip[seq_slot] = if has_skipped_swa { page.n_tokens } else { 0 };
        Ok(has_skipped_swa)
    }

    /// Returns the shifted SWA skip count currently active on `slot`.
    pub(crate) fn mongrel_swa_skip(&self, slot: u32) -> u32 {
        self.mongrel
            .swa_skip
            .get(slot as usize)
            .copied()
            .unwrap_or(0)
    }

    /// Clears shifted SWA position state for `slot`.
    pub(crate) fn clear_mongrel(&mut self, slot: u32) {
        if let Some(skip) = self.mongrel.swa_skip.get_mut(slot as usize) {
            *skip = 0;
        }
    }

    /// Builds shifted SWA `Role::FramePositions` input for `rows`.
    pub(crate) fn mongrel_frame_pos(
        &self,
        rows: &[Row],
        filled: usize,
        order: Option<&[usize]>,
    ) -> Tensor {
        let row_at = |i: usize| rows[i.min(rows.len() - 1)];
        let pos_of = |r: &Row| {
            let skip = self
                .mongrel
                .swa_skip
                .get(r.slot as usize)
                .copied()
                .unwrap_or(0);
            r.position.saturating_sub(skip)
        };
        let data = match order {
            Some(perm) => perm.iter().map(|&i| pos_of(&row_at(i))).collect(),
            None => (0..filled).map(|i| pos_of(&row_at(i))).collect(),
        };
        Tensor::u32(vec![filled], data)
    }
}
