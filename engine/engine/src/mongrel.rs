//! Engine adapter for MongrelKV hydration and shifted SWA positions.

use crate::{Engine, Error, Row, Tensor};
use std::sync::Arc;
pub use tessera_engine_forward::{MongrelPlan, check_page};
use tessera_engine_forward::{hydrate_slot, inspect_graph, rewrite_swa};
pub use tessera_engine_hooks::{
    MongrelConfig, MongrelPage, MongrelPayload, MongrelRequest, SwaPolicy, decode_hex, escape_salt,
    load_page, parse_rope, read_key_file,
};
use tessera_engine_hooks::{MongrelError, MongrelReport};
use tessera_graph::Graph;
use tessera_lower::{Recipe, Settings};
use tessera_run::open;

/// Per-engine MongrelKV plan and per-slot SWA skip state.
pub(crate) struct MongrelSlotState {
    pub(crate) plan: Option<Arc<MongrelPlan>>,
    pub(crate) swa_skip: Vec<u32>,
}

impl MongrelSlotState {
    pub(crate) fn new(slots: usize) -> Self {
        Self {
            plan: None,
            swa_skip: vec![0; slots],
        }
    }
}

impl Engine {
    /// Opens an engine with SWA position rewrite for MongrelKV.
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
        Ok(engine)
    }

    /// Returns the immutable graph plan for MongrelKV validation.
    pub fn mongrel_plan(&self) -> Result<Arc<MongrelPlan>, Error> {
        if let Some(plan) = &self.mongrel.plan {
            return Ok(Arc::clone(plan));
        }
        Ok(Arc::new(inspect_graph(&self.graph, self.context, false)?))
    }

    /// Hydrates a verified MongrelKV page atomically into `slot`.
    pub fn hydrate_mongrel(
        &mut self,
        slot: u32,
        page: &MongrelPage,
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
        let report = hydrate_slot(self.runner.as_mut(), &plan, seq_slot, self.context, page)?;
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
