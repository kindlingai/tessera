//! MongrelKV admission and hydration helpers for `Batch`.

use super::{Batch, Seq};
use crate::kept::SnapTrack;
use crate::sample::Sampler;
use crate::{Allowed, Error, Event, MongrelPage, Request, Row, Sink};
use std::time::Instant;
use tessera_engine_settings::metrics::{PROMPT, QUEUE_WAIT};

impl Seq {
    /// An answer in `slot` starting after hydrated `prefix` tokens.
    pub(super) fn hydrated(slot: u32, request: Request, sink: Sink, prefix: usize) -> Self {
        let total = prefix + request.tokens.len();
        Self {
            slot,
            pending: request.tokens.iter().copied().collect(),
            history: Vec::new(),
            prompt_len: total,
            refeed: total,
            waited: 0,
            snaps: SnapTrack::default(),
            sampler: Sampler::of(&request),
            request,
            sink,
            fed: prefix,
            start_pos: prefix,
            made: 0,
            next: Allowed::Any,
            edits: Vec::new(),
            marks: Vec::new(),
            prompt_lp_sent: 0,
            live: None,
        }
    }
}

impl Batch<'_> {
    /// Checks whether a MongrelKV request fits `context` and is valid.
    pub(super) fn bad_mongrel(&self, req: &Request) -> bool {
        let Some(page) = &req.mongrel else {
            return false;
        };
        let prefix = (page.pos_offset as usize).saturating_add(page.n_tokens as usize);
        let long = prefix
            .checked_add(req.tokens.len())
            .is_none_or(|n| n > self.engine.context);
        long || !req.reads.is_empty() || req.prompt_logprobs.is_some() || req.visual.is_some()
    }

    /// Pauses a MongrelKV sequence without keeping cache rows.
    pub(super) fn pause_mongrel(&mut self, mut seq: Seq) {
        let mut all = std::mem::take(&mut seq.history);
        let written = all.len();
        all.extend(seq.pending.drain(..));
        seq.snaps = SnapTrack::default();
        self.release_slot(seq.slot, Vec::new(), Vec::new(), (0, None));
        seq.pending = all.into();
        (seq.fed, seq.refeed) = (0, seq.refeed.max(written));
        self.paused.push_front(seq);
    }

    /// Allocates pages for `[0..prefix)` and hydrates `page` into `slot`.
    pub(super) fn hydrate_slot(&mut self, slot: u32, page: &MongrelPage) -> Result<(), Error> {
        self.engine.clear_state_snaps(slot, &[]);
        let prefix = (page.pos_offset as usize) + (page.n_tokens as usize);
        if self.kept.is_some() && self.engine.lanes.is_some() && prefix > 0 {
            let rows: Vec<Row> = (0..prefix)
                .map(|p| Row {
                    slot,
                    token: 0,
                    position: p as u32,
                })
                .collect();
            loop {
                match self.page(&rows) {
                    Ok(()) => break,
                    Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt() => continue,
                    Err(e) => return Err(e),
                }
            }
        }
        self.engine.hydrate_mongrel(slot, page)?;
        Ok(())
    }

    /// Re-hydrates a paused MongrelKV sequence into `slot`.
    pub(super) fn resume_mongrel(
        &mut self,
        slot: u32,
        mut seq: Seq,
        tokens: Vec<u32>,
        page: &MongrelPage,
    ) {
        let prefix = (page.pos_offset as usize) + (page.n_tokens as usize);
        self.coalesce_cuts[slot as usize].clear();
        self.slot_floor[slot as usize] = 0;
        if let Err(err) = self.hydrate_slot(slot, page) {
            (seq.sink)(Event::Error {
                message: err.to_string(),
                retryable: false,
            });
            self.release_slot(slot, Vec::new(), Vec::new(), (0, None));
            return;
        }
        seq.slot = slot;
        seq.snaps = SnapTrack::default();
        seq.history.clear();
        seq.pending = tokens.into();
        seq.fed = prefix;
        seq.start_pos = prefix;
        seq.marks.clear();
        self.engine.set_slot_visual(slot, None);
        self.active.push(seq);
    }

    /// Admits a waiting MongrelKV request into `slot`.
    pub(super) fn admit_mongrel(
        &mut self,
        slot: u32,
        request: Request,
        mut sink: Sink,
        enqueued: Instant,
        page: &MongrelPage,
    ) -> Result<(), Error> {
        let prefix = (page.pos_offset as usize) + (page.n_tokens as usize);
        let total = prefix + request.tokens.len();
        if let Some(msg) = self.check_admit_budget(total, request.tokens.len())? {
            sink(Event::Error {
                message: msg,
                retryable: !self.active.is_empty(),
            });
            self.release_slot(slot, Vec::new(), Vec::new(), (0, None));
            self.maybe_shrink_kv_pool()?;
            return Ok(());
        }
        if let Err(err) = self.hydrate_slot(slot, page) {
            sink(Event::Error {
                message: err.to_string(),
                retryable: false,
            });
            self.release_slot(slot, Vec::new(), Vec::new(), (0, None));
            self.maybe_shrink_kv_pool()?;
            return Ok(());
        }
        PROMPT.add(request.tokens.len() as u64);
        QUEUE_WAIT.observe(enqueued.elapsed().as_micros() as u64);
        let mut seq = Seq::hydrated(slot, request, sink, prefix);
        self.engine.set_slot_visual(slot, None);
        match seq.settle() {
            Some(reason) => {
                (seq.sink)(Event::Done(reason));
                self.retire(seq)?;
            }
            None => {
                seq.prompt_len = seq.fed + seq.pending.len();
                self.active.push(seq);
            }
        }
        Ok(())
    }

    /// Queues an answer to feed again from its first token.
    pub(super) fn pause(&mut self, mut seq: Seq) {
        if seq.request.mongrel.is_some() {
            return self.pause_mongrel(seq);
        }
        let mut all = std::mem::take(&mut seq.history);
        let written = all.len();
        let kept_tokens = all.clone();
        all.extend(seq.pending.drain(..));
        let snaps = std::mem::take(&mut seq.snaps).into_snaps();
        self.release_slot(
            seq.slot,
            kept_tokens,
            snaps,
            (written, seq.request.visual.as_ref()),
        );
        seq.pending = all.into();
        (seq.fed, seq.refeed) = (0, seq.refeed.max(written));
        self.paused.push_front(seq);
    }

    /// Frees an answer's slot, or keeps its rows.
    pub(super) fn retire(&mut self, seq: Seq) -> Result<(), Error> {
        if seq.live.is_some() {
            self.live_back(seq);
            return Ok(());
        }
        let w = seq.history.len();
        if seq.request.mongrel.is_some() {
            self.release_slot(seq.slot, Vec::new(), Vec::new(), (0, None));
        } else {
            self.release_slot(
                seq.slot,
                seq.history,
                seq.snaps.into_snaps(),
                (w, seq.request.visual.as_ref()),
            );
        }
        self.maybe_shrink_kv_pool()
    }
}
