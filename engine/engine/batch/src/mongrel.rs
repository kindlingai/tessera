//! MongrelKV admission, isolated `Kept` prefix reuse (`I4`), partial-overlap slice-injection,
//! and hydration helpers for `Batch`.

use super::{Batch, Host, Seq};
use std::time::Instant;
use tessera_engine_hooks::kept::{ExactAdopt, SnapTrack};
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Allowed, Error, Event, MongrelPage, Request, Row, Sink};
use tessera_engine_settings::metrics::{PROMPT, PROMPT_CACHED, QUEUE_WAIT};

impl Seq {
    /// An answer in `slot` starting after hydrated `prefix` tokens (optionally skipping
    /// `suffix_skip` already-cached continuation tokens on an isolated `Kept` hit).
    pub(super) fn hydrated_at(
        slot: u32,
        request: Request,
        sink: Sink,
        prefix: usize,
        suffix_skip: usize,
    ) -> Self {
        let total = prefix + request.tokens.len();
        let skip_s = suffix_skip.min(request.tokens.len());
        let fed = prefix + skip_s;
        let history = request.tokens[..skip_s].to_vec();
        let pending = request.tokens[skip_s..].iter().copied().collect();
        Self {
            slot,
            pending,
            history,
            prompt_len: total,
            refeed: total,
            waited: 0,
            snaps: SnapTrack::default(),
            sampler: Sampler::of(&request),
            request,
            sink,
            fed,
            start_pos: fed,
            made: 0,
            next: Allowed::Any,
            edits: Vec::new(),
            marks: Vec::new(),
            prompt_lp_sent: 0,
            live: None,
        }
    }
}

impl<H: Host> Batch<'_, H> {
    /// Checks whether a MongrelKV request fits `context` and is valid.
    pub(super) fn bad_mongrel(&self, req: &Request) -> bool {
        let Some(page) = &req.mongrel else {
            return false;
        };
        let prefix = (page.pos_offset as usize).saturating_add(page.n_tokens as usize);
        let long = prefix
            .checked_add(req.tokens.len())
            .is_none_or(|n| n > self.engine.context());
        long || !req.reads.is_empty()
            || req.prompt_logprobs.is_some()
            || req.visual.is_some()
            || req.steering != Default::default()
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

    /// Allocates pages for `[base_pos..prefix)` (running any COW copy for shared partial pages)
    /// and hydrates `page` starting at `base_pos` into `slot`.
    pub(super) fn hydrate_slot_from(
        &mut self,
        slot: u32,
        page: &MongrelPage,
        base_pos: usize,
    ) -> Result<(), Error> {
        self.engine.clear_state_snaps(slot, &[]);
        self.engine.steer_slot(slot, Default::default())?;
        let prefix = (page.pos_offset as usize) + (page.n_tokens as usize);
        if self.kept.is_some() && self.engine.lanes().is_some() && prefix > base_pos {
            let rows: Vec<Row> = (base_pos..prefix)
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
        self.engine.hydrate_mongrel_from(slot, page, base_pos)?;
        Ok(())
    }

    /// Re-hydrates (or reuses isolated `Kept` prefix for) a paused MongrelKV sequence into `slot`.
    pub(super) fn resume_mongrel(
        &mut self,
        ad: &ExactAdopt,
        mut seq: Seq,
        tokens: Vec<u32>,
        page: &MongrelPage,
    ) {
        let slot = ad.slot;
        let prefix = (page.pos_offset as usize) + (page.n_tokens as usize);
        let pos0 = page.pos_offset as usize;
        let skip = ad.skip;
        self.coalesce_cuts[slot as usize].clear();
        self.slot_floor[slot as usize] = 0;

        let setup_res = if skip >= prefix {
            self.engine.clear_state_snaps(slot, &[]);
            self.engine
                .steer_slot(slot, Default::default())
                .and_then(|()| self.engine.adopt_mongrel_skip(slot, page).map(|_| ()))
        } else {
            let base_pos = skip.max(pos0);
            self.hydrate_slot_from(slot, page, base_pos)
        };
        if let Err(err) = setup_res {
            (seq.sink)(Event::Error {
                message: err.to_string(),
                retryable: false,
            });
            self.release_slot(slot, Vec::new(), Vec::new(), (0, None));
            return;
        }
        let suffix_skip = skip.saturating_sub(prefix).min(tokens.len());
        seq.slot = slot;
        seq.snaps = SnapTrack::default();
        seq.history = tokens[..suffix_skip].to_vec();
        seq.pending = tokens[suffix_skip..].iter().copied().collect();
        seq.fed = prefix + suffix_skip;
        seq.start_pos = seq.fed;
        seq.marks.clear();
        self.engine.set_slot_visual(slot, None);
        self.active.push(seq);
    }

    /// Admits a waiting MongrelKV request into `ad.slot`, reusing any isolated `Kept` prefix
    /// match (`skip >= prefix` skips hydration completely; `pos_offset < skip < prefix` uses
    /// partial-overlap slice-injection with preserved RoPE `delta_pos`).
    pub(super) fn admit_mongrel(
        &mut self,
        ad: &ExactAdopt,
        request: Request,
        mut sink: Sink,
        enqueued: Instant,
        page: &MongrelPage,
    ) -> Result<(), Error> {
        let slot = ad.slot;
        let prefix = (page.pos_offset as usize) + (page.n_tokens as usize);
        let pos0 = page.pos_offset as usize;
        let total = prefix + request.tokens.len();
        let skip = ad.skip;
        let suffix_skip = skip.saturating_sub(prefix).min(request.tokens.len());
        let prefill_tokens = request.tokens.len().saturating_sub(suffix_skip);
        if let Some(msg) = self.check_admit_budget(total, prefill_tokens)? {
            sink(Event::Error {
                message: msg,
                retryable: !self.active.is_empty(),
            });
            self.release_slot(slot, Vec::new(), Vec::new(), (0, None));
            self.maybe_shrink_kv_pool()?;
            return Ok(());
        }

        let setup_res = if skip >= prefix {
            // Isolated `Kept` prefix hit covers the entire hydrated page (and possibly part of
            // the continuation prompt): skip hydration completely and restore SWA skip state.
            self.engine.clear_state_snaps(slot, &[]);
            self.engine
                .steer_slot(slot, Default::default())
                .and_then(|()| self.engine.adopt_mongrel_skip(slot, page).map(|_| ()))
        } else {
            let base_pos = skip.max(pos0);
            self.hydrate_slot_from(slot, page, base_pos)
        };
        if let Err(err) = setup_res {
            sink(Event::Error {
                message: err.to_string(),
                retryable: false,
            });
            self.release_slot(slot, Vec::new(), Vec::new(), (0, None));
            self.maybe_shrink_kv_pool()?;
            return Ok(());
        }

        PROMPT.add(request.tokens.len() as u64);
        if skip > 0 {
            PROMPT_CACHED.add(skip as u64);
        }
        QUEUE_WAIT.observe(enqueued.elapsed().as_micros() as u64);
        let mut seq = Seq::hydrated_at(slot, request, sink, prefix, suffix_skip);
        self.engine.set_slot_visual(slot, None);
        if skip > 0 {
            (seq.sink)(Event::Kept(skip));
        }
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
}
