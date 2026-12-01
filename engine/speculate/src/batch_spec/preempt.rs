//! Preemption, resume, and tiered KV restore for `BatchMtp`.

use super::{ActiveSeq, BatchMtp, PrefillSeq, admit};
use crate::batch_dual::BatchDfSeq;
use crate::draft_vocab::DraftVocabState;
use crate::spec_loop::span;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Error, Request, Sink};
use tessera_lower::Wants;

/// Decoding state preserved while a preempted `ActiveSeq` re-prefills its history.
pub(crate) struct ResumeState {
    pub(crate) request: Request,
    pub(crate) history: Vec<u32>,
    pub(crate) start: usize,
    pub(crate) anchor: u32,
    pub(crate) emitted: usize,
    pub(crate) sampler: Sampler,
}

/// Preempted prefill waiting for KV pool room to resume.
pub(crate) struct PausedPrefill {
    pub(crate) request: Request,
    pub(crate) sink: Option<Sink>,
}

/// Preempted active decode waiting for KV pool room to resume.
pub(crate) struct PausedActive {
    pub(crate) resume: ResumeState,
    pub(crate) sink: Option<Sink>,
}

impl BatchMtp<'_> {
    pub(crate) fn has_paused(&self) -> bool {
        !self.paused_active.is_empty() || !self.paused_prefill.is_empty()
    }

    pub(crate) fn retire_slot(&mut self, slot: u32, mut history: Vec<u32>, mtp_valid: usize) {
        if self.can_reuse() {
            let valid = mtp_valid.min(self.core.max_ctx);
            self.drafter
                .spill_kv(self.core.kept.as_ref(), slot, &history, valid);
            history.truncate(valid);
            self.core.retire(slot, history, None);
        } else {
            self.core.retire(slot, Vec::new(), None);
        }
        self.maybe_shrink_kv_pool();
    }

    /// Restores target and MTP KV pages past `skip`.
    pub(super) fn restore_store_mtp(
        &mut self,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        can_reuse: bool,
    ) -> Result<usize, Error> {
        if !can_reuse || self.core.target.stateful() || self.core.kept.is_none() {
            return Ok(skip);
        }
        let limit = tokens.len().saturating_sub(1);
        if limit <= skip {
            return Ok(skip);
        }
        let Some(page) = self.core.target.lanes().map(|l| l.page) else {
            return Ok(skip);
        };
        let vram = skip / page;
        let local_hit = match self.core.target.kv_prefix_local(&tokens[..limit], skip) {
            Some((tv, t_hit)) if tv == vram => {
                if self.drafter.lanes().is_some() {
                    match self.drafter.kv_prefix_local(tokens, skip) {
                        Some((dv, d_hit)) if dv == vram => t_hit.min(d_hit),
                        _ => 0,
                    }
                } else {
                    t_hit
                }
            }
            _ => 0,
        };
        let hit = self.core.target.sync_min(local_hit)?;
        if hit == 0 {
            return Ok(skip);
        }
        let need = (vram + hit) * page;
        let grown = {
            let kept = self.core.kept.as_mut().expect("kept");
            match kept.grow(slot, need) {
                Ok((_, copies)) => kept.pages(slot).map(|p| (p.to_vec(), copies)),
                Err(_) => None,
            }
        };
        if self.core.target.sync_min(usize::from(grown.is_some()))? == 0 {
            return Ok(skip);
        }
        let (pages, copies) = grown.expect("grown");
        let local_loaded = (|| -> Result<usize, Error> {
            if !copies.is_empty() {
                self.core.target.copy_kept_pages(page, &copies, None)?;
                self.drafter.copy_kept_pages(page, &copies)?;
            }
            let t_loaded = self
                .core
                .target
                .load_kv_pages(&pages, &tokens[..limit], vram, hit)?;
            if self.drafter.lanes().is_some() {
                let d_loaded = self.drafter.load_kv_pages(&pages, tokens, vram, t_loaded)?;
                Ok(t_loaded.min(d_loaded))
            } else {
                Ok(t_loaded)
            }
        })()
        .unwrap_or(0);
        let loaded = self.core.target.sync_min(local_loaded)?;
        if let Some(tl) = self.core.target.lanes_mut() {
            tl.set(slot, &pages);
        }
        if let Some(dl) = self.drafter.lanes_mut() {
            dl.set(slot, &pages);
        }
        Ok(if loaded > 0 {
            (vram + loaded) * page
        } else {
            skip
        })
    }

    pub(crate) fn pause_prefill_seq(&mut self, seq: PrefillSeq) {
        debug_assert!(!self.core.target.has_slot_visual(seq.slot));
        if let Some(resume) = seq.resumed {
            let hist = resume.history.clone();
            self.retire_slot(seq.slot, hist, seq.mtp_valid);
            self.paused_active.push_front(PausedActive {
                resume,
                sink: seq.sink,
            });
        } else {
            let valid = seq.mtp_valid.min(seq.request.tokens.len());
            let hist = seq.request.tokens[..valid.saturating_add(1).min(seq.request.tokens.len())]
                .to_vec();
            self.retire_slot(seq.slot, hist, valid);
            self.paused_prefill.push_front(PausedPrefill {
                request: seq.request,
                sink: seq.sink,
            });
        }
    }

    pub(super) fn pause_active_seq(&mut self, seq: ActiveSeq) {
        debug_assert!(!self.core.target.has_slot_visual(seq.slot));
        let hist = seq.history.clone();
        self.retire_slot(seq.slot, hist, seq.mtp_valid);
        self.paused_active.push_front(PausedActive {
            resume: ResumeState {
                request: seq.request,
                history: seq.history,
                start: seq.start,
                anchor: seq.anchor,
                emitted: seq.emitted,
                sampler: seq.sampler,
            },
            sink: seq.sink,
        });
    }

    pub(crate) fn preempt_other(&mut self, allow_active_last: bool) -> bool {
        if let Some(idx) = self
            .prefilling
            .iter()
            .rposition(|s| !self.core.target.has_slot_visual(s.slot))
        {
            let victim = self.prefilling.remove(idx).expect("prefill victim");
            self.pause_prefill_seq(victim);
            return true;
        }
        let min_keep = usize::from(!allow_active_last);
        if self.active.len() > min_keep
            && let Some(idx) = self
                .active
                .iter()
                .rposition(|s| !self.core.target.has_slot_visual(s.slot))
        {
            let victim = self.active.remove(idx);
            self.pause_active_seq(victim);
            return true;
        }
        false
    }

    fn try_admit_paused(&mut self, tokens: &[u32], reuse_ok: bool) -> Option<(u32, usize)> {
        let paged = self.core.target.lanes().is_some();
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        if let Some(need) = self
            .core
            .kept
            .as_ref()
            .and_then(|k| k.grow_needed_for_admit(tokens.len()))
        {
            let _ = self.grow_kv_pool(need);
        }
        let Some(kept) = &mut self.core.kept else {
            return self.core.free.pop().map(|slot| (slot, 0));
        };
        let limit = if reuse_ok {
            tokens.len().saturating_sub(1)
        } else {
            0
        };
        let extra = kept.admit_need(tokens, limit, usize::from(reuse_ok));
        if paged
            && !self
                .core
                .admit
                .admit(admit::Ask::of(kept.totals().pool, busy, extra))
        {
            return None;
        }
        crate::batch_dual::admit_one(kept, tokens, reuse_ok)
    }

    pub(super) fn finish_resumed(
        &mut self,
        slot: u32,
        resume: ResumeState,
        sink: Option<Sink>,
        d_tail: Vec<f32>,
    ) {
        let draft_vocab = DraftVocabState::new(&resume.history, self.core.target.draft_vocab_cap());
        let batch_df = self.can_batch_dflash().then(|| {
            let peer = self.dual.as_ref().expect("dual peer");
            BatchDfSeq {
                selector: peer.selector.fresh(),
                rates: peer.adaptive.new_slot(),
                last_lp: None,
                d_base: resume.start,
                d_ctx_pos: 0,
                m_start: resume.start as u32,
                m_tokens: Vec::new(),
                m_taps: Vec::new(),
            }
        });
        self.active.push(ActiveSeq {
            slot,
            request: resume.request,
            sink,
            start: resume.start,
            anchor: resume.anchor,
            drafts: Vec::new(),
            spec: self.spec_len.fresh(),
            draft_lps: Vec::new(),
            draft_vocab,
            emitted: resume.emitted,
            cancelled: false,
            solo: None,
            batch_df,
            d_tail,
            history: resume.history,
            mtp_valid: resume.start,
            sampler: resume.sampler,
        });
    }

    pub(super) fn resume_paused(&mut self) -> Result<(), Error> {
        let can_reuse = self.can_reuse();
        while let Some(front) = self.paused_active.front() {
            let tokens = front.resume.history.clone();
            let Some((slot, skip)) = self.try_admit_paused(&tokens, can_reuse) else {
                return Ok(());
            };
            let paused = self.paused_active.pop_front().expect("paused active");
            let skip = self
                .restore_store_mtp(slot, &paused.resume.history, skip, can_reuse)?
                .min(paused.resume.start);
            if skip >= paused.resume.start {
                self.finish_resumed(slot, paused.resume, paused.sink, Vec::new());
            } else {
                self.prefilling.push_back(PrefillSeq {
                    slot,
                    request: Request::default(),
                    sink: paused.sink,
                    pos: skip,
                    mtp_valid: skip,
                    solo_mode: false,
                    drop_before: skip,
                    d_ctx_pos: 0,
                    d_buf: Vec::new(),
                    resumed: Some(paused.resume),
                });
            }
        }
        while let Some(front) = self.paused_prefill.front() {
            let tokens = front.request.tokens.clone();
            let Some((slot, skip)) = self.try_admit_paused(&tokens, can_reuse) else {
                return Ok(());
            };
            let paused = self.paused_prefill.pop_front().expect("paused prefill");
            let skip = self.restore_store_mtp(slot, &paused.request.tokens, skip, can_reuse)?;
            self.prefilling.push_back(PrefillSeq {
                slot,
                request: paused.request,
                sink: paused.sink,
                pos: skip,
                mtp_valid: skip,
                solo_mode: false,
                drop_before: skip,
                d_ctx_pos: 0,
                d_buf: Vec::new(),
                resumed: None,
            });
        }
        Ok(())
    }

    pub(super) fn prefill_resumed_step(&mut self, mut seq: PrefillSeq) -> Result<(), Error> {
        let n = seq.resumed.as_ref().expect("resumed").start;
        let pos0 = seq.pos;
        if pos0 >= n {
            let resume = seq.resumed.take().expect("resumed");
            self.finish_resumed(seq.slot, resume, seq.sink, seq.d_buf);
            return Ok(());
        }
        let len = (n - pos0).min(self.core.prefill_chunk);
        let mut rows = Vec::with_capacity(len);
        {
            let hist = &seq.resumed.as_ref().expect("resumed").history;
            span(
                &mut rows,
                seq.slot,
                pos0,
                hist[pos0..pos0 + len].iter().copied(),
            );
        }
        loop {
            match self.ensure_pages(&rows) {
                Ok(()) => break,
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt_other(false) => {
                    continue;
                }
                Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if !self.active.is_empty() => {
                    self.pause_prefill_seq(seq);
                    return Ok(());
                }
                Err(e) => return Err(e),
            }
        }
        let dual_widths = self.dual.as_ref().map(|p| (p.d_width, p.m_width));
        let taps = self.core.target.step_taps_only(&rows)?;
        let shifted =
            seq.resumed.as_ref().expect("resumed").history[pos0 + 1..pos0 + len + 1].to_vec();
        if let Some((d_w, m_w)) = dual_widths {
            self.prefill_tail(&mut seq.d_buf, &taps, len)?;
            self.run_mtp_prefill_chunk(seq.slot, pos0 as u32, &shifted, &taps, 0, (d_w, m_w))?;
        } else {
            self.drafter.run_taps(
                self.core.target,
                seq.slot,
                pos0 as u32,
                &shifted,
                taps.as_in(),
                Wants::NONE,
                true,
            )?;
        }
        seq.pos = pos0 + len;
        seq.mtp_valid = pos0 + len;
        if seq.pos >= n {
            let resume = seq.resumed.take().expect("resumed");
            self.finish_resumed(seq.slot, resume, seq.sink, seq.d_buf);
        } else {
            self.prefilling.push_front(seq);
        }
        Ok(())
    }
}
