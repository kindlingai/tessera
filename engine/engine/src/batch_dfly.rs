//! Multi-slot continuous-batching Hy4 DFly2 speculative decoder.

use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    EXACT_TAIL_SPLIT, Error, Hooks, Request, Row, SlotSnaps, TapsBuf, VerifyOut, drop_follower_row,
};
use tessera_lower::Wants;
use tessera_speculate::dfly_host::{
    ActiveSeq, Admitted, At, BatchCore, DualCfg, Host, Launched, Packed, Prefill, Res, Round,
    RoundDraft, RoundEnd, Slot, SlotDraft, Verified, admit_dual_queue, dual_ensure_pages,
    dual_ensure_slot_pages, notify_kept, run_prefill_taps, taps_slice,
};
use tessera_speculate::{CostModel, DflyDrafter, SpecLen, dfly_ring_slack};
use tessera_speculate_core::dfly::DflySeq;

crate::metric_registry!(DFLY_METRICS = "dfly");
crate::metric!(DFLY_ROUNDS in DFLY_METRICS = Counter "tessera:dfly_rounds_total", "DFly2 verify rounds.");
crate::metric!(DFLY_DRAFTED in DFLY_METRICS = Counter "tessera:dfly_drafted_total", "DFly2 draft tokens proposed.");
crate::metric!(DFLY_ACCEPTED in DFLY_METRICS = Counter "tessera:dfly_accepted_total", "DFly2 draft tokens accepted.");
crate::metric!(DFLY_EMITTED in DFLY_METRICS = Counter "tessera:dfly_emitted_total", "DFly2 tokens emitted (accepted + bonus).");

fn mrope_delta(req: &Request) -> i32 {
    let p_len = req.tokens.len() as u32;
    req.visual
        .as_ref()
        .map_or(0, |v| v.mrope_at(p_len)[0] as i32 - p_len as i32)
}

pub struct DflyJob {
    active_idx: usize,
    slot: u32,
    ctx_start: u32,
    ctx_len: usize,
    tap_row_off: usize,
    anchor_row: usize,
    anchor_pos: u32,
    mrope_delta: i32,
    bonus_tok: u32,
    avail: usize,
}

/// Hy4 DFly2 drafter of a batch.
pub struct Dfly<'a> {
    drafter: &'a mut DflyDrafter,
    snaps: SlotSnaps,
    /// End of the rows each slot fed to the drafter.
    fed: Vec<usize>,
    /// Kept slack of the target and drafter rings.
    slack: usize,
    /// Whether drafter rows follow kept rows on reuse.
    follows: bool,
}

/// Batched multi-slot Hy4 DFly2 speculative decoder.
pub type BatchDfly<'a> = Round<'a, Dfly<'a>>;

impl Dfly<'_> {
    fn step(&mut self, seqs: &[DflySeq<'_>], wants: Wants) -> Res<Vec<Vec<u32>>> {
        let out = self.drafter.step_batch(seqs, wants, true)?;
        for s in seqs {
            self.fed[s.slot as usize] = s.ctx_start as usize + s.ctx_len;
        }
        Ok(out)
    }

    fn exact(r: &BatchDfly<'_>) -> bool {
        r.reuse && r.core.target.exact_tail_reusable()
    }

    fn save_snap(r: &mut BatchDfly<'_>, slot: u32, (end, n): (usize, usize)) -> Res<()> {
        let on = Self::exact(r);
        r.draft.snaps.save(on, r.core.target, slot, (end, n))
    }

    /// Feeds verified rows without a draft for reuse.
    fn catch_up(r: &mut BatchDfly<'_>, (i, v): (usize, &Verified), taps: &TapsBuf) -> Res<()> {
        let (item, draft_k) = (&r.active[i], r.draft.drafter.draft_k());
        if !r.reuse || item.seq.start + draft_k >= r.core.max_ctx {
            return Ok(());
        }
        let seq = DflySeq {
            slot: item.seq.slot,
            ctx_start: v.old_start as u32,
            ctx_len: 1 + v.accepted,
            taps: taps_slice(taps, v.off, 1 + v.accepted, r.cfg.tap_width),
            anchor_row: v.accepted,
            anchor_pos: item.seq.start as u32,
            mrope_delta: item.d,
            bonus_tok: r.draft.drafter.mask_token(),
        };
        r.draft.step(&[seq], Wants::NONE).map(drop)
    }

    /// Keeps rows and snaps up to the drafter's fed end.
    fn free_slot(r: &mut BatchDfly<'_>, slot: u32, mut history: Vec<u32>) {
        let len = history.len();
        let fed = r.draft.fed[slot as usize].min(len);
        let written = len + r.draft.drafter.draft_k() + 1;
        // Exact state is at the tail end. Lag keeps none.
        let keep = match Self::exact(r) {
            true if fed == len && written - fed <= r.draft.slack => len,
            true => 0,
            false => fed,
        };
        history.truncate(keep);
        let mut snaps = r.draft.snaps.take(slot);
        snaps.retain(|&(p, _)| p <= keep);
        let exact = Self::exact(r).then_some((snaps, 0, written));
        let history = if r.reuse { history } else { Vec::new() };
        r.core.retire(slot, history, exact);
    }

    fn ensure_slot_pages(
        r: &mut BatchDfly<'_>,
        ends: impl Iterator<Item = (u32, usize)>,
    ) -> Result<(), Error> {
        if r.draft.drafter.lanes().is_none() {
            return Ok(());
        }
        let block = r.draft.drafter.draft_k() + 1;
        for (slot, end) in ends {
            let need = (end + block).min(r.core.max_ctx);
            dual_ensure_slot_pages(&mut r.core, r.draft.drafter, slot, need)?;
        }
        Ok(())
    }
}

impl<'a> SlotDraft<'a> for Dfly<'a> {
    /// M-RoPE position delta of the prompt.
    type Pre = i32;
    type Slot = i32;

    fn slots(&self) -> usize {
        self.drafter.slots()
    }
    fn reuses(&self) -> bool {
        self.follows
    }
    fn fast(p: &Prefill<i32>) -> bool {
        p.request.sampling.greedy()
    }

    fn admit_local(r: &mut BatchDfly<'a>, busy: bool) -> Vec<Admitted> {
        let (reuse, exact) = (r.reuse, Self::exact(r));
        let rows = admit_dual_queue(&mut r.core, busy, reuse, |kept, tokens, limit| {
            kept.admit_any(tokens, limit, (exact, 0))
                .map(|a| (a.slot, a))
        });
        let mut out = Vec::with_capacity(rows.len());
        for (mut item, adopt) in rows {
            item.adopt = adopt;
            out.push(item);
        }
        out
    }

    fn admit(r: &mut BatchDfly<'a>, admitted: Vec<Admitted>, follower: bool) -> Res<()> {
        r.admit_each(admitted, follower)
    }

    fn verify(r: &mut BatchDfly<'a>) -> Res<()> {
        r.verify_round()
    }

    fn prefill(r: &mut BatchDfly<'a>) -> Res<usize> {
        r.prefill_round()
    }

    fn retire(r: &mut BatchDfly<'a>, s: Slot<i32>) {
        Self::free_slot(r, s.seq.slot, s.seq.history);
    }
}

impl<'a> RoundDraft<'a> for Dfly<'a> {
    type Drafter = &'a mut DflyDrafter;
    type Job = DflyJob;

    fn open(
        target: &'a mut dyn Hooks,
        drafter: &'a mut DflyDrafter,
    ) -> Res<(BatchCore<'a>, DualCfg, Self)> {
        if drafter.draft_k() > target.exact_tail_slack() {
            return Err(Error::Stateful);
        }
        let ring = dfly_ring_slack(drafter);
        let slack = target.exact_tail_slack().min(ring);
        // Rings need the exact path. Paged kept needs paged drafter.
        let follows = (target.lanes().is_none() || drafter.lanes().is_some())
            && (ring == usize::MAX || target.exact_tail_reusable());
        let (mut core, cfg) = DualCfg::open(
            target,
            drafter.tap_width(),
            drafter.slots(),
            Some(drafter.context()),
            drafter.draft_k(),
            CostModel::mtp(),
        )?;
        core.cap_slack(slack);
        let slots = drafter.slots();
        let draft = Self {
            drafter,
            snaps: SlotSnaps::new(slots),
            fed: vec![0; slots],
            slack,
            follows,
        };
        Ok((core, cfg, draft))
    }

    fn tail_split(r: &BatchDfly<'a>) -> usize {
        usize::from(Self::exact(r)) * EXACT_TAIL_SPLIT
    }

    fn grow(r: &mut BatchDfly<'a>, rows: &[Row], ends: &[(u32, usize)]) -> Res<()> {
        dual_ensure_pages(&mut r.core, r.draft.drafter, rows)?;
        Self::ensure_slot_pages(r, ends.iter().copied())
    }

    fn launch(
        r: &mut BatchDfly<'a>,
        rows: &[Row],
        packed: &[Packed<i32>],
    ) -> Res<Option<Launched>> {
        let finals = packed
            .iter()
            .filter(|s| s.pos0 + s.len == s.seq.request.tokens.len());
        // Finals the thinking limit binds pick on the host.
        let host = finals.clone().any(|s| {
            let think = s.seq.request.think;
            think.is_some_and(|l| l.binds(l.start()))
        });
        if host {
            let picks: Vec<u32> = finals.map(|s| (s.off + s.len - 1) as u32).collect();
            let (logits, vocab, taps) = r.core.target.logits_local(rows, &picks, true, false)?;
            let taps = taps.expect("taps were asked for");
            return Ok(Some((Vec::new(), taps, Some((logits, vocab)))));
        }
        let (ids, taps) =
            run_prefill_taps(r.core.target, rows, packed, |s| s.request.tokens.len())?;
        Ok(Some((ids, taps, None)))
    }

    fn sampler(_r: &BatchDfly<'a>, request: &Request) -> Sampler {
        Sampler::of(request)
    }

    fn feed(r: &mut BatchDfly<'a>, s: &Packed<i32>, taps: Option<&TapsBuf>) -> Res<()> {
        let taps = taps.expect("DFly prefill always has taps");
        let end = s.pos0 + s.len;
        Self::save_snap(r, s.seq.slot, (end, s.seq.request.tokens.len()))?;
        if s.seq.request.tokens.len() <= r.core.max_ctx && s.len > 0 {
            let seq = DflySeq {
                slot: s.seq.slot,
                ctx_start: s.pos0 as u32,
                ctx_len: s.len,
                taps: taps_slice(taps, s.off, s.len, r.cfg.tap_width),
                anchor_row: s.len - 1,
                anchor_pos: (end - 1) as u32,
                mrope_delta: s.seq.d,
                bonus_tok: r.draft.drafter.mask_token(),
            };
            r.draft.step(&[seq], Wants::NONE)?;
        }
        Ok(())
    }

    fn activate(
        r: &mut BatchDfly<'a>,
        mut act: ActiveSeq,
        mdelta: i32,
        (pos0, off, len): At,
        taps: &TapsBuf,
        _host: &mut Host,
    ) -> Res<Option<DflyJob>> {
        Self::save_snap(r, act.slot, (act.start, act.start))?;
        let draft_k = r.draft.drafter.draft_k();
        let avail = act.room(r.core.max_ctx).min(draft_k);
        let spec = r.cfg.spec_len.fresh();
        let mut rates = r.cfg.adaptive.new_slot();
        rates.scan(r.cfg.adaptive.tokens(), &[act.anchor]);
        if avail > 0 && act.start + draft_k < r.core.max_ctx {
            let seq = DflySeq {
                slot: act.slot,
                ctx_start: pos0 as u32,
                ctx_len: len,
                taps: taps_slice(taps, off, len, r.cfg.tap_width),
                anchor_row: len - 1,
                anchor_pos: act.start as u32,
                mrope_delta: mdelta,
                bonus_tok: act.anchor,
            };
            let wants = r.draft.drafter.draft_wants();
            let mut drafts = r.draft.step(&[seq], wants)?.pop().unwrap_or_default();
            let k = spec.choose(None, avail, drafts.len());
            drafts.truncate(k);
            act.drafts = drafts;
        }
        r.active.push(Slot {
            seq: act,
            spec,
            rates,
            d: mdelta,
        });
        Ok(None)
    }

    fn draft(r: &mut BatchDfly<'a>, jobs: Vec<DflyJob>, taps: &TapsBuf, _host: Host) -> Res<()> {
        let wants = r.draft.drafter.draft_wants();
        let tap_w = r.cfg.tap_width;
        let seqs: Vec<DflySeq<'_>> = jobs
            .iter()
            .map(|job| DflySeq {
                slot: job.slot,
                ctx_start: job.ctx_start,
                ctx_len: job.ctx_len,
                taps: taps_slice(taps, job.tap_row_off, job.ctx_len, tap_w),
                anchor_row: job.anchor_row,
                anchor_pos: job.anchor_pos,
                mrope_delta: job.mrope_delta,
                bonus_tok: job.bonus_tok,
            })
            .collect();
        let batched = r.draft.step(&seqs, wants)?;
        for (job, mut drafts) in jobs.iter().zip(batched) {
            let item = &mut r.active[job.active_idx];
            let k = item.spec.choose(None, job.avail, drafts.len());
            drafts.truncate(k);
            item.seq.drafts = drafts;
        }
        Ok(())
    }
    fn free(r: &mut BatchDfly<'a>, slot: u32, history: Vec<u32>, _peak: usize) {
        Self::free_slot(r, slot, history);
    }

    fn admit_one(
        r: &mut BatchDfly<'a>,
        mut item: Admitted,
        follower: bool,
    ) -> Res<Option<Prefill<i32>>> {
        let tokens = &item.request.tokens;
        let mut adopt = std::mem::take(&mut item.adopt);
        let exact = Self::exact(r);
        if follower && let Some(kept) = &mut r.core.kept {
            let limit = usize::from(r.reuse && item.request.visual.is_none())
                * tokens.len().saturating_sub(1);
            let mine = kept
                .admit_any(tokens, limit, (exact, 0))
                .ok_or(Error::RowPlace)?;
            if (mine.slot, mine.skip) != (item.slot, adopt.skip) {
                return Err(drop_follower_row(kept, &mut *r.core.target, mine.slot));
            }
            adopt = mine;
        }
        // The store holds no drafter rows.
        let skip = (r.core).restore_store(item.slot, &tokens[..adopt.skip], adopt.skip)?;
        (r.draft.snaps).adopt(r.core.target, item.slot, adopt, &tokens[..skip])?;
        r.draft.fed[item.slot as usize] = skip;
        notify_kept(&mut item.sink, skip);
        let d = mrope_delta(&item.request);
        Ok(Some(Prefill {
            slot: item.slot,
            request: item.request,
            sink: item.sink,
            pos: skip,
            start_pos: skip,
            d,
        }))
    }

    fn observe<'s>(_d: &'s i32, _spec: &SpecLen) -> (bool, Option<&'s [f32]>) {
        (true, None)
    }

    fn verified(_s: &mut Slot<i32>, v: &Verified) {
        DFLY_ROUNDS.add(1);
        DFLY_DRAFTED.add(v.k as u64);
        DFLY_ACCEPTED.add(v.accepted as u64);
        DFLY_EMITTED.add((v.accepted + 1) as u64);
    }

    fn after_verify(
        r: &mut BatchDfly<'a>,
        (i, v, _): (usize, &Verified, usize),
        _out: &mut VerifyOut,
        taps: &TapsBuf,
        _host: &mut Host,
    ) -> Res<Option<DflyJob>> {
        let (draft_k, max_ctx, item) = (r.draft.drafter.draft_k(), r.core.max_ctx, &r.active[i]);
        let avail = item.seq.room(max_ctx).min(draft_k);
        if avail == 0 {
            Self::catch_up(r, (i, v), taps)?;
            return Ok(None);
        }
        if item.seq.start + draft_k >= max_ctx {
            return Ok(None);
        }
        Ok(Some(DflyJob {
            active_idx: i,
            slot: item.seq.slot,
            ctx_start: v.old_start as u32,
            ctx_len: 1 + v.accepted,
            tap_row_off: v.off,
            anchor_row: v.accepted,
            anchor_pos: item.seq.start as u32,
            mrope_delta: item.d,
            bonus_tok: item.seq.anchor,
            avail,
        }))
    }

    fn ended(r: &mut BatchDfly<'a>, v: (usize, &Verified), taps: &TapsBuf) -> Res<()> {
        Self::catch_up(r, v, taps)
    }

    fn finish(r: &mut BatchDfly<'a>, end: RoundEnd<'_, DflyJob>) -> Res<()> {
        let steady = end.jobs.len() == r.active.len() && !end.finished.iter().any(|&f| f);
        if !end.jobs.is_empty() {
            Self::draft(r, end.jobs, end.taps, end.host)?;
        }
        if r.cfg.spec_len.is_adaptive() && steady && r.core.target.rank().is_none_or(|k| k == 0) {
            let ms = end.started.elapsed().as_secs_f64() * 1e3;
            r.cfg.pending_timing = Some((end.rows as u32, ms));
        }
        Ok(())
    }
}
