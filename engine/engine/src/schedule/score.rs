//! Sparse prompt reads and full-vocab prompt logprobs.

use super::{Batch, Picked, Seq};
use crate::sample::Target;
use crate::{Error, Event, Reason, Row, TokenLogprob};
use tessera_engine_hooks::sample::{PromptLpPlan, prompt_lp_chunk};

impl Batch<'_> {
    /// Feeds each admitted read's rows, then sends its scores.
    pub(super) fn read(&mut self) -> Result<bool, Error> {
        let ran = !self.reading.is_empty();
        let (budget, _) = self.rows();
        while let Some(mut seq) = self.reading.pop() {
            let mut scores = Vec::with_capacity(seq.request.reads.len());
            while seq.pending() > 0 {
                let need = seq.pending();
                let n = self.fold_take(budget, 0, need).unwrap_or(need.min(budget));
                let rows: Vec<Row> = (0..n).filter_map(|i| seq.row(i)).collect();
                self.page(&rows)?;
                let (mut picks, mut ids) = (Vec::new(), Vec::new());
                for r in &seq.request.reads[scores.len()..] {
                    let at = r.row as usize - seq.fed;
                    if at >= n {
                        break;
                    }
                    picks.push(at as u32);
                    ids.push(r.ids.clone());
                }
                match picks.is_empty() {
                    true => self.engine.fill(&rows)?,
                    false => scores.extend(self.engine.scores(&rows, &picks, &ids)?),
                }
                seq.history.extend(seq.pending.drain(..n));
                seq.fed += n;
                self.age(n);
            }
            (seq.sink)(Event::Scores(scores));
            (seq.sink)(Event::Done(Reason::Stop));
            self.retire(seq);
        }
        Ok(ran)
    }

    /// Runs one bounded prompt-logprobs chunk for an active prompt.
    pub(super) fn score_prompt(&mut self) -> Result<bool, Error> {
        let Some(at) = self.active.iter().position(Seq::scoring_prompt) else {
            return Ok(false);
        };
        let (budget, _) = self.rows();
        let vocab = self.engine.vocab.ok_or(Error::Scores)?;
        let cap = prompt_lp_chunk(vocab, budget, self.prompt_lp_mib());
        let top_n = self.active[at].request.prompt_logprobs.unwrap_or(0);
        let seq = &self.active[at];
        let need = seq.prompt_len - seq.fed;
        let n = need.min(cap).min(seq.pending());
        let rows: Vec<Row> = (0..n).filter_map(|i| seq.row(i)).collect();
        match self.page(&rows) {
            Ok(()) => {}
            Err(Error::Kept(tessera_kv::Error::NoRoom(_))) if self.preempt() => return Ok(true),
            Err(e) => return Err(e),
        }
        let n = rows.len();
        let (fed0, sent0) = (self.active[at].fed, self.active[at].prompt_lp_sent);
        let plan = PromptLpPlan::of(
            fed0,
            n,
            self.active[at].prompt_len,
            self.active[at].request.max_tokens,
            sent0,
        );
        if plan.pick_n == 0 || (plan.is_last && !plan.need_gen && plan.scored() == 0) {
            let mut seq = self.active.swap_remove(at);
            (seq.sink)(Event::Done(Reason::Length));
            self.retire(seq);
            return Ok(true);
        }
        let picks = plan.picks();
        if picks.is_empty() {
            self.engine.fill(&rows)?;
            self.launched(&[(at, false)], n);
            self.active[at].advance(n, Target::Ids(&[]), None);
            self.save_points(at, true)?;
            return Ok(true);
        }
        let (mut logits, vocab) = self.engine.logits_for(&rows, &picks)?;
        self.launched(&[(at, plan.is_last)], n);
        let mut emit_ok = true;
        let scored_n = plan.scored();
        if scored_n > 0 {
            let mut targets = Vec::with_capacity(scored_n);
            for i in plan.skip..plan.score_n {
                targets.push(self.active[at].pending[i + 1]);
            }
            let slice = &logits[..scored_n * vocab];
            let scored: Vec<TokenLogprob> = TokenLogprob::score_rows(&targets, slice, vocab, top_n)
                .into_iter()
                .flatten()
                .collect();
            emit_ok = (self.active[at].sink)(Event::PromptLogprobs(scored));
            self.active[at].prompt_lp_sent = sent0.max(fed0 + plan.score_n);
        }
        if !emit_ok || (plan.is_last && !plan.need_gen) {
            let mut seq = self.active.swap_remove(at);
            seq.history.extend(seq.pending.drain(..n));
            seq.fed += n;
            let reason = if emit_ok {
                Reason::Length
            } else {
                Reason::Stop
            };
            (seq.sink)(Event::Done(reason));
            self.retire(seq);
            return Ok(true);
        }
        if !plan.is_last {
            self.active[at].advance(n, Target::Ids(&[]), None);
            self.save_points(at, true)?;
            return Ok(true);
        }
        let allowed = self.allowed(&[(at, true)]);
        let seq = &mut self.active[at];
        let row = &mut logits[scored_n * vocab..(scored_n + 1) * vocab];
        let mask = allowed.as_ref().map(|a| &a[0]);
        let w = seq.sampler.weights(row, mask, &seq.edits);
        let u = seq.sampler.unit();
        let lp = seq
            .request
            .logprobs
            .map(|k| TokenLogprob::drawn(&w, u, row, k));
        let mut picked = Picked::Drawn(vec![w], vec![u], vec![lp]);
        let gen_lp = picked.take_lp(0);
        if let Some(reason) = seq.advance(n, picked.target(0), gen_lp) {
            (seq.sink)(Event::Done(reason));
            self.save_points(at, false)?;
            self.finish(at);
        } else {
            self.save_points(at, true)?;
        }
        Ok(true)
    }
}
