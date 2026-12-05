//! Load-aware MTP draft depth for batched rounds.

use super::{BatchMtp, DraftJob, SpecLen};
use std::time::Instant;

impl BatchMtp<'_> {
    /// Configures adaptive or fixed draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.load = self.load.take().filter(|_| !spec_len.is_adaptive());
        self.spec_len = spec_len;
        self
    }

    /// Drafts to chain for `jobs`, capped by their room.
    pub(crate) fn chain_for(&self, jobs: &[DraftJob]) -> usize {
        let avail = jobs.iter().map(|j| j.avail).min().unwrap_or(0);
        let specs = jobs.iter().map(|j| &self.active[j.active_idx].spec);
        self.load.as_ref().map_or(avail, |l| l.pick(specs, avail))
    }

    /// Times whole rounds, from one verify start to the next.
    pub(crate) fn time_round(
        &mut self,
        start: Instant,
        spans: &[(usize, usize)],
        chain: usize,
        jobs: usize,
    ) {
        let verified = spans.first().map_or(0, |s| s.1);
        let same = jobs == spans.len() && spans.iter().all(|s| s.1 == verified);
        let round = (same && self.prefilling.is_empty()).then_some((jobs, verified, chain));
        if let Some(load) = &mut self.load {
            load.lap(start, round);
        }
    }
}
