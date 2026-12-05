//! Draft depth from measured round times.

use super::{MAX_K, SpecLen};
use std::collections::HashMap;
use std::time::Instant;

/// Weight of a new round time in the running mean.
const ALPHA: f64 = 0.1;

/// Mean ms, samples, and the last round of one key.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Timed {
    ms: f64,
    samples: u32,
    round: u64,
}

/// Streams, drafts each verified, and depth drafted next.
pub type Round = (usize, usize, usize);

/// Round milliseconds by active streams and MTP draft depth.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadDepth {
    /// Rounds after which an unused depth is timed again.
    probe: u64,
    rounds: u64,
    ms: HashMap<(usize, usize), Timed>,
    /// Start, streams, and depth of the last steady round.
    mark: Option<(Instant, usize, usize)>,
    pending: Option<(u32, f64)>,
}

impl LoadDepth {
    /// Rounds between times of an unused depth, by default.
    pub const DEFAULT_PROBE: usize = 64;

    /// Times an unused depth again after `probe` rounds.
    pub fn new(probe: usize) -> Self {
        Self {
            probe: probe as u64,
            rounds: 0,
            ms: HashMap::new(),
            mark: None,
            pending: None,
        }
    }

    /// The depth up to `cap` with most tokens per ms.
    pub fn pick<'s>(&self, specs: impl Iterator<Item = &'s SpecLen> + Clone, cap: usize) -> usize {
        let streams = specs.clone().count();
        if cap > MAX_K {
            return cap;
        }
        let mut best = (cap, 0.0);
        for depth in (1..=cap).rev() {
            let Some(t) = self.ms.get(&(streams, depth)) else {
                return depth;
            };
            if t.samples < 2 || self.rounds - t.round > self.probe {
                return depth;
            }
            let tokens: f64 = specs.clone().map(|s| s.ratio(depth, None, depth).0).sum();
            if tokens / t.ms > best.1 {
                best = (depth, tokens / t.ms);
            }
        }
        best.0
    }

    /// Times the marked round to `start`, then marks `round`.
    pub fn lap(&mut self, start: Instant, round: Option<Round>) {
        if let (Some((at, streams, depth)), Some((now, verified, _))) = (self.mark, round)
            && (now, verified) == (streams, depth)
        {
            let ms = start.duration_since(at).as_secs_f64() * 1e3;
            let key = streams * (MAX_K + 1) + depth;
            self.pending = u32::try_from(key).ok().map(|key| (key, ms));
        }
        let steady = round.filter(|&(_, verified, depth)| verified == depth);
        self.mark = steady.map(|(streams, _, depth)| (start, streams, depth));
    }

    /// The round time that rank 0 sends to all ranks.
    pub fn take(&mut self) -> Option<(u32, f64)> {
        self.pending.take()
    }

    /// Adds a round time from `take` on each rank.
    pub fn observe(&mut self, (key, ms): (u32, f64)) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        self.rounds += 1;
        let key = key as usize;
        let at = (key / (MAX_K + 1), key % (MAX_K + 1));
        let t = self.ms.entry(at).or_insert(Timed {
            ms,
            samples: 0,
            round: 0,
        });
        // The first round of a shape can include warm-up.
        let weight = if t.samples < 2 { 1.0 } else { ALPHA };
        t.ms += weight * (ms - t.ms);
        t.samples += 1;
        t.round = self.rounds;
    }
}
