//! Passes of attention kernels over rows and window tiles.

use crate::PRODUCT_KEYS;
use crate::tiles::Bank;
use std::ops::Range;
use tessera_ax8860_axk::{Part, Passes};

/// Starts of the first row, for a mean time.
const STARTS: usize = PRODUCT_KEYS;
/// Steps of this part of a bank give even starts.
const START_STEP: f64 = 0.618_034;

/// Rows of each core.
pub(crate) fn core_rows(rows: usize, cores: usize) -> Vec<Range<usize>> {
    let first = |core| core * rows / cores;
    (0..cores).map(|c| first(c)..first(c + 1)).collect()
}

/// The keys of a bank that the rows read.
pub(crate) struct Reach<'a> {
    pub bank: &'a Bank,
    /// Earlier keys that a row reads. `None` is all.
    pub earlier: Option<usize>,
    pub batch: usize,
}

impl Reach<'_> {
    /// Rows of one slot.
    pub fn slot_rows(&self) -> usize {
        self.batch.div_ceil(self.bank.slots.min(self.batch))
    }

    /// Position of the first row if the bank is full.
    fn start(&self, case: usize) -> usize {
        let keys = self.bank.keys;
        if self.bank.ring {
            ((case as f64 * START_STEP).fract() * keys as f64) as usize
        } else {
            keys.saturating_sub(self.slot_rows()).saturating_sub(case)
        }
    }

    /// Slots of `rows`, and the rows of each.
    pub fn split(&self, rows: usize) -> (usize, usize) {
        let banks = rows.div_ceil(self.slot_rows());
        (banks, rows.div_ceil(banks))
    }

    /// Tiles of `rows` if the first row is at `start`.
    fn tiles(&self, start: usize, rows: &Range<usize>) -> usize {
        let keys = self.bank.keys;
        let (banks, each) = self.split(rows.len());
        let all = keys.div_ceil(PRODUCT_KEYS);
        let Some(earlier) = self.earlier else {
            return banks * all;
        };
        let count = |from: usize, to: usize| to.div_ceil(PRODUCT_KEYS) - from / PRODUCT_KEYS;
        let first = start + rows.start % self.slot_rows();
        let one = if self.bank.ring {
            let size = earlier.saturating_add(each).min(keys);
            let from = first % keys;
            let over = (from + size).saturating_sub(keys);
            count(from, from + size - over) + over.div_ceil(PRODUCT_KEYS)
        } else {
            count(first.saturating_sub(earlier), (first + each).min(keys))
        };
        banks * one.min(all)
    }

    /// `of` gives the passes of a core.
    pub fn passes(
        &self,
        cores: usize,
        of: impl Fn(usize, &dyn Fn(&Range<usize>) -> usize) -> f64,
    ) -> Passes {
        let mut cases = Vec::with_capacity(STARTS);
        for case in 0..STARTS {
            let start = self.start(case);
            let tiles = |rows: &Range<usize>| self.tiles(start, rows);
            cases.push((0..cores).map(|core| of(core, &tiles)).collect());
        }
        Passes(cases)
    }
}

/// Unrolled passes over rows.
pub(crate) struct RowPasses {
    pub cores: Vec<Range<usize>>,
    /// Most rows of a pass.
    pub size: usize,
}

impl RowPasses {
    fn count(&self, core: usize) -> usize {
        self.cores[core].len().div_ceil(self.size)
    }

    pub fn most(&self) -> usize {
        let counts = (0..self.cores.len()).map(|core| self.count(core));
        counts.fold(0, usize::max)
    }

    fn rows(&self, core: usize, pass: usize) -> Range<usize> {
        let own = &self.cores[core];
        let first = own.start + pass * self.size;
        first..own.end.min(first + self.size)
    }

    /// Texts of one pass, and whether it has loops.
    pub fn parts(
        &self,
        reach: &Reach,
        text: impl Fn(usize, bool) -> Option<&'static str>,
        loops_of: impl Fn(usize, usize) -> usize,
    ) -> Option<Vec<Part>> {
        let (most, cores) = (self.most(), self.cores.len());
        let part = |number: usize, runs: Vec<usize>| {
            let passes = reach.passes(cores, |core, tiles| {
                let first = number.max(1) - 1;
                let mut turns = 0;
                for pass in first..first + runs[core] {
                    let rows = self.rows(core, pass);
                    if !rows.is_empty() {
                        turns += loops_of(core, tiles(&rows));
                    }
                }
                turns as f64 / runs[core].max(1) as f64
            });
            // Without a loop, the next segment starts earlier.
            let loops = passes.0.iter().flatten().any(|&turns| turns > 0.0);
            Some(Part {
                text: text(number, loops)?,
                runs,
                passes,
            })
        };
        let counts: Vec<_> = (0..cores).map(|core| self.count(core)).collect();
        if most <= 1 {
            // The text has the times of all cores.
            return Some(vec![part(0, vec![1; cores])?]);
        }
        let equal = |own: &Range<usize>| own.len() == most * self.size;
        if self.cores.iter().all(equal) {
            return Some(vec![part(1, counts)?]);
        }
        let last = |count: &usize| usize::from(*count == most);
        let before = counts.iter().map(|count| count - last(count)).collect();
        let after = counts.iter().map(last).collect();
        Some(vec![part(1, before)?, part(most, after)?])
    }
}
