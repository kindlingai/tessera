//! Values that depend on a plan's rows or chip.

use std::ops::RangeInclusive;
use tessera_graph::same_text;

/// The test of one table row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum When<'a> {
    /// The plan's rows, from the first to the second.
    Rows(u64, u64),
    /// The platform's architecture name.
    Chip(&'a str),
}

/// A value for the plans its test holds at.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub when: When<'static>,
    pub value: usize,
}

/// A row for plans of `range` rows.
pub const fn rows(range: RangeInclusive<u64>, value: usize) -> Row {
    let when = When::Rows(*range.start(), *range.end());
    Row { when, value }
}

/// A row for plans on the chip called `name`.
pub const fn chip(name: &'static str, value: usize) -> Row {
    let when = When::Chip(name);
    Row { when, value }
}

/// The plan a value resolves for.
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    pub rows: u64,
    pub chip: &'a str,
}

impl Target<'_> {
    /// A plan outside every row.
    pub const NONE: Target<'static> = Target { rows: 0, chip: "" };
}

impl<'a> When<'a> {
    pub fn holds(&self, target: &Target) -> bool {
        match *self {
            When::Rows(from, to) => (from..=to).contains(&target.rows),
            When::Chip(name) => name == target.chip,
        }
    }

    /// Whether one plan can match both. Unlike keys always can.
    pub const fn meets(&self, other: &When) -> bool {
        match (*self, *other) {
            (When::Rows(a, b), When::Rows(c, d)) => a <= d && c <= b,
            (When::Chip(a), When::Chip(b)) => same_text(a, b),
            _ => true,
        }
    }

    /// The count of this row's plans in `other`.
    const fn shared(&self, other: &When) -> u64 {
        match (*self, *other) {
            (When::Rows(a, b), When::Rows(c, d)) if a <= d && c <= b => {
                let from = if a > c { a } else { c };
                let to = if b < d { b } else { d };
                to - from + 1
            }
            (When::Chip(a), When::Chip(b)) if same_text(a, b) => 1,
            _ => 0,
        }
    }

    const fn count(&self) -> u64 {
        match *self {
            When::Rows(from, to) => to - from + 1,
            When::Chip(_) => 1,
        }
    }

    /// Reads `M=4`, `M=4..8` with both ends, or `chip=name`.
    pub fn parse(text: &'a str) -> Result<Self, String> {
        let bad = || format!("`@{text}` is not @M=rows, @M=first..last or @chip=name");
        match text.split_once('=') {
            Some(("chip", name)) if !name.is_empty() => Ok(When::Chip(name)),
            Some(("M", span)) => {
                let (from, to) = span.split_once("..").unwrap_or((span, span));
                let from = from.parse::<u64>().map_err(|_| bad())?;
                let to = to.parse::<u64>().map_err(|_| bad())?;
                if from > to {
                    return Err(bad());
                }
                Ok(When::Rows(from, to))
            }
            _ => Err(bad()),
        }
    }
}

/// The value of the row that holds at `target`.
pub fn pick(table: &[Row], target: &Target) -> Option<usize> {
    table.iter().find(|r| r.when.holds(target)).map(|r| r.value)
}

/// Whether one plan matches at most one row.
pub const fn apart(table: &[Row]) -> bool {
    let mut i = 0;
    while i < table.len() {
        let mut j = i + 1;
        while j < table.len() {
            if table[i].when.meets(&table[j].when) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Whether some row gives `value`.
pub const fn gives(table: &[Row], value: usize) -> bool {
    let mut i = 0;
    while i < table.len() {
        if table[i].value == value {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether `row` gives what `under` and `base` give without it.
pub const fn repeats(row: &Row, under: &[Row], base: usize) -> bool {
    let mut covered = 0;
    let mut i = 0;
    while i < under.len() {
        if row.when.meets(&under[i].when) {
            if under[i].value != row.value {
                return false;
            }
            covered += row.when.shared(&under[i].when);
        }
        i += 1;
    }
    covered == row.when.count() || base == row.value
}
