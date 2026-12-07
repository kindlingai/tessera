//! Semantic span tags and pluggable KV page filter policies.

use crate::tiering::{EVICT_COLD, EVICT_HOT, EVICT_MIDDLE, EVICT_PINNED, EVICT_SHARED};

/// Semantic span tags attached to token ranges in a slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SpanKind(u8);

impl SpanKind {
    pub const NONE: Self = Self(0);
    pub const SYSTEM: Self = Self(1 << 0);
    pub const USER: Self = Self(1 << 1);
    pub const ASSISTANT: Self = Self(1 << 2);
    pub const THINKING: Self = Self(1 << 3);
    pub const TOOL_CALL: Self = Self(1 << 4);
    pub const TOOL_RESULT: Self = Self(1 << 5);

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0 && other.0 != 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Parses one span tag name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "system" => Some(Self::SYSTEM),
            "user" => Some(Self::USER),
            "assistant" => Some(Self::ASSISTANT),
            "thinking" => Some(Self::THINKING),
            "tool_call" => Some(Self::TOOL_CALL),
            "tool_result" => Some(Self::TOOL_RESULT),
            _ => None,
        }
    }

    /// Names of every tag bit set on `self`.
    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (bit, name) in [
            (Self::SYSTEM, "system"),
            (Self::USER, "user"),
            (Self::ASSISTANT, "assistant"),
            (Self::THINKING, "thinking"),
            (Self::TOOL_CALL, "tool_call"),
            (Self::TOOL_RESULT, "tool_result"),
        ] {
            if self.contains(bit) {
                out.push(name);
            }
        }
        out
    }
}

/// Half-open token range `[start, end)` carrying semantic `kind` tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenSpan {
    pub start: usize,
    pub end: usize,
    pub kind: SpanKind,
}

impl TokenSpan {
    pub const fn new(start: usize, end: usize, kind: SpanKind) -> Self {
        Self { start, end, kind }
    }
}

/// Policy action requested for one logical page in a slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageAction {
    /// Keep resident in VRAM ahead of normal hot pages.
    Pin,
    /// Keep hot in VRAM and allow promotion from host tier.
    Hot,
    /// Normal mid-tier retention priority.
    Middle,
    /// Mark cold so tiering demotes this page first.
    Cold,
    /// Prefer immediate host-tier demotion under pressure.
    Demote,
    /// Forward-compatible discard request (Phase 2).
    Drop,
    /// Forward-compatible lower-bit transcode request (Phase 3).
    Quantize(String),
}

impl PageAction {
    /// Maps an action to its Phase 1 tiering priority level.
    pub fn priority(&self) -> u8 {
        match self {
            Self::Pin => EVICT_PINNED,
            Self::Hot => EVICT_HOT,
            Self::Middle => EVICT_MIDDLE,
            Self::Cold | Self::Demote | Self::Drop | Self::Quantize(_) => EVICT_COLD,
        }
    }

    /// Parses an action from `(op, dtype)`.
    pub fn parse(op: &str, dtype: Option<&str>) -> Option<Self> {
        match op {
            "pin" => Some(Self::Pin),
            "hot" => Some(Self::Hot),
            "middle" => Some(Self::Middle),
            "cold" => Some(Self::Cold),
            "demote" => Some(Self::Demote),
            "drop" => Some(Self::Drop),
            "quantize" => Some(Self::Quantize(dtype.unwrap_or("int4").to_string())),
            _ => None,
        }
    }
}

/// Summary of one logical page passed to a [`KvFilter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageInfo {
    pub idx: usize,
    pub start_pos: usize,
    pub end_pos: usize,
    pub age_pages: usize,
    pub tier: &'static str,
    pub holders: u32,
    pub shared: bool,
    pub spans: SpanKind,
}

/// Slot snapshot passed to [`KvFilter::filter`].
#[derive(Clone, Debug)]
pub struct FilterContext {
    pub slot: u32,
    pub seq_len: usize,
    pub page_rows: usize,
    pub vram_pages: usize,
    pub vram_free: usize,
    pub host_pages: usize,
    pub host_free: usize,
    pub pages: Vec<PageInfo>,
}

/// Policy choosing per-page KV retention actions for a slot.
pub trait KvFilter: Send {
    /// Human-readable filter name.
    fn name(&self) -> &str;

    /// Returns `(logical_page_idx, action)` overrides for `ctx`.
    fn filter(&mut self, ctx: &FilterContext) -> Vec<(usize, PageAction)>;
}

/// Built-in zero-overhead Rust KV filter presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// Demotes completed thinking pages while pinning system and tail.
    ThinkingCold,
    /// Demotes old thinking and tool-result pages first.
    ToolCold,
    /// Keeps system, opening prefix, and recent tail hot.
    LongTail,
}

impl Preset {
    /// Parses a preset name.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "thinking-cold" => Some(Self::ThinkingCold),
            "tool-cold" => Some(Self::ToolCold),
            "long-tail" => Some(Self::LongTail),
            _ => None,
        }
    }
}

impl KvFilter for Preset {
    fn name(&self) -> &str {
        match self {
            Self::ThinkingCold => "thinking-cold",
            Self::ToolCold => "tool-cold",
            Self::LongTail => "long-tail",
        }
    }

    fn filter(&mut self, ctx: &FilterContext) -> Vec<(usize, PageAction)> {
        let mut out = Vec::new();
        for p in &ctx.pages {
            if p.shared || p.age_pages == 0 {
                continue;
            }
            let action = match self {
                Self::ThinkingCold => {
                    if p.spans.contains(SpanKind::SYSTEM) && p.idx < 32 {
                        Some(PageAction::Pin)
                    } else if p.age_pages < 16 {
                        Some(PageAction::Hot)
                    } else if p.spans.contains(SpanKind::THINKING) {
                        Some(PageAction::Cold)
                    } else {
                        None
                    }
                }
                Self::ToolCold => {
                    if p.spans.contains(SpanKind::SYSTEM) && p.idx < 32 {
                        Some(PageAction::Pin)
                    } else if p.age_pages < 16 {
                        Some(PageAction::Hot)
                    } else if p.spans.contains(SpanKind::THINKING)
                        || p.spans.contains(SpanKind::TOOL_RESULT)
                        || p.spans.contains(SpanKind::TOOL_CALL)
                    {
                        Some(PageAction::Cold)
                    } else {
                        None
                    }
                }
                Self::LongTail => {
                    if p.spans.contains(SpanKind::SYSTEM) && p.idx < 32 {
                        Some(PageAction::Pin)
                    } else if p.idx < 8 || p.age_pages < 32 {
                        Some(PageAction::Hot)
                    } else {
                        Some(PageAction::Cold)
                    }
                }
            };
            if let Some(act) = action {
                out.push((p.idx, act));
            }
        }
        out
    }
}

/// Projects token spans onto per-page [`SpanKind`] masks.
pub(crate) fn project_spans(
    spans: &[TokenSpan],
    page_rows: usize,
    page_count: usize,
) -> Vec<SpanKind> {
    let mut out = vec![SpanKind::NONE; page_count];
    if page_rows == 0 || page_count == 0 {
        return out;
    }
    for s in spans {
        if s.start >= s.end || s.kind.is_empty() {
            continue;
        }
        let first = s.start / page_rows;
        let last = (s.end - 1) / page_rows;
        for slot in out
            .iter_mut()
            .take((last + 1).min(page_count))
            .skip(first.min(page_count))
        {
            *slot = slot.union(s.kind);
        }
    }
    out
}

/// Per-slot span state and cached page priority overrides.
#[derive(Default)]
struct SlotFilter {
    spans: Vec<TokenSpan>,
    seq_len: usize,
    last_pages: usize,
    overrides: Vec<Option<u8>>,
}

/// Holds the active [`KvFilter`] and per-slot priority overrides.
pub(crate) struct FilterState {
    filter: Box<dyn KvFilter>,
    slots: Vec<SlotFilter>,
}

impl FilterState {
    pub(crate) fn new(filter: Box<dyn KvFilter>, slots: usize) -> Self {
        Self {
            filter,
            slots: (0..slots).map(|_| SlotFilter::default()).collect(),
        }
    }

    pub(crate) fn name(&self) -> &str {
        self.filter.name()
    }

    pub(crate) fn reset(&mut self) {
        for s in &mut self.slots {
            *s = SlotFilter::default();
        }
    }

    pub(crate) fn clear_slot(&mut self, slot: u32) {
        if let Some(s) = self.slots.get_mut(slot as usize) {
            *s = SlotFilter::default();
        }
    }

    pub(crate) fn set_spans(&mut self, slot: u32, spans: Vec<TokenSpan>, seq_len: usize) {
        if let Some(s) = self.slots.get_mut(slot as usize) {
            s.spans = spans;
            s.seq_len = seq_len;
            s.last_pages = 0;
        }
    }

    pub(crate) fn push_span(&mut self, slot: u32, span: TokenSpan, seq_len: usize) {
        if let Some(s) = self.slots.get_mut(slot as usize) {
            if span.start < span.end && !span.kind.is_empty() {
                s.spans.push(span);
            }
            s.seq_len = s.seq_len.max(seq_len);
            s.last_pages = 0;
        }
    }

    /// Re-evaluates the filter when `slot`'s spans or pages change.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refresh(
        &mut self,
        slot: u32,
        seq_len: usize,
        page_rows: usize,
        pages: &[u32],
        vram_pages: usize,
        vram_free: usize,
        host_pages: usize,
        host_free: usize,
        tier_of: impl Fn(u32) -> &'static str,
        holders_of: impl Fn(u32) -> u32,
    ) {
        let Some(state) = self.slots.get_mut(slot as usize) else {
            return;
        };
        let page_count = pages.len();
        state.seq_len = state.seq_len.max(seq_len);
        if page_count == 0 {
            state.overrides.clear();
            state.last_pages = 0;
            return;
        }
        if state.last_pages == page_count && state.overrides.len() == page_count {
            return;
        }
        let masks = project_spans(&state.spans, page_rows, page_count);
        let mut info = Vec::with_capacity(page_count);
        for (idx, &p) in pages.iter().enumerate() {
            let start_pos = idx * page_rows;
            let end_pos = ((idx + 1) * page_rows).min(state.seq_len.max(start_pos));
            let holders = holders_of(p);
            info.push(PageInfo {
                idx,
                start_pos,
                end_pos,
                age_pages: page_count.saturating_sub(idx + 1),
                tier: tier_of(p),
                holders,
                shared: holders > 1,
                spans: masks[idx],
            });
        }
        let ctx = FilterContext {
            slot,
            seq_len: state.seq_len,
            page_rows,
            vram_pages,
            vram_free,
            host_pages,
            host_free,
            pages: info,
        };
        let actions = self.filter.filter(&ctx);
        state.overrides.clear();
        state.overrides.resize(page_count, None);
        for (idx, act) in actions {
            if let Some(cell) = state.overrides.get_mut(idx) {
                *cell = Some(act.priority());
            }
        }
        state.last_pages = page_count;
    }

    /// Priority override for `(slot, at)`, preserving active and shared invariants.
    pub(crate) fn override_for(
        &self,
        slot: u32,
        at: usize,
        len: usize,
        holders: u32,
    ) -> Option<u8> {
        if at + 1 == len {
            return Some(EVICT_PINNED);
        }
        let ov = self
            .slots
            .get(slot as usize)
            .and_then(|s| s.overrides.get(at))
            .copied()
            .flatten()?;
        if holders > 1 {
            return Some(ov.max(EVICT_SHARED));
        }
        Some(ov)
    }
}
