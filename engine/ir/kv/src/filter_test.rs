use crate::filter::{
    FilterContext, KvFilter, PageAction, Preset, SpanKind, TokenSpan, project_spans,
};
use crate::tiering::{EVICT_COLD, EVICT_HOT, EVICT_MIDDLE, EVICT_PINNED, EVICT_SHARED};
use crate::{Aged, Lanes, Spot};

fn spot(at: usize, len: usize, holders: u32) -> Spot {
    Spot {
        slot: 0,
        at,
        len,
        holders,
    }
}

#[test]
fn span_projection_and_presets() {
    let spans = [
        TokenSpan::new(0, 10, SpanKind::SYSTEM),
        TokenSpan::new(10, 48, SpanKind::THINKING),
        TokenSpan::new(48, 64, SpanKind::TOOL_RESULT),
    ];
    let masks = project_spans(&spans, 16, 4);
    assert!(masks[0].contains(SpanKind::SYSTEM) && masks[0].contains(SpanKind::THINKING));
    assert_eq!(
        (masks[1], masks[3]),
        (SpanKind::THINKING, SpanKind::TOOL_RESULT)
    );
    assert_eq!(
        SpanKind::from_name("tool_result"),
        Some(SpanKind::TOOL_RESULT)
    );
    assert_eq!(masks[0].names(), vec!["system", "thinking"]);

    let mut lanes = Lanes::new(16, 256, 2, 16);
    lanes.enable_tier(64, Box::new(Aged::default()));
    lanes.set_filter(Box::new(Preset::ToolCold));
    let pages: Vec<u32> = (0..24).collect();
    lanes.set_spans(
        0,
        vec![
            TokenSpan::new(0, 16, SpanKind::SYSTEM),
            TokenSpan::new(16, 48, SpanKind::THINKING),
            TokenSpan::new(48, 80, SpanKind::TOOL_RESULT),
        ],
        24 * 16,
    );
    lanes.refresh_filter(0, 24 * 16, &pages, |_| 1);
    assert_eq!(lanes.class(spot(0, 24, 1), 1), EVICT_PINNED);
    assert_eq!(lanes.class(spot(1, 24, 1), 1), EVICT_COLD);
    assert_eq!(lanes.class(spot(3, 24, 1), 1), EVICT_COLD);
    assert_eq!(lanes.class(spot(20, 24, 1), 1), EVICT_HOT);
    assert_eq!(lanes.class(spot(23, 24, 1), 1), EVICT_PINNED);
    assert_eq!(lanes.class(spot(1, 24, 2), 2), EVICT_SHARED);
}

struct CustomDemote;
impl KvFilter for CustomDemote {
    fn name(&self) -> &str {
        "custom"
    }
    fn filter(&mut self, ctx: &FilterContext) -> Vec<(usize, PageAction)> {
        ctx.pages
            .iter()
            .filter(|p| p.spans.contains(SpanKind::THINKING))
            .map(|p| (p.idx, PageAction::Demote))
            .collect()
    }
}

#[test]
fn filter_survives_enable_tier() {
    let mut lanes = Lanes::new(8, 64, 1, 8);
    lanes.set_filter(Box::new(CustomDemote));
    lanes.enable_tier(16, Box::new(Aged::default()));
    assert_eq!(lanes.filter_name(), Some("custom"));
    let pages: Vec<u32> = (0..6).collect();
    lanes.push_span(0, TokenSpan::new(8, 24, SpanKind::THINKING), 48);
    lanes.refresh_filter(0, 48, &pages, |_| 1);
    assert_eq!(lanes.class(spot(1, 6, 1), 1), EVICT_COLD);
    assert_eq!(lanes.class(spot(5, 6, 1), 1), EVICT_PINNED);
    lanes.clear_slot(0);
    assert_eq!(lanes.class(spot(1, 6, 1), 1), EVICT_MIDDLE);
}
