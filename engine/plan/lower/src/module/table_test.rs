use super::guards::bare_bounds;
use super::table::{Row, Target, When, apart, chip, pick, repeats, rows};
use crate::{Backend, Knob, Knobs, register_knob};

const TABLE: [Row; 2] = [rows(4..=8, 2), rows(24..=32, 3)];

fn at(rows: u64, chip: &str) -> Target<'_> {
    Target { rows, chip }
}

#[test]
fn rows_and_chips_pick() {
    assert_eq!(pick(&TABLE, &at(8, "")), Some(2));
    assert_eq!(pick(&TABLE, &at(9, "")), None);
    assert_eq!(pick(&[chip("sm_100", 3)], &at(1, "sm_100")), Some(3));
    assert_eq!(pick(&[chip("sm_100", 3)], &at(1, "sm_121")), None);
    assert!(apart(&TABLE));
    assert!(!apart(&[rows(4..=8, 2), rows(8..=9, 3)]));
    assert!(!apart(&[chip("a", 2), chip("a", 3)]));
}

#[test]
fn rows_repeat_under() {
    // The base value alone is under the row.
    assert!(repeats(&rows(1..=2, 7), &[], 7));
    assert!(!repeats(&rows(1..=2, 6), &[], 7));
    // Rows of the same value cover it.
    assert!(repeats(&rows(5..=7, 2), &TABLE, 1));
    assert!(!repeats(&rows(5..=9, 2), &TABLE, 1));
    assert!(!repeats(&rows(5..=7, 1), &TABLE, 1));
}

#[test]
fn flags_take_tests() {
    register_knob(Knob {
        kernel: "table_test",
        name: "k",
        least: 1,
        most: 9,
    });
    let mut knobs = Knobs::default();
    knobs.parse("table_test:k=5").unwrap();
    knobs.parse("table_test:k=2@M=16..32").unwrap();
    assert_eq!(knobs.at("table_test", "k", &at(8, "")), Some(5));
    assert_eq!(knobs.at("table_test", "k", &at(32, "")), Some(2));
    // One knob takes rows tests or chip tests, never both.
    let mixed = knobs.parse("table_test:k=3@chip=sm_100").unwrap_err();
    assert!(mixed.contains("overlaps"), "{mixed}");
    let overlap = knobs.parse("table_test:k=4@M=32..40").unwrap_err();
    assert!(overlap.contains("overlaps"), "{overlap}");
    assert!(knobs.parse("table_test:k=4@rows=3").is_err());
    assert_eq!(When::parse("M=4"), Ok(When::Rows(4, 4)));
}

#[test]
fn bounds_need_a_name() {
    let text = "#if defined(TESSERA_HIP)\n__launch_bounds__(64)\n#endif\n\
                __launch_bounds__(WARPS * 32u, GROUPS)\n__launch_bounds__(WARPS * 32u, 3)\n";
    assert_eq!(bare_bounds(text, Backend::Cuda), 1);
    assert_eq!(bare_bounds(text, Backend::Rocm), 2);
}
