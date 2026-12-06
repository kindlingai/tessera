//! The router lane knob and its default.

use tessera_lower::{Knobs, router_side};

#[test]
fn router_lane_default() {
    let mut knobs = Knobs::default();
    // Unset, the lane serves one-row plans on sm_121 only.
    assert!(router_side(&knobs, "sm_121", 1) && !router_side(&knobs, "sm_121", 2));
    assert!(!router_side(&knobs, "sm_120", 1));
    knobs.set("lanes:router", 0).unwrap();
    assert!(!router_side(&knobs, "sm_121", 1));
    knobs.set("lanes:router", 1).unwrap();
    assert!(router_side(&knobs, "sm_120", 4));
}
