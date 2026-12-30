//! A rank without `TESSERA_DEVICE` loads its own card, not card 0.

use tessera_run::Rank;
use tessera_run::testing::{host, layered_plan, pair};

#[test]
fn rank_open_selects_its_ordinal() {
    let mut plan = layered_plan(1, 8, 1.0);
    plan.ranks = 2;
    plan.rank = 1;
    let (_, rank_1, _) = pair();
    let opened = Rank::open(plan, &host(), rank_1);
    drop(opened);
    assert_eq!(tessera_gpukit::device::ordinal(), 1);
}
