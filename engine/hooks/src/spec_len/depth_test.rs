use super::{LoadDepth, MAX_K, SpecLen};

fn timed(load: &mut LoadDepth, streams: usize, depth: usize, ms: f64) {
    let key = u32::try_from(streams * (MAX_K + 1) + depth).expect("key");
    load.observe((key, ms));
}

#[test]
fn depth_follows_cost() {
    let spec = SpecLen::fixed(2).with_mtp_seeds();
    let one = || [&spec].into_iter();
    let mut load = LoadDepth::new(4);
    assert_eq!(load.pick(one(), 2), 2);
    timed(&mut load, 1, 2, 90.0);
    timed(&mut load, 1, 2, 30.0);
    assert_eq!(load.pick(one(), 2), 1);
    timed(&mut load, 1, 1, 24.0);
    timed(&mut load, 1, 1, 24.0);
    assert_eq!(load.pick(one(), 2), 2);
    for _ in 0..5 {
        timed(&mut load, 1, 2, 60.0);
    }
    assert_eq!(load.pick(one(), 2), 1);
    timed(&mut load, 1, 1, 24.0);
    assert_eq!(load.pick([&spec, &spec].into_iter(), 2), 2);
}
