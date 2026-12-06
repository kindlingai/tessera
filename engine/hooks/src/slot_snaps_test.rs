use crate::kept::Kept;

/// Exact tails the pool evicts drop out with their snapshots.
#[test]
fn evicted_tail_releases() {
    let mut kept = Kept::paged(2, 64, 4, 16);
    let a = kept.admit_exact_snap(&[1; 40], 0).unwrap();
    kept.grow(a.slot, 40).unwrap();
    kept.finish_exact_snaps(a.slot, vec![1; 40], vec![(20, 6)], 40);
    assert_eq!((kept.snap_ids(a.slot), kept.take_gone()), (vec![6], vec![]));
    let b = kept.admit_exact_snap(&[2; 60], 0).unwrap();
    kept.grow(b.slot, 60).unwrap();
    assert_eq!((b.slot != a.slot, kept.take_gone()), (true, vec![a.slot]));
    assert!(kept.snap_ids(a.slot).is_empty());
}

/// Kept 40-row tail with a chunk snapshot at row 6.
fn long_tail(kept: &mut Kept) -> u32 {
    let long: Vec<u32> = [7; 8].into_iter().chain([1; 32]).collect();
    let a = kept.admit_exact_snap(&long, 39).unwrap();
    kept.finish_exact_snaps(a.slot, long, vec![(6, 0)], 40);
    a.slot
}

/// Under marks, short matches spare tails while pages stay free.
#[test]
fn marks_spare_tails() {
    let short = |x| [7; 8].into_iter().chain([x; 10]).collect::<Vec<u32>>();
    let (mut kept, mut plain) = (Kept::new(3, 64), Kept::new(3, 64));
    kept.hold_evicted();
    let (a, p) = (long_tail(&mut kept), long_tail(&mut plain));
    let c = kept.admit_exact_snap(&short(3), 17).unwrap();
    let gone = kept.take_evicted();
    assert_eq!((c.skip, kept.snap_ids(a), gone), (0, vec![0], None));
    kept.admit_exact_snap(&[5; 20], 19).unwrap();
    let d = kept.admit_exact_snap(&short(4), 17).unwrap();
    assert_eq!((d.slot, d.skip, d.restored), (a, 6, Some(0)));
    let gone = kept.take_evicted().map(|(s, t)| (s, t.len()));
    assert_eq!(gone, Some((a, 40)));
    assert_eq!(plain.admit_exact_snap(&short(3), 17).unwrap().slot, p);
}

/// Keeps tail `t` of 40 tokens with four snapshots.
fn keep_tail(kept: &mut Kept, t: u32) -> u32 {
    let a = kept.admit_exact_snap(&[t; 40], 39).unwrap();
    let snaps = vec![(8, 2), (10, 6), (20, 7), (30, 4)];
    kept.finish_exact_snaps(a.slot, vec![t; 40], snaps, 40);
    a.slot
}

/// Idle tails drop landmarks, then prompt ends, oldest tail first.
#[test]
fn idle_snaps_order() {
    let mut kept = Kept::new(2, 64);
    let (x, y) = (keep_tail(&mut kept, 1), keep_tail(&mut kept, 2));
    // The lower slot keeps the newer tail.
    let (old, new) = (x.max(y), keep_tail(&mut kept, 1 + u32::from(y < x)));
    assert_eq!(
        (kept.drop_idle_snap(), kept.snap_ids(old)),
        (Some(old), vec![2, 7, 4])
    );
    let rest: Vec<u32> = std::iter::from_fn(|| kept.drop_idle_snap()).collect();
    let left = (kept.snap_ids(old), kept.snap_ids(new));
    assert_eq!(
        (rest, left),
        (vec![old, new, new, old, new], (vec![2], vec![2]))
    );
}

type Host = (Vec<(u32, u32)>, usize);

fn room(h: &mut Host, n: usize) -> bool {
    h.0.len() + n <= h.1
}

fn clear(h: &mut Host, s: u32, keep: &[u32]) {
    h.0.retain(|x| x.0 != s || keep.contains(&x.1));
}

/// Saves `pair`'s landmarks, then prompt ends, while `host` has room.
fn save_pair(host: &mut Host, slots: usize, pair: &[(u32, u32); 2]) -> [Vec<(usize, u32)>; 2] {
    let mut snaps = [Vec::new(), Vec::new()];
    for (pos, id) in [(10, 6), (20, 7), (30, 4)] {
        for (&(_, slot), s) in pair.iter().zip(&mut snaps) {
            if room(host, crate::snap_need(id, slots)) {
                host.0.push((slot, id));
                s.push((pos, id));
            }
        }
    }
    snaps
}

/// Live answer pairs keep prompt-end room under a cap.
#[test]
fn snap_cap_churn() {
    assert_eq!([3, 5, 6].map(|id| crate::snap_need(id, 2)), [0, 1, 3]);
    let (slots, mut host, mut last) = (6, (Vec::new(), 0), [0, 0]);
    let mut kept = Kept::new(slots, 64);
    // Small caps drain idle copies, a large one keeps some.
    for (t, cap) in [(1, 2), (2, 2), (3, 2), (4, 10)] {
        host.1 = cap;
        let pair = [t, t + 50].map(|t| (t, kept.admit_exact_snap(&[t; 40], 0).unwrap().slot));
        last = pair.map(|p| p.1);
        let snaps = save_pair(&mut host, slots, &pair);
        for ((t, slot), s) in pair.into_iter().zip(snaps) {
            assert!(s.contains(&(30, 4)) && host.0.len() <= host.1);
            kept.finish_exact_snaps(slot, vec![t; 40], s, 40);
            kept.release(&mut host, slot, room, clear);
            assert!(slot == last[1] || host.0.contains(&(last[1], 4)));
        }
        let held = |s: u32| kept.snap_ids(s).iter().all(|&id| host.0.contains(&(s, id)));
        assert!((0..slots as u32).all(held));
    }
    assert_eq!(last.map(|s| kept.snap_ids(s)), [vec![4], vec![6, 7, 4]]);
}
