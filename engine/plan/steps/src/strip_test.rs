//! Unit tests for L2-resident row-strip region discovery.

use crate::kernel::{RowPlan, pick_strip_rows_with};
use crate::strip::{StripOp, StripVal, StripValRef, build_strip_plan};

fn pick_strip_rows(
    rows: usize,
    align: usize,
    min_rows: usize,
    stages: &[(usize, usize)],
    budget: usize,
) -> Option<usize> {
    pick_strip_rows_with(rows, align, align, min_rows, budget, |s| {
        stages
            .iter()
            .map(|&(fi, w)| (fi as u128 * s as u128 / rows as u128) as usize + w)
            .max()
    })
}

fn mk_val(bytes: usize, len: usize, f: [bool; 4], elem_bytes: usize) -> StripVal {
    StripVal {
        bytes,
        len,
        temp: f[0],
        sliceable: f[1],
        mutable: false,
        output: f[2],
        plain: f[3],
        elem_bytes,
        form: None,
    }
}

fn f32_val(len: usize, temp: bool, output: bool) -> StripVal {
    mk_val(len * 4, len, [temp, true, output, true], 4)
}

fn weight_val(bytes: usize) -> StripVal {
    mk_val(bytes, bytes, [false, false, false, false], 0)
}

fn packed_val(bytes: usize) -> StripVal {
    mk_val(bytes, bytes / 4, [true, true, false, false], 0)
}

fn op(
    rows: usize,
    align: usize,
    min_rows: usize,
    masks: (u16, u16, u16),
    reads: &[usize],
    writes: &[usize],
) -> StripOp<'static> {
    StripOp {
        zone: 0,
        plan: Some(RowPlan {
            rows,
            align,
            min_rows,
            row_reads: masks.0,
            packed_reads: masks.1,
            packed_writes: masks.2,
            stream_reads: 0,
            stream_writes: 0,
        }),
        kernel: None,
        reads: reads.to_vec(),
        writes: writes.to_vec(),
    }
}

fn stream(mut o: StripOp<'static>, sr: u16, sw: u16) -> StripOp<'static> {
    let p = o.plan.as_mut().unwrap();
    (p.stream_reads, p.stream_writes) = (sr, sw);
    o
}

fn sl(of: usize, skip: usize, len: usize) -> StripValRef {
    StripValRef::Slice { of, skip, len }
}

fn opaque(reads: &[usize], writes: &[usize]) -> StripOp<'static> {
    StripOp {
        zone: 0,
        plan: None,
        kernel: None,
        reads: reads.to_vec(),
        writes: writes.to_vec(),
    }
}

#[test]
fn hyperconn_picks_512() {
    // Qwen4 2048-row HyperConn: hn=64MiB, xpre=16.5MiB, W_dn=W_up=2.16MiB.
    let (m, w) = (2048usize, 2_260_992usize);
    let vals = vec![
        f32_val(m * 8192, false, false),
        f32_val(m * 2048, false, false),
        f32_val(m * 4, false, false),
        weight_val(8192 * 4),
        f32_val(m * 8192, true, false),
        f32_val(m * 8192, true, true),
        weight_val(4 * 8192 * 2),
        f32_val(m * 4, true, true),
        packed_val(m * 8192 * 33 / 32),
        weight_val(w),
        packed_val(3 * m * 256 * 4),
        f32_val(m * 256, true, false),
        f32_val(m * 256, true, false),
        weight_val(w),
        f32_val(m * 2048, true, true),
    ];
    let ops = vec![
        stream(
            op(m, 1, 1, (0b0111, 0, 0), &[0, 1, 2, 3], &[4, 5]),
            0b0011,
            2,
        ),
        op(m, 1, 33, (1, 0, 0), &[4, 6], &[7]),
        op(m, 128, 128, (1, 0, 1), &[4], &[8]),
        op(m, 128, 256, (0, 1, 1), &[8, 9], &[10]),
        op(m, 1, 1, (0, 1, 0), &[10], &[11]),
        op(0, 4, 1, (1, 0, 0), &[11], &[12]),
        op(m, 1, 1, (0b101, 0, 0), &[12, 13, 4], &[14]),
    ];
    // Pre-retire peak at 512 is 24.94 MB.
    let strict = build_strip_plan(&ops, &vals, 22_000_000).expect("strict 256");
    assert_eq!(strict.regions[0][0][0].rows, 256);
    let plan = build_strip_plan(&ops, &vals, 27_500_000).expect("strips hyperconn");
    assert_eq!(plan.regions.len(), 1);
    assert_eq!(plan.regions[0].len(), 4);
    assert_eq!(plan.regions[0][0].len(), 7);
    assert_eq!(plan.regions[0][0][0].rows, 512);
    assert_eq!(plan.edges, (0..27).map(|i| (i, i + 1)).collect::<Vec<_>>());
    assert_eq!(
        plan.regions[0][1][0].reads[0],
        StripValRef::Slice {
            of: 0,
            skip: 512 * 8192,
            len: 512 * 8192,
        }
    );
    assert_eq!(plan.regions[0][1][0].reads[3], StripValRef::Keep(3));
}

#[test]
fn gdn_out_strips() {
    let build = |m: usize, sr: u16, budget: usize| {
        let vals = vec![
            f32_val(m * 4096, false, false),
            f32_val(m * 4096, false, false),
            weight_val(128 * 4),
            f32_val(m * 4096, true, false),
            packed_val(m * 4096 * 33 / 32),
            weight_val(9_043_968),
            f32_val(m * 2048, true, true),
        ];
        let ops = vec![
            stream(op(m, 1, 1, (0b011, 0, 0), &[0, 1, 2], &[3]), sr, 0),
            op(m, 128, 128, (1, 0, 1), &[3], &[4]),
            op(m, 128, 384, (0, 1, 0), &[4, 5], &[6]),
        ];
        build_strip_plan(&ops, &vals, budget)
    };
    let p2k = build(2048, 0b011, 22_000_000).expect("strips streaming gdn out");
    assert_eq!(p2k.regions[0].len(), 2);
    assert_eq!(p2k.regions[0][0][0].rows, 1024);
    assert!(build(1024, 0b011, 22_000_000).is_none());
    // Cached boundary slices drop strip size from 1024 to 512.
    let cached = build(2048, 0, 27_500_000).expect("budgets cached boundaries");
    assert_eq!(cached.regions[0][0][0].rows, 512);
    // Cached output write alone drops 1024 to 512.
    let tight = build(2048, 0b011, 21_500_000).expect("budgets cached out write");
    assert_eq!(tight.regions[0][0][0].rows, 512);
}

#[test]
fn skips_large_weights() {
    let m = 2048usize;
    let vals = vec![
        f32_val(m * 4096, false, false),
        f32_val(m * 4096, true, false),
        weight_val(24_000_000),
        f32_val(m * 2048, true, true),
    ];
    let ops = vec![
        op(m, 1, 1, (1, 0, 0), &[0], &[1]),
        op(m, 128, 128, (1, 0, 0), &[1, 2], &[3]),
    ];
    assert!(build_strip_plan(&ops, &vals, 22_000_000).is_none());
}

#[test]
fn skips_non_convex() {
    let m = 2048usize;
    let vals = vec![
        f32_val(m * 8192, false, false),
        f32_val(m * 8192, true, false),
        f32_val(m * 256, true, false),
        f32_val(m * 256, true, true),
    ];
    let ops = vec![
        op(m, 128, 128, (1, 0, 0), &[0], &[1]),
        StripOp {
            zone: 0,
            plan: None,
            kernel: None,
            reads: vec![1],
            writes: vec![2],
        },
        op(m, 128, 128, (0b11, 0, 0), &[1, 2], &[3]),
    ];
    assert!(build_strip_plan(&ops, &vals, 22_000_000).is_none());
}

#[test]
fn skips_unsafe_edges() {
    let m = 2048usize;
    let base = || {
        vec![
            f32_val(m * 8192, false, false),
            f32_val(m * 8192, true, false),
            f32_val(m * 256, true, true),
        ]
    };
    // Reject non-row read of internal temp.
    let ops = [
        op(m, 128, 128, (1, 0, 0), &[0], &[1]),
        op(m, 128, 128, (0, 0, 0), &[1], &[2]),
    ];
    assert!(build_strip_plan(&ops, &base(), 22_000_000).is_none());
    // Reject mutable kept or non-sliceable weight row reads.
    let ok = [
        op(m, 128, 128, (1, 0, 0), &[0], &[1]),
        op(m, 128, 128, (1, 0, 0), &[1], &[2]),
    ];
    let mut kept = base();
    kept[0].mutable = true;
    assert!(build_strip_plan(&ok, &kept, 22_000_000).is_none());
    let mut wt = base();
    wt[0].sliceable = false;
    assert!(build_strip_plan(&ok, &wt, 22_000_000).is_none());
    // Reject whole-buffer read of an in-region graph output.
    let vals_out = vec![
        f32_val(m * 8192, false, false),
        f32_val(m * 8192, true, false),
        f32_val(m * 4, true, true),
        f32_val(m * 4, true, true),
    ];
    let ops_out = [
        op(m, 128, 128, (1, 0, 0), &[0], &[1, 2]),
        op(m, 128, 128, (0b01, 0, 0), &[1, 2], &[3]),
    ];
    assert!(build_strip_plan(&ops_out, &vals_out, 22_000_000).is_none());
    // Reject zero alignment and >16-write ops cleanly.
    let bad_align = [
        op(m, 0, 1, (1, 0, 0), &[0], &[1]),
        op(m, 128, 128, (1, 0, 0), &[1], &[2]),
    ];
    assert!(build_strip_plan(&bad_align, &base(), 22_000_000).is_none());
    let mut wide_v = base();
    wide_v.extend((0..16).map(|_| f32_val(m * 4, true, true)));
    let wide_w: Vec<usize> = (1..18).collect();
    let wide = [
        op(m, 128, 128, (1, 0, 0), &[0], &wide_w),
        op(m, 128, 128, (1, 0, 0), &[1], &[18]),
    ];
    assert!(build_strip_plan(&wide, &wide_v, 22_000_000).is_none());
}

#[test]
fn prefers_exact_divisor() {
    let stages = &[(84_410_368, 0), (17_301_504, 2_260_992)];
    assert_eq!(
        pick_strip_rows(2048, 128, 128, stages, 22_000_000),
        Some(512)
    );
    assert_eq!(
        pick_strip_rows(512, 128, 128, &[(21_102_592, 0)], 22_000_000),
        None
    );
    // 1664 picks 640 (384 tail), 640 picks 384.
    assert_eq!(
        pick_strip_rows(1664, 128, 256, &[(45_000_000, 0)], 22_000_000),
        Some(640)
    );
    assert_eq!(
        pick_strip_rows(640, 128, 256, &[(30_000_000, 0)], 22_000_000),
        Some(384)
    );
    // 1025 rows, 4-byte external stride allows 1-row tail.
    let vals = vec![
        f32_val(1025, false, false),
        f32_val(1025 * 8192, true, false),
        f32_val(1025, true, true),
    ];
    let ops = [
        op(1025, 1, 1, (1, 0, 0), &[0], &[1]),
        op(1025, 1, 1, (1, 0, 0), &[1], &[2]),
    ];
    let tail = build_strip_plan(&ops, &vals, 16_800_000).expect("allows 1-row tail");
    let lens: Vec<usize> = tail.regions[0].iter().map(|s| s[0].rows).collect();
    assert_eq!(lens, [512, 512, 1]);
    // Mixed mult=3 with align=128 and external-writer entry gating.
    let mv = vec![
        f32_val(2048 * 8192, false, false),
        f32_val(2048 * 4, true, false),
        f32_val(2048 * 8192, true, false),
        f32_val(2048 * 12, true, true),
    ];
    let mo = [
        opaque(&[0], &[1]),
        op(2048, 1, 1, (1, 0, 0), &[0], &[2]),
        op(6144, 128, 128, (0b11, 0, 0), &[2, 1], &[3]),
    ];
    let mp = build_strip_plan(&mo, &mv, 22_000_000).expect("strips mixed mult");
    let (s0, s1) = (&mp.regions[0][0], &mp.regions[0][1]);
    assert_eq!([s0[0].rows, s0[1].rows], [256, 768]);
    assert_eq!(s1[0].reads[0], sl(0, 256 * 8192, 256 * 8192));
    assert_eq!(s1[1].writes[0], sl(3, 256 * 12, 256 * 12));
    assert!(mp.edges.contains(&(0, 1)) && mp.edges.contains(&(1, 2)));
    // Graph output reused later stays live across intervening ops.
    let rv = vec![
        f32_val(1024 * 256, false, false),
        f32_val(1024 * 6144, true, false),
        f32_val(1024 * 2048, true, true),
        weight_val(7 << 20),
        f32_val(1024 * 256, true, false),
        f32_val(1024 * 256, true, true),
    ];
    let ro = [
        stream(op(1024, 128, 128, (1, 0, 0), &[0], &[1, 2]), 1, 0),
        op(1024, 128, 128, (1, 0, 0), &[1, 3], &[4]),
        op(1024, 128, 128, (0b11, 0, 0), &[1, 2], &[5]),
    ];
    // 512 rows peaks at 23.5 MiB > 20 MiB.
    let rp = build_strip_plan(&ro, &rv, 20 << 20).expect("keeps reused output live");
    assert_eq!([rp.regions[0][0].len(), rp.regions[0][0][0].rows], [3, 256]);
}
