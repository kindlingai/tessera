//! Seeded inputs and error checks for tree KDA tests.
pub const ROOT: u32 = u32::MAX;
pub const PA: [u32; 16] = [ROOT, 0, 1, 2, 0, 4, 4, 6, 0, 8, 9, 8, 11, 12, 11, 14];
pub const DP: [u32; 16] = [0, 1, 2, 3, 1, 2, 2, 3, 1, 2, 3, 2, 3, 4, 3, 4];
pub const ACC: [usize; 5] = [0, 8, 11, 12, 13];
/// `n` seeded values in `lo..hi`.
pub fn det(n: usize, mut s: u64, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            lo + (hi - lo) * (((s >> 33) as f32) / ((1u64 << 31) as f32))
        })
        .collect()
}
/// Returns `(max_abs, max_norm)` where `norm = |a-b|/max(1,|b|)`.
pub fn err_b(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold((0.0f32, 0.0f32), |(ma, mn), (&x, &y)| {
            assert!(x.is_finite() && y.is_finite());
            let d = (x - y).abs();
            (ma.max(d), mn.max(d / y.abs().max(1.0)))
        })
}
