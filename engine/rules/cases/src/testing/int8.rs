//! Host int8 references for rotated trellis matmuls.

use tessera_mem::trellis::MUL1_SCALE;

/// Int8 code of step `S - 510`, ties toward zero.
fn weight_code(d: i32) -> i32 {
    let e = d + 1;
    (e - (e >> 31)) >> 2
}

/// Int8 codes and dequant scale of one rotated span.
fn quantize(v: &[f32]) -> (Vec<i32>, f32) {
    let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    let s = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let q = v
        .iter()
        .map(|x| ((x * s).round_ties_even() as i32).clamp(-127, 127));
    (q.collect(), amax / 127.0)
}

/// Scaled Walsh-Hadamard transform of each 128 block.
fn rotate(v: &mut [f32]) {
    for blk in v.chunks_mut(128) {
        for h in (0..7).map(|b| 1 << b) {
            for i in (0..128).filter(|i| i & h == 0) {
                (blk[i], blk[i + h]) = (blk[i] + blk[i + h], blk[i] - blk[i + h]);
            }
        }
        blk.iter_mut().for_each(|x| *x *= 0.088_388_346);
    }
}

/// Rotated int8 rows by pmul1x-f16 codes, one scale per `span`.
pub fn int8_turned(x: &[f32], [suh, w, svh]: [&[f32]; 3], span: usize) -> Vec<f32> {
    let k = suh.len();
    let code = |v: &f32| weight_code((v / MUL1_SCALE).round() as i32);
    let wq: Vec<i32> = w.iter().map(code).collect();
    let mut out = Vec::new();
    for row in x.chunks(k) {
        let mut xr: Vec<f32> = row.iter().zip(suh).map(|(a, s)| a * s).collect();
        rotate(&mut xr);
        let spans: Vec<_> = xr.chunks(span).map(quantize).collect();
        let dot = |wr: &[i32]| {
            let mut acc = 0f32;
            for ((q, s), c) in spans.iter().zip(wr.chunks(span)) {
                let sum: i32 = q.iter().zip(c).map(|(a, b)| a * b).sum();
                acc = (sum as f32).mul_add(*s, acc);
            }
            acc * (4.0 * MUL1_SCALE)
        };
        let mut y: Vec<f32> = wq.chunks(k).map(dot).collect();
        rotate(&mut y);
        out.extend(y.iter().zip(svh).map(|(v, s)| v * s));
    }
    out
}
