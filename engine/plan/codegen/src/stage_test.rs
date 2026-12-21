//! Row stage tests.

use crate::stage::{Row, apply};

#[test]
fn mul_clamp_bits() {
    let c = 10.0f32;
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let e = [nan, inf, -inf, c, -c, 0.0, -0.0, 9.5, -11.0, 1e30];
    let pairs = e.iter().flat_map(|g| e.iter().map(move |u| (*g, *u)));
    let (gate, up): (Vec<f32>, Vec<f32>) = pairs.unzip();
    let mut fused = gate.clone();
    apply(Row::MulClamp, &mut fused, &up, c);
    let mut held = up.clone();
    apply(Row::Min, &mut held, &[], c);
    apply(Row::Max, &mut held, &[], -c);
    let mut split = gate.clone();
    apply(Row::Mul, &mut split, &held, 0.0);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&fused), bits(&split));
}
