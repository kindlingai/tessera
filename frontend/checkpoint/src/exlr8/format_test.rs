use super::format::{codes, halves, record};
use super::qheal::View;
use crate::file::File;
use std::path::Path;
use tessera_engine::trellis::rotated;

/// The four layer 44 matrices of each sample.
const NAMES: [&str; 4] = [
    "self_attn.o_proj",
    "self_attn.q_b_proj",
    "self_attn.q_a_proj",
    "self_attn.kv_a_proj_with_mqa",
];

/// f32 to bf16 bits, nearest even.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

/// Differing bf16 values, and worst error past 1 ulp.
fn differ(got: &[f32], want: &[u16]) -> (usize, f32) {
    let rms = (got.iter().map(|x| x * x).sum::<f32>() / got.len() as f32).sqrt();
    let (mut wrong, mut worst) = (0, 0f32);
    for (x, w) in got.iter().zip(want) {
        let ulps = (i32::from(bf16(*x)) - i32::from(*w)).abs();
        wrong += usize::from(ulps > 0);
        if ulps > 1 {
            worst = worst.max((x - f32::from_bits(u32::from(*w) << 16)).abs() / rms);
        }
    }
    (wrong, worst)
}

/// Needs `TESSERA_K56_SAMPLES`: K5 and K6 mul1-f16 encodes and weights.
#[test]
#[ignore]
#[expect(
    clippy::disallowed_methods,
    reason = "the sample directory comes from the caller"
)]
fn encoder_weights_match() {
    let dir = std::env::var("TESSERA_K56_SAMPLES").unwrap();
    for k in [5, 6] {
        let at = |what: &str| Path::new(&dir).join(format!("k{k}-{what}-044.safetensors"));
        let (file, dw) = (
            File::open(&at("exlr8-dense")).unwrap(),
            File::open(&at("dw")).unwrap(),
        );
        for name in NAMES {
            let f = View::plain(&file);
            let r = record(f, name).unwrap();
            let side = |s: &str| halves(f, &format!("{name}.{s}")).unwrap();
            let t = codes(f, name).unwrap();
            let got = rotated(&t, r.inp, r.out, &side("suh"), &side("svh"));
            let want = dw.bytes(&format!("model.layers.44.{name}.weight")).unwrap();
            let want: Vec<u16> = want
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            // f32 sum order flips a few bf16 ulps.
            let (wrong, worst) = differ(&got, &want);
            assert!(
                wrong * 1000 < want.len() && worst < 1e-5,
                "K{k} {name}: {wrong} {worst}"
            );
        }
    }
}
