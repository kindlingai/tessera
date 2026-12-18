//! CUDA FITQ 1.0 dense and MoE matmul rules.

mod dense;
#[cfg(test)]
mod fitq_test;
mod moe;

use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};

tessera_kernel_registry::kernel_header!("cuda-fitq", "fitq_decode.cuh");

pub(crate) const DECODE_HDR: &[(&str, &str)] =
    &[("fitq_decode.cuh", include_str!("fitq_decode.cuh"))];
pub(crate) const FLAG_X_BF16: u32 = 1 << 0;
pub(crate) const FLAG_Y_BF16: u32 = 1 << 1;

pub(crate) fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

pub(crate) fn pick_ob(n: usize) -> usize {
    for ob in [128, 64, 32, 16] {
        if n.is_multiple_of(ob) {
            return ob;
        }
    }
    16
}

/// Scratch f32 length for `rows` prepared A8 vectors.
pub(crate) fn prep_f32_len(rows: usize, k: usize) -> usize {
    let a_bytes = rows * k;
    let meta_off = a_bytes.next_multiple_of(16);
    let total = meta_off + rows * 8;
    total.div_ceil(4)
}

/// Shared memory bytes for `fitq_prep_row` on width `k`.
pub(crate) fn prep_smem(k: usize) -> usize {
    (k.min(8192) + 32) * 4
}
