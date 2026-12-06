//! Metal argmax, attention residual, batched matmul, convolution and rope kernels.

mod argmax;
mod attn_res;
mod batched;
mod hc_post_metal;
mod neighbours;
mod norm_gate_metal;
mod rope;

use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::included_text as kernel_text;

pub(crate) fn form_bf16(f: &dyn Stored) -> Option<bool> {
    if f.name() == F32_FORM.name() {
        Some(false)
    } else if f.name() == BF16_FORM.name() {
        Some(true)
    } else {
        None
    }
}
