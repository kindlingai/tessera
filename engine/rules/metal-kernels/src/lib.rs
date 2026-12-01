//! Metal argmax, attention residual, batched matmul, and convolution kernels.

mod argmax;
mod attn_res;
mod batched;
mod neighbours;

use tessera_lower::form::METAL_PRELUDE;
use tessera_lower::module::Module;

/// The file's text. A reader of `FP8_LUT` gets the prelude.
fn kernel_text(m: &'static Module) -> &'static str {
    if m.raw.contains("FP8_LUT") {
        tessera_lower::prefixed(METAL_PRELUDE, m.raw)
    } else {
        m.raw
    }
}
