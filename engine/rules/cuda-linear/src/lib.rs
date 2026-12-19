//! CUDA MXFP8 and linear lowering rules.

mod batched;
mod bf16_n256;
#[cfg(test)]
mod bounds_test;
mod gemv_mxfp8;
mod mxfp8_decode;
mod mxfp8_k32;
mod mxfp8_narrow;
pub mod mxfp8_prefill;
mod nvfp4;
pub mod picked_group;
mod picked_mxfp4;

pub use tessera_device::form_bf16 as plain_bf16;
use tessera_device::module_text as kernel_text;
pub use tessera_linear::match_matmul;
use tessera_linear::{MatmulSite, match_matmul_with};

tessera_kernel_registry::kernel_header!("cuda-linear", "mxfp8_k32_tc.cuh");
tessera_kernel_registry::kernel_header!("cuda-linear", "linear_util.cuh");

/// Included texts for `device_module!` files that use the shared helpers.
pub(crate) const LINEAR_UTIL: &[(&str, &str)] =
    &[("linear_util.cuh", include_str!("linear_util.cuh"))];
/// Included texts for the picked matmul files.
pub(crate) const PICKED_UTIL: &[(&str, &str)] = &[LINEAR_UTIL[0], picked_group::HEADER];
/// Included texts for the prefill matmul files.
pub(crate) const PREFILL_UTIL: &[(&str, &str)] = &[
    LINEAR_UTIL[0],
    ("prefill_util.cuh", include_str!("prefill_util.cuh")),
];

pub fn flag(cond: bool, bit: u32) -> u32 {
    if cond { bit } else { 0 }
}
