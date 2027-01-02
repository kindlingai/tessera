//! Vectorized CUDA argmax rule over F32 and BF16 rows.

use tessera_kernels::argmax::Entry;
use tessera_lower::GUESS;

tessera_lower::kernel_module! {
    file = "argmax.cu",
    base = tessera_kernels::argmax,
    rule = "cuda_argmax",
    row = Entry::new("cuda_argmax_row", "rocm_argmax_row"),
    part = Entry::new("cuda_argmax_part", "rocm_argmax_part"),
    fin = Entry::new("cuda_argmax_fin", "rocm_argmax_fin"),
    groups = 128,
    bf16 = true,
    guess = GUESS * 0.25,
}
