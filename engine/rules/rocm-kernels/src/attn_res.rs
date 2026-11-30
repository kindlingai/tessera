//! Fused depth attention residual on ROCm.

tessera_kernels::attn_res_port!(
    gpu tessera_device::Rocm,
    rocm_rule,
    "attn_res_rocm",
    ["warps", "trips", "reg_cache"],
);
