//! Fused depth attention residual on CUDA.

tessera_kernels::attn_res_port!(
    gpu tessera_device::Cuda,
    cuda_rule,
    "attn_res_cuda",
    ["warps", "trips", "reg_cache", "min_groups"],
);
