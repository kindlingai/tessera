//! Fused depth attention residual on Metal.

use tessera_kernels::attn_res::{Port, propose};
use tessera_lower::{Backend, Draft, Needs, T, Tree, kernel_module};

kernel_module!(ATTN_RES = "attn_res.metal");

static PORT: Port = Port {
    module: &ATTN_RES,
    text: |m| m.text,
    names: ["attn_res_metal", "attn_res_metal_n3"],
    entries: ["attn_res_metal_n1", "attn_res_metal_n3"],
    knobs: &["warps", "trips"],
    query_bytes: 0,
    needs: |group_bytes, group_threads| Needs {
        lanes: 32,
        group_bytes,
        group_threads,
        compiler: true,
        msl_bfloat: true,
        lacks: Backend::Metal.others(),
        ..Needs::default()
    },
};

fn fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, &PORT)
}

tessera_lower::rule!("attn_res_metal", fused);
