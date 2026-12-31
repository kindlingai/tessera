//! End-to-end CPU tests for MongrelKV across three families.

use std::fs;
use std::path::PathBuf;
use tessera_models::{gemma4, nemotron_h, qwen35};
use tessera_parity::mongrel::{gemma4_sparse, nemotron_chsp, qwen35_mhsp};
use tessera_trace::Linear;

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-mk-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn gemma_cfg() -> gemma4::Config {
    let mut c = gemma4::small();
    (
        c.stack.max_seqs,
        c.stack.max_context,
        c.stack.vocab,
        c.stack.hidden,
    ) = (2, 32, 64, 32);
    (
        c.stack.heads,
        c.stack.head_dim,
        c.stack.ffn,
        c.kv_heads,
        c.full_kv_heads,
    ) = (2, 16, 64, 2, 2);
    (c.full_head_dim, c.full_turned, c.per_layer, c.window) = (64, 16, 0, 4);
    c
}

#[test]
fn gemma4_sparse_mkkv() {
    gemma4_sparse(gemma4::stepper::<Linear>(&gemma_cfg()));
}

#[test]
fn qwen35_mhsp_parity() {
    let mut cfg = qwen35::small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 16);
    let dir = scratch("mhsp");
    qwen35_mhsp(
        qwen35::stepper(&cfg),
        cfg.stack.hidden as u32,
        cfg.stack.vocab as u32,
        &dir,
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nemotron_chsp_parity() {
    let mut cfg = nemotron_h::Config::small();
    (
        cfg.stack.max_seqs,
        cfg.stack.max_context,
        cfg.mamba.head_dim,
        cfg.mamba.state_size,
    ) = (2, 16, 8, 8);
    let dir = scratch("chsp");
    nemotron_chsp(
        nemotron_h::stepper(&cfg),
        gemma4::stepper::<Linear>(&gemma_cfg()),
        cfg.stack.hidden as u32,
        cfg.stack.heads as u32,
        &dir,
    );
    let _ = fs::remove_dir_all(&dir);
}
