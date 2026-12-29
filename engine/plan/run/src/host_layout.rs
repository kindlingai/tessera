//! Host offsets of paged KV pools.

use std::sync::Arc;
use tessera_kv::remote::RemotePool;

pub use tessera_steps::remote::host_layout;

/// Per-argument override supplied by active remote KV tiering.
#[derive(Clone, Copy, Debug)]
pub enum ArgSub {
    Ptr(u64),
    U32(u32),
}

/// Remote step `(remote_pages, authoritative_slot_tables)` payload.
pub type RemoteStep = (Vec<u32>, Vec<(u32, Vec<u32>)>);

/// Operations configuring or querying active remote KV tiering.
pub enum RemoteKvOp {
    Open {
        pool: Arc<RemotePool>,
        pages: usize,
        page: usize,
    },
    SetStep(Option<RemoteStep>),
    Active,
}
