//! Kernels and their lowering rules. Linking this crate registers them.

tessera_automod::dir!(
    "src",
    private,
    skip = [
        "argmax",
        "attn_res",
        "batched",
        "gate",
        "gate_down",
        "gate_mm",
        "neighbours",
        "rope",
        "route",
        "ssm"
    ]
);
pub mod argmax;
pub mod attn_res;
pub mod batched;
pub mod gate;
pub mod gate_down;
pub mod gate_mm;
pub mod neighbours;
pub mod rope;
pub mod route;
pub mod ssm;

// Linking this crate registers the row and view rules too.
use tessera_rows as _;
use tessera_views as _;

pub use tessera_rows::mean;
pub use tessera_views::{BLOCK, spin, spin_inline, spin_pair, spin_pair_inline};

pub(crate) use tessera_lower::form::io_name;
pub(crate) use tessera_lower::plan_target;
