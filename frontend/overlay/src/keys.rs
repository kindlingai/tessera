//! Registry of model key mappers for overlay stems.

use crate::merge::SliceOp;
use scattered_collect::declarative::gather;
pub use scattered_collect::declarative::scatter;

/// Maps one overlay stem to checkpoint names and slices.
pub type KeyMapper = fn(&str) -> Vec<(String, SliceOp)>;

gather! {
    /// Every registered key mapper.
    #[gather]
    pub static KEY_MAPPERS: scattered_collect::ScatteredSlice<KeyMapper>;
}

/// Registers a key mapper function.
#[macro_export]
macro_rules! key_mapper {
    ($map:path) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::KEY_MAPPERS)]
                static MAPPER: $crate::KeyMapper = $map;
            }
        };
    };
}

/// Targets for `stem` from every registered mapper, in registry order.
pub fn mapped_targets(stem: &str) -> Vec<(String, SliceOp)> {
    let mut out = Vec::new();
    for map in KEY_MAPPERS.iter() {
        out.extend(map(stem));
    }
    out
}
