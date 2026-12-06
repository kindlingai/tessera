//! Core drafter runtime and speculative decode loop.

#[doc(hidden)]
pub mod spec_loop;
#[cfg(test)]
mod spec_loop_test;
#[doc(hidden)]
pub mod speculate;
#[cfg(test)]
mod speculate_test;

pub use speculate::{Drafter, SpecStats, Speculate};
use tessera_engine_hooks::spec_len;
