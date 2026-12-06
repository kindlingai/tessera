//! CUDA LM head picks, screened by an INT4 copy.

mod dualhead;

pub use dualhead::{SCREEN_AB_KERNEL, SCREEN_KERNEL};

use tessera_device::module_text as kernel_text;
