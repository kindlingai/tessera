use crate::sums::{KERNEL, STOP_TIMEOUT, reject_bf16};
use std::time::Duration;
use tessera_device::{Backend, Options, flatten};

#[test]
fn sums_bf16_reject_stop() {
    let msg = reject_bf16("all-reduce").to_string();
    assert!(msg.contains("sums=grid") && msg.contains("BF16") && msg.contains("--sums arx"));
    assert!(STOP_TIMEOUT > Duration::ZERO && STOP_TIMEOUT <= Duration::from_secs(30));
    // sum.cu flattens cleanly and keeps timeout on shutdown.
    let text = flatten("sum.cu", KERNEL, &|_| None, &Options::plain(Backend::Cuda))
        .unwrap()
        .text;
    assert!(text.contains("tessera_sums") && text.contains("tessera_hand"));
    assert!(!text.contains("if (n == 0) return;"));
}
