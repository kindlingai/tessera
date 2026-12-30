//! Kernel reference caching tests.

use crate::{Kernel, KernelRef, Launch, Needs, Source, Step};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
struct Counted(Arc<AtomicUsize>);

impl Kernel for Counted {
    fn name(&self) -> &'static str {
        "counted"
    }
    fn source(&self) -> Source {
        self.0.fetch_add(1, Ordering::Relaxed);
        Source::cuda("extern \"C\" __global__ void k() {}\n", "k")
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

/// Entry-only calls cache without computing identity hash.
#[test]
fn entry_caches_source() {
    let calls = Arc::new(AtomicUsize::new(0));
    let k = KernelRef::new(Counted(Arc::clone(&calls)));
    let first = k.entry();
    for _ in 0..100 {
        assert_eq!(k.entry(), first);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[test]
fn lanes_fit_list() {
    let list = crate::Lanes::OneOf(&[32, 64]);
    assert_eq!([16, 32, 64].map(|n| list.fits(n)), [false, true, true]);
    assert_eq!(
        [0, 64].map(|n| crate::Lanes::from(n).fits(32)),
        [true, false]
    );
}

#[test]
fn ax8860_needs_text() {
    let ax8860 = tessera_platform::platform::LowerPlatform {
        backend: "ax8860".into(),
        ..Default::default()
    };
    let fits = [Needs::NONE, Needs::text()].map(|n| n.fits(&ax8860));
    assert_eq!(fits, [false, true]);
}
