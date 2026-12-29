#[test]
#[should_panic(expected = "dev snap past snap")]
fn snap_at_overflow_panics() {
    crate::kv::snap_at(u64::MAX - 8, 8, 16);
}

#[test]
#[should_panic(expected = "kv upload past allocation")]
fn kv_upload_overflow_panics() {
    // Wrapping `off + len` passes a plain check in release.
    crate::paged::bound("kv upload", usize::MAX, 1, usize::MAX);
}

#[test]
fn metal_no_zero() {
    use tessera_gpukit::backend::Backend;
    use tessera_run::held::Holds;

    for holds in [Holds::Weights, Holds::Kept, Holds::Control, Holds::Other] {
        assert!(!crate::kv::should_zero_alloc(Backend::Metal, holds));
        assert!(crate::kv::should_zero_alloc(Backend::Cuda, holds));
        assert!(crate::kv::should_zero_alloc(Backend::Rocm, holds));
        assert!(crate::kv::should_zero_alloc(Backend::Intel, holds));
    }
}

#[test]
fn trim_and_resize() {
    use crate::device::Runner;
    use crate::tiny_test::{TinyDevice, kept_info, lock_ctx};
    use std::sync::Arc;
    use tessera_engine_settings::Settings;
    use tessera_lower::{Plan, Slot};
    use tessera_run::Run;

    let (_guard, ctx) = lock_ctx();
    {
        let mut s = ctx.state();
        s.unified = true;
        s.mapped = true;
    }

    let mk = |kept_bytes: usize, scratch_bytes: usize| Plan {
        id: Plan::fresh(),
        zones: vec![0, 0],
        buffers: vec![kept_bytes, scratch_bytes],
        kept: vec![(0, Slot::floats(0, kept_bytes / 4))],
        kept_info: vec![kept_info(1, (kept_bytes / 16) as u32, 4, 16)],
        ..Plan::default()
    };

    // Warm giant scratch, then return to decode.
    let decode = Arc::new(mk(4096, 1024));
    let warm = Arc::new(mk(4096, 2 << 20));
    let mut runner = Runner::<TinyDevice>::new((*decode).clone(), &Settings::default()).unwrap();
    let sentinel = vec![0x5au8; 4096];
    runner
        .held_mut()
        .upload(decode.kept[0].1, &sentinel)
        .unwrap();

    runner.replan_shared(Arc::clone(&warm)).unwrap();
    assert_eq!(runner.held().scratch_bytes(), 2 << 20);
    runner.replan_shared(Arc::clone(&decode)).unwrap();
    assert_eq!(runner.held().scratch_bytes(), 2 << 20);

    // Trim scratch without recompiling or losing kept bytes.
    let compiles_before = ctx.state().compiles;
    runner.trim_scratch().unwrap();
    assert_eq!(runner.held().scratch_bytes(), 1024);
    assert_eq!(ctx.state().compiles, compiles_before);
    assert_eq!(runner.held().bytes(decode.kept[0].1).unwrap(), sentinel);

    // Resizing kept pool drops oversized scratch first.
    runner.replan_shared(Arc::clone(&warm)).unwrap();
    assert_eq!(runner.held().scratch_bytes(), 2 << 20);
    let resized_kv = Arc::new(mk(8192, 1024));
    runner.replan_shared(Arc::clone(&resized_kv)).unwrap();
    assert_eq!(runner.held().scratch_bytes(), 1024);
    let got = runner.held().bytes(resized_kv.kept[0].1).unwrap();
    assert_eq!(&got[..4096], &sentinel[..]);
}
