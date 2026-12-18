use super::{Fns, Program, Rtc, SUCCESS};
use crate::Error;
use crate::rtc_search::Search;
use std::ffi::{c_char, c_int};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

static INSIDE: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn create(
    p: *mut Program,
    _: *const c_char,
    _: *const c_char,
    _: c_int,
    _: *const *const c_char,
    _: *const *const c_char,
) -> c_int {
    unsafe { *p = std::ptr::dangling_mut() };
    SUCCESS
}

unsafe extern "C" fn compile(_: Program, _: c_int, _: *const *const c_char) -> c_int {
    let now = INSIDE.fetch_add(1, Ordering::SeqCst) + 1;
    MOST.fetch_max(now, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(2));
    INSIDE.fetch_sub(1, Ordering::SeqCst);
    SUCCESS
}

unsafe extern "C" fn size(_: Program, n: *mut usize) -> c_int {
    unsafe { *n = 0 };
    SUCCESS
}

unsafe extern "C" fn read(_: Program, _: *mut c_char) -> c_int {
    SUCCESS
}

unsafe extern "C" fn destroy(_: *mut Program) -> c_int {
    SUCCESS
}

#[test]
fn nvrtc_compiles_one_at_a_time() {
    #[cfg(feature = "cuda")]
    assert!(crate::cuda::driver::NVRTC.serial.is_some());
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let fns = Fns {
        create,
        compile,
        code_size: size,
        code: read,
        #[cfg(feature = "cuda")]
        cubin_size: None,
        #[cfg(feature = "cuda")]
        cubin: None,
        log_size: size,
        log: read,
        destroy,
        version: None,
    };
    let rtc = Rtc {
        name: "fake",
        prefix: "fake",
        code: "PTX",
        libraries: &[],
        search: Search {
            noun: "fake",
            homes: &[],
            roots: &[],
            subdirs: &[],
            library: "",
            builtins: "",
        },
        install: "",
        error: Error::Cuda,
        serial: Some(&ONE),
        lib: OnceLock::new(),
    };
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..4 {
                    rtc.compile_with(&fns, "k", "", &[], "PTX", size, read)
                        .unwrap();
                }
            });
        }
    });
    assert_eq!(MOST.load(Ordering::SeqCst), 1);
}
