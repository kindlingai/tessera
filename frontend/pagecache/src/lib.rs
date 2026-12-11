//! Maps files and evicts their pages from the OS cache.

#[cfg(test)]
mod pagecache_test;

use std::fs;
use std::io;
use std::sync::OnceLock;
use tessera_engine::progress::Step;

/// Bytes prefaulted and evicted per mmap window.
const MAP_WINDOW: usize = 4 << 20;

const PROT_READ: std::ffi::c_int = 1;
const MAP_SHARED: std::ffi::c_int = 1;
const MADV_WILLNEED: std::ffi::c_int = 3;
const MADV_DONTNEED: std::ffi::c_int = 4;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const MADV_POPULATE_READ: std::ffi::c_int = 22;

/// Runtime OS page size, at least 4 KiB.
pub fn page_size() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| {
        unsafe extern "C" {
            fn getpagesize() -> std::ffi::c_int;
        }
        // SAFETY: `getpagesize` queries a constant kernel property.
        let raw = usize::try_from(unsafe { getpagesize() }).unwrap_or(4096);
        if raw >= 4096 && raw.is_power_of_two() {
            raw
        } else {
            raw.max(4096).next_power_of_two()
        }
    })
}

/// Strictly interior page-aligned span safe to evict.
fn evict_bounds(start: usize, end: usize, file_len: usize, page: usize) -> (usize, usize) {
    let Some(lo) = start.checked_next_multiple_of(page) else {
        return (0, 0);
    };
    let hi = if end == file_len {
        file_len
    } else {
        end & !(page - 1)
    };
    if hi > lo { (lo, hi) } else { (lo, lo) }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const POSIX_FADV_DONTNEED: std::ffi::c_int = 4;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" {
    fn posix_fadvise(
        fd: std::ffi::c_int,
        offset: i64,
        len: i64,
        advice: std::ffi::c_int,
    ) -> std::ffi::c_int;
}

unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: std::ffi::c_int,
        flags: std::ffi::c_int,
        fd: std::ffi::c_int,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> std::ffi::c_int;
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: std::ffi::c_int)
    -> std::ffi::c_int;
}

/// Drops Linux page cache from `at` for `len` bytes.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn fadvise_dontneed(file: &fs::File, at: u64, len: u64) {
    use std::os::fd::AsRawFd;
    let (Ok(off), Ok(size)) = (i64::try_from(at), i64::try_from(len)) else {
        return;
    };
    // SAFETY: `file` owns the descriptor during this call.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), off, size, POSIX_FADV_DONTNEED);
    }
}

/// Non-Linux targets leave the OS file cache alone.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
fn fadvise_dontneed(_file: &fs::File, _at: u64, _len: u64) {}

/// Drops Linux page cache for `file` after buffered reads.
pub fn evict_cache(file: &fs::File) {
    fadvise_dontneed(file, 0, 0);
}

/// Drops Linux page cache for one span.
pub fn evict_range(file: &fs::File, at: u64, len: usize) {
    if len == 0 {
        return;
    }
    fadvise_dontneed(file, at, len as u64);
}

/// Whole read-only file mapping with page-aligned window eviction.
pub struct Map {
    base: *mut u8,
    len: usize,
    page: usize,
}

// SAFETY: Read-only file mapping shared across reader threads.
unsafe impl Send for Map {}
// SAFETY: Read-only file mapping shared across reader threads.
unsafe impl Sync for Map {}

impl Map {
    pub fn new(file: &fs::File) -> io::Result<Self> {
        use std::os::fd::AsRawFd;
        let raw_len = file.metadata()?.len();
        let len = usize::try_from(raw_len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "file exceeds address space")
        })?;
        let page = page_size();
        if len == 0 {
            return Ok(Self {
                base: std::ptr::null_mut(),
                len: 0,
                page,
            });
        }
        // SAFETY: `file` owns the descriptor and offset 0 is page-aligned.
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if p as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            base: p.cast::<u8>(),
            len,
            page,
        })
    }

    fn prefault(&self, a: usize, n: usize) -> io::Result<()> {
        if n == 0 {
            return Ok(());
        }
        // SAFETY: `a` is page-aligned and `a + n <= self.len`.
        let ptr = unsafe { self.base.add(a) }.cast::<std::ffi::c_void>();
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        {
            // SAFETY: `ptr` is page-aligned within the live mapping.
            let rc = unsafe { madvise(ptr, n, MADV_POPULATE_READ) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if !matches!(
                err.kind(),
                io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
            ) {
                return Err(err);
            }
        }
        // SAFETY: `ptr` is page-aligned within the live mapping.
        unsafe {
            let _ = madvise(ptr, n, MADV_WILLNEED);
        }
        Ok(())
    }

    fn dontneed(&self, a: usize, n: usize) {
        if n == 0 {
            return;
        }
        // SAFETY: `a` is page-aligned within the live mapping.
        let ptr = unsafe { self.base.add(a) }.cast::<std::ffi::c_void>();
        unsafe {
            let _ = madvise(ptr, n, MADV_DONTNEED);
        }
    }

    /// Prefaults, copies and evicts complete interior pages per window.
    pub fn copy_out(
        &self,
        cached: &fs::File,
        at: u64,
        into: &mut [u8],
        track: Option<&Step>,
    ) -> io::Result<()> {
        if into.is_empty() {
            return Ok(());
        }
        let end = at
            .checked_add(into.len() as u64)
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        if end > self.len as u64 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let page = self.page;
        let window = MAP_WINDOW.next_multiple_of(page);
        let mut done = 0usize;
        while done < into.len() {
            let cur = at as usize + done;
            let limit = (cur + (into.len() - done)).min((cur & !(page - 1)).saturating_add(window));
            let take = limit - cur;
            let pref_a = cur & !(page - 1);
            let pref_b = limit.next_multiple_of(page).min(self.len);
            self.prefault(pref_a, pref_b - pref_a)?;
            // SAFETY: `cur + take <= self.len` was verified above.
            let src = unsafe { std::slice::from_raw_parts(self.base.add(cur), take) };
            into[done..done + take].copy_from_slice(src);
            if let Some(step) = track {
                step.add(take as u64);
            }
            let (evict_a, evict_b) = evict_bounds(cur, limit, self.len, page);
            if evict_b > evict_a {
                let evict_n = evict_b - evict_a;
                self.dontneed(evict_a, evict_n);
                let fadv_len = if evict_b == self.len {
                    0
                } else {
                    evict_n as u64
                };
                fadvise_dontneed(cached, evict_a as u64, fadv_len);
            }
            done += take;
        }
        Ok(())
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        if !self.base.is_null() {
            // SAFETY: `self.base` came from `mmap` with `self.len`.
            unsafe {
                let _ = munmap(self.base.cast::<std::ffi::c_void>(), self.len);
            }
        }
    }
}
