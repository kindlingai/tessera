//! Stream-ordered multi-card collectives over `libaxccl.so`.

use crate::axcl::{CPtr, Ptr, check_c_err, load_fn, open_first_global};
use crate::driver::Driver;
use std::collections::HashSet;
use std::ffi::{c_char, c_int};
use std::ptr::null_mut;
use std::sync::OnceLock;

/// Size of `axCclRootInfo` exchanged across ranks during communicator init.
pub const ROOT_INFO_BYTES: usize = 128;

pub(crate) const OP_SUM: u32 = 0;

const CCL_LIBS: &[&str] = &[
    "/usr/local/axhelix/lib/libaxccl.so",
    "/usr/lib/libaxccl.so",
    "/usr/lib/x86_64-linux-gnu/libaxccl.so",
    "/usr/lib/aarch64-linux-gnu/libaxccl.so",
    "libaxccl.so",
];

/// Data types accepted by `libaxccl.so` collectives (`axccl.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CclDType {
    Fp16 = 8,
    Fp32 = 9,
    Bf16 = 11,
}

#[repr(C)]
pub(crate) struct RootInfo(pub(crate) [u8; ROOT_INFO_BYTES]);

pub(crate) struct CclApi {
    pub(crate) get_root_info: unsafe extern "C" fn(*mut RootInfo) -> c_int,
    pub(crate) comm_init_rank:
        unsafe extern "C" fn(*mut Ptr, i32, *const RootInfo, i32, i32) -> c_int,
    pub(crate) comm_finalize: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) comm_destroy: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) comm_async_err: unsafe extern "C" fn(Ptr, *mut c_int) -> c_int,
    pub(crate) all_reduce: unsafe extern "C" fn(CPtr, Ptr, usize, u32, u32, Ptr, Ptr) -> c_int,
    pub(crate) all_gather: unsafe extern "C" fn(CPtr, Ptr, usize, u32, Ptr, Ptr) -> c_int,
    pub(crate) reduce_scatter: unsafe extern "C" fn(CPtr, Ptr, usize, u32, u32, Ptr, Ptr) -> c_int,
    pub(crate) err_str: Option<unsafe extern "C" fn(c_int) -> *const c_char>,
}

unsafe impl Send for CclApi {}
unsafe impl Sync for CclApi {}

impl CclApi {
    fn check(&self, rc: c_int, op: &str) -> Result<(), String> {
        check_c_err(rc, op, self.err_str)
    }

    fn open() -> Result<Self, String> {
        let lib = open_first_global(CCL_LIBS)
            .map_err(|last| format!("libaxccl.so unavailable ({last})"))?;
        let find = |name: &str| -> Option<Ptr> { unsafe { lib.function::<Ptr>(name) }.ok() };
        unsafe {
            let init: unsafe extern "C" fn() -> c_int = load_fn(&find, "axCclInit")?;
            let rc = init();
            if rc != 0 {
                return Err(format!("axCclInit: {rc:#x}"));
            }
            Ok(Self {
                get_root_info: load_fn(&find, "axCclGetRootInfo")?,
                comm_init_rank: load_fn(&find, "axCclCommInitRank")?,
                comm_finalize: load_fn(&find, "axCclCommFinalize")?,
                comm_destroy: load_fn(&find, "axCclCommDestroy")?,
                comm_async_err: load_fn(&find, "axCclCommGetAsyncError")?,
                all_reduce: load_fn(&find, "axCclAllReduce")?,
                all_gather: load_fn(&find, "axCclAllGather")?,
                reduce_scatter: load_fn(&find, "axCclReduceScatter")?,
                err_str: load_fn(&find, "axCclGetErrorString").ok(),
            })
        }
    }
}

static CCL_API: OnceLock<Result<CclApi, String>> = OnceLock::new();

fn ccl_api() -> Result<&'static CclApi, String> {
    CCL_API
        .get_or_init(CclApi::open)
        .as_ref()
        .map_err(Clone::clone)
}

/// Encodes `(card_id, device_id)` for topology exchange across ranks.
pub fn encode_peer(drv: &Driver) -> Result<[u8; 8], String> {
    let axcl = drv
        .axcl()
        .ok_or_else(|| "axccl requires the host AXCL runtime".to_string())?;
    let card = axcl.card_id().unwrap_or(u32::MAX);
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&card.to_le_bytes());
    out[4..].copy_from_slice(&axcl.device_id().to_le_bytes());
    Ok(out)
}

/// Verifies all ranks share one card and distinct physical devices.
pub fn check_peers(mine: [u8; 8], peers: &[Vec<u8>], ranks: usize) -> Result<(), String> {
    let my_card = u32::from_le_bytes([mine[0], mine[1], mine[2], mine[3]]);
    let mut devs = HashSet::with_capacity(peers.len());
    let mut same_card = my_card != u32::MAX && peers.len() == ranks;
    for raw in peers {
        if raw.len() != 8 {
            same_card = false;
            continue;
        }
        let card = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let dev = i32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        same_card &= card == my_card;
        devs.insert(dev);
    }
    if !same_card {
        return Err("axccl requires all ranks on one C2C card".into());
    }
    if devs.len() != peers.len() {
        return Err("axccl requires distinct devices per rank".into());
    }
    Ok(())
}

/// Generates rank 0's 128-byte root info token.
pub fn root_info() -> Result<[u8; ROOT_INFO_BYTES], String> {
    let api = ccl_api()?;
    let mut info = RootInfo([0u8; ROOT_INFO_BYTES]);
    api.check(
        unsafe { (api.get_root_info)(&mut info) },
        "axCclGetRootInfo",
    )?;
    Ok(info.0)
}

/// One rank's AXCCL communicator.
pub struct AxCclComm {
    api: &'static CclApi,
    comm: Ptr,
    world_size: usize,
}

unsafe impl Send for AxCclComm {}
unsafe impl Sync for AxCclComm {}

impl Drop for AxCclComm {
    fn drop(&mut self) {
        let _ = unsafe { (self.api.comm_finalize)(self.comm) };
        let _ = unsafe { (self.api.comm_destroy)(self.comm) };
    }
}

impl AxCclComm {
    pub(crate) fn init_with(
        api: &'static CclApi,
        device_id: i32,
        root: &[u8; ROOT_INFO_BYTES],
        world_size: usize,
        rank: usize,
    ) -> Result<Self, String> {
        let mut comm: Ptr = null_mut();
        let info = RootInfo(*root);
        api.check(
            unsafe {
                (api.comm_init_rank)(&mut comm, device_id, &info, world_size as i32, rank as i32)
            },
            "axCclCommInitRank",
        )?;
        Ok(Self {
            api,
            comm,
            world_size,
        })
    }

    /// Initializes this rank's communicator from rank 0's `root`.
    pub fn init_rank(
        drv: &Driver,
        root: &[u8; ROOT_INFO_BYTES],
        world_size: usize,
        rank: usize,
    ) -> Result<Self, String> {
        let api = ccl_api()?;
        let axcl = drv
            .axcl()
            .ok_or_else(|| "axccl requires the host AXCL runtime".to_string())?;
        axcl.with_stream(|_| Self::init_with(api, axcl.device_id(), root, world_size, rank))
    }

    /// Number of ranks in this communicator.
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub(crate) fn submit_on(
        &self,
        stream: Ptr,
        op: &str,
        f: impl FnOnce(&CclApi, Ptr, Ptr) -> c_int,
    ) -> Result<(), String> {
        self.api.check(f(self.api, self.comm, stream), op)
    }

    fn with_stream(
        &self,
        drv: &Driver,
        f: impl FnOnce(Ptr) -> Result<(), String>,
    ) -> Result<(), String> {
        let axcl = drv
            .axcl()
            .ok_or_else(|| "axccl requires the host AXCL runtime".to_string())?;
        axcl.with_stream(f)
    }

    pub(crate) fn ar_on(
        &self,
        stream: Ptr,
        send: u64,
        recv: u64,
        count: usize,
        dtype: CclDType,
    ) -> Result<(), String> {
        self.submit_on(stream, "axCclAllReduce", |a, c, s| unsafe {
            (a.all_reduce)(send as CPtr, recv as Ptr, count, dtype as u32, OP_SUM, c, s)
        })
    }

    pub(crate) fn ag_on(
        &self,
        stream: Ptr,
        send: u64,
        recv: u64,
        count: usize,
        dtype: CclDType,
    ) -> Result<(), String> {
        self.submit_on(stream, "axCclAllGather", |a, c, s| unsafe {
            (a.all_gather)(send as CPtr, recv as Ptr, count, dtype as u32, c, s)
        })
    }

    pub(crate) fn rs_on(
        &self,
        stream: Ptr,
        send: u64,
        recv: u64,
        count: usize,
        dtype: CclDType,
    ) -> Result<(), String> {
        self.submit_on(stream, "axCclReduceScatter", |a, c, s| unsafe {
            (a.reduce_scatter)(send as CPtr, recv as Ptr, count, dtype as u32, OP_SUM, c, s)
        })
    }

    /// Enqueues a sum all-reduce on `drv`'s host AXCL stream.
    pub fn all_reduce(
        &self,
        drv: &Driver,
        send: u64,
        recv: u64,
        count: usize,
        dtype: CclDType,
    ) -> Result<(), String> {
        self.with_stream(drv, |s| self.ar_on(s, send, recv, count, dtype))
    }

    /// Enqueues an equal-count all-gather on `drv`'s host AXCL stream.
    pub fn all_gather(
        &self,
        drv: &Driver,
        send: u64,
        recv: u64,
        count: usize,
        dtype: CclDType,
    ) -> Result<(), String> {
        self.with_stream(drv, |s| self.ag_on(s, send, recv, count, dtype))
    }

    /// Enqueues a sum reduce-scatter on `drv`'s host AXCL stream.
    pub fn reduce_scatter(
        &self,
        drv: &Driver,
        send: u64,
        recv: u64,
        count: usize,
        dtype: CclDType,
    ) -> Result<(), String> {
        self.with_stream(drv, |s| self.rs_on(s, send, recv, count, dtype))
    }

    /// Reports any asynchronous collective error on this communicator.
    pub fn check_async(&self) -> Result<(), String> {
        let mut async_err: c_int = 0;
        self.api.check(
            unsafe { (self.api.comm_async_err)(self.comm, &mut async_err) },
            "axCclCommGetAsyncError",
        )?;
        self.api.check(async_err, "axCcl async")
    }
}
