//! Ranks on one box, writing into a mapped file.

use crate::link::{Blocking, Link, Put, Span, exchange_regions, fits};
use crate::pace::{Step, Waiting};
use crate::{Error, RoundLimit, Transport};
use std::fs::File;
#[cfg(unix)]
use std::fs::{self, OpenOptions};
use std::io;
#[cfg(unix)]
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tessera_hostmem::{BLOCK, Mapped, ROUND};

fn padded(n: usize) -> usize {
    n.next_multiple_of(16)
}

fn block(regions: &[usize]) -> usize {
    regions
        .iter()
        .map(|&n| padded(n))
        .sum::<usize>()
        .next_multiple_of(BLOCK)
}

/// A mapped file: each rank's regions, one rank after another.
pub struct ShmLink {
    rank: u32,
    ranks: u32,
    sizes: Vec<usize>,
    /// Region offsets in a rank's block, then its size.
    offsets: Vec<usize>,
    block: usize,
    map: Mapped,
    done: Vec<u64>,
}

impl ShmLink {
    /// The file size `ranks` need for these region sizes.
    pub fn room(ranks: u32, regions: &[usize]) -> usize {
        ranks as usize * block(regions)
    }

    /// Rank `rank` over `file`, zeroed and at least `room` long.
    pub fn over(rank: u32, ranks: u32, file: File, regions: &[usize]) -> Result<Self, Error> {
        let (have, len) = (file.metadata()?.len() as usize, Self::room(ranks, regions));
        if rank >= ranks || have < len {
            let what = format!("{have} bytes for rank {rank} of {ranks}");
            return Err(Error::Fit(what));
        }
        let mut offsets = Vec::with_capacity(regions.len());
        let mut at = 0;
        for &n in regions {
            offsets.push(at);
            at += padded(n);
        }
        Ok(ShmLink {
            rank,
            ranks,
            sizes: regions.to_vec(),
            offsets,
            block: block(regions),
            map: Mapped::over(file, len)?,
            done: Vec::new(),
        })
    }

    /// The address of `at` in `rank`'s regions, checked.
    fn at(&self, rank: u32, at: Span, align: usize) -> Result<*mut u8, Error> {
        if rank >= self.ranks {
            return Err(Error::Fit(format!("no rank {rank} of {}", self.ranks)));
        }
        fits(&self.sizes, at, align)?;
        let offset = rank as usize * self.block + self.offsets[at.region] + at.at;
        // SAFETY: `fits` verified offset lies within the mapped file.
        Ok(unsafe { self.map.base().add(offset) })
    }

    fn atomic(&self, rank: u32, at: Span) -> Result<&AtomicU64, Error> {
        let word = self.at(rank, Span::new(at.region, at.at, 8), 8)?;
        // SAFETY: pointer is in bounds and 8-byte aligned.
        Ok(unsafe { &*(word as *const AtomicU64) })
    }
}

impl Link for ShmLink {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn ranks(&self) -> u32 {
        self.ranks
    }

    fn put(&mut self, put: Put) -> Result<(), Error> {
        if put.from.len != put.into.len || put.flag.len != 16 {
            return Err(Error::Fit(format!("{put:?} has spans that differ")));
        }
        let from = self.at(self.rank, put.from, 1)?;
        let into = self.at(put.to, put.into, 1)?;
        let ordinal = self.atomic(put.to, put.flag)?;
        let count = self.atomic(put.to, Span::new(put.flag.region, put.flag.at + 8, 8))?;
        // SAFETY: spans are verified in bounds and aligned above.
        unsafe { std::ptr::copy(from, into, put.from.len) };
        count.store(put.words[1], Ordering::Relaxed);
        ordinal.store(put.words[0], Ordering::Release);
        self.done.push(put.tag);
        Ok(())
    }

    fn word(&mut self, to: u32, at: Span, value: u64, tag: u64) -> Result<(), Error> {
        self.atomic(to, at)?.store(value, Ordering::Release);
        self.done.push(tag);
        Ok(())
    }

    fn poll(&mut self, done: &mut Vec<u64>) -> Result<(), Error> {
        done.append(&mut self.done);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.done.clear();
        Ok(())
    }

    fn memory(&self, region: usize) -> Option<(*mut u8, Option<u64>, usize)> {
        let size = *self.sizes.get(region)?;
        let at = self.at(self.rank, Span::new(region, 0, size), 1).ok()?;
        Some((at, None, size))
    }

    fn load(&self, at: Span) -> Result<u64, Error> {
        Ok(self.atomic(self.rank, at)?.load(Ordering::Acquire))
    }

    fn read(&self, at: Span) -> Result<Vec<u8>, Error> {
        let from = self.at(self.rank, at, 1)?;
        let mut out = vec![0u8; at.len];
        // SAFETY: `from` points to `at.len` valid mapped bytes.
        unsafe { std::ptr::copy_nonoverlapping(from, out.as_mut_ptr(), at.len) };
        Ok(out)
    }

    fn write(&mut self, at: Span, bytes: &[u8]) -> Result<(), Error> {
        let into = self.at(self.rank, Span::new(at.region, at.at, bytes.len()), 1)?;
        // SAFETY: `into` points to `bytes.len()` writable mapped bytes.
        unsafe { std::ptr::copy(bytes.as_ptr(), into, bytes.len()) };
        Ok(())
    }
}

/// The exchange over a mapped file.
pub type Shm = Blocking<ShmLink>;

impl Blocking<ShmLink> {
    /// The file size `ranks` need for `capacity` byte slots.
    pub fn room(ranks: u32, capacity: usize) -> usize {
        ShmLink::room(ranks, &exchange_regions(ranks, padded(capacity)))
    }

    /// Rank `rank` over `file`, sized by `room` for `capacity`.
    pub fn over(rank: u32, ranks: u32, file: File, capacity: usize) -> Result<Self, Error> {
        let capacity = padded(capacity);
        let link = ShmLink::over(rank, ranks, file, &exchange_regions(ranks, capacity))?;
        Ok(Blocking::new(link, capacity, ROUND))
    }
}

/// Runtime knobs for shared-memory bus sizing and waiting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmConfig {
    /// Explicit slot size in bytes, or zero for auto sizing.
    pub slot_bytes: usize,
    /// Maximum data bytes used by automatic slot sizing.
    pub max_total: usize,
    /// Busy-spin iterations before entering paced waiting.
    pub fast_spins: u32,
    /// Wait duration before yielding the thread.
    pub yield_after: Duration,
    /// Optional per-round wait ceiling overriding `RoundLimit`.
    pub wait_limit: Option<Duration>,
}

impl Default for ShmConfig {
    fn default() -> Self {
        Self {
            slot_bytes: 0,
            max_total: 128 << 20,
            fast_spins: 64,
            yield_after: Duration::ZERO,
            wait_limit: None,
        }
    }
}

/// Cache-line stride for per-rank atomic headers.
const LINE: usize = 64;
/// Page alignment for data slots and headers.
#[cfg(unix)]
const PAGE: usize = 4096;
/// Descending slot sizes tried by automatic sizing.
#[cfg(unix)]
const SLOT_LADDER: [usize; 5] = [16 << 20, 8 << 20, 4 << 20, 1 << 20, 256 << 10];
/// Filename prefix for shared-memory bus files.
#[cfg(unix)]
const BUS_PREFIX: &str = "tessera-shm-";
/// Header magic confirming peers map one shared file.
#[cfg(unix)]
const MAGIC: u64 = 0x5445_5353_5348_4D31;
/// Prefix bytes carried in bootstrap announce payload.
#[cfg(unix)]
const ANNOUNCE_HDR: usize = 24;

#[cfg(unix)]
unsafe extern "C" {
    #[cfg(target_os = "linux")]
    fn posix_fallocate(fd: i32, offset: i64, len: i64) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Unlinks the shared file when bootstrap ends.
#[cfg(unix)]
struct Unlink(PathBuf);

#[cfg(unix)]
impl Drop for Unlink {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Directory for host shared-memory files.
#[cfg(unix)]
fn shm_dir() -> PathBuf {
    let dev_shm = Path::new("/dev/shm");
    if dev_shm.is_dir() {
        dev_shm.to_path_buf()
    } else {
        PathBuf::from("/tmp")
    }
}

/// Header byte length, aligned to a page.
#[cfg(unix)]
fn bus_header(ranks: u32) -> usize {
    ((2 * ranks as usize + 1) * LINE).next_multiple_of(PAGE)
}

/// Data slot bytes for `ranks` and `slot_bytes`.
#[cfg(unix)]
fn bus_data_bytes(ranks: u32, slot_bytes: usize) -> Option<usize> {
    let stride = slot_bytes.checked_next_multiple_of(PAGE)?;
    (2usize).checked_mul(ranks as usize)?.checked_mul(stride)
}

/// Total file length for `ranks` and `slot_bytes`.
#[cfg(unix)]
fn bus_total(ranks: u32, slot_bytes: usize) -> Option<usize> {
    bus_header(ranks).checked_add(bus_data_bytes(ranks, slot_bytes)?)
}

/// Generates a 128-bit random token for unique filenames and nonces.
#[cfg(unix)]
fn random_nonce() -> [u64; 2] {
    use std::io::Read;
    let mut raw = [0u8; 16];
    let ok = File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut raw))
        .is_ok();
    if ok {
        let lo = u64::from_le_bytes(raw[..8].try_into().expect("8 bytes"));
        let hi = u64::from_le_bytes(raw[8..].try_into().expect("8 bytes"));
        return [lo, hi];
    }
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    static FALLBACK: AtomicU64 = AtomicU64::new(1);
    let seq = FALLBACK.fetch_add(1, Ordering::Relaxed);
    let mut a = RandomState::new().build_hasher();
    a.write_u64(seq);
    let mut b = RandomState::new().build_hasher();
    b.write_u32(std::process::id());
    [a.finish(), b.finish()]
}

#[cfg(unix)]
fn pid_dead(pid: u32) -> bool {
    const ESRCH: i32 = 3;
    if pid == 0 || pid == std::process::id() {
        return false;
    }
    // SAFETY: signal zero checks process existence without delivering a signal.
    let rc = unsafe { kill(pid as i32, 0) };
    rc == -1 && io::Error::last_os_error().raw_os_error() == Some(ESRCH)
}

#[cfg(unix)]
fn reserve_file(file: &File, total: usize) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: fd belongs to an open writable file.
        let rc = unsafe { posix_fallocate(file.as_raw_fd(), 0, total as i64) };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        file.set_len(total as u64)
    }
}

#[cfg(unix)]
fn create_bus(ranks: u32, slot_bytes: usize) -> Result<(Unlink, Mapped, [u64; 2]), Error> {
    use std::os::unix::fs::OpenOptionsExt;

    let total =
        bus_total(ranks, slot_bytes).ok_or_else(|| Error::Fit("shm bus size overflow".into()))?;
    for _ in 0..8 {
        let nonce = random_nonce();
        let name = format!("{BUS_PREFIX}{:016x}{:016x}.shm", nonce[0], nonce[1]);
        let path = shm_dir().join(name);
        let file = match OpenOptions::new()
            .create_new(true)
            .mode(0o600)
            .read(true)
            .write(true)
            .open(&path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        };
        let guard = Unlink(path);
        reserve_file(&file, total)?;
        let map = Mapped::over(file, total)?;
        // SAFETY: header bytes lie within the mapped file length.
        unsafe { map.base().write_bytes(0, bus_header(ranks)) };
        map.word(8).store(nonce[0], Ordering::Relaxed);
        map.word(16).store(nonce[1], Ordering::Relaxed);
        map.word(24).store(u64::from(ranks), Ordering::Relaxed);
        map.word(0).store(MAGIC, Ordering::Release);
        return Ok((guard, map, nonce));
    }
    Err(Error::Link("failed to create unique shm bus file".into()))
}

#[cfg(unix)]
fn create_auto(ranks: u32, cfg: ShmConfig) -> Result<(usize, Unlink, Mapped, [u64; 2]), Error> {
    if cfg.slot_bytes > 0 {
        let slot = cfg.slot_bytes.next_multiple_of(PAGE);
        let (guard, map, nonce) = create_bus(ranks, slot)?;
        return Ok((slot, guard, map, nonce));
    }
    let mut last = None;
    for &slot in &SLOT_LADDER {
        let fits = bus_data_bytes(ranks, slot).is_some_and(|d| d <= cfg.max_total);
        if !fits && slot != *SLOT_LADDER.last().expect("ladder") {
            continue;
        }
        match create_bus(ranks, slot) {
            Ok((guard, map, nonce)) => return Ok((slot, guard, map, nonce)),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| Error::Fit("no valid shm slot size".into())))
}

#[cfg(unix)]
fn join_bus(ranks: u32, raw: &[u8]) -> Result<(usize, Mapped), Error> {
    if raw.len() <= ANNOUNCE_HDR {
        return Err(Error::Fit("missing shm bootstrap path".into()));
    }
    let slot = u64::from_le_bytes(raw[..8].try_into().expect("8 bytes")) as usize;
    let nonce_lo = u64::from_le_bytes(raw[8..16].try_into().expect("8 bytes"));
    let nonce_hi = u64::from_le_bytes(raw[16..24].try_into().expect("8 bytes"));
    let text = std::str::from_utf8(&raw[ANNOUNCE_HDR..])
        .map_err(|_| Error::Fit("invalid shm path".into()))?;
    let path = Path::new(text);
    let ok_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with(BUS_PREFIX) && n.ends_with(".shm"));
    if !ok_name || path.parent() != Some(shm_dir().as_path()) {
        return Err(Error::Fit("invalid shm bus path".into()));
    }
    let total = bus_total(ranks, slot).ok_or_else(|| Error::Fit("shm size overflow".into()))?;
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    if (file.metadata()?.len() as usize) < total {
        return Err(Error::Fit("shm file size mismatch".into()));
    }
    let map = Mapped::over(file, total)?;
    let ok_hdr = map.word(0).load(Ordering::Acquire) == MAGIC
        && map.word(8).load(Ordering::Relaxed) == nonce_lo
        && map.word(16).load(Ordering::Relaxed) == nonce_hi
        && map.word(24).load(Ordering::Relaxed) == u64::from(ranks);
    if !ok_hdr {
        return Err(Error::Fit("shm bus header nonce mismatch".into()));
    }
    Ok((slot, map))
}

/// Lock-free double-buffered shared-memory transport for same-host ranks.
pub struct ShmBus<G = crate::Sockets> {
    rank: u32,
    ranks: u32,
    slot_bytes: usize,
    slot_stride: usize,
    data_off: usize,
    map: Mapped,
    round: u64,
    limit: RoundLimit,
    fast_spins: u32,
    yield_after: Duration,
    wait_limit: Option<Duration>,
    #[cfg(unix)]
    pid_check: Vec<bool>,
    guard: Option<G>,
    broken: bool,
}

impl<G> Drop for ShmBus<G> {
    fn drop(&mut self) {
        self.mark_closed();
    }
}

impl<G: Transport> ShmBus<G> {
    /// Bootstraps a shared-memory bus over `boot`.
    pub fn connect(
        boot: &mut dyn Transport,
        slot_bytes: usize,
        limit: RoundLimit,
    ) -> Result<Self, Error> {
        let cfg = ShmConfig {
            slot_bytes,
            ..ShmConfig::default()
        };
        Self::connect_with(boot, cfg, limit)
    }

    /// Bootstraps a shared-memory bus over `boot` with custom knobs.
    #[cfg(not(unix))]
    pub fn connect_with(_: &mut dyn Transport, _: ShmConfig, _: RoundLimit) -> Result<Self, Error> {
        Err(Error::Io(io::ErrorKind::Unsupported.into()))
    }

    /// Bootstraps a shared-memory bus over `boot` with custom knobs.
    #[cfg(unix)]
    pub fn connect_with(
        boot: &mut dyn Transport,
        cfg: ShmConfig,
        limit: RoundLimit,
    ) -> Result<Self, Error> {
        let (rank, ranks) = (boot.rank(), boot.ranks());
        if ranks == 0 || rank >= ranks {
            return Err(Error::Fit(format!("invalid rank {rank} of {ranks}")));
        }
        let owner = (rank == 0).then(|| create_auto(ranks, cfg));
        let mut announce = Vec::new();
        if let Some(Ok((slot, guard, _, nonce))) = &owner {
            announce.extend_from_slice(&(*slot as u64).to_le_bytes());
            announce.extend_from_slice(&nonce[0].to_le_bytes());
            announce.extend_from_slice(&nonce[1].to_le_bytes());
            announce.extend_from_slice(guard.0.as_os_str().as_encoded_bytes());
        }
        let paths = boot.exchange(&announce)?;
        let (_unlink, local) = match owner {
            Some(Ok((slot, guard, map, _))) => (Some(guard), Ok((slot, map))),
            Some(Err(e)) => (None, Err(e)),
            None => (
                None,
                join_bus(ranks, paths.first().map_or(&[], Vec::as_slice)),
            ),
        };
        if let Ok((_, map)) = &local {
            let off = LINE + (ranks as usize + rank as usize) * LINE + 24;
            map.word(off)
                .store(u64::from(std::process::id()), Ordering::Release);
        }
        let votes = boot.exchange(&[u8::from(local.is_ok())])?;
        let all_ok = votes.len() == ranks as usize && votes.iter().all(|v| v.as_slice() == [1]);
        let (slot_bytes, map) = local?;
        if !all_ok {
            return Err(Error::Link("peer failed opening shm bus".into()));
        }
        let mut pid_check = vec![false; ranks as usize];
        for (r, check) in pid_check.iter_mut().enumerate() {
            if r as u32 == rank {
                continue;
            }
            let off = LINE + (ranks as usize + r) * LINE + 24;
            let pid = map.word(off).load(Ordering::Acquire) as u32;
            // Skip PID checks when peer lives in another namespace.
            *check = pid != 0 && pid != std::process::id() && !pid_dead(pid);
        }
        Ok(Self {
            rank,
            ranks,
            slot_bytes,
            slot_stride: slot_bytes.next_multiple_of(PAGE),
            data_off: bus_header(ranks),
            map,
            round: 0,
            limit,
            fast_spins: cfg.fast_spins,
            yield_after: cfg.yield_after,
            wait_limit: cfg.wait_limit,
            pid_check,
            guard: None,
            broken: false,
        })
    }

    /// Configured data slot size per rank in bytes.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Attaches a bootstrap guard for crash liveness checks.
    pub fn with_guard(mut self, guard: G) -> Self {
        self.guard = Some(guard);
        self
    }

    fn peer_dead(&self, parity: usize, round: u64) -> Result<bool, Error> {
        if self.guard.as_ref().is_some_and(|g| !g.alive()) {
            if self.check_peers(parity, round)? {
                return Ok(true);
            }
            return Err(Error::Link("peer disconnected".into()));
        }
        #[cfg(unix)]
        for r in 0..self.ranks {
            if r == self.rank
                || !self.pid_check[r as usize]
                || self.seq(parity, r).load(Ordering::Acquire) >= round
            {
                continue;
            }
            let pid = self.peer_pid(r).load(Ordering::Acquire) as u32;
            if pid_dead(pid) {
                if self.check_peers(parity, round)? {
                    return Ok(true);
                }
                return Err(Error::Link(format!("rank {r} process exited")));
            }
        }
        Ok(false)
    }

    fn wait_round(&mut self, parity: usize, round: u64) -> Result<(), Error> {
        for _ in 0..self.fast_spins {
            if self.check_peers(parity, round)? {
                return Ok(());
            }
            std::hint::spin_loop();
        }
        let mut waiting = Waiting::new(self.wait_limit.or_else(|| self.limit.get()));
        let mut yielding = self.yield_after.is_zero();
        let mut checks = 0u32;
        loop {
            if self.check_peers(parity, round)? {
                return Ok(());
            }
            checks = checks.wrapping_add(1);
            if !yielding && (checks & 63) == 0 && waiting.elapsed() >= self.yield_after {
                yielding = true;
            }
            match waiting.idle(|| self.begun(parity, round)) {
                Some(Step::Spin) => {
                    if yielding {
                        std::thread::yield_now();
                    } else {
                        std::hint::spin_loop();
                    }
                }
                Some(Step::Poll) => {
                    if self.peer_dead(parity, round)? {
                        return Ok(());
                    }
                    if yielding {
                        std::thread::yield_now();
                    }
                }
                Some(Step::Nap(nap)) => {
                    if self.peer_dead(parity, round)? {
                        return Ok(());
                    }
                    std::thread::sleep(nap);
                }
                None => {
                    let who = self.missing_rank(parity, round);
                    if let Some(limit) = self.wait_limit {
                        return Err(Error::Link(format!(
                            "rank {who} never reached round {round} within {} ms",
                            limit.as_millis()
                        )));
                    }
                    return Err(self.limit.late(who, round));
                }
            }
        }
    }

    fn begin_round(&mut self, mine: &[u8]) -> Result<(u64, usize, Vec<usize>, usize), Error> {
        if self.broken {
            self.mark_closed();
            return Err(Error::Link("an earlier exchange failed".into()));
        }
        let round = self.round + 1;
        let parity = (round & 1) as usize;
        let first = mine.len().min(self.slot_bytes);
        self.publish(parity, round, &mine[..first], mine.len());
        if let Err(e) = self.wait_round(parity, round) {
            self.broken = true;
            self.mark_closed();
            return Err(e);
        }
        let mut totals = Vec::with_capacity(self.ranks as usize);
        let mut max_total = mine.len();
        for r in 0..self.ranks {
            if r == self.rank {
                totals.push(mine.len());
                continue;
            }
            let total = self.msg_total(parity, r).load(Ordering::Relaxed) as usize;
            let got = self.chunk_len(parity, r).load(Ordering::Relaxed) as usize;
            if got > self.slot_bytes || got > total {
                self.broken = true;
                self.mark_closed();
                return Err(Error::Fit(format!("rank {r} sent invalid chunk {got}")));
            }
            totals.push(total);
            max_total = max_total.max(total);
        }
        Ok((round, parity, totals, max_total))
    }

    fn stream_rest(
        &mut self,
        mine: &[u8],
        mut out: Vec<Vec<u8>>,
        totals: &[usize],
        max_total: usize,
    ) -> Result<Vec<Vec<u8>>, Error> {
        let mut off = self.slot_bytes;
        while off < max_total {
            let round = self.round + 1;
            let parity = (round & 1) as usize;
            let chunk = if off < mine.len() {
                &mine[off..mine.len().min(off + self.slot_bytes)]
            } else {
                &[]
            };
            self.publish(parity, round, chunk, mine.len());
            if let Err(e) = self.wait_round(parity, round) {
                self.broken = true;
                self.mark_closed();
                return Err(e);
            }
            for r in 0..self.ranks {
                let idx = r as usize;
                if r == self.rank || off >= totals[idx] {
                    continue;
                }
                let want = (totals[idx] - off).min(self.slot_bytes);
                let got = self.chunk_len(parity, r).load(Ordering::Relaxed) as usize;
                if got != want {
                    self.broken = true;
                    self.mark_closed();
                    return Err(Error::Fit(format!("rank {r} chunk {got} != {want}")));
                }
                out[idx].extend_from_slice(self.read_slot(parity, r, got));
            }
            self.round = round;
            off += self.slot_bytes;
        }
        Ok(out)
    }
}

impl<G> ShmBus<G> {
    fn hdr_off(&self, parity: usize, rank: u32) -> usize {
        LINE + (parity * self.ranks as usize + rank as usize) * LINE
    }

    fn seq(&self, parity: usize, rank: u32) -> &AtomicU64 {
        self.map.word(self.hdr_off(parity, rank))
    }

    fn chunk_len(&self, parity: usize, rank: u32) -> &AtomicU64 {
        self.map.word(self.hdr_off(parity, rank) + 8)
    }

    fn msg_total(&self, parity: usize, rank: u32) -> &AtomicU64 {
        self.map.word(self.hdr_off(parity, rank) + 16)
    }

    fn closed_flag(&self, rank: u32) -> &AtomicU64 {
        self.map.word(self.hdr_off(0, rank) + 24)
    }

    #[cfg(unix)]
    fn peer_pid(&self, rank: u32) -> &AtomicU64 {
        self.map.word(self.hdr_off(1, rank) + 24)
    }

    fn slot_ptr(&self, parity: usize, rank: u32) -> *mut u8 {
        let idx = parity * self.ranks as usize + rank as usize;
        let off = self.data_off + idx * self.slot_stride;
        // SAFETY: slot offset lies within mapped file length.
        unsafe { self.map.base().add(off) }
    }

    fn mark_closed(&self) {
        self.closed_flag(self.rank).store(1, Ordering::Release);
    }

    fn publish(&self, parity: usize, round: u64, data: &[u8], total: usize) {
        if !data.is_empty() {
            let dst = self.slot_ptr(parity, self.rank);
            // SAFETY: data fits own slot and does not overlap source.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()) };
        }
        self.msg_total(parity, self.rank)
            .store(total as u64, Ordering::Relaxed);
        self.chunk_len(parity, self.rank)
            .store(data.len() as u64, Ordering::Relaxed);
        self.seq(parity, self.rank).store(round, Ordering::Release);
    }

    fn check_peers(&self, parity: usize, round: u64) -> Result<bool, Error> {
        for r in 0..self.ranks {
            if r == self.rank {
                continue;
            }
            if self.seq(parity, r).load(Ordering::Acquire) >= round {
                continue;
            }
            if self.closed_flag(r).load(Ordering::Acquire) != 0 {
                if self.seq(parity, r).load(Ordering::Acquire) >= round {
                    continue;
                }
                return Err(Error::Link(format!("rank {r} closed shm bus")));
            }
            return Ok(false);
        }
        Ok(true)
    }

    fn missing_rank(&self, parity: usize, round: u64) -> u32 {
        for r in 0..self.ranks {
            if r != self.rank && self.seq(parity, r).load(Ordering::Acquire) < round {
                return r;
            }
        }
        self.rank
    }

    fn begun(&self, parity: usize, round: u64) -> bool {
        self.rank == 0 || self.seq(parity, 0).load(Ordering::Acquire) >= round
    }

    fn read_slot(&self, parity: usize, rank: u32, len: usize) -> &[u8] {
        if len == 0 {
            return &[];
        }
        // SAFETY: peer published len bytes with release ordering.
        unsafe { std::slice::from_raw_parts(self.slot_ptr(parity, rank), len) }
    }

    fn copy_first(&self, parity: usize, totals: &[usize], own: Option<&[u8]>) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(self.ranks as usize);
        for (r, &total) in totals.iter().enumerate() {
            if r as u32 == self.rank {
                out.push(own.map_or_else(Vec::new, <[u8]>::to_vec));
                continue;
            }
            let first = total.min(self.slot_bytes);
            let mut buf = Vec::with_capacity(total);
            buf.extend_from_slice(self.read_slot(parity, r as u32, first));
            out.push(buf);
        }
        out
    }
}

impl<G: Transport> Transport for ShmBus<G> {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn ranks(&self) -> u32 {
        self.ranks
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        let (round, parity, totals, max_total) = self.begin_round(mine)?;
        let out = self.copy_first(parity, &totals, Some(mine));
        self.round = round;
        if max_total > self.slot_bytes {
            return self.stream_rest(mine, out, &totals, max_total);
        }
        Ok(out)
    }

    fn exchange_view(
        &mut self,
        mine: &[u8],
        on_parts: &mut dyn FnMut(&[&[u8]]),
    ) -> Result<(), Error> {
        let (round, parity, totals, max_total) = self.begin_round(mine)?;
        if max_total <= self.slot_bytes {
            // Mark broken until `on_parts` returns, for unwind safety.
            self.broken = true;
            let n = totals.len();
            if n <= 8 {
                let mut refs = [&[][..]; 8];
                for (r, &total) in totals.iter().enumerate() {
                    refs[r] = if r as u32 == self.rank {
                        mine
                    } else {
                        self.read_slot(parity, r as u32, total)
                    };
                }
                on_parts(&refs[..n]);
            } else {
                let mut refs: Vec<&[u8]> = Vec::with_capacity(n);
                for (r, &total) in totals.iter().enumerate() {
                    refs.push(if r as u32 == self.rank {
                        mine
                    } else {
                        self.read_slot(parity, r as u32, total)
                    });
                }
                on_parts(&refs);
            }
            self.broken = false;
            self.round = round;
            return Ok(());
        }
        let out = self.copy_first(parity, &totals, None);
        self.round = round;
        let out = self.stream_rest(mine, out, &totals, max_total)?;
        let mut refs: Vec<&[u8]> = Vec::with_capacity(self.ranks as usize);
        for (r, buf) in out.iter().enumerate() {
            refs.push(if r as u32 == self.rank { mine } else { buf });
        }
        on_parts(&refs);
        Ok(())
    }
}
