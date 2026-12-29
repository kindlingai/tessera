//! Remote KV store client for the `kvman-remote` wire protocol.

pub mod ibv;
pub mod verbs;

use crate::spec::GroupSpec;
use crate::store::{LruClock, PageKey, StoreStats};
use ibv::{SendWr, Sge, Wc};
use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use verbs::{Cq, Device, Mr, Pd, Qp, QpEnd};

const MAGIC_VER: u32 = 0x5653_3647 ^ 1;
const OP_OK: u32 = 0;
const OP_OPEN: u32 = 1;
const OP_RDMA: u32 = 3;
const OP_READ: u32 = 4;
const OP_WRITE: u32 = 5;
const OP_GATHER: u32 = 6;
const OP_STATS: u32 = 7;
const OP_GOPEN: u32 = 8;
const OP_SEGS: u32 = 12;
const MAX_RANGES: usize = 1 << 16;
const MAX_ERR_MSG: usize = 4096;
const QP_DEPTH: u32 = 1024;
const QP_TIMEOUT: u8 = 14;
const SIGNAL_STRIDE: usize = 128;
const MIN_STAGE_BYTES: usize = 4 << 20;

static LEASE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Active data-plane transport for a remote lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Tcp,
    Rdma,
}

#[derive(Clone, Copy)]
struct Header {
    op: u32,
    a: u64,
    b: u64,
    c: u64,
}

impl Header {
    fn new(op: u32, a: u64, b: u64, c: u64) -> Self {
        Self { op, a, b, c }
    }

    fn write(self, w: &mut impl Write) -> io::Result<()> {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&MAGIC_VER.to_le_bytes());
        b[4..8].copy_from_slice(&self.op.to_le_bytes());
        for (i, v) in [self.a, self.b, self.c].into_iter().enumerate() {
            b[8 + i * 8..16 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        w.write_all(&b)
    }

    fn read(r: &mut impl Read) -> io::Result<Self> {
        let mut b = [0u8; 32];
        r.read_exact(&mut b)?;
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let magic = u32_at(0);
        if magic != MAGIC_VER {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad magic {magic:#x}"),
            ));
        }
        Ok(Self {
            op: u32_at(4),
            a: u64_at(8),
            b: u64_at(16),
            c: u64_at(24),
        })
    }
}

fn read_reply(s: &mut TcpStream) -> io::Result<Header> {
    let hdr = Header::read(s)?;
    if hdr.op == OP_OK {
        return Ok(hdr);
    }
    let len = (hdr.c as usize).min(MAX_ERR_MSG);
    let mut msg = vec![0u8; len];
    if len > 0 {
        s.read_exact(&mut msg)?;
    }
    let text = String::from_utf8_lossy(&msg);
    Err(io::Error::other(format!(
        "remote KV error {}: {text}",
        hdr.op
    )))
}

fn connect(address: &str) -> io::Result<TcpStream> {
    if address == "auto" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "remote:auto requires an explicit host:port",
        ));
    }
    let addr = address.to_socket_addrs()?.next().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("remote KV address {address} did not resolve"),
        )
    })?;
    let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(10))?;
    stream.set_nodelay(true)?;
    Ok(stream)
}

/// Queries the JSON `STATS` document from a `kvman-remote` node.
pub fn stats_json(address: &str) -> io::Result<String> {
    let mut s = connect(address)?;
    Header::new(OP_STATS, 0, 0, 0).write(&mut s)?;
    let hdr = read_reply(&mut s)?;
    let mut buf = vec![0u8; hdr.a as usize];
    s.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn lease_name(local: SocketAddr, rank: u32) -> String {
    let seq = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tag: String = local
        .ip()
        .to_string()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    format!("tessera-{tag}-p{}-r{rank}-n{seq}", std::process::id())
}

fn fresh_psn() -> u32 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(7, |d| d.subsec_nanos());
    let seq = LEASE_SEQ.fetch_add(1, Ordering::Relaxed) as u32;
    (nanos ^ seq.wrapping_mul(2_654_435_761) ^ std::process::id()) & 0x00ff_ffff
}

/// RDMA state in strict reverse-destruction field order.
struct RdmaWire {
    qp: Qp,
    mr: Option<Mr>,
    staging: Vec<u8>,
    pd: Arc<Pd>,
    dev: Arc<Device>,
    span: u64,
    segs: Vec<(u64, u32)>,
}

impl RdmaWire {
    fn setup(
        ctl: &mut TcpStream,
        local: SocketAddr,
        per_seg: u64,
        lease_bytes: u64,
        stage_bytes: usize,
    ) -> io::Result<Self> {
        let IpAddr::V4(ip) = local.ip() else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "RDMA needs IPv4",
            ));
        };
        let dev = Device::open(ip)?;
        let (pd, cq) = (Pd::new(&dev)?, Cq::new(&dev, QP_DEPTH + 16)?);
        let qp = Qp::new(&pd, &cq, QP_DEPTH, fresh_psn())?;
        let end = qp.end();
        Header::new(OP_RDMA, 1, dev.mtu as u64, dev.max_init_rd_atom as u64).write(ctl)?;
        let mut req = [0u8; 24];
        req[0..16].copy_from_slice(&dev.gid);
        req[16..20].copy_from_slice(&end.qpn.to_le_bytes());
        req[20..24].copy_from_slice(&end.psn.to_le_bytes());
        ctl.write_all(&req)?;
        let hdr = read_reply(ctl)?;
        let mut rep = [0u8; 24];
        ctl.read_exact(&mut rep)?;
        let peer_gid: [u8; 16] = rep[0..16].try_into().unwrap();
        let peer_end = QpEnd {
            qpn: u32::from_le_bytes(rep[16..20].try_into().unwrap()),
            psn: u32::from_le_bytes(rep[20..24].try_into().unwrap()),
        };
        qp.connect(
            peer_end,
            &peer_gid,
            (hdr.c as u32).min(dev.mtu),
            dev.max_init_rd_atom.min((hdr.c >> 32) as u32).max(1),
            QP_TIMEOUT,
        )?;
        let (span, segs) = if per_seg > 0 {
            fetch_segs(ctl)?
        } else {
            (lease_bytes, vec![(hdr.a, hdr.b as u32)])
        };
        let len = stage_bytes.max(MIN_STAGE_BYTES);
        let mut staging = vec![0u8; len];
        let mr = Some(Mr::new(
            &pd,
            staging.as_mut_ptr(),
            len,
            ibv::ACCESS_LOCAL_WRITE,
        )?);
        Ok(Self {
            qp,
            mr,
            staging,
            pd,
            dev,
            span,
            segs,
        })
    }

    fn ensure_stage(&mut self, need: usize) -> io::Result<()> {
        if self.staging.len() >= need {
            return Ok(());
        }
        // Deregister MR before reallocating staging storage.
        self.mr = None;
        self.staging.resize(need, 0);
        let (ptr, len) = (self.staging.as_mut_ptr(), self.staging.len());
        self.mr = Some(Mr::new(&self.pd, ptr, len, ibv::ACCESS_LOCAL_WRITE)?);
        Ok(())
    }

    fn target(&self, off: u64, len: usize) -> io::Result<(u64, u32)> {
        let (seg, at) = ((off / self.span) as usize, off % self.span);
        match self.segs.get(seg) {
            Some(&(addr, rkey)) if len as u64 <= self.span - at => Ok((addr + at, rkey)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "remote offset OOB",
            )),
        }
    }

    fn post_batch(&mut self, opcode: u32, ops: &[(usize, u64, usize)]) -> io::Result<()> {
        let lkey = self
            .mr
            .as_ref()
            .ok_or_else(|| io::Error::other("missing RDMA staging MR"))?
            .lkey();
        let base = self.staging.as_ptr() as u64;
        self.post_mr_batch(opcode, base, lkey, ops)
    }

    fn post_mr_batch(
        &mut self,
        opcode: u32,
        base: u64,
        lkey: u32,
        ops: &[(usize, u64, usize)],
    ) -> io::Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let max_wr = (self.qp.depth as usize).max(1);
        for chunk in ops.chunks(max_wr) {
            let (mut sges, mut wrs, mut expected) = (
                Vec::with_capacity(chunk.len()),
                Vec::with_capacity(chunk.len()),
                0usize,
            );
            for (i, &(local_off, remote_off, len)) in chunk.iter().enumerate() {
                let (raddr, rkey) = self.target(remote_off, len)?;
                sges.push(Sge {
                    addr: base + local_off as u64,
                    length: len as u32,
                    lkey,
                });
                let signaled = i + 1 == chunk.len() || (i + 1) % SIGNAL_STRIDE == 0;
                expected += usize::from(signaled);
                wrs.push(SendWr {
                    wr_id: i as u64,
                    num_sge: 1,
                    opcode,
                    send_flags: if signaled { ibv::SEND_SIGNALED } else { 0 },
                    remote_addr: raddr,
                    rkey,
                    ..Default::default()
                });
            }
            for i in 0..chunk.len() {
                wrs[i].sg_list = &mut sges[i];
                if i + 1 < chunk.len() {
                    wrs[i].next = &mut wrs[i + 1];
                }
            }
            // SAFETY: `wrs` and `sges` stay pinned until completions drain.
            unsafe { self.qp.post(wrs.as_mut_ptr())? };
            let (mut done, mut wc) = (0usize, [Wc::default(); 32]);
            while done < expected {
                let n = self.qp.cq.poll(&mut wc)?;
                for item in &wc[..n] {
                    if item.status != 0 {
                        let st = verbs::wc_status(item.status);
                        return Err(io::Error::other(format!(
                            "RDMA completion error on {}: {st} ({:#x})",
                            self.dev.name, item.vendor_err
                        )));
                    }
                }
                done += n;
                if n == 0 {
                    std::hint::spin_loop();
                }
            }
        }
        Ok(())
    }
}

fn tcp_write(ctl: &mut TcpStream, off: u64, data: &[u8]) -> io::Result<()> {
    Header::new(OP_WRITE, off, data.len() as u64, 0).write(ctl)?;
    ctl.write_all(data)?;
    read_reply(ctl).map(|_| ())
}

fn tcp_gather(ctl: &mut TcpStream, ranges: &[(u64, usize)]) -> io::Result<usize> {
    Header::new(OP_GATHER, ranges.len() as u64, 0, 0).write(ctl)?;
    let (mut req, mut want) = (Vec::with_capacity(ranges.len() * 16), 0usize);
    for &(roff, len) in ranges {
        req.extend_from_slice(&roff.to_le_bytes());
        req.extend_from_slice(&(len as u64).to_le_bytes());
        want += len;
    }
    ctl.write_all(&req)?;
    let hdr = read_reply(ctl)?;
    if hdr.a as usize != want {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("remote gather returned {} bytes, expected {want}", hdr.a),
        ));
    }
    Ok(want)
}

fn fetch_segs(ctl: &mut TcpStream) -> io::Result<(u64, Vec<(u64, u32)>)> {
    Header::new(OP_SEGS, 0, 0, 0).write(ctl)?;
    let hdr = read_reply(ctl)?;
    let mut buf = vec![0u8; hdr.a as usize * 16];
    ctl.read_exact(&mut buf)?;
    let segs = buf
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            (
                u64::from_le_bytes(c[0..8].try_into().unwrap()),
                u64::from_le_bytes(c[8..16].try_into().unwrap()) as u32,
            )
        })
        .collect();
    Ok((hdr.b, segs))
}

enum Wire {
    Tcp,
    Rdma(Box<RdmaWire>),
}

/// LRU-bounded remote KV page store over TCP or RoCEv2 RDMA.
pub struct RemoteStore {
    // Declare `wire` before `ctl` so QPs drop first.
    wire: Wire,
    ctl: TcpStream,
    span: u64,
    segs: u64,
    slot_bytes: usize,
    max_slots: u64,
    next_slot: u64,
    free_slots: Vec<u64>,
    entries: HashMap<PageKey, u64>,
    lru: LruClock,
    hits: u64,
    misses: u64,
    saves: u64,
    evictions: u64,
}

fn open_lease(
    address: &str,
    bytes: u64,
    group: Option<&GroupSpec>,
    rank: u32,
    ranks: u32,
    init_block: u64,
) -> io::Result<(TcpStream, SocketAddr, u64, u64, u64, u64)> {
    let mut ctl = connect(address)?;
    let local = ctl.local_addr()?;
    let name = lease_name(local, rank);
    let (lease_bytes, span, segs, per_seg) = match group {
        None => {
            let blocks = (bytes / init_block).max(1);
            Header::new(OP_OPEN, init_block, blocks, name.len() as u64).write(&mut ctl)?;
            ctl.write_all(name.as_bytes())?;
            let hdr = read_reply(&mut ctl)?;
            (hdr.b, hdr.b, 1u64, 0u64)
        }
        Some(g) => {
            let nr = ranks.max(1);
            let weight = g.weight.unwrap_or(1000);
            let cap = g.cap.unwrap_or(0);
            let names = format!("{} {name}", g.name);
            let mut payload = Vec::with_capacity(40 + names.len());
            for x in [init_block, bytes, cap] {
                payload.extend_from_slice(&x.to_le_bytes());
            }
            for x in [nr, rank, weight, 0] {
                payload.extend_from_slice(&x.to_le_bytes());
            }
            payload.extend_from_slice(names.as_bytes());
            Header::new(OP_GOPEN, payload.len() as u64, 0, 0).write(&mut ctl)?;
            ctl.write_all(&payload)?;
            let hdr = read_reply(&mut ctl)?;
            let seg_span = hdr.c.saturating_mul(init_block);
            let total = hdr.b.saturating_mul(seg_span);
            (total, seg_span, hdr.b, hdr.c)
        }
    };
    let mut token = [0u8; 16];
    ctl.read_exact(&mut token)?;
    Ok((ctl, local, lease_bytes, span, segs, per_seg))
}

impl RemoteStore {
    /// Opens a remote lease on `address` for `rank`/`ranks`.
    pub fn open(
        address: &str,
        bytes: u64,
        group: Option<&GroupSpec>,
        rank: u32,
        ranks: u32,
        page_bytes: Option<usize>,
    ) -> io::Result<Self> {
        let init_block = page_bytes.map_or_else(|| bytes.clamp(1, 4096), |b| b as u64);
        let (mut ctl, local, lease_bytes, span, segs, per_seg) =
            open_lease(address, bytes, group, rank, ranks, init_block)?;
        let stage_bytes = page_bytes.unwrap_or(MIN_STAGE_BYTES);
        let wire = RdmaWire::setup(&mut ctl, local, per_seg, lease_bytes, stage_bytes)
            .map_or(Wire::Tcp, |r| Wire::Rdma(Box::new(r)));
        let (slot_bytes, max_slots) = match page_bytes {
            Some(pb) if pb > 0 => (pb, segs.saturating_mul(span / pb as u64)),
            _ => (0, 0),
        };
        Ok(Self {
            wire,
            ctl,
            span,
            segs,
            slot_bytes,
            max_slots,
            next_slot: 0,
            free_slots: Vec::new(),
            entries: HashMap::new(),
            lru: LruClock::default(),
            hits: 0,
            misses: 0,
            saves: 0,
            evictions: 0,
        })
    }

    /// Active transport (`Rdma` or `Tcp`).
    pub fn transport(&self) -> Transport {
        if matches!(self.wire, Wire::Rdma(_)) {
            Transport::Rdma
        } else {
            Transport::Tcp
        }
    }

    /// Whether `key` lives in the remote lease.
    pub fn has(&self, key: PageKey) -> bool {
        self.entries.contains_key(&key)
    }

    pub fn stats(&self) -> StoreStats {
        let bytes = (self.entries.len() as u64).saturating_mul(self.slot_bytes as u64);
        StoreStats {
            pages: self.entries.len(),
            bytes,
            hits: self.hits,
            misses: self.misses,
            saves: self.saves,
            evictions: self.evictions,
        }
    }

    fn bind_size(&mut self, len: usize) -> bool {
        if len == 0 || len as u64 > self.span {
            return false;
        }
        if self.slot_bytes == 0 {
            self.slot_bytes = len;
            self.max_slots = self.segs.saturating_mul(self.span / len as u64);
        }
        self.slot_bytes == len && self.max_slots > 0
    }

    fn slot_offset(&self, slot: u64) -> u64 {
        let per_seg = self.span / self.slot_bytes as u64;
        (slot / per_seg) * self.span + (slot % per_seg) * self.slot_bytes as u64
    }

    fn alloc_slot(&mut self) -> Option<u64> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        if self.next_slot < self.max_slots {
            self.next_slot += 1;
            return Some(self.next_slot - 1);
        }
        let victim = self.lru.pop_oldest()?;
        let slot = self.entries.remove(&victim)?;
        self.lru.remove(&victim);
        self.evictions += 1;
        Some(slot)
    }

    /// Reads `key` from the remote store into `dst`.
    pub fn load(&mut self, key: PageKey, dst: &mut [u8]) -> io::Result<bool> {
        let Some(&slot) = self.entries.get(&key) else {
            self.misses += 1;
            return Ok(false);
        };
        if dst.len() != self.slot_bytes {
            self.entries.remove(&key);
            self.lru.remove(&key);
            self.free_slots.push(slot);
            self.misses += 1;
            return Ok(false);
        }
        self.read_raw(self.slot_offset(slot), dst)?;
        self.lru.touch(key);
        self.hits += 1;
        Ok(true)
    }

    /// Reads a batch of keys into contiguous `stride`-byte slices.
    pub fn load_many(
        &mut self,
        keys: &[PageKey],
        dst: &mut [u8],
        stride: usize,
    ) -> io::Result<usize> {
        if keys.is_empty() || stride == 0 || stride != self.slot_bytes {
            return Ok(0);
        }
        let mut plan = Vec::with_capacity(keys.len());
        for &key in keys {
            let Some(&slot) = self.entries.get(&key) else {
                self.misses += 1;
                break;
            };
            plan.push((key, self.slot_offset(slot)));
        }
        if plan.is_empty() {
            return Ok(0);
        }
        let count = plan.len();
        match &mut self.wire {
            Wire::Rdma(rdma) => {
                rdma.ensure_stage(stride)?;
                let cap = (rdma.staging.len() / stride).max(1);
                for (c_idx, chunk) in plan.chunks(cap).enumerate() {
                    let ops: Vec<_> = chunk
                        .iter()
                        .enumerate()
                        .map(|(j, &(_, o))| (j * stride, o, stride))
                        .collect();
                    rdma.post_batch(ibv::WR_RDMA_READ, &ops)?;
                    let (off, bytes) = (c_idx * cap * stride, chunk.len() * stride);
                    dst[off..off + bytes].copy_from_slice(&rdma.staging[..bytes]);
                }
            }
            Wire::Tcp => {
                for (c_idx, chunk) in plan.chunks(MAX_RANGES).enumerate() {
                    let ranges: Vec<_> = chunk.iter().map(|&(_, o)| (o, stride)).collect();
                    let want = tcp_gather(&mut self.ctl, &ranges)?;
                    let off = c_idx * MAX_RANGES * stride;
                    self.ctl.read_exact(&mut dst[off..off + want])?;
                }
            }
        }
        for &(key, _) in &plan {
            self.lru.touch(key);
        }
        self.hits += count as u64;
        Ok(count)
    }

    /// Writes `data` under `key`, evicting LRU slots when full.
    pub fn save(&mut self, key: PageKey, data: &[u8]) -> io::Result<bool> {
        if !self.bind_size(data.len()) {
            return Ok(false);
        }
        if self.entries.contains_key(&key) {
            self.lru.touch(key);
            return Ok(false);
        }
        let Some(slot) = self.alloc_slot() else {
            return Ok(false);
        };
        let off = self.slot_offset(slot);
        if let Err(err) = self.write_raw(off, data) {
            self.free_slots.push(slot);
            return Err(err);
        }
        self.entries.insert(key, slot);
        self.lru.touch(key);
        self.saves += 1;
        Ok(true)
    }

    /// Writes a batch of contiguous `stride`-byte pages.
    pub fn save_many(&mut self, keys: &[PageKey], src: &[u8], stride: usize) -> io::Result<usize> {
        if keys.is_empty() || !self.bind_size(stride) {
            return Ok(0);
        }
        let mut plan: Vec<(usize, PageKey, u64)> = Vec::with_capacity(keys.len());
        let mut held = 0u64;
        for (i, &key) in keys.iter().enumerate() {
            if self.entries.contains_key(&key) {
                self.lru.touch(key);
                held += 1;
                continue;
            }
            // Past the lease, a new page would evict this batch.
            if held >= self.max_slots {
                break;
            }
            held += 1;
            let Some(slot) = self.alloc_slot() else {
                break;
            };
            self.entries.insert(key, slot);
            self.lru.touch(key);
            plan.push((i, key, slot));
        }
        if plan.is_empty() {
            return Ok(0);
        }
        let res = self.write_batch(&plan, src, stride);
        if let Err(err) = res {
            for &(_, key, slot) in &plan {
                self.entries.remove(&key);
                self.lru.remove(&key);
                self.free_slots.push(slot);
            }
            return Err(err);
        }
        self.saves += plan.len() as u64;
        Ok(plan.len())
    }

    fn write_batch(
        &mut self,
        plan: &[(usize, PageKey, u64)],
        src: &[u8],
        stride: usize,
    ) -> io::Result<()> {
        let offs: Vec<u64> = plan.iter().map(|&(_, _, s)| self.slot_offset(s)).collect();
        match &mut self.wire {
            Wire::Rdma(rdma) => {
                rdma.ensure_stage(stride)?;
                let cap = (rdma.staging.len() / stride).max(1);
                for (ci, chunk) in plan.chunks(cap).enumerate() {
                    let ops: Vec<_> = chunk
                        .iter()
                        .enumerate()
                        .map(|(j, &(src_i, _, _))| {
                            let dst_off = j * stride;
                            rdma.staging[dst_off..dst_off + stride]
                                .copy_from_slice(&src[src_i * stride..(src_i + 1) * stride]);
                            (dst_off, offs[ci * cap + j], stride)
                        })
                        .collect();
                    rdma.post_batch(ibv::WR_RDMA_WRITE, &ops)?;
                }
                Ok(())
            }
            Wire::Tcp => {
                for (j, &(src_i, _, _)) in plan.iter().enumerate() {
                    tcp_write(
                        &mut self.ctl,
                        offs[j],
                        &src[src_i * stride..(src_i + 1) * stride],
                    )?;
                }
                Ok(())
            }
        }
    }

    fn read_raw(&mut self, off: u64, dst: &mut [u8]) -> io::Result<()> {
        match &mut self.wire {
            Wire::Rdma(rdma) => {
                rdma.ensure_stage(dst.len())?;
                rdma.post_batch(ibv::WR_RDMA_READ, &[(0, off, dst.len())])?;
                dst.copy_from_slice(&rdma.staging[..dst.len()]);
                Ok(())
            }
            Wire::Tcp => {
                Header::new(OP_READ, off, dst.len() as u64, 0).write(&mut self.ctl)?;
                let hdr = read_reply(&mut self.ctl)?;
                if hdr.a as usize != dst.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("remote read {} != {}", hdr.a, dst.len()),
                    ));
                }
                self.ctl.read_exact(dst)
            }
        }
    }

    fn write_raw(&mut self, off: u64, data: &[u8]) -> io::Result<()> {
        match &mut self.wire {
            Wire::Rdma(rdma) => {
                rdma.ensure_stage(data.len())?;
                rdma.staging[..data.len()].copy_from_slice(data);
                rdma.post_batch(ibv::WR_RDMA_WRITE, &[(0, off, data.len())])
            }
            Wire::Tcp => tcp_write(&mut self.ctl, off, data),
        }
    }
}

/// Caller-pinned buffer registered for zero-copy remote RDMA I/O.
pub struct RemoteMr {
    ptr: *mut u8,
    len: usize,
    lkey: u32,
    _mr: Option<Mr>,
}

// SAFETY: Caller keeps backing memory valid until `RemoteMr` drops.
unsafe impl Send for RemoteMr {}
// SAFETY: Read/write ranges are synchronized by `RemotePool` commands.
unsafe impl Sync for RemoteMr {}

/// Pending asynchronous read issued on a `RemotePool`.
pub struct ReadTicket(mpsc::Receiver<io::Result<()>>);

impl ReadTicket {
    pub fn wait(self) -> io::Result<()> {
        recv_pool(self.0)
    }
}

fn recv_pool(rx: mpsc::Receiver<io::Result<()>>) -> io::Result<()> {
    rx.recv()
        .map_err(|_| io::Error::other("remote pool worker exited"))?
}

enum PoolCmd {
    Io(
        bool,
        Arc<RemoteMr>,
        Vec<(usize, u64, usize)>,
        Option<mpsc::SyncSender<io::Result<()>>>,
    ),
    Settle(mpsc::SyncSender<io::Result<()>>),
    Stop,
}

enum PoolWire {
    Rdma(Box<RdmaWire>),
    Tcp(TcpStream),
}

impl PoolWire {
    fn run(&mut self, write: bool, mr: &RemoteMr, ops: &[(usize, u64, usize)]) -> io::Result<()> {
        for &(lo, _, len) in ops {
            if lo.checked_add(len).is_none_or(|end| end > mr.len) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "remote op exceeds MR bounds",
                ));
            }
        }
        match self {
            PoolWire::Rdma(r) => {
                let op = if write {
                    ibv::WR_RDMA_WRITE
                } else {
                    ibv::WR_RDMA_READ
                };
                r.post_mr_batch(op, mr.ptr as u64, mr.lkey, ops)
            }
            PoolWire::Tcp(ctl) if write => {
                for &(lo, roff, len) in ops {
                    // SAFETY: Bounds verified above.
                    tcp_write(ctl, roff, unsafe {
                        std::slice::from_raw_parts(mr.ptr.add(lo), len)
                    })?;
                }
                Ok(())
            }
            PoolWire::Tcp(ctl) => {
                for chunk in ops.chunks(MAX_RANGES) {
                    let ranges: Vec<_> = chunk.iter().map(|&(_, r, l)| (r, l)).collect();
                    let _ = tcp_gather(ctl, &ranges)?;
                    for &(lo, _, len) in chunk {
                        // SAFETY: Bounds verified above.
                        ctl.read_exact(unsafe {
                            std::slice::from_raw_parts_mut(mr.ptr.add(lo), len)
                        })?;
                    }
                }
                Ok(())
            }
        }
    }
}

/// Byte-addressable remote KV memory pool with FIFO background I/O.
pub struct RemotePool {
    queue: Arc<(Mutex<VecDeque<PoolCmd>>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    pd: Option<Arc<Pd>>,
    _ctl: Option<TcpStream>,
    capacity: u64,
    span: u64,
    transport: Transport,
}

fn pool_worker(mut wire: PoolWire, shared: Arc<(Mutex<VecDeque<PoolCmd>>, Condvar)>) {
    let mut async_err: Option<io::Error> = None;
    loop {
        let cmd = {
            let mut q = shared.0.lock().unwrap_or_else(|e| e.into_inner());
            while q.is_empty() {
                q = shared.1.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.pop_front().expect("non-empty queue")
        };
        match cmd {
            PoolCmd::Io(write, mr, ops, reply) => {
                let res = async_err
                    .take()
                    .map_or_else(|| wire.run(write, &mr, &ops), Err);
                if let Some(tx) = reply {
                    let _ = tx.send(res);
                } else {
                    async_err = res.err();
                }
            }
            PoolCmd::Settle(tx) => {
                let _ = tx.send(async_err.take().map_or(Ok(()), Err));
            }
            PoolCmd::Stop => break,
        }
    }
}

impl RemotePool {
    /// Opens a remote pool lease on `address` for `rank`/`ranks`.
    pub fn open(
        address: &str,
        bytes: u64,
        group: Option<&GroupSpec>,
        rank: u32,
        ranks: u32,
        block_bytes: usize,
    ) -> io::Result<Self> {
        let (mut ctl, local, capacity, span, _, per_seg) = open_lease(
            address,
            bytes,
            group,
            rank,
            ranks,
            (block_bytes as u64).max(4096),
        )?;
        let (wire, pd, _ctl, transport) =
            match RdmaWire::setup(&mut ctl, local, per_seg, capacity, 4096) {
                Ok(r) => {
                    let pd = Arc::clone(&r.pd);
                    (
                        PoolWire::Rdma(Box::new(r)),
                        Some(pd),
                        Some(ctl),
                        Transport::Rdma,
                    )
                }
                Err(_) => (PoolWire::Tcp(ctl), None, None, Transport::Tcp),
            };
        let queue = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
        let shared = Arc::clone(&queue);
        let worker = thread::Builder::new()
            .name("kv-remote-pool".into())
            .spawn(move || pool_worker(wire, shared))?;
        Ok(Self {
            queue,
            worker: Some(worker),
            pd,
            _ctl,
            capacity,
            span,
            transport,
        })
    }

    pub fn capacity_bytes(&self) -> u64 {
        self.capacity
    }
    pub fn segment_span(&self) -> u64 {
        self.span
    }
    pub fn transport(&self) -> Transport {
        self.transport
    }

    /// # Safety
    /// Caller keeps `ptr..ptr+len` valid while the MR lives.
    pub unsafe fn register(&self, ptr: *mut u8, len: usize) -> io::Result<Arc<RemoteMr>> {
        let m = self
            .pd
            .as_ref()
            .map(|pd| Mr::new(pd, ptr, len, ibv::ACCESS_LOCAL_WRITE))
            .transpose()?;
        Ok(Arc::new(RemoteMr {
            ptr,
            len,
            lkey: m.as_ref().map_or(0, Mr::lkey),
            _mr: m,
        }))
    }

    fn push(&self, cmd: PoolCmd) {
        self.queue
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(cmd);
        self.queue.1.notify_one();
    }

    fn submit_sync(
        &self,
        write: bool,
        mr: &Arc<RemoteMr>,
        ops: Vec<(usize, u64, usize)>,
    ) -> io::Result<ReadTicket> {
        let (tx, rx) = mpsc::sync_channel(1);
        if ops.is_empty() {
            let _ = tx.send(Ok(()));
        } else {
            self.push(PoolCmd::Io(write, Arc::clone(mr), ops, Some(tx)));
        }
        Ok(ReadTicket(rx))
    }

    pub fn write_sync(&self, mr: &Arc<RemoteMr>, ops: Vec<(usize, u64, usize)>) -> io::Result<()> {
        self.submit_sync(true, mr, ops)?.wait()
    }
    pub fn write_async(&self, mr: &Arc<RemoteMr>, ops: Vec<(usize, u64, usize)>) {
        if !ops.is_empty() {
            self.push(PoolCmd::Io(true, Arc::clone(mr), ops, None));
        }
    }
    pub fn settle(&self) -> io::Result<()> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.push(PoolCmd::Settle(tx));
        recv_pool(rx)
    }
    pub fn read_async(
        &self,
        mr: &Arc<RemoteMr>,
        ops: Vec<(usize, u64, usize)>,
    ) -> io::Result<ReadTicket> {
        self.submit_sync(false, mr, ops)
    }
    pub fn read_sync(&self, mr: &Arc<RemoteMr>, ops: Vec<(usize, u64, usize)>) -> io::Result<()> {
        self.submit_sync(false, mr, ops)?.wait()
    }
}

impl Drop for RemotePool {
    fn drop(&mut self) {
        self.push(PoolCmd::Stop);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}
