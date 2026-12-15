//! TCP between every pair of ranks, over streams already connected.

use crate::{Error, Transport};
use std::io::{self, ErrorKind, IoSlice, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// Stack frame size for small control exchanges (8B+248B).
const SMALL_FRAME: usize = 256;
/// Header length in bytes (`u64` little-endian payload length).
const HDR_LEN: usize = 8;

/// A stream to every other rank.
pub struct Sockets {
    rank: u32,
    /// By rank. This rank's own entry is empty.
    peers: Vec<Option<TcpStream>>,
    /// Per-peer `(read, write)` idle stall timeouts.
    timeouts: Vec<(Option<Duration>, Option<Duration>)>,
}

impl Sockets {
    /// Rank `rank` over `peers`, one stream per other rank.
    pub fn over(rank: u32, peers: Vec<Option<TcpStream>>) -> Result<Self, Error> {
        let missing = |(r, p): (usize, &Option<TcpStream>)| p.is_none() != (r == rank as usize);
        if (rank as usize) >= peers.len() || peers.iter().enumerate().any(missing) {
            return Err(Error::Fit(format!(
                "rank {rank} of {} streams",
                peers.len()
            )));
        }
        let mut timeouts = Vec::with_capacity(peers.len());
        for peer in &peers {
            if let Some(stream) = peer {
                let rt = stream.read_timeout()?;
                let wt = stream.write_timeout()?;
                stream.set_nonblocking(true)?;
                let _ = stream.set_nodelay(true);
                timeouts.push((rt, wt));
            } else {
                timeouts.push((None, None));
            }
        }
        Ok(Self {
            rank,
            peers,
            timeouts,
        })
    }
}

/// Per-peer bidirectional non-blocking exchange state.
struct PeerState {
    rank: usize,
    tx_pos: usize,
    rx_hdr: [u8; HDR_LEN],
    rx_hdr_pos: usize,
    rx_buf: Vec<u8>,
    rx_pos: usize,
    rx_done: bool,
    read_timeout: Option<Duration>,
    write_timeout: Option<Duration>,
    tx_deadline: Option<Instant>,
    rx_deadline: Option<Instant>,
}

impl PeerState {
    fn new(
        rank: usize,
        read_timeout: Option<Duration>,
        write_timeout: Option<Duration>,
        now: Instant,
    ) -> Self {
        Self {
            rank,
            tx_pos: 0,
            rx_hdr: [0u8; HDR_LEN],
            rx_hdr_pos: 0,
            rx_buf: Vec::new(),
            rx_pos: 0,
            rx_done: false,
            read_timeout,
            write_timeout,
            tx_deadline: write_timeout.map(|t| now + t),
            rx_deadline: read_timeout.map(|t| now + t),
        }
    }
}

/// Max bytes per peer visit before yielding.
const VISIT_BYTES: usize = 64 << 10;
/// Max syscalls per peer visit.
const VISIT_CALLS: usize = 8;

/// Advances outbound frame without blocking, bounded per peer visit.
fn step_tx(
    stream: &mut TcpStream,
    state: &mut PeerState,
    small: Option<&[u8]>,
    hdr: &[u8; HDR_LEN],
    mine: &[u8],
    total_tx: usize,
) -> io::Result<bool> {
    let mut moved = false;
    let (mut bytes, mut calls) = (0usize, 0usize);
    while state.tx_pos < total_tx && bytes < VISIT_BYTES && calls < VISIT_CALLS {
        let room = VISIT_BYTES - bytes;
        calls += 1;
        let res = if let Some(frame) = small {
            let end = (state.tx_pos + room).min(total_tx);
            stream.write(&frame[state.tx_pos..end])
        } else if state.tx_pos < HDR_LEN {
            let h = &hdr[state.tx_pos..];
            let m_cap = room.saturating_sub(h.len()).min(mine.len());
            let bufs = [IoSlice::new(h), IoSlice::new(&mine[..m_cap])];
            stream.write_vectored(&bufs)
        } else {
            let off = state.tx_pos - HDR_LEN;
            let end = (off + room).min(mine.len());
            stream.write(&mine[off..end])
        };
        match res {
            Ok(0) => return Err(io::Error::from(ErrorKind::WriteZero)),
            Ok(n) => {
                state.tx_pos += n;
                bytes += n;
                moved = true;
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => break,
            Err(e) => return Err(e),
        }
    }
    if moved {
        state.tx_deadline = state.write_timeout.map(|t| Instant::now() + t);
    }
    Ok(moved)
}

/// Allocates a validated receive buffer for wire length `raw`.
fn alloc_frame(raw: u64) -> io::Result<Vec<u8>> {
    let len = usize::try_from(raw)
        .map_err(|_| io::Error::new(ErrorKind::InvalidData, "frame length overflow"))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| io::Error::new(ErrorKind::InvalidData, "frame allocation failed"))?;
    buf.resize(len, 0);
    Ok(buf)
}

/// Advances inbound frame without blocking, bounded per peer visit.
fn step_rx(stream: &mut TcpStream, state: &mut PeerState) -> io::Result<bool> {
    let mut moved = false;
    let (mut bytes, mut calls) = (0usize, 0usize);
    while !state.rx_done && bytes < VISIT_BYTES && calls < VISIT_CALLS {
        calls += 1;
        if state.rx_hdr_pos < HDR_LEN {
            match stream.read(&mut state.rx_hdr[state.rx_hdr_pos..]) {
                Ok(0) => return Err(io::Error::from(ErrorKind::UnexpectedEof)),
                Ok(n) => {
                    state.rx_hdr_pos += n;
                    bytes += n;
                    moved = true;
                    if state.rx_hdr_pos == HDR_LEN {
                        let raw = u64::from_le_bytes(state.rx_hdr);
                        if raw == 0 {
                            state.rx_done = true;
                        } else {
                            state.rx_buf = alloc_frame(raw)?;
                        }
                    }
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                    break;
                }
                Err(e) => return Err(e),
            }
        } else {
            let end = (state.rx_pos + (VISIT_BYTES - bytes)).min(state.rx_buf.len());
            match stream.read(&mut state.rx_buf[state.rx_pos..end]) {
                Ok(0) => return Err(io::Error::from(ErrorKind::UnexpectedEof)),
                Ok(n) => {
                    state.rx_pos += n;
                    bytes += n;
                    moved = true;
                    if state.rx_pos == state.rx_buf.len() {
                        state.rx_done = true;
                    }
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                    break;
                }
                Err(e) => return Err(e),
            }
        }
    }
    if moved {
        state.rx_deadline = state.read_timeout.map(|t| Instant::now() + t);
    }
    Ok(moved)
}

/// Earliest active stall deadline across unfinished peers.
fn next_deadline(states: &[PeerState], total_tx: usize) -> Option<Instant> {
    let mut earliest: Option<Instant> = None;
    let mut push = |at: Option<Instant>| {
        if let Some(d) = at {
            earliest = Some(earliest.map_or(d, |cur| cur.min(d)));
        }
    };
    for st in states {
        if st.tx_pos < total_tx {
            push(st.tx_deadline);
        }
        if !st.rx_done {
            push(st.rx_deadline);
        }
    }
    earliest
}

#[cfg(unix)]
fn wait_ready(
    peers: &[Option<TcpStream>],
    states: &[PeerState],
    total_tx: usize,
    deadline: Option<Instant>,
) -> io::Result<()> {
    use std::ffi::{c_int, c_short};
    use std::os::fd::AsRawFd;

    #[cfg(target_os = "linux")]
    type Nfds = std::ffi::c_ulong;
    #[cfg(not(target_os = "linux"))]
    type Nfds = std::ffi::c_uint;

    #[repr(C)]
    struct PollFd {
        fd: c_int,
        events: c_short,
        revents: c_short,
    }

    const POLLIN: c_short = 0x0001;
    const POLLOUT: c_short = 0x0004;

    unsafe extern "C" {
        fn poll(fds: *mut PollFd, nfds: Nfds, timeout: c_int) -> c_int;
    }

    let mut fds = Vec::with_capacity(states.len());
    for st in states {
        let mut events = 0;
        if st.tx_pos < total_tx {
            events |= POLLOUT;
        }
        if !st.rx_done {
            events |= POLLIN;
        }
        if events != 0
            && let Some(stream) = &peers[st.rank]
        {
            fds.push(PollFd {
                fd: stream.as_raw_fd(),
                events,
                revents: 0,
            });
        }
    }
    if fds.is_empty() {
        return Ok(());
    }
    loop {
        let timeout_ms: c_int = match deadline {
            None => -1,
            Some(at) => {
                let left = at.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(io::Error::from(ErrorKind::TimedOut));
                }
                left.as_nanos()
                    .div_ceil(1_000_000)
                    .clamp(1, c_int::MAX as u128) as c_int
            }
        };
        let rc = unsafe { poll(fds.as_mut_ptr(), fds.len() as Nfds, timeout_ms) };
        if rc > 0 {
            return Ok(());
        }
        if rc == 0 {
            if let Some(at) = deadline
                && Instant::now() >= at
            {
                return Err(io::Error::from(ErrorKind::TimedOut));
            }
            continue;
        }
        let err = io::Error::last_os_error();
        if err.kind() == ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

#[cfg(not(unix))]
fn wait_ready(
    _peers: &[Option<TcpStream>],
    _states: &[PeerState],
    _total_tx: usize,
    deadline: Option<Instant>,
) -> io::Result<()> {
    if deadline.is_some_and(|at| Instant::now() >= at) {
        return Err(io::Error::from(ErrorKind::TimedOut));
    }
    std::thread::yield_now();
    Ok(())
}

impl Transport for Sockets {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn ranks(&self) -> u32 {
        self.peers.len() as u32
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        let mut out: Vec<Vec<u8>> = vec![Vec::new(); self.peers.len()];
        out[self.rank as usize] = mine.to_vec();
        let hdr = (mine.len() as u64).to_le_bytes();
        let total_tx = HDR_LEN + mine.len();
        let mut stack_frame = [0u8; SMALL_FRAME];
        let small = if total_tx <= SMALL_FRAME {
            stack_frame[..HDR_LEN].copy_from_slice(&hdr);
            stack_frame[HDR_LEN..total_tx].copy_from_slice(mine);
            Some(&stack_frame[..total_tx])
        } else {
            None
        };
        let start = Instant::now();
        let mut states: Vec<PeerState> = self
            .peers
            .iter()
            .enumerate()
            .filter_map(|(r, p)| {
                let (rt, wt) = self.timeouts[r];
                p.as_ref().map(|_| PeerState::new(r, rt, wt, start))
            })
            .collect();
        loop {
            let mut progress = false;
            let mut pending = false;
            for i in 0..states.len() {
                let rank = states[i].rank;
                let Some(stream) = self.peers[rank].as_mut() else {
                    continue;
                };
                if states[i].tx_pos < total_tx {
                    progress |= step_tx(stream, &mut states[i], small, &hdr, mine, total_tx)?;
                }
                if !states[i].rx_done {
                    progress |= step_rx(stream, &mut states[i])?;
                }
                if states[i].tx_pos < total_tx || !states[i].rx_done {
                    pending = true;
                }
                if next_deadline(&states, total_tx).is_some_and(|at| Instant::now() >= at) {
                    return Err(io::Error::from(ErrorKind::TimedOut).into());
                }
            }
            if !pending {
                break;
            }
            let deadline = next_deadline(&states, total_tx);
            if !progress {
                wait_ready(&self.peers, &states, total_tx, deadline)?;
            }
        }
        for st in states {
            out[st.rank] = st.rx_buf;
        }
        Ok(out)
    }
}
