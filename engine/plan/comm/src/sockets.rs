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
    /// Shortest read/write timeout observed on the input streams, if any.
    timeout: Option<Duration>,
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
        let mut timeout: Option<Duration> = None;
        for peer in peers.iter().flatten() {
            for t in [peer.read_timeout()?, peer.write_timeout()?]
                .into_iter()
                .flatten()
            {
                timeout = Some(timeout.map_or(t, |cur| cur.min(t)));
            }
            peer.set_nonblocking(true)?;
            let _ = peer.set_nodelay(true);
        }
        Ok(Self {
            rank,
            peers,
            timeout,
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
}

impl PeerState {
    fn new(rank: usize) -> Self {
        Self {
            rank,
            tx_pos: 0,
            rx_hdr: [0u8; HDR_LEN],
            rx_hdr_pos: 0,
            rx_buf: Vec::new(),
            rx_pos: 0,
            rx_done: false,
        }
    }
}

/// Advances outbound frame without blocking, returning progress.
fn step_tx(
    stream: &mut TcpStream,
    state: &mut PeerState,
    small: Option<&[u8]>,
    hdr: &[u8; HDR_LEN],
    mine: &[u8],
    total_tx: usize,
) -> io::Result<bool> {
    let mut moved = false;
    while state.tx_pos < total_tx {
        let res = if let Some(frame) = small {
            stream.write(&frame[state.tx_pos..total_tx])
        } else if state.tx_pos < HDR_LEN {
            let bufs = [IoSlice::new(&hdr[state.tx_pos..]), IoSlice::new(mine)];
            stream.write_vectored(&bufs)
        } else {
            stream.write(&mine[state.tx_pos - HDR_LEN..])
        };
        match res {
            Ok(0) => return Err(io::Error::from(ErrorKind::WriteZero)),
            Ok(n) => {
                state.tx_pos += n;
                moved = true;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(e) => return Err(e),
        }
    }
    Ok(moved)
}

/// Advances inbound frame without blocking, returning progress.
fn step_rx(stream: &mut TcpStream, state: &mut PeerState) -> io::Result<bool> {
    let mut moved = false;
    while !state.rx_done {
        if state.rx_hdr_pos < HDR_LEN {
            match stream.read(&mut state.rx_hdr[state.rx_hdr_pos..]) {
                Ok(0) => return Err(io::Error::from(ErrorKind::UnexpectedEof)),
                Ok(n) => {
                    state.rx_hdr_pos += n;
                    moved = true;
                    if state.rx_hdr_pos == HDR_LEN {
                        let len = u64::from_le_bytes(state.rx_hdr) as usize;
                        if len == 0 {
                            state.rx_done = true;
                        } else {
                            state.rx_buf = vec![0u8; len];
                        }
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => return Err(e),
            }
        } else {
            match stream.read(&mut state.rx_buf[state.rx_pos..]) {
                Ok(0) => return Err(io::Error::from(ErrorKind::UnexpectedEof)),
                Ok(n) => {
                    state.rx_pos += n;
                    moved = true;
                    if state.rx_pos == state.rx_buf.len() {
                        state.rx_done = true;
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) => return Err(e),
            }
        }
    }
    Ok(moved)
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
                left.as_millis().clamp(1, c_int::MAX as u128) as c_int
            }
        };
        let rc = unsafe { poll(fds.as_mut_ptr(), fds.len() as Nfds, timeout_ms) };
        if rc > 0 {
            return Ok(());
        }
        if rc == 0 {
            return Err(io::Error::from(ErrorKind::TimedOut));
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
        let mut states: Vec<PeerState> = self
            .peers
            .iter()
            .enumerate()
            .filter_map(|(r, p)| p.as_ref().map(|_| PeerState::new(r)))
            .collect();
        let deadline = self.timeout.map(|t| Instant::now() + t);
        loop {
            let mut progress = false;
            let mut pending = false;
            for st in &mut states {
                let Some(stream) = self.peers[st.rank].as_mut() else {
                    continue;
                };
                if st.tx_pos < total_tx {
                    progress |= step_tx(stream, st, small, &hdr, mine, total_tx)?;
                }
                if !st.rx_done {
                    progress |= step_rx(stream, st)?;
                }
                if st.tx_pos < total_tx || !st.rx_done {
                    pending = true;
                }
            }
            if !pending {
                break;
            }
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
