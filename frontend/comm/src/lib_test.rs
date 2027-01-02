use crate::{HostLink, PeerCap, host_link_flag, shm, sockets_within, transient, upgrade_shm};
use std::io::{self, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use tessera_engine::comm::{Error, Shm, Sockets, Transport};
use tessera_testkit::{tcp_bind, tcp_connect, tcp_pair};

/// A rank 0 listener, its address, and two-rank addresses.
fn bound() -> (TcpListener, SocketAddr, [SocketAddr; 2]) {
    let listener = tcp_bind().unwrap();
    let addr = listener.local_addr().unwrap();
    (listener, addr, [addr, addr])
}

/// Connects to `addr` and names rank 1.
fn rank1(addr: SocketAddr) -> TcpStream {
    let mut stream = tcp_connect(addr).unwrap();
    stream.write_all(&1u32.to_le_bytes()).unwrap();
    stream
}

/// Accepts rank 1 on `listener` in a thread.
fn accept0(
    listener: TcpListener,
    addrs: Vec<SocketAddr>,
    wait: Duration,
) -> std::thread::JoinHandle<Result<Sockets, Error>> {
    std::thread::spawn(move || sockets_within(0, listener, &addrs, wait, None))
}

/// Rank 1 skips a stale file for rank 0's.
#[test]
fn shm_joins() {
    let path = tessera_testkit::scratch(&format!("join-{}", std::process::id()));
    let stale = std::fs::File::create(&path).unwrap();
    stale.set_len(Shm::room(2, 16) as u64 + 2).unwrap();
    std::thread::scope(|s| {
        let late = s.spawn(|| shm(&path, 1, 2, 16).unwrap());
        std::thread::sleep(Duration::from_millis(20));
        let mut first = shm(&path, 0, 2, 16).unwrap();
        let mut late = late.join().unwrap();
        let a = s.spawn(move || first.exchange(&[7]).unwrap());
        assert_eq!(late.exchange(&[8]).unwrap(), [vec![7], vec![8]]);
        assert_eq!(a.join().unwrap(), [vec![7], vec![8]]);
    });
    assert!(!path.exists());
}

/// Handshake rejects sandbox errors and aborts.
#[test]
fn sockets_fast_fails() {
    for (kind, want) in [
        (ErrorKind::ConnectionRefused, true),
        (ErrorKind::Interrupted, true),
        (ErrorKind::PermissionDenied, false),
        (ErrorKind::AddrNotAvailable, false),
        (ErrorKind::NetworkUnreachable, false),
        (ErrorKind::HostUnreachable, false),
        (ErrorKind::TimedOut, false),
    ] {
        assert_eq!(transient(&io::Error::from(kind)), want);
    }
    let (listener, _, addrs) = bound();
    let abort = AtomicBool::new(true);
    let aborted = sockets_within(0, listener, &addrs, Duration::from_millis(30), Some(&abort));
    assert!(matches!(aborted, Err(Error::Io(e)) if e.kind() == ErrorKind::ConnectionAborted));
}

/// A stray connection is dropped and the real rank joins.
#[test]
fn stray_bytes_dropped() {
    let (listener, addr, addrs) = bound();
    let acceptor = accept0(listener, addrs.to_vec(), Duration::from_secs(10));
    let mut stray = tcp_connect(addr).unwrap();
    stray.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
    let _ = stray.read(&mut [0u8; 1]);
    let _rank1 = rank1(addr);
    assert!(acceptor.join().unwrap().is_ok());
}

/// A silent connection cannot block the real ranks.
#[test]
fn silent_stray_dropped() {
    let (listener, addr, addrs) = bound();
    let acceptor = accept0(listener, addrs.to_vec(), Duration::from_secs(5));
    let _silent = tcp_connect(addr).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let _rank1 = rank1(addr);
    assert!(acceptor.join().unwrap().is_ok());
}

/// Strays alone leave the accept timeout naming the missing rank.
#[test]
fn only_strays_times_out() {
    let (listener, addr, addrs) = bound();
    let mut stray = tcp_connect(addr).unwrap();
    stray.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
    let Err(Error::Io(e)) = sockets_within(0, listener, &addrs, Duration::from_millis(200), None)
    else {
        panic!("expected accept timeout");
    };
    assert_eq!(e.kind(), ErrorKind::TimedOut);
    let msg = e.to_string();
    let want = "rank 0 timed out after 200ms accepting peers on";
    assert!(msg.contains(want), "{msg}");
    assert!(msg.contains(&format!("rank 1 at {addr}")), "{msg}");
}

/// A rank that already joined stays a fatal fit error.
#[test]
fn duplicate_rank_fatal() {
    let (listener, addr, _) = bound();
    let acceptor = accept0(listener, vec![addr, addr, addr], Duration::from_secs(10));
    let _first = rank1(addr);
    std::thread::sleep(Duration::from_millis(100));
    // A second rank 1 means two ranks share one number.
    let _second = rank1(addr);
    assert!(matches!(acceptor.join().unwrap(), Err(Error::Fit(_))));
}

/// Connect timeout names the rank and peer.
#[test]
fn timeout_diagnostics() {
    let short = Duration::from_millis(30);
    let closed = tcp_bind().unwrap();
    let closed_addr = closed.local_addr().unwrap();
    drop(closed);
    let l1 = tcp_bind().unwrap();
    let a1 = l1.local_addr().unwrap();
    let Err(Error::Io(e)) = sockets_within(1, l1, &[closed_addr, a1], short, None) else {
        panic!("expected connect timeout");
    };
    assert_eq!(e.kind(), ErrorKind::TimedOut);
    let msg = e.to_string();
    let want = format!("rank 1 timed out after 30ms connecting to rank 0 at {closed_addr}");
    assert!(msg.contains(&want), "{msg}");
}

/// Same-host ranks upgrade to shared memory cleanly.
#[test]
fn shm_upgrade_same_host() {
    let cap = |host| PeerCap {
        host,
        backend: 0,
        device: 0,
        fabric: false,
        rdma_rate: 0.0,
    };
    let same = [cap(9), cap(9)];
    let diff = [cap(9), cap(10)];
    assert!(PeerCap::same_host(&same) && !PeerCap::same_host(&diff));
    assert_eq!(host_link_flag("auto"), Some(HostLink::Auto));
    assert_eq!(host_link_flag("tcp"), Some(HostLink::Tcp));
    assert_eq!(host_link_flag("shm"), Some(HostLink::Shm));
    assert_eq!(host_link_flag("bad"), None);
    let knobs = tessera_engine::Knobs::default();
    assert_eq!((knobs.shm_yield_us(), knobs.shm_fast_spins()), (0, 64));
    let mut tuned = tessera_engine::Knobs::default();
    tuned.set("ranks:shm_yield_us", 50).unwrap();
    tuned.set("ranks:shm_fast_spins", 1000).unwrap();
    assert_eq!((tuned.shm_yield_us(), tuned.shm_fast_spins()), (50, 1000));
    let pair_run = |m0, m1, k: &tessera_engine::Knobs| {
        let (a, b) = tcp_pair().unwrap();
        std::thread::scope(|s| {
            let h = s.spawn(move || {
                let s1 =
                    Box::new(Sockets::over(1, vec![Some(b), None]).unwrap()) as Box<dyn Transport>;
                let mut t1 = upgrade_shm(s1, &same, m1, k)?;
                t1.exchange(&[2, 3])
            });
            let s0 = Box::new(Sockets::over(0, vec![None, Some(a)]).unwrap()) as Box<dyn Transport>;
            let r0 = upgrade_shm(s0, &same, m0, k).and_then(|mut t0| t0.exchange(&[0, 1]));
            (r0, h.join().unwrap())
        })
    };
    for (m0, m1, k) in [
        (HostLink::Auto, HostLink::Auto, &knobs),
        (HostLink::Auto, HostLink::Tcp, &knobs),
        (HostLink::Auto, HostLink::Shm, &tuned),
    ] {
        let (r0, r1) = pair_run(m0, m1, k);
        assert_eq!(r0.unwrap(), [vec![0, 1], vec![2, 3]], "{m0:?} + {m1:?}");
        assert_eq!(r1.unwrap(), [vec![0, 1], vec![2, 3]], "{m0:?} + {m1:?}");
    }
    let (e0, e1) = pair_run(HostLink::Shm, HostLink::Tcp, &knobs);
    assert!(e0.is_err() && e1.is_err());
    let (c, _) = tcp_pair().unwrap();
    let s0 = Box::new(Sockets::over(0, vec![None, Some(c)]).unwrap()) as Box<dyn Transport>;
    assert!(upgrade_shm(s0, &diff, HostLink::Shm, &knobs).is_err());
}
