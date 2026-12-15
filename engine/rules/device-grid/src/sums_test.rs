use crate::sums::{KERNEL, STOP_TIMEOUT, StopOps, bounded_stop, check_bf16_slice, reject_bf16};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;
use tessera_device::resident::Error;
use tessera_device::{Backend, Options, flatten};

struct MockStop {
    ack: Arc<AtomicU64>,
    abort: Arc<AtomicU64>,
    done: Arc<AtomicU64>,
    fault: Arc<AtomicBool>,
    joined: bool,
    no_join: bool,
}

impl MockStop {
    fn new(no_join: bool) -> Self {
        let z = || Arc::new(AtomicU64::new(0));
        Self {
            ack: z(),
            abort: z(),
            done: z(),
            fault: Arc::new(AtomicBool::new(false)),
            joined: false,
            no_join,
        }
    }
}

impl StopOps for MockStop {
    fn poll_fault(&mut self) -> Result<bool, Error> {
        Ok(!self.fault.load(Ordering::Acquire))
    }
    fn queue_stop(&mut self, _: u64, _: Duration) -> Result<(), Error> {
        Ok(())
    }
    fn read_ack(&self) -> u64 {
        self.ack.load(Ordering::Acquire)
    }
    fn read_grid_done(&self) -> u64 {
        self.done.load(Ordering::Acquire)
    }
    fn signal_abort(&self) {
        self.abort.store(1, Ordering::Release);
    }
    fn join(&mut self) -> Result<(), Error> {
        assert!(!self.no_join, "join must not run on wedged grid");
        self.joined = true;
        Ok(())
    }
    fn status(&mut self) -> Result<(), Error> {
        match self.fault.load(Ordering::Acquire) {
            true => Err(Error::Plan("mock grid fault".into())),
            false => Ok(()),
        }
    }
}

fn within<T: Send + 'static>(bound: Duration, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(bound).expect("stop exceeded bound")
}

#[test]
fn sums_bf16_vs_f16() {
    let msg = reject_bf16("all-reduce").to_string();
    assert!(msg.contains("sums=grid") && msg.contains("BF16") && msg.contains("--sums arx"));
    assert!(check_bf16_slice("reduce-scatter", true).is_err());
    assert!(check_bf16_slice("gather-rows", true).is_err());
    assert!(!check_bf16_slice("reduce-scatter", false).unwrap());
    assert!(!check_bf16_slice("gather-rows", false).unwrap());
    assert!(STOP_TIMEOUT > Duration::ZERO && STOP_TIMEOUT <= Duration::from_secs(30));
    let text = flatten("sum.cu", KERNEL, &|_| None, &Options::plain(Backend::Cuda))
        .unwrap()
        .text;
    assert!(text.contains("tessera_sums") && text.contains("tessera_hand"));
    assert!(text.contains("mark_grid_done") && !text.contains("if (n == 0) return;"));
}

#[test]
fn sums_stop_bounded() {
    let (lim, cap) = (Duration::from_millis(40), Duration::from_millis(300));
    // Healthy stop completes promptly without aborting.
    let mut ok = MockStop::new(false);
    let (a, d) = (ok.ack.clone(), ok.done.clone());
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        a.store(1, Ordering::Release);
        d.store(1, Ordering::Release);
    });
    let (res, joined, ab) = within(cap, move || {
        let r = bounded_stop(&mut ok, 1, 1, Duration::from_millis(200));
        (r, ok.joined, ok.abort.load(Ordering::Acquire))
    });
    assert!(res.result.is_ok() && !res.wedged && joined && ab == 0);

    // Stalled stream: ack never arrives, abort stops responsive grid.
    let mut stalled = MockStop::new(false);
    let (ab, d) = (stalled.abort.clone(), stalled.done.clone());
    std::thread::spawn(move || {
        while ab.load(Ordering::Acquire) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        d.store(1, Ordering::Release);
    });
    let (res, joined) = within(cap, move || {
        let r = bounded_stop(&mut stalled, 1, 1, lim);
        (r, stalled.joined)
    });
    assert!(res.result.unwrap_err().to_string().contains("timed out") && !res.wedged && joined);

    // Stalled stream and wedged grid returns bounded without join.
    let mut wedged = MockStop::new(true);
    let (res, joined, ab) = within(cap, move || {
        let r = bounded_stop(&mut wedged, 1, 1, lim);
        (r, wedged.joined, wedged.abort.load(Ordering::Acquire))
    });
    assert!(res.result.unwrap_err().to_string().contains("timed out"));
    assert!(res.wedged && !joined && ab == 1);

    // Mid-wait fault aborts early well before timeout bound.
    let mut fault = MockStop::new(false);
    let (fl, ab, d) = (fault.fault.clone(), fault.abort.clone(), fault.done.clone());
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        fl.store(true, Ordering::Release);
        while ab.load(Ordering::Acquire) == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
        d.store(1, Ordering::Release);
    });
    let (res, joined) = within(cap, move || {
        let r = bounded_stop(&mut fault, 1, 1, Duration::from_millis(500));
        (r, fault.joined)
    });
    assert!(
        res.result
            .unwrap_err()
            .to_string()
            .contains("mock grid fault")
    );
    assert!(!res.wedged && joined);
}
