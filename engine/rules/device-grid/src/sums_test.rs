use crate::sums::{
    JoinOutcome, KERNEL, ROOM, STOP_TIMEOUT, StopOps, StopResult, bounded_stop, check_bf16_slice,
    reject_bf16,
};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Arc, mpsc};
use std::thread::{sleep, spawn};
use std::time::Duration;
use tessera_device::{Backend, Options, flatten, resident::Error};

/// `[0=ack, 1=abort, 2=done, 3=main, 4=fault, 5=joined, 6=retired]`.
#[derive(Default)]
struct State([AtomicU64; 7]);
impl State {
    fn set(&self, ids: &[usize]) {
        ids.iter().for_each(|&i| self.0[i].store(1, Release));
    }
    fn got(&self, i: usize) -> bool {
        self.0[i].load(Acquire) != 0
    }
    fn wait(&self, i: usize, n: u32) -> bool {
        for _ in 0..n {
            if self.got(i) {
                return true;
            }
            sleep(Duration::from_millis(1));
        }
        self.got(i)
    }
}

struct MockRes(Arc<State>);
impl Drop for MockRes {
    fn drop(&mut self) {
        self.0.set(&[6]);
    }
}

struct MockStop(
    Arc<State>,
    Option<MockRes>,
    bool,
    Option<mpsc::Receiver<()>>,
);

fn mock() -> (MockStop, Arc<State>) {
    let s = Arc::new(State::default());
    (MockStop(s.clone(), Some(MockRes(s.clone())), true, None), s)
}

impl StopOps for MockStop {
    fn poll_fault(&mut self) -> Result<bool, Error> {
        Ok(!self.0.got(4))
    }
    fn queue_stop(&mut self, _: u64, _: Duration) -> Result<(), Error> {
        Ok(())
    }
    fn arm_main_fence(&mut self) -> bool {
        self.2
    }
    fn streams_done(&self, t: u64, g: u64) -> bool {
        self.0.0[0].load(Acquire) >= t && self.0.got(3) && self.0.0[2].load(Acquire) >= g
    }
    fn signal_abort(&self) {
        self.0.set(&[1]);
    }
    fn join_until(&mut self, rem: Duration) -> JoinOutcome {
        self.0.set(&[5]);
        let (res, gate) = (self.1.take().unwrap(), self.3.take());
        let (tx, rx) = mpsc::channel();
        spawn(move || {
            let _ = gate.map(|g| g.recv());
            let _ = tx.send(res);
        });
        if let Ok(res) = rx.recv_timeout(rem) {
            self.1 = Some(res);
            return JoinOutcome::Done(Ok(()));
        }
        JoinOutcome::TimedOut
    }
    fn quarantine(&mut self, need_grid: u64, need_main: bool, unc: bool) {
        let res = self.1.take().unwrap();
        if unc {
            return std::mem::forget(res);
        }
        let s = self.0.clone();
        spawn(move || {
            while s.0[2].load(Acquire) < need_grid || (need_main && !s.got(3)) {
                sleep(Duration::from_millis(2));
            }
            drop(res);
        });
    }
}

fn run_stop(mut m: MockStop, lim: Duration) -> (StopResult, bool) {
    let (tx, rx) = mpsc::channel();
    spawn(move || drop(tx.send((bounded_stop(&mut m, 1, 1, true, lim), m.1.is_some()))));
    rx.recv_timeout(Duration::from_millis(300)).unwrap()
}

#[test]
fn sums_bf16_vs_f16() {
    let msg = reject_bf16("all-reduce").to_string();
    assert!(msg.contains("sums=grid") && msg.contains("BF16") && msg.contains("--sums arx"));
    for op in ["reduce-scatter", "gather-rows"] {
        assert!(check_bf16_slice(op, true).is_err() && !check_bf16_slice(op, false).unwrap());
    }
    assert!(STOP_TIMEOUT > Duration::ZERO && STOP_TIMEOUT <= Duration::from_secs(30));
    let t = flatten("sum.cu", KERNEL, &|_| None, &Options::plain(Backend::Cuda))
        .unwrap()
        .text;
    assert!(
        t.contains("tessera_sums") && t.contains("tessera_hand") && t.contains("mark_grid_done")
    );
    assert!(t.contains("rem > cur.len") && t.contains("rem <= r_cnt"));
    assert!(!t.contains("cur.done + sum_room") && !t.contains("r0 += step_rows"));
    // Chunk transitions near u32::MAX must not wrap.
    let chk = |d: u32, l: u32, tot: u32, r: u32, w| {
        assert_eq!((tot - d > l).then(|| (d + l, r.min(tot - d - l))), w);
    };
    let (r, m, b, f) = (ROOM, u32::MAX, ROOM << 1, 0xfffc_0000);
    chk(0xfff8_0000, r, m, r, Some((f, 0x3_ffff)));
    chk(f, 0x3_ffff, m, r, None);
    chk(0xfff0_0000, b, m, b, Some((0xfff8_0000, 0x7_ffff)));
    chk(0xfff8_0000, 0x7_ffff, m, b, None);
    chk(0xfff4_0000, r, f, r, Some((0xfff8_0000, r)));
    chk(0xfff8_0000, r, f, r, None);
}

#[test]
fn sums_stop_bounded() {
    let ms = Duration::from_millis;
    let live = |s: &State, d| {
        sleep(ms(d));
        assert!(!s.got(6));
    };
    let after = |s: &Arc<State>, d, ids: &'static [usize]| {
        let s = s.clone();
        spawn(move || {
            sleep(ms(d));
            s.set(ids);
        });
    };
    // Healthy stop completes and keeps resources reusable.
    let (ok, s) = mock();
    after(&s, 5, &[0, 2, 3]);
    let (r, kept) = run_stop(ok, ms(200));
    assert!(r.result.is_ok() && !r.quarantined && kept && !s.got(1) && s.got(6));
    // Delayed hand after resident exit keeps resources quarantined.
    let (del, s) = mock();
    let s2 = s.clone();
    spawn(move || {
        assert!(s2.wait(1, 200));
        s2.set(&[2]);
    });
    let (r, _) = run_stop(del, ms(40));
    assert!(r.result.unwrap_err().to_string().contains("timed out") && r.quarantined && !s.got(5));
    live(&s, 30);
    s.set(&[0, 3]);
    assert!(s.wait(6, 200));
    // Exit marker published while stream join hangs past deadline.
    let (mut hj, s) = mock();
    let (gtx, grx) = mpsc::channel();
    hj.3 = Some(grx);
    s.set(&[0, 2, 3]);
    let (r, _) = run_stop(hj, ms(40));
    assert!(r.result.unwrap_err().to_string().contains("timed out") && r.quarantined && s.got(1));
    live(&s, 25);
    let _ = gtx.send(());
    assert!(s.wait(6, 200));
    // Mid-wait fault quarantines until both streams finish.
    let (flt, s) = mock();
    after(&s, 5, &[4]);
    let (r, _) = run_stop(flt, ms(500));
    assert!(r.result.unwrap_err().to_string().contains("device fault") && r.quarantined);
    assert!(!s.got(5) && !s.got(6));
    s.set(&[2]);
    live(&s, 15);
    s.set(&[3]);
    assert!(s.wait(6, 200));
    // Failed main fence keeps resources quarantined indefinitely.
    let (mut unc, s) = mock();
    unc.2 = false;
    s.set(&[4, 2]);
    let (r, _) = run_stop(unc, ms(40));
    assert!(r.result.is_err() && r.quarantined);
    live(&s, 20);
}
