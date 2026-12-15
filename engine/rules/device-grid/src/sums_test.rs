use crate::sums::*;
use std::sync::{Arc, Mutex, atomic::AtomicU64, atomic::Ordering::*, mpsc};
use std::thread::{sleep, spawn};
use std::time::Duration;
use tessera_device::{Backend, Options, flatten, resident::Error};

/// `[0=ack, 1=abort, 2=done, 3=fault, 4=joined, 5=retired, 6..9=lanes, 9=pub]`.
#[derive(Default)]
struct State([AtomicU64; 10], Mutex<Vec<u8>>);
impl State {
    fn set(&self, ids: &[usize]) {
        ids.iter().for_each(|&i| self.0[i].store(1, Release));
    }
    fn got(&self, i: usize) -> bool {
        self.0[i].load(Acquire) != 0
    }
    fn wait(&self, i: usize, n: u32) -> bool {
        (0..n).any(|_| {
            self.got(i) || {
                sleep(Duration::from_millis(1));
                false
            }
        }) || self.got(i)
    }
}

struct MockAbort(Arc<State>);
impl AbortHandle for MockAbort {
    fn trigger(&self) {
        self.0.set(&[1]);
    }
}

#[derive(Default)]
struct MockTarget {
    s: Arc<State>,
    fence_fail: bool,
    join_err: bool,
    sub_gate: Option<mpsc::Receiver<()>>,
    post_gate: Option<mpsc::Receiver<()>>,
    drop_gate: Option<mpsc::Receiver<()>>,
}

impl Drop for MockTarget {
    fn drop(&mut self) {
        let _ = self.drop_gate.take().map(|g| g.recv());
        self.s.set(&[5]);
    }
}

fn mock() -> (MockTarget, Arc<State>) {
    let m = MockTarget::default();
    let s = m.s.clone();
    (m, s)
}

impl StopTarget for MockTarget {
    type Abort = MockAbort;
    fn abort_handle(&self) -> Self::Abort {
        MockAbort(self.s.clone())
    }
    fn poll_fault(&mut self) -> Result<bool, Error> {
        Ok(!self.s.got(3))
    }
    fn submit_stop(&mut self, _: u64, _: u8, lanes: &[u8], _: Duration) -> SubmitOutcome {
        let _ = self.sub_gate.take().map(|g| g.recv());
        self.s.1.lock().unwrap().extend_from_slice(lanes);
        match self.fence_fail {
            false => SubmitOutcome::Ok,
            true => SubmitOutcome::FenceErr(Error::Plan("fence failed".into())),
        }
    }
    fn fence_lanes(&mut self, lanes: &[u8]) -> bool {
        self.s.1.lock().unwrap().extend_from_slice(lanes);
        !self.fence_fail
    }
    fn streams_done(&self, t: u64, g: u64, lanes: &[u8]) -> bool {
        self.s.0[0].load(Acquire) >= t && self.grid_and_lanes_done(g, lanes)
    }
    fn grid_and_lanes_done(&self, g: u64, lanes: &[u8]) -> bool {
        self.s.0[2].load(Acquire) >= g && lanes.iter().all(|&l| self.s.got(6 + l as usize))
    }
    fn signal_abort(&self) {
        self.s.set(&[1]);
    }
    fn join(&mut self) -> Result<(), Error> {
        self.s.set(&[4]);
        match self.join_err {
            true => Err(Error::Plan("join fault".into())),
            false => Ok(()),
        }
    }
    fn take_publish_gate(&mut self) -> Option<PublishGate> {
        let (g, s) = (self.post_gate.take()?, self.s.clone());
        Some(Box::new(move || {
            s.set(&[9]);
            let _ = g.recv();
        }))
    }
}

fn run_stop(m: MockTarget, fl: &[u8], sl: &[u8], lim: u64, cap: u64) -> (StopResult, bool) {
    let cfg = StopCfg {
        target: 1,
        start_gen: 1,
        stop_lane: sl[0],
        fault_lanes: fl.to_vec(),
        stop_lanes: sl.to_vec(),
        limit: Duration::from_millis(lim),
    };
    let (tx, rx) = mpsc::channel();
    spawn(move || {
        let (back, res) = bounded_stop(m, cfg);
        let _ = tx.send((res, back.is_some()));
    });
    rx.recv_timeout(Duration::from_millis(cap)).unwrap()
}

#[test]
fn sums_bf16_vs_f16() {
    let msg = reject_bf16("all-reduce").to_string();
    assert!(msg.contains("sums=grid") && msg.contains("BF16") && msg.contains("--sums arx"));
    for op in ["reduce-scatter", "gather-rows"] {
        assert!(check_bf16_slice(op, true).is_err() && !check_bf16_slice(op, false).unwrap());
    }
    assert!(!CAPTURABLE && check_capture(true).is_err() && check_capture(false).is_ok());
    assert!(!gather_fits(ROOM as usize + 1, 1, 1) && !gather_fits(8, 4, 1));
    assert!(!gather_fits(4, ROOM as usize + 1, 1) && gather_fits(4, 8, 2));
    assert!(STOP_TIMEOUT > Duration::ZERO && STOP_TIMEOUT <= Duration::from_secs(30));
    let opt = Options::plain(Backend::Cuda);
    let t = flatten("sum.cu", KERNEL, &|_| None, &opt).unwrap().text;
    assert!(t.contains("want_prev") && t.contains("store_release_gpu64(&j->seq, ack_val)"));
    assert!(t.contains("n == 0u && ack != nullptr"));
    assert!(!t.contains("load_acquire_gpu64(&j->seq) + 1"));
    assert!(t.contains("n > total") && t.contains("width_sum != cols"));
    assert!(t.contains("rem > cur.len") && t.contains("rem <= r_cnt"));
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
        assert!(!s.got(5));
    };
    fn wait_ge(a: &AtomicU64, v: u64) {
        while a.load(Acquire) < v {
            sleep(Duration::from_millis(1));
        }
    }
    // Two lanes serialized by ack_val preserve distinct results before stop.
    let reg = Arc::new([const { AtomicU64::new(0) }; 3]);
    let out = Arc::new(Mutex::new(Vec::new()));
    let (rr, ro) = (reg.clone(), out.clone());
    let res_t = spawn(move || {
        for want in 1..=3u64 {
            wait_ge(&rr[0], want);
            let val = rr[2].load(Acquire);
            if val != 0 {
                ro.lock().unwrap().push(val);
            }
            rr[1].store(want, Release);
        }
    });
    let mut log = LaneLog::default();
    let launch = |lane: u8, ack: u64, val: u64, delay: u64, log: &mut LaneLog| {
        log.record(lane);
        let r = reg.clone();
        spawn(move || {
            sleep(ms(delay));
            wait_ge(&r[1], ack - 1);
            r[2].store(val, Release);
            r[0].store(ack, Release);
            wait_ge(&r[1], ack);
        })
    };
    let h1 = launch(1, 1, 0xAA, 15, &mut log);
    let h2 = launch(2, 2, 0xBB, 0, &mut log);
    let (stop_lane, fl, sl) = log.take_stop(0);
    assert_eq!((stop_lane, &fl[..], &sl[..]), (2, &[1, 2][..], &[1, 2][..]));
    let h3 = launch(stop_lane, 3, 0, 0, &mut LaneLog::default());
    let _ = [h1, h2, h3, res_t].map(|h| h.join().unwrap());
    assert_eq!(*out.lock().unwrap(), [0xAA, 0xBB]);
    let to =
        |r: StopResult| r.quarantined && r.result.unwrap_err().to_string().contains("timed out");
    // Healthy stop returns reusable resources and records fenced lanes.
    let (ok, s) = mock();
    s.set(&[0, 2, 7, 8]);
    let (r, kept) = run_stop(ok, &fl, &sl, 200, 250);
    assert!(r.result.is_ok() && !r.quarantined && kept && s.wait(5, 200));
    assert_eq!(*s.1.lock().unwrap(), [1, 2]);
    // Two independently gated lanes retain resources until both finish.
    let (mut dl, (two, s)) = (LaneLog::default(), mock());
    [1, 2].into_iter().for_each(|l| dl.record(l));
    spawn_reap(two, 1, dl.take_fault());
    s.set(&[2, 8]);
    live(&s, 20);
    s.set(&[7]);
    assert!(s.wait(5, 200) && *s.1.lock().unwrap() == [1, 2]);
    // Held submission times out within deadline and defers retirement.
    let ((mut sub, s), (stx, srx)) = (mock(), mpsc::channel());
    sub.sub_gate = Some(srx);
    assert!(to(run_stop(sub, &[1], &[1, 2], 40, 70).0) && s.got(1));
    live(&s, 20);
    let _ = stx.send(());
    s.set(&[2, 8]);
    live(&s, 20);
    s.set(&[7]);
    assert!(s.wait(5, 200));
    // Publisher paused at publication point still returns by deadline.
    let ((mut pj, s), (ptx, prx)) = (mock(), mpsc::channel());
    pj.post_gate = Some(prx);
    s.set(&[0, 2, 6]);
    assert!(to(run_stop(pj, &[0], &[0], 40, 70).0) && s.got(4) && s.got(9));
    live(&s, 20);
    let _ = ptx.send(());
    assert!(s.wait(5, 200));
    // Stalled cleanup after join error stays off caller thread.
    let ((mut cln, s), (dtx, drx)) = (mock(), mpsc::channel());
    (cln.join_err, cln.drop_gate) = (true, Some(drx));
    s.set(&[0, 2, 6]);
    let r = run_stop(cln, &[0], &[0], 100, 120).0;
    assert!(r.result.unwrap_err().to_string().contains("join fault") && r.quarantined);
    live(&s, 20);
    let _ = dtx.send(());
    assert!(s.wait(5, 200));
    // Failed fence keeps resources quarantined indefinitely.
    let (mut unc, s) = mock();
    unc.fence_fail = true;
    s.set(&[2, 3]);
    let r = run_stop(unc, &[1], &[1], 40, 70).0;
    assert!(r.result.is_err() && r.quarantined);
    live(&s, 20);
}
