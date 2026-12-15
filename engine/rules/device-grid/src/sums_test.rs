use crate::sums::{
    AbortHandle, KERNEL, ROOM, STOP_TIMEOUT, StopCfg, StopResult, StopTarget, SubmitOutcome,
    bounded_stop, check_bf16_slice, reject_bf16, spawn_reap,
};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Arc, mpsc};
use std::thread::{sleep, spawn};
use std::time::Duration;
use tessera_device::{Backend, Options, flatten, resident::Error};

/// `[0=ack, 1=abort, 2=done, 3=fault, 4=joined, 5=retired, 6..10=lanes]`.
#[derive(Default)]
struct State([AtomicU64; 10]);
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

struct MockAbort(Arc<State>);
impl AbortHandle for MockAbort {
    fn trigger(&self) {
        self.0.set(&[1]);
    }
}

struct MockTarget {
    s: Arc<State>,
    fence_ok: bool,
    join_err: bool,
    sub_gate: Option<mpsc::Receiver<()>>,
    join_gate: Option<mpsc::Receiver<()>>,
    drop_gate: Option<mpsc::Receiver<()>>,
}

impl Drop for MockTarget {
    fn drop(&mut self) {
        let _ = self.drop_gate.take().map(|g| g.recv());
        self.s.set(&[5]);
    }
}

fn mock() -> (MockTarget, Arc<State>) {
    let s = Arc::new(State::default());
    let m = MockTarget {
        s: s.clone(),
        fence_ok: true,
        join_err: false,
        sub_gate: None,
        join_gate: None,
        drop_gate: None,
    };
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
    fn submit_stop(&mut self, _: u64, _: u8, _: &[u8], _: Duration) -> SubmitOutcome {
        let _ = self.sub_gate.take().map(|g| g.recv());
        match self.fence_ok {
            true => SubmitOutcome::Ok,
            false => SubmitOutcome::FenceErr(Error::Plan("fence failed".into())),
        }
    }
    fn fence_lanes(&mut self, _: &[u8]) -> bool {
        self.fence_ok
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
        let _ = self.join_gate.take().map(|g| g.recv());
        match self.join_err {
            true => Err(Error::Plan("join fault".into())),
            false => Ok(()),
        }
    }
}

fn run_stop(m: MockTarget, fl: &[u8], sl: &[u8], lim: Duration) -> (StopResult, bool) {
    let cfg = StopCfg {
        target: 1,
        start_gen: 1,
        stop_lane: sl[0],
        fault_lanes: fl.to_vec(),
        stop_lanes: sl.to_vec(),
        limit: lim,
    };
    let (tx, rx) = mpsc::channel();
    spawn(move || {
        let (back, res) = bounded_stop(m, cfg);
        let _ = tx.send((res, back.is_some()));
    });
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
        assert!(!s.got(5));
    };
    // Healthy stop returns reusable resources.
    let (ok, s) = mock();
    s.set(&[0, 2, 6]);
    let (r, kept) = run_stop(ok, &[0], &[0], ms(200));
    assert!(r.result.is_ok() && !r.quarantined && kept && !s.got(1) && s.wait(5, 200));
    // Two independently gated lanes retain resources until both finish.
    let (two, s) = mock();
    spawn_reap(two, 1, vec![1, 2]);
    s.set(&[2, 8]);
    live(&s, 25);
    s.set(&[7]);
    assert!(s.wait(5, 200));
    // Held submission times out, signals abort, and defers retirement.
    let (mut sub, s) = mock();
    let (stx, srx) = mpsc::channel();
    sub.sub_gate = Some(srx);
    let (r, _) = run_stop(sub, &[1], &[1, 2], ms(40));
    assert!(r.result.unwrap_err().to_string().contains("timed out") && r.quarantined && s.got(1));
    live(&s, 20);
    let _ = stx.send(());
    s.set(&[2, 8]);
    live(&s, 20);
    s.set(&[7]);
    assert!(s.wait(5, 200));
    // Stalled cleanup after join error stays off caller thread.
    let (mut cln, s) = mock();
    let (dtx, drx) = mpsc::channel();
    cln.join_err = true;
    cln.drop_gate = Some(drx);
    s.set(&[0, 2, 6]);
    let (r, _) = run_stop(cln, &[0], &[0], ms(100));
    assert!(r.result.unwrap_err().to_string().contains("join fault") && r.quarantined);
    live(&s, 20);
    let _ = dtx.send(());
    assert!(s.wait(5, 200));
    // Exit marker published while stream join hangs past deadline.
    let (mut hj, s) = mock();
    let (jtx, jrx) = mpsc::channel();
    hj.join_gate = Some(jrx);
    s.set(&[0, 2, 6]);
    let (r, _) = run_stop(hj, &[0], &[0], ms(40));
    assert!(r.result.unwrap_err().to_string().contains("timed out") && r.quarantined && s.got(1));
    live(&s, 20);
    let _ = jtx.send(());
    assert!(s.wait(5, 200));
    // Failed fence keeps resources quarantined indefinitely.
    let (mut unc, s) = mock();
    unc.fence_ok = false;
    s.set(&[2, 3]);
    let (r, _) = run_stop(unc, &[1], &[1], ms(40));
    assert!(r.result.is_err() && r.quarantined);
    live(&s, 20);
}
