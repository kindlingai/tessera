//! A plan's sums through a persistent grid and its proxy.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use tessera_device::proxy::Op;
use tessera_device::resident::{Error, LanePlan, Plan, PoolPlan, Resident, persistent};
use tessera_device::{Options, flatten};
use tessera_engine_comm::Link;
use tessera_gpukit::backend::{Backend as Gpu, OnGpu};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::DType;

pub use tessera_run::Sum;

pub(crate) const KERNEL: &str = include_str!("sum.cu");
const ENTRY: &str = "tessera_sums";
const HAND: &str = "tessera_hand";
/// Floats per round. A longer sum takes several.
pub(crate) const ROOM: u32 = 256 << 10;
const THREADS: u32 = 512;
/// The grid stays up, so it keeps few blocks.
const SHARE: u32 = 64;
/// Bytes of the job the hand kernel passes.
const JOB: usize = 80;
/// Where the job keeps its host-toggled timing flag.
const TIMED: usize = 36;
/// Where the job keeps its summed wait and move ticks.
const TICKS: usize = 56;
/// Constant `1u64` in job for main-stream fences.
const FENCE_ONE: usize = 72;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Pinned host control page size: `[hand_ack, host_abort, grid_done, main_done]`.
const HOST_CTL_BYTES: usize = 64;
/// Bounded wait for a persistent grid to stop before aborting.
pub(crate) const STOP_TIMEOUT: Duration = Duration::from_secs(10);

/// The most bytes in one relayed put.
pub const RELAY: usize = ROOM as usize * 4;

tessera_registry::knob_table! {
    kernel "grid_sum";
    threads = THREADS as usize, knob 32..=1024;
    share = SHARE as usize, knob 1..=256;
    min_blocks, knob 1..=16, unset;
}

/// One two-way pool of every rank, slots of `RELAY` bytes.
pub(crate) fn pool(ranks: u32) -> PoolPlan {
    PoolPlan {
        depth: 4,
        one_way: false,
        group: (0..ranks).collect(),
        send_bytes: RELAY as u32,
        recv_bytes: RELAY as u32,
    }
}

pub(crate) fn plan(ranks: u32) -> Plan {
    plan_with(ranks, THREADS, SHARE)
}

fn plan_with(ranks: u32, threads: u32, share: u32) -> Plan {
    let lane = |op, elem| LanePlan {
        op,
        elem,
        pool: 0,
        block: 0,
    };
    Plan {
        pools: vec![pool(ranks)],
        lanes: vec![
            lane(Op::Sum, tessera_device::layout::BF16),
            lane(Op::Gather, tessera_device::layout::F32),
            lane(Op::Sum, tessera_device::layout::F32),
        ],
        items: Vec::new(),
        forms: Vec::new(),
        kept: Vec::new(),
        pages: Vec::new(),
        arenas: Vec::new(),
        threads,
        shared: 0,
        share,
    }
}

/// The regions a link must hold for `ranks`.
pub fn regions(ranks: u32) -> Vec<usize> {
    plan(ranks).regions().to_vec()
}

/// Pinned host control words `[hand_ack, host_abort, grid_done, main_done]`.
struct PinnedCtl<D: Device> {
    ctx: D,
    host: u64,
    dev: u64,
}

impl<D: Device> PinnedCtl<D> {
    fn word(&self, index: usize) -> &AtomicU64 {
        let ptr = self.host as *const AtomicU64;
        // SAFETY: `index < 8` lies within the 64-byte 8-byte-aligned pinned page.
        unsafe { &*ptr.add(index) }
    }

    /// Mutable 8-byte view of word 3 for `queue_download` DMA registration.
    #[allow(clippy::mut_from_ref)]
    unsafe fn main_done_slot(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut((self.host as *mut u8).add(24), 8) }
    }
}

impl<D: Device> Drop for PinnedCtl<D> {
    fn drop(&mut self) {
        self.ctx.unpin(self.host);
    }
}

/// GPU and pinned resources used by both streams.
struct GridResources<D: Device, L> {
    resident: Resident<D, L>,
    job: DeviceBuffer<D>,
    hand: <D as Device>::Kernel,
    ctl: PinnedCtl<D>,
}

// SAFETY: `D`, `Kernel`, `DeviceBuffer`, `Apart`, and `L` are `Send`.
unsafe impl<D: Device, L: Send> Send for GridResources<D, L> {}

/// A grid that stays up, and its hand kernel.
struct Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    res: Option<GridResources<D, L>>,
    ctx: D,
    /// Generation stamped into `tessera_sums` on each start.
    start_gen: u64,
    /// Monotonic counter of main-stream `tessera_hand` launches.
    hand_seq: u64,
    /// The grid stays running across unprofiled submits until stop/drop.
    running: bool,
    /// True after failed stop. Reuse is forbidden.
    quarantined: bool,
    /// Whether sums record wait and transfer ticks.
    timed: bool,
    /// Wait and move ticks at the last `spent`.
    last: [u64; 2],
}

/// Outcome of joining the resident stream before deadline.
pub(crate) enum JoinOutcome {
    Done(Result<(), Error>),
    TimedOut,
}

/// Host-side outcome of a bounded stop sequence.
pub(crate) struct StopResult {
    pub(crate) result: Result<(), Error>,
    pub(crate) quarantined: bool,
}

/// Abstracts the two-stream grid stop handshake and resource quarantine.
pub(crate) trait StopOps {
    fn poll_fault(&mut self) -> Result<bool, Error>;
    fn queue_stop(&mut self, target: u64, limit: Duration) -> Result<(), Error>;
    fn arm_main_fence(&mut self) -> bool;
    fn streams_done(&self, target: u64, start_gen: u64) -> bool;
    fn signal_abort(&self);
    fn join_until(&mut self, rem: Duration) -> JoinOutcome;
    fn quarantine(&mut self, need_grid: u64, need_main: bool, main_uncertain: bool);
}

fn quarantine_err(
    ops: &mut impl StopOps,
    start_gen: u64,
    need_main: bool,
    main_uncertain: bool,
    err: Error,
) -> StopResult {
    ops.signal_abort();
    ops.quarantine(start_gen, need_main, main_uncertain);
    StopResult {
        result: Err(err),
        quarantined: true,
    }
}

/// Stops a running grid within a host deadline.
pub(crate) fn bounded_stop(
    ops: &mut impl StopOps,
    target: u64,
    start_gen: u64,
    prior_main_work: bool,
    limit: Duration,
) -> StopResult {
    let deadline = Instant::now() + limit;
    match ops.poll_fault() {
        Ok(true) => {}
        Ok(false) => {
            let (nm, unc) = match prior_main_work {
                true => (true, !ops.arm_main_fence()),
                false => (false, false),
            };
            let err = Error::Plan("sums=grid device fault before stop".into());
            return quarantine_err(ops, start_gen, nm, unc, err);
        }
        Err(err) => {
            let (nm, unc) = match prior_main_work {
                true => (true, !ops.arm_main_fence()),
                false => (false, false),
            };
            return quarantine_err(ops, start_gen, nm, unc, err);
        }
    }
    if let Err(err) = ops.queue_stop(target, limit) {
        let unc = !ops.arm_main_fence();
        return quarantine_err(ops, start_gen, true, unc, err);
    }
    let mut spins = 0u32;
    loop {
        match ops.poll_fault() {
            Ok(true) => {}
            Ok(false) => {
                let err = Error::Plan("sums=grid device fault during stop".into());
                return quarantine_err(ops, start_gen, true, false, err);
            }
            Err(err) => return quarantine_err(ops, start_gen, true, false, err),
        }
        if ops.streams_done(target, start_gen) {
            match ops.poll_fault() {
                Ok(true) => {}
                Ok(false) => {
                    let err = Error::Plan("sums=grid device fault during stop".into());
                    return quarantine_err(ops, start_gen, true, false, err);
                }
                Err(err) => return quarantine_err(ops, start_gen, true, false, err),
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            return match ops.join_until(rem) {
                JoinOutcome::Done(Ok(())) => StopResult {
                    result: Ok(()),
                    quarantined: false,
                },
                JoinOutcome::Done(Err(err)) => StopResult {
                    result: Err(err),
                    quarantined: true,
                },
                JoinOutcome::TimedOut => {
                    ops.signal_abort();
                    StopResult {
                        result: Err(Error::Plan(format!(
                            "sums=grid stream join timed out after {limit:?}"
                        ))),
                        quarantined: true,
                    }
                }
            };
        }
        if Instant::now() >= deadline {
            let err = Error::Plan(format!("sums=grid stop timed out after {limit:?}"));
            return quarantine_err(ops, start_gen, true, false, err);
        }
        spins = spins.saturating_add(1);
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Quarantines stream resources until both streams complete.
fn quarantine_resources<D, L>(
    res: GridResources<D, L>,
    need_grid: u64,
    need_main: bool,
    main_uncertain: bool,
    lane: u8,
) where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    if main_uncertain {
        std::mem::forget(res);
        return;
    }
    let (tx, rx) = mpsc::channel::<GridResources<D, L>>();
    let spawned = std::thread::Builder::new()
        .name("grid-reap".into())
        .spawn(move || {
            let Ok(mut res) = rx.recv() else {
                return;
            };
            let mut delay = Duration::from_millis(2);
            loop {
                let grid_done = res.ctl.word(2).load(Ordering::Acquire) >= need_grid;
                let main_done = !need_main || res.ctl.word(3).load(Ordering::Acquire) != 0;
                if grid_done && main_done {
                    break;
                }
                std::thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_millis(50));
            }
            res.ctl.ctx.set_lane(lane);
            let _ = res.resident.join();
            drop(res);
        });
    if spawned.is_err() {
        std::mem::forget(res);
        return;
    }
    if let Err(err) = tx.send(res) {
        std::mem::forget(err.0);
    }
}

/// Queues async D2H copy of `1` into `ctl[3]`.
fn queue_main_fence<D: Device, L>(ctx: &D, res: &GridResources<D, L>) -> bool {
    if ctx.capturing() {
        return false;
    }
    res.ctl.word(3).store(0, Ordering::Release);
    let src = res.job.device_ptr() + FENCE_ONE as u64;
    // SAFETY: `ctl[3]` is idle until `queue_download` registers the DMA destination.
    let dst = unsafe { res.ctl.main_done_slot() };
    ctx.queue_download(src, dst).is_ok()
}

struct GridStop<'a, D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    grid: &'a mut Grid<D, L>,
}

impl<D, L> StopOps for GridStop<'_, D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    fn poll_fault(&mut self) -> Result<bool, Error> {
        self.grid.res_mut()?.resident.poll()
    }

    fn queue_stop(&mut self, target: u64, limit: Duration) -> Result<(), Error> {
        self.grid.hand_with(0, 0, 0, (0, 0), false, limit, target)?;
        let ok = self
            .grid
            .res
            .as_ref()
            .is_some_and(|r| queue_main_fence(&self.grid.ctx, r));
        match ok {
            true => Ok(()),
            false => Err(Error::Plan("sums=grid failed to queue main fence".into())),
        }
    }

    fn arm_main_fence(&mut self) -> bool {
        self.grid
            .res
            .as_ref()
            .is_some_and(|r| queue_main_fence(&self.grid.ctx, r))
    }

    fn streams_done(&self, target: u64, start_gen: u64) -> bool {
        self.grid.res.as_ref().is_some_and(|r| {
            r.ctl.word(0).load(Ordering::Acquire) >= target
                && r.ctl.word(3).load(Ordering::Acquire) != 0
                && r.ctl.word(2).load(Ordering::Acquire) >= start_gen
        })
    }

    fn signal_abort(&self) {
        if let Some(res) = &self.grid.res {
            res.ctl.word(1).store(1, Ordering::Release);
        }
    }

    fn join_until(&mut self, rem: Duration) -> JoinOutcome {
        let Some(res) = self.grid.res.take() else {
            return JoinOutcome::TimedOut;
        };
        let lane = self.grid.ctx.active_lane();
        let (in_tx, in_rx) = mpsc::channel::<GridResources<D, L>>();
        let (out_tx, out_rx) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("grid-join".into())
            .spawn(move || {
                let Ok(mut res) = in_rx.recv() else {
                    return;
                };
                res.ctl.ctx.set_lane(lane);
                let status = res.resident.join();
                let _ = out_tx.send((res, status));
            });
        if spawned.is_err() {
            std::mem::forget(res);
            return JoinOutcome::TimedOut;
        }
        if let Err(err) = in_tx.send(res) {
            std::mem::forget(err.0);
            return JoinOutcome::TimedOut;
        }
        match out_rx.recv_timeout(rem) {
            Ok((res, Ok(()))) => {
                self.grid.res = Some(res);
                JoinOutcome::Done(Ok(()))
            }
            Ok((res, Err(err))) => {
                // Both streams finished. Retire resources and disallow reuse.
                drop(res);
                JoinOutcome::Done(Err(err))
            }
            Err(_) => JoinOutcome::TimedOut,
        }
    }

    fn quarantine(&mut self, need_grid: u64, need_main: bool, main_uncertain: bool) {
        if let Some(res) = self.grid.res.take() {
            let lane = self.grid.ctx.active_lane();
            quarantine_resources(res, need_grid, need_main, main_uncertain, lane);
        }
    }
}

impl<D, L> Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    fn res_mut(&mut self) -> Result<&mut GridResources<D, L>, Error> {
        if self.quarantined {
            return Err(Error::Plan(
                "sums=grid quarantined after failed or timed-out stop".into(),
            ));
        }
        self.res
            .as_mut()
            .ok_or_else(|| Error::Plan("sums=grid resources unavailable".into()))
    }

    /// Queues the hand kernel with an explicit acknowledgment sequence.
    #[allow(clippy::too_many_arguments)]
    fn hand_with(
        &mut self,
        from: u64,
        to: u64,
        n: u32,
        (rows, total): (u32, u32),
        wide: bool,
        limit: Duration,
        ack_val: u64,
    ) -> Result<(), Error> {
        let timeout = (limit.as_secs_f64() * self.ctx.ticks()) as u64;
        let res = self.res_mut()?;
        let table = res.resident.table();
        let job_ptr = res.job.device_ptr();
        let ctl_dev = res.ctl.dev;
        let mut args = KernelArgs::new();
        args.device_ptr(table)
            .device_ptr(job_ptr)
            .u64(from)
            .u64(to)
            .u32(n)
            .u32(rows)
            .u32(total)
            .u32(wide as u32)
            .u64(timeout)
            .u64(ctl_dev)
            .u64(ack_val);
        res.ctl.ctx.programmatic(false);
        let one = (1, 1, 1);
        Ok(res.ctl.ctx.launch(&res.hand, one, one, 0, &mut args)?)
    }

    /// Queues a work hand kernel on the main stream.
    fn hand(
        &mut self,
        from: u64,
        to: u64,
        n: u32,
        (rows, total): (u32, u32),
        wide: bool,
        limit: Duration,
    ) -> Result<(), Error> {
        self.hand_seq += 1;
        let seq = self.hand_seq;
        self.hand_with(from, to, n, (rows, total), wide, limit, seq)
    }

    /// Starts the grid unless it runs.
    fn start(&mut self) -> Result<(), Error> {
        if self.quarantined {
            return Err(Error::Plan(
                "sums=grid quarantined after failed or timed-out stop".into(),
            ));
        }
        if self.running {
            return match self.res_mut()?.resident.poll()? {
                true => Ok(()),
                false => self.stop(),
            };
        }
        self.start_gen += 1;
        let epoch = self.start_gen;
        let res = self.res_mut()?;
        res.ctl.word(1).store(0, Ordering::Release);
        let job_at = res.job.device_ptr();
        let ctl_at = res.ctl.dev;
        let values = [
            ROOM,
            job_at as u32,
            (job_at >> 32) as u32,
            ctl_at as u32,
            (ctl_at >> 32) as u32,
            epoch as u32,
            (epoch >> 32) as u32,
        ];
        res.resident.start(&values)?;
        self.running = true;
        Ok(())
    }

    /// Stops a running grid within a host wall-clock bound.
    fn stop(&mut self) -> Result<(), Error> {
        if self.quarantined {
            return Err(Error::Plan(
                "sums=grid quarantined after failed or timed-out stop".into(),
            ));
        }
        if !std::mem::take(&mut self.running) {
            return self.res_mut()?.resident.status();
        }
        let prior_main = self.hand_seq > 0;
        self.hand_seq += 1;
        let (target, start_gen) = (self.hand_seq, self.start_gen);
        let res = bounded_stop(
            &mut GridStop { grid: self },
            target,
            start_gen,
            prior_main,
            STOP_TIMEOUT,
        );
        if res.quarantined {
            self.quarantined = true;
        }
        res.result
    }
}

impl<D, L> Drop for Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    fn drop(&mut self) {
        if std::mem::take(&mut self.running) && !self.quarantined {
            if let Some(res) = self.res.take() {
                res.ctl.word(1).store(1, Ordering::Release);
                let (need_main, uncertain) = match self.hand_seq > 0 {
                    true => (true, !queue_main_fence(&self.ctx, &res)),
                    false => (false, false),
                };
                let lane = self.ctx.active_lane();
                quarantine_resources(res, self.start_gen, need_main, uncertain, lane);
            }
            self.quarantined = true;
        }
    }
}

/// Rejects unsupported BF16 collectives on `sums=grid`.
pub(crate) fn reject_bf16(op: &str) -> tessera_run::Error {
    tessera_run::Error::Sums(Box::new(Error::Plan(format!(
        "sums=grid does not support BF16 {op}; use --sums arx (or f32 activations)"
    ))))
}

/// Evaluates `sums=grid` support for strictly-BF16 collective ops.
pub(crate) fn check_bf16_slice(op: &str, bf16: bool) -> Result<bool, tessera_run::Error> {
    if bf16 {
        Err(reject_bf16(op))
    } else {
        Ok(false)
    }
}

impl<D, L> Sum for Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    fn sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<(), tessera_run::Error> {
        let wide = match wire {
            DType::F32 => true,
            DType::Bf16 => false,
            other => return Err(tessera_run::Error::Wire(other)),
        };
        let n = u32::try_from(len).map_err(|_| tessera_run::Error::SumTooLong(len))?;
        let queued = match n {
            0 => self.start(),
            n if self.ctx.capturing() => self.hand(from, to, n, (0, 0), wide, TIMEOUT),
            n => (self.start()).and_then(|_| self.hand(from, to, n, (0, 0), wide, TIMEOUT)),
        };
        queued.map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum_bf16(
        &mut self,
        _from: u64,
        _to: u64,
        _len: usize,
        _wire: DType,
    ) -> Result<bool, tessera_run::Error> {
        Err(reject_bf16("all-reduce"))
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        let fits = rows > 0
            && part > 0
            && total > 0
            && part.is_multiple_of(rows)
            && total.is_multiple_of(rows)
            && total / rows <= ROOM as usize;
        if !fits {
            return Ok(false);
        }
        let (Ok(n), Ok(rows), Ok(total)) = (
            u32::try_from(part),
            u32::try_from(rows),
            u32::try_from(total),
        ) else {
            return Ok(false);
        };
        let queued = match self.ctx.capturing() {
            true => self.hand(from, to, n, (rows, total), false, TIMEOUT),
            false => self
                .start()
                .and_then(|_| self.hand(from, to, n, (rows, total), false, TIMEOUT)),
        };
        queued.map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        Ok(true)
    }

    fn gather_bf16(
        &mut self,
        _from: u64,
        _to: u64,
        _part: usize,
        _total: usize,
        _rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        // Shared with F16 in rank::grid_cross: keep host fallback.
        Ok(false)
    }

    fn gather_parts(&mut self, _op: tessera_run::GatherOp<'_>) -> Result<bool, tessera_run::Error> {
        // Shared with F16 in rank::grid_cross: keep host fallback.
        Ok(false)
    }

    fn reduce_scatter(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        check_bf16_slice("reduce-scatter", op.bf16)
    }

    fn gather_rows(&mut self, op: tessera_run::SliceOp) -> Result<bool, tessera_run::Error> {
        check_bf16_slice("gather-rows", op.bf16)
    }

    fn capturable(&self) -> bool {
        true
    }

    fn pause(&mut self) -> Result<(), tessera_run::Error> {
        if self.quarantined {
            let err = Error::Plan("sums=grid quarantined after failed or timed-out stop".into());
            return Err(tessera_run::Error::Sums(Box::new(err)));
        }
        if self.running {
            self.stop()
                .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        }
        Ok(())
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        if self.quarantined {
            let err = Error::Plan("sums=grid quarantined after failed or timed-out stop".into());
            return Err(tessera_run::Error::Sums(Box::new(err)));
        }
        let status = match self.running {
            false => self.res_mut().and_then(|r| r.resident.status()),
            true => match self.res_mut().and_then(|r| r.resident.poll()) {
                Ok(true) => Ok(()),
                Ok(false) => self.stop(),
                Err(e) => {
                    let _ = self.stop();
                    Err(e)
                }
            },
        };
        status.map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn timing(&mut self, on: bool) {
        if self.timed != on
            && let Some(res) = &self.res
        {
            self.timed = on;
            let at = res.job.device_ptr() + TIMED as u64;
            let _ = self.ctx.upload(at, &u32::from(on).to_ne_bytes());
        }
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed {
            return Ok(None);
        }
        let at = self
            .res_mut()
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?
            .job
            .device_ptr()
            + TICKS as u64;
        crate::read_ticks(&self.ctx, at, &mut self.last)
            .map(Some)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }
}

/// Sums over `link` in a grid on `ctx`.
pub fn on<D, L>(ctx: &D, link: L, knobs: &Knobs) -> Result<Box<dyn Sum>, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    let options = Options::plain(tessera_device::resident::backend::<D>()?);
    let scoped = crate::chip_knobs(knobs, &ctx.platform().arch);
    let tune = Tune::of(&scoped);
    let most = tune.threads() as u32;
    let limit = ctx.platform().limits.group_threads as u32;
    let threads = (limit.min(most) & !31).max(32);
    let share = tune.share() as u32;
    let min_blocks = tune.min_blocks();
    let mut text = flatten("sum.cu", KERNEL, &|_| None, &options)?.text;
    let mut defs = Vec::new();
    if threads != THREADS {
        defs.push(("SUM_THREADS", threads.to_string()));
    }
    if let Some(mb) = min_blocks {
        defs.push(("SUM_MIN_BLOCKS", mb.to_string()));
    }
    if !defs.is_empty() {
        let prefix = tessera_lower::define_prefix(defs.iter().map(|(k, v)| (*k, v.as_str())))
            .expect("valid cuda define");
        text = format!("{prefix}{text}");
    }
    let plan = plan_with(link.ranks(), threads, share);
    let hand = ctx.compile(&text, HAND)?;
    let job = DeviceBuffer::alloc(ctx, JOB)?;
    ctx.zero(job.device_ptr(), JOB)?;
    ctx.upload(job.device_ptr() + FENCE_ONE as u64, &1u64.to_ne_bytes())?;
    let (host, dev) = ctx.pin(HOST_CTL_BYTES)?;
    unsafe {
        std::ptr::write_bytes(host as *mut u8, 0, HOST_CTL_BYTES);
    }
    let ctl = PinnedCtl {
        ctx: ctx.clone(),
        host,
        dev,
    };
    let resident = Resident::open(ctx, &text, ENTRY, link, &plan)?;
    Ok(Box::new(Grid {
        res: Some(GridResources {
            resident,
            job,
            hand,
            ctl,
        }),
        ctx: ctx.clone(),
        start_gen: 0,
        hand_seq: 0,
        running: false,
        quarantined: false,
        timed: false,
        last: [0; 2],
    }))
}

struct Start<'a, L>(L, &'a Knobs);

impl<L: Link + 'static> OnGpu for Start<'_, L> {
    type Out = Result<Box<dyn Sum>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        on(cached_context::<D>()?, self.0, self.1)
    }
}

/// Sums over `link` on the GPU `gpu` names.
pub fn open<L: Link + 'static>(
    gpu: Option<Gpu>,
    link: L,
    knobs: &Knobs,
) -> Result<Box<dyn Sum>, Error> {
    persistent(gpu, Start(link, knobs))
}
