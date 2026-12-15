//! A plan's sums through a persistent grid and its proxy.

use std::sync::atomic::{AtomicU64, Ordering};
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
const ROOM: u32 = 256 << 10;
const THREADS: u32 = 512;
/// The grid stays up, so it keeps few blocks.
const SHARE: u32 = 64;
/// Bytes of the job the hand kernel passes.
const JOB: usize = 72;
/// Where the job keeps its host-toggled timing flag.
const TIMED: usize = 36;
/// Where the job keeps its summed wait and move ticks.
const TICKS: usize = 56;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(120);
/// Pinned host control page size: `[ack, abort, grid_done]`.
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

/// A grid that stays up, and its hand kernel.
struct Grid<D: Device, L> {
    resident: Option<Resident<D, L>>,
    ctx: D,
    hand: <D as Device>::Kernel,
    job: DeviceBuffer<D>,
    /// Pinned host words `(host_ptr, dev_ptr)` for `[ack, abort, grid_done]`.
    ctl: (u64, u64),
    /// Generation stamped into `tessera_sums` on each start.
    start_gen: u64,
    /// Monotonic stop acknowledgment target.
    stop_gen: u64,
    /// The grid stays running across unprofiled submits until drop.
    running: bool,
    /// True once a stop timed out with a wedged grid.
    wedged: bool,
    /// Whether sums record wait and transfer ticks.
    timed: bool,
    /// Wait and move ticks at the last `spent`.
    last: [u64; 2],
}

/// Host-side outcome of a bounded stop sequence.
pub(crate) struct StopResult {
    pub(crate) result: Result<(), Error>,
    pub(crate) wedged: bool,
}

/// Abstracts the grid stop handshake for host-bounded testing.
pub(crate) trait StopOps {
    fn poll_fault(&mut self) -> Result<bool, Error>;
    fn queue_stop(&mut self, target: u64, limit: Duration) -> Result<(), Error>;
    fn read_ack(&self) -> u64;
    fn read_grid_done(&self) -> u64;
    fn signal_abort(&self);
    fn join(&mut self) -> Result<(), Error>;
    fn status(&mut self) -> Result<(), Error>;
}

fn wait_grid_exit(ops: &impl StopOps, start_gen: u64, grace: Duration) -> bool {
    let end = Instant::now() + grace;
    while ops.read_grid_done() < start_gen {
        if Instant::now() >= end {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

fn abort_and_finish(
    ops: &mut impl StopOps,
    start_gen: u64,
    grace: Duration,
    err: Option<Error>,
) -> StopResult {
    ops.signal_abort();
    let exited = wait_grid_exit(ops, start_gen, grace);
    if exited {
        let joined = ops.join();
        let result = match err {
            Some(e) => Err(e),
            None => joined.and_then(|()| ops.status()),
        };
        StopResult {
            result,
            wedged: false,
        }
    } else {
        let result =
            Err(err
                .unwrap_or_else(|| Error::Plan("sums=grid did not exit after host abort".into())));
        StopResult {
            result,
            wedged: true,
        }
    }
}

/// Stops a running persistent grid within a host wall-clock bound.
pub(crate) fn bounded_stop(
    ops: &mut impl StopOps,
    target: u64,
    start_gen: u64,
    limit: Duration,
) -> StopResult {
    let grace = (limit / 2).clamp(Duration::from_millis(10), Duration::from_millis(250));
    match ops.poll_fault() {
        Ok(true) => {}
        Ok(false) => return abort_and_finish(ops, start_gen, grace, None),
        Err(err) => return abort_and_finish(ops, start_gen, grace, Some(err)),
    }
    if let Err(err) = ops.queue_stop(target, limit) {
        return abort_and_finish(ops, start_gen, grace, Some(err));
    }
    let deadline = Instant::now() + limit;
    let mut spins = 0u32;
    loop {
        if ops.read_ack() >= target && ops.read_grid_done() >= start_gen {
            return match ops.poll_fault() {
                Ok(true) => StopResult {
                    result: ops.join(),
                    wedged: false,
                },
                Ok(false) => {
                    let _ = ops.join();
                    StopResult {
                        result: ops.status(),
                        wedged: false,
                    }
                }
                Err(err) => {
                    let _ = ops.join();
                    StopResult {
                        result: Err(err),
                        wedged: false,
                    }
                }
            };
        }
        match ops.poll_fault() {
            Ok(true) => {}
            Ok(false) => return abort_and_finish(ops, start_gen, grace, None),
            Err(err) => return abort_and_finish(ops, start_gen, grace, Some(err)),
        }
        if Instant::now() >= deadline {
            let err = Error::Plan(format!("sums=grid stop timed out after {limit:?}"));
            return abort_and_finish(ops, start_gen, grace, Some(err));
        }
        spins = spins.saturating_add(1);
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

struct GridStop<'a, D: Device, L> {
    grid: &'a mut Grid<D, L>,
}

impl<D, L> StopOps for GridStop<'_, D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    fn poll_fault(&mut self) -> Result<bool, Error> {
        self.grid.resident_mut()?.poll()
    }

    fn queue_stop(&mut self, target: u64, limit: Duration) -> Result<(), Error> {
        let ack = self.grid.ctl.1;
        self.grid.hand(0, 0, 0, (0, 0), false, limit, ack, target)
    }

    fn read_ack(&self) -> u64 {
        self.grid.ctl_word(0).load(Ordering::Acquire)
    }

    fn read_grid_done(&self) -> u64 {
        self.grid.ctl_word(2).load(Ordering::Acquire)
    }

    fn signal_abort(&self) {
        self.grid.ctl_word(1).store(1, Ordering::Release);
    }

    fn join(&mut self) -> Result<(), Error> {
        self.grid.resident_mut()?.join()
    }

    fn status(&mut self) -> Result<(), Error> {
        self.grid.resident_mut()?.status()
    }
}

impl<D: Device, L> Grid<D, L> {
    fn ctl_word(&self, index: usize) -> &AtomicU64 {
        let ptr = self.ctl.0 as *const AtomicU64;
        unsafe { &*ptr.add(index) }
    }

    fn resident_mut(&mut self) -> Result<&mut Resident<D, L>, Error> {
        if self.wedged {
            return Err(Error::Plan("sums=grid wedged after stop timeout".into()));
        }
        self.resident
            .as_mut()
            .ok_or_else(|| Error::Plan("sums=grid resident unavailable".into()))
    }
}

impl<D, L> Grid<D, L>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    /// Queues the hand kernel. Zero floats stop the grid.
    #[allow(clippy::too_many_arguments)]
    fn hand(
        &mut self,
        from: u64,
        to: u64,
        n: u32,
        (rows, total): (u32, u32),
        wide: bool,
        limit: Duration,
        ack_dev: u64,
        ack_val: u64,
    ) -> Result<(), Error> {
        let table = self.resident_mut()?.table();
        let timeout = (limit.as_secs_f64() * self.ctx.ticks()) as u64;
        let mut args = KernelArgs::new();
        args.device_ptr(table)
            .device_ptr(self.job.device_ptr())
            .u64(from)
            .u64(to)
            .u32(n)
            .u32(rows)
            .u32(total)
            .u32(wide as u32)
            .u64(timeout)
            .u64(ack_dev)
            .u64(ack_val);
        self.ctx.programmatic(false);
        let one = (1, 1, 1);
        Ok(self.ctx.launch(&self.hand, one, one, 0, &mut args)?)
    }

    /// Starts the grid unless it runs.
    fn start(&mut self) -> Result<(), Error> {
        if self.wedged {
            return Err(Error::Plan("sums=grid wedged after stop timeout".into()));
        }
        if self.running {
            return match self.resident_mut()?.poll()? {
                true => Ok(()),
                false => self.stop(),
            };
        }
        self.start_gen += 1;
        let epoch = self.start_gen;
        self.ctl_word(1).store(0, Ordering::Release);
        let job_at = self.job.device_ptr();
        let ctl_at = self.ctl.1;
        let values = [
            ROOM,
            job_at as u32,
            (job_at >> 32) as u32,
            ctl_at as u32,
            (ctl_at >> 32) as u32,
            epoch as u32,
            (epoch >> 32) as u32,
        ];
        self.resident_mut()?.start(&values)?;
        self.running = true;
        Ok(())
    }

    /// Stops a running grid within a host wall-clock bound.
    fn stop(&mut self) -> Result<(), Error> {
        if self.wedged {
            return Err(Error::Plan("sums=grid wedged after stop timeout".into()));
        }
        if !std::mem::take(&mut self.running) {
            return self.resident_mut()?.status();
        }
        self.stop_gen += 1;
        let (target, start_gen) = (self.stop_gen, self.start_gen);
        let res = bounded_stop(
            &mut GridStop { grid: self },
            target,
            start_gen,
            STOP_TIMEOUT,
        );
        if res.wedged {
            self.wedged = true;
        }
        res.result
    }
}

impl<D: Device, L> Drop for Grid<D, L> {
    fn drop(&mut self) {
        if std::mem::take(&mut self.running) && !self.wedged {
            self.ctl_word(1).store(1, Ordering::Release);
            let end = Instant::now() + Duration::from_millis(250);
            while self.ctl_word(2).load(Ordering::Acquire) < self.start_gen {
                if Instant::now() >= end {
                    self.wedged = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        if self.wedged {
            std::mem::forget(self.resident.take());
        } else {
            drop(self.resident.take());
            self.ctx.unpin(self.ctl.0);
        }
    }
}

/// Rejects unsupported BF16 collectives on `sums=grid` before graph-split hangs.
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
            n if self.ctx.capturing() => self.hand(from, to, n, (0, 0), wide, TIMEOUT, 0, 0),
            n => (self.start()).and_then(|_| self.hand(from, to, n, (0, 0), wide, TIMEOUT, 0, 0)),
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
            true => self.hand(from, to, n, (rows, total), false, TIMEOUT, 0, 0),
            false => self
                .start()
                .and_then(|_| self.hand(from, to, n, (rows, total), false, TIMEOUT, 0, 0)),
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
        if self.running {
            self.stop()
                .map_err(|e| tessera_run::Error::Sums(Box::new(e)))?;
        }
        Ok(())
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        if self.wedged {
            let err = Error::Plan("sums=grid wedged after stop timeout".into());
            return Err(tessera_run::Error::Sums(Box::new(err)));
        }
        let status = match self.running {
            false => self.resident_mut().and_then(Resident::status),
            true => match self.resident_mut().and_then(Resident::poll) {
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
        if self.timed != on {
            self.timed = on;
            let at = self.job.device_ptr() + TIMED as u64;
            let _ = self.ctx.upload(at, &u32::from(on).to_ne_bytes());
        }
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed {
            return Ok(None);
        }
        let at = self.job.device_ptr() + TICKS as u64;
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
    let ctl = ctx.pin(HOST_CTL_BYTES)?;
    unsafe {
        std::ptr::write_bytes(ctl.0 as *mut u8, 0, HOST_CTL_BYTES);
    }
    let resident = match Resident::open(ctx, &text, ENTRY, link, &plan) {
        Ok(r) => r,
        Err(err) => {
            ctx.unpin(ctl.0);
            return Err(err);
        }
    };
    Ok(Box::new(Grid {
        resident: Some(resident),
        ctx: ctx.clone(),
        hand,
        job,
        ctl,
        start_gen: 0,
        stop_gen: 0,
        running: false,
        wedged: false,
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
