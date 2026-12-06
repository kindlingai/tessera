use crate::spec_loop::{PleRound, round_ple};
use crate::speculate::Drafter;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use tessera_engine::{PleRowFormat, Recipe, Settings};
use tessera_engine_hooks::{TapsBuf, TapsIn, context_bucket, spec_len::TapAccum};
use tessera_interp::Tensor;
use tessera_lower::{Plan, Platform, Slot, Weight};
use tessera_models::dflash::{self, TargetSpec};
use tessera_run::{Base, Error as RunError, Run};
use tessera_testkit::{Noise, weights};

const EXT_BASE: u64 = 0x1000_0000_0000;
const DEV_BASE: u64 = 0x2000_0000_0000;

struct DeviceSimRun {
    inner: Box<dyn Run>,
    ext: Rc<RefCell<Vec<u8>>>,
    addr_bump: Rc<Cell<u64>>,
    pad_copies: Rc<Cell<usize>>,
}

impl Run for DeviceSimRun {
    fn base(&self) -> &Base {
        self.inner.base()
    }
    fn base_mut(&mut self) -> &mut Base {
        self.inner.base_mut()
    }
    fn replan(&mut self, plan: &Plan) -> Result<(), RunError> {
        self.inner.replan(plan)
    }
    fn submit(&mut self, steps: std::ops::Range<usize>) -> Result<(), RunError> {
        self.inner.submit(steps)
    }
    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, RunError> {
        self.inner.repeat(step, times)
    }
    fn device(&self) -> String {
        self.inner.device()
    }
    fn platform(&self) -> Platform {
        self.inner.platform()
    }
    fn precision(&self) -> tessera_codegen::Precision {
        self.inner.precision()
    }
    fn address(&self, slot: Slot) -> Option<u64> {
        Some(DEV_BASE + self.addr_bump.get() + ((slot.buffer as u64) << 32) + slot.start() as u64)
    }
    fn copy_from(
        &mut self,
        dst: Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
    ) -> Result<(), RunError> {
        if bytes == 0 {
            return Ok(());
        }
        if (EXT_BASE..DEV_BASE).contains(&src_addr) {
            let off = (src_addr - EXT_BASE) as usize;
            let ext = self.ext.borrow();
            return self
                .inner
                .held_mut()
                .upload_at(dst, dst_byte_off, &ext[off..off + bytes]);
        }
        let base = self.address(dst).ok_or(RunError::Unaddressed(0))?;
        let rel = src_addr
            .checked_sub(base)
            .and_then(|d| usize::try_from(d).ok())
            .ok_or(RunError::Unaddressed(0))?;
        let mut tmp = vec![0u8; bytes];
        self.inner.held().download(dst, rel, &mut tmp)?;
        self.pad_copies.set(self.pad_copies.get() + 1);
        self.inner.held_mut().upload_at(dst, dst_byte_off, &tmp)
    }
}

fn push_ext_taps(ext: &RefCell<Vec<u8>>, taps: &[f32]) -> u64 {
    let mut buf = ext.borrow_mut();
    let off = buf.len();
    taps.iter()
        .for_each(|v| buf.extend_from_slice(&v.to_ne_bytes()));
    EXT_BASE + off as u64
}

fn assert_bits_eq(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "mismatch at float {i}");
    }
}

#[test]
fn round_ple_modes() {
    let sbf = round_ple(
        Tensor::f32(vec![1, 2], vec![f32::from_bits(0x7fff_ffff), 1.0]),
        PleRowFormat::F32,
        PleRound::Bf16Soft,
    );
    assert_eq!(sbf.floats().unwrap()[0].to_bits(), (-0.0f32).to_bits());
    let snan = Tensor::f32(vec![1, 2], vec![f32::from_bits(0x7f81_0000), -f32::NAN]);
    let h_bf = round_ple(snan.clone(), PleRowFormat::Bf16, PleRound::Bf16Hw);
    let c_bf = round_ple(snan, PleRowFormat::Bf16, PleRound::Bf16Cuda);
    assert_eq!(h_bf.floats().unwrap()[0].to_bits(), 0x7fc0_0000);
    assert_eq!(c_bf.floats().unwrap()[1].to_bits(), 0x7fff_0000);
    let sfp = round_ple(
        Tensor::f32(vec![1, 2], vec![f32::NAN, -f32::NAN]),
        PleRowFormat::F32,
        PleRound::Fp8Soft,
    );
    assert_eq!(sfp.floats().unwrap(), [480.0, -480.0]);
}

#[test]
fn staged_taps_integrity() {
    let spec = TargetSpec {
        vocab: 16,
        hidden: 16,
        layers: 2,
        tied: true,
    };
    let g = dflash::stepper::<()>(&dflash::Config::toy(&spec, 4, 0, 1, 512));
    let w: Vec<_> = weights(&g, &mut Noise(41))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let (rcp, set) = (Recipe::default(), Settings::default());
    let mut dr_host = Drafter::open(g.clone(), 512, 4, 0, &rcp, &set).unwrap();
    let mut dr_dev = Drafter::open(g, 512, 4, 0, &rcp, &set).unwrap();
    dr_host.load(&w).unwrap();
    dr_dev.load(&w).unwrap();
    let ext = Rc::new(RefCell::new(Vec::new()));
    let (addr_bump, pad_copies) = (Rc::new(Cell::new(0u64)), Rc::new(Cell::new(0usize)));
    let p0 = tessera_run::open(dr_dev.core.runner.plan().clone(), &set).unwrap();
    let inner = std::mem::replace(&mut dr_dev.core.runner, p0);
    dr_dev.core.runner = Box::new(DeviceSimRun {
        inner,
        ext: Rc::clone(&ext),
        addr_bump: Rc::clone(&addr_bump),
        pad_copies: Rc::clone(&pad_copies),
    });
    let (tw, wants) = (dr_dev.tap_width(), dr_dev.draft_wants());
    let rows: Vec<f32> = (0..256 * tw)
        .map(|i| ((i as f32) * 0.013 - 0.5).sin())
        .collect();
    let sl = |lo: usize, hi: usize| &rows[lo * tw..hi * tw];
    let stage = |dr: &mut Drafter, lo: usize, hi: usize, cap, end| {
        let addr = push_ext_taps(&ext, sl(lo, hi));
        let t = TapsIn::Device {
            addr,
            rows: hi - lo,
            stride: tw,
        };
        assert!(dr.stage_taps(t, cap, end).unwrap());
    };
    assert_eq!(
        [13, 300, 256, 257].map(|n| context_bucket(n, 512)),
        [256, 512, 256, 512]
    );
    // Multi-step staging and drain match host TapAccum verbatim.
    let mut accum = TapAccum::new(0, 0, TapsBuf::Host(sl(0, 3).to_vec()));
    accum.materialize(&*dr_host.core.runner, tw).unwrap();
    for (lo, hi) in [(3, 4), (4, 6)] {
        let buf = TapsBuf::Host(sl(lo, hi).to_vec());
        accum
            .push_commit(&*dr_host.core.runner, buf, hi - lo, tw)
            .unwrap();
    }
    for (lo, hi, cap) in [(0, 3, 8), (3, 4, 0), (4, 6, 0)] {
        stage(&mut dr_dev, lo, hi, cap, 256);
    }
    assert!(dr_dev.has_staged());
    assert_bits_eq(&dr_dev.drain_staged().unwrap().unwrap(), accum.pending());
    assert!(!dr_dev.has_staged());
    // Early flush (cap_ctx=512, need_ctx=256) reuses plan and pads tail.
    let run_h = |dr: &mut Drafter, a, s, c| {
        dr.run_taps(0, a, s, c, TapsIn::Host(sl(c, s)), wants)
            .unwrap()
    };
    run_h(&mut dr_host, 2, 4, 0);
    run_h(&mut dr_dev, 2, 4, 0);
    for (lo, hi, cap) in [(4, 7, 8), (7, 8, 0), (8, 9, 0)] {
        stage(&mut dr_dev, lo, hi, cap, 300);
    }
    let staged_pid = dr_dev.core.runner.plan().id;
    let staged_slot = dr_dev.core.runner.plan().inputs[4];
    let pads0 = pad_copies.get();
    let (od, oh) = (
        dr_dev.flush_staged(0, 5, 9, 4, wants).unwrap(),
        run_h(&mut dr_host, 5, 9, 4),
    );
    assert!(dr_dev.core.runner.plan().id == staged_pid && pad_copies.get() > pads0);
    let raw = dr_dev.core.runner.read(staged_slot).unwrap();
    let sf = raw.floats().unwrap();
    assert_bits_eq(&sf[..5 * tw], sl(4, 9));
    for pad_row in 5..8 {
        assert_bits_eq(&sf[pad_row * tw..(pad_row + 1) * tw], sl(8, 9));
    }
    assert_eq!(
        dr_dev.read_draft(&od).unwrap(),
        dr_host.read_draft(&oh).unwrap()
    );
    // Host fallback when need_ctx=512 exceeds staged cap_ctx=256.
    run_h(&mut dr_host, 3, 250, 9);
    run_h(&mut dr_dev, 3, 250, 9);
    stage(&mut dr_dev, 250, 253, 4, 256);
    let (staged_id, pads1) = (dr_dev.core.runner.plan().id, pad_copies.get());
    let (od, oh) = (
        dr_dev.flush_staged(0, 6, 253, 250, wants).unwrap(),
        run_h(&mut dr_host, 6, 253, 250),
    );
    assert!(dr_dev.core.runner.plan().id != staged_id && pad_copies.get() == pads1);
    assert_eq!(
        dr_dev.read_draft(&od).unwrap(),
        dr_host.read_draft(&oh).unwrap()
    );
    // Host fallback when staged slot address changes before flush.
    stage(&mut dr_dev, 253, 256, 4, 260);
    addr_bump.set(0x1000);
    let pads2 = pad_copies.get();
    let (od, oh) = (
        dr_dev.flush_staged(0, 7, 256, 253, wants).unwrap(),
        run_h(&mut dr_host, 7, 256, 253),
    );
    assert_eq!(pad_copies.get(), pads2);
    assert_eq!(
        dr_dev.read_draft(&od).unwrap(),
        dr_host.read_draft(&oh).unwrap()
    );
}
