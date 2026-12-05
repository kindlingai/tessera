//! Draws and verify redraws from device logits.

use super::Runner;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_gpukit::sample::{DeviceSampler, ScreenedHead};
use tessera_graph::DType;
use tessera_lower::Slot;
use tessera_run::run::Run;
use tessera_run::{Drawn, Error, SampleRow, VerifyRow};

const SCREEN_AB_KERNEL: &str = "cuda_dh_screen_ab";

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Device geometry if `slot` holds `cuda_dh_screen_ab` bounds.
    fn screened_head(&self, slot: Slot, vocab: usize) -> Result<Option<ScreenedHead>, Error> {
        self.check_ready()?;
        let (lo, hi) = (
            slot.at(0),
            slot.at(0).saturating_add(slot.form.bytes(slot.len)),
        );
        let overlaps = |w: Slot| {
            let (wl, wh) = (w.at(0), w.at(0).saturating_add(w.form.bytes(w.len)));
            w.buffer == slot.buffer && (lo == wl || (lo < wh && wl < hi))
        };
        let Some(step) = self
            .base
            .plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == SCREEN_AB_KERNEL && overlaps(s.write))
        else {
            return Ok(None);
        };
        let bad = || tessera_gpukit::Error::Gpu("invalid screened head slot").into();
        if step.write != slot || D::BACKEND != Backend::Cuda || !self.can_sample_rows() {
            return Err(bad());
        }
        let [_, _, w_slot] = step.reads[..] else {
            return Err(bad());
        };
        let sizes = step.kernel.sizes();
        let [plan_rows, n, k] = sizes[..] else {
            return Err(bad());
        };
        if n != vocab || plan_rows == 0 || k == 0 || !slot.len.is_multiple_of(plan_rows) {
            return Err(bad());
        }
        let per_row = slot.len / plan_rows;
        let base = 2 * vocab + k;
        if per_row <= base || !(per_row - base).is_multiple_of(2) {
            return Err(bad());
        }
        let tiles = (per_row - base) / 2;
        Ok(Some(ScreenedHead {
            w_bf16_ptr: self.buffer(w_slot).device_ptr() + w_slot.at(0) as u64,
            ab_ptr: self.buffer(slot).device_ptr() + slot.at(0) as u64,
            plan_rows,
            vocab,
            k,
            tiles,
        }))
    }

    /// The device address of `slot`, if `len` F32 floats fit.
    fn sample_ptr(&self, slot: Slot, len: usize) -> Result<Option<u64>, Error> {
        self.check_ready()?;
        if len > slot.len {
            let short = tessera_gpukit::Error::Gpu("the logits slot is shorter than its rows");
            return Err(short.into());
        }
        let plain = slot.form.dtype() == DType::F32 && !slot.form.narrow();
        if !self.can_sample_rows() || !plain {
            return Ok(None);
        }
        Ok(Some(self.buffer(slot).device_ptr() + slot.at(0) as u64))
    }

    /// One draw per row, or `None` for the host.
    pub(super) fn draw_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        let head = self.screened_head(slot, vocab)?;
        let out = match head {
            Some(h) => DeviceSampler::draw_screened_in(&mut self.sampler, self.ctx, h, rows)?,
            None => match self.sample_ptr(slot, rows.len() * vocab)? {
                Some(ptr) => DeviceSampler::draw_in(&mut self.sampler, self.ctx, ptr, vocab, rows)?,
                None => None,
            },
        };
        Ok(out)
    }

    /// Each verify row's redraw, or `None` for the host.
    pub(super) fn verify_draws(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, Error> {
        if let Some(h) = self.screened_head(slot, vocab)? {
            return Ok(DeviceSampler::verify_screened_in(
                &mut self.sampler,
                self.ctx,
                h,
                rows,
            )?);
        }
        let end = rows.iter().map(|r| r.row as usize + 1).max().unwrap_or(0);
        let Some(ptr) = self.sample_ptr(slot, end * vocab)? else {
            return Ok(None);
        };
        Ok(DeviceSampler::verify_in(
            &mut self.sampler,
            self.ctx,
            ptr,
            vocab,
            rows,
        )?)
    }
}
