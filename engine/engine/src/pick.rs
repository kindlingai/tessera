//! Banned greedy picks on graphs without a mask port.

use crate::{Allowed, Engine, Error, Head, Row};
use std::ops::Range;
use tessera_graph::Role;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Slot, Wants};

impl Engine {
    /// Guided picks without a mask port, from device ids first.
    pub(crate) fn pick_unmasked(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        allowed: &[Allowed],
    ) -> Result<Vec<u32>, Error> {
        let vocab = self.vocab.ok_or(Error::Mask)?;
        self.check_rows(rows)?;
        let both = [Role::Tokens, Role::Logits];
        let roles = match self.device_picks(rows, picks, allowed)? {
            true => &both[..],
            false => &both[1..],
        };
        let (ids_at, logits_at) = (
            self.output(roles, Role::Tokens),
            self.output(roles, Role::Logits),
        );
        let wants = Wants::roles(&self.graph, self.full, roles);
        let outputs = self.run(rows, picks, Head::Full(None), wants)?;
        let slot = outputs[logits_at.ok_or(Error::Scores)?];
        let (mut ids, mut keep) = (vec![0; picks.len()], vec![false; picks.len()]);
        if let Some(ids_at) = ids_at {
            ids = self.runner.ids(outputs[ids_at])?;
            ids.truncate(picks.len());
            let fits = |(&id, allow): (&u32, &Allowed)| {
                (id as usize) < vocab && !matches!(allow, Allowed::Bits(_)) && allow.allows(id)
            };
            keep = ids.iter().zip(allowed).map(fits).collect();
        }
        let mut floats = None;
        if keep.contains(&false) {
            floats = Some(self.read_floats(slot, picks.len() * vocab)?);
        }
        // Kept picks need normal logits, equal under any float mode.
        for (k, &id) in ids.iter().enumerate() {
            if !keep[k] {
                continue;
            }
            let at = k * vocab + id as usize;
            keep[k] = match &floats {
                Some(all) => all[at].is_normal(),
                None => self.read_span(slot, at..at + 1)?[0].is_normal(),
            };
            if !keep[k] && floats.is_none() {
                floats = Some(self.read_floats(slot, picks.len() * vocab)?);
            }
        }
        if let Some(all) = floats {
            for (k, (id, allow)) in ids.iter_mut().zip(allowed).enumerate() {
                if !keep[k] {
                    *id = crate::sample::argmax(&all[k * vocab..(k + 1) * vocab], Some(allow));
                }
            }
        }
        self.report();
        Ok(ids)
    }

    /// Whether one quiet, unpaged rank installs a device top 1.
    fn device_picks(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        allowed: &[Allowed],
    ) -> Result<bool, Error> {
        let base = self.runner.base();
        let quiet = self.control.is_none() && base.beside == 0 && base.profile.is_none();
        let bits = allowed.iter().all(|a| matches!(a, Allowed::Bits(_)));
        // Kernel index sums stay in u32 below i32 widths.
        let narrow = self.vocab.is_some_and(|v| i32::try_from(v).is_ok());
        if !quiet || bits || !narrow {
            return Ok(false);
        }
        self.grow_solo_pool(rows)?;
        let full = self.full;
        let both = [Role::Tokens, Role::Logits];
        let logits_at = self.output(&both, Role::Logits);
        let wants = Wants::roles(&self.graph, full, &both);
        let Ok((graph, plan, runner)) = self.planned(rows, picks, wants) else {
            return Ok(false);
        };
        let form = logits_at
            .and_then(|at| plan.outputs.get(at))
            .map(|o| o.slot.form.name());
        // F32 and BF16 share one normal range, decoded alone.
        let wide = form.is_some_and(|f| f == F32_FORM.name() || f == BF16_FORM.name());
        // A raw fit keeps the pager closed and grids unused.
        let raw = runner.base().validate(plan, 0).is_ok()
            && plan.steps.iter().all(|s| s.kernel.resident().is_none());
        // A failed install falls back to host picks.
        Ok(wide && raw && Wants::top_of_logits(graph, full) && runner.replan(plan).is_ok())
    }

    /// The place of `role` among the entry's `roles` outputs.
    fn output(&self, roles: &[Role], role: Role) -> Option<usize> {
        let outs = self.graph.entries[self.full].outputs.iter();
        outs.filter(|o| roles.contains(&o.role))
            .position(|o| o.role == role)
    }

    /// Elements `at` of `slot`, alone if they decode alone.
    pub(crate) fn read_span(&mut self, slot: Slot, at: Range<usize>) -> Result<Vec<f32>, Error> {
        if ![F32_FORM.name(), BF16_FORM.name()].contains(&slot.form.name()) {
            return Ok(self.read_floats(slot, at.end)?.split_off(at.start));
        }
        let mut bytes = vec![0; slot.form.bytes(at.len())];
        let held = self.runner.held();
        held.download(slot, slot.form.offset(at.start), &mut bytes)?;
        Ok(slot.form.unpack_all(&bytes))
    }

    /// Whether the runner draws sampled tokens on the device.
    pub(crate) fn can_sample_rows(&self) -> bool {
        self.vocab.is_some() && self.runner.can_sample_rows()
    }

    /// Draws each row's last token on the device.
    pub(crate) fn last_sampled(
        &mut self,
        rows: &[Row],
        params: &[tessera_run::SampleRow],
    ) -> Result<Vec<u32>, Error> {
        let (picks, vocab) = (crate::ends(rows), self.vocab.ok_or(Error::Scores)?);
        let full = Wants::role(&self.graph, self.full, Role::Logits);
        let screen = picks.len() <= 32
            && params.iter().all(|p| p.temp.is_finite())
            && self.screened(picks.len());
        let out = self.run(
            rows,
            &picks,
            crate::Head::Full(None),
            full.screen_if(screen),
        )?[0];
        let ids = match self.runner.sample_rows(out, vocab, params)? {
            Some(ids) => ids,
            // Packed logits draw on the host, with the same units.
            None => {
                let mut logits = self.read_floats(out, picks.len() * vocab)?;
                crate::sample::host_draws(&mut logits, vocab, params)
            }
        };
        self.report();
        Ok(ids)
    }

    pub(crate) fn logits_with(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
        on_taps: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), Error> {
        let vocab = self.vocab.ok_or(Error::Scores)?;
        let (out, taps) = self.tapped(
            rows,
            picks,
            (crate::Head::Full(None), peek),
            &[Role::Logits],
            (taps, false),
            on_taps,
        )?;
        let logits = self.read_floats(out[0], picks.len() * vocab)?;
        self.report();
        Ok((logits, vocab, taps))
    }

    pub(crate) fn launch_with(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: crate::Head,
        taps: bool,
        peek: bool,
        on_taps: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<(Vec<u32>, Option<tessera_engine_hooks::TapsBuf>), Error> {
        let (out, taps) = self.tapped(
            rows,
            picks,
            (head, peek),
            &[Role::Tokens],
            (taps, false),
            on_taps,
        )?;
        let mut ids = self.runner.ids(out[0])?;
        ids.truncate(picks.len());
        self.report();
        Ok((ids, taps))
    }

    /// Runs `rows` locally: the `first` outputs, and taps if asked.
    pub(crate) fn tapped(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        (head, peek): (crate::Head, bool),
        first: &[Role],
        (taps, screen): (bool, bool),
        on_taps: Option<tessera_engine_hooks::TapCb<'_>>,
    ) -> Result<
        (
            Vec<tessera_lower::Slot>,
            Option<tessera_engine_hooks::TapsBuf>,
        ),
        Error,
    > {
        let width = if !taps {
            0
        } else {
            self.taps.ok_or(Error::Taps)?
        };
        let roles = [first, &[Role::Taps][..taps as usize]].concat();
        let wants = tessera_lower::Wants::roles(&self.graph, self.full, &roles).screen_if(screen);
        // Outputs come in the entry's order.
        let order = &self.graph.entries[self.full].outputs;
        let wanted = order.iter().filter(|o| roles.contains(&o.role));
        let at = |role| wanted.clone().position(|o| o.role == role).unwrap_or(0);
        let places: Vec<usize> = roles.iter().map(|&r| at(r)).collect();
        let tap_cb = on_taps.filter(|_| taps).map(|cb| (places[first.len()], cb));
        let outputs = match self.run_sliced(rows, picks, head, wants, peek, 1, tap_cb)? {
            tessera_run::SliceOut::Done(out) => out,
            tessera_run::SliceOut::Pending(_) => unreachable!("single slice never suspends"),
        };
        let buf = taps
            .then(|| self.taps_buf(outputs[places[first.len()]], rows.len(), width))
            .transpose()?;
        let out = places[..first.len()].iter().map(|&i| outputs[i]).collect();
        Ok((out, buf))
    }

    /// Whether single-rank device sampling can use a screened head.
    pub(crate) fn screened(&mut self, rows: usize) -> bool {
        let Some(vocab) = self.vocab else {
            return false;
        };
        self.control.is_none()
            && tessera_lower::Wants::has_screen(&self.graph, self.full, &self.device.pins)
            && self.runner.can_screen_rows(rows, vocab)
    }
}
