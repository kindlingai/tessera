//! GPU repack cache for MXFP4 weights, scales, and shadows.

use crate::device::{Runner, device_buf};
use crate::{Grid, pause_grid};
use std::collections::{HashMap, HashSet};
use tessera_gpukit::Error as GpuError;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_lower::{Fp4ShadowArg, Plan, ShadowFormat, Slot};
use tessera_run::Error;
use tessera_steps::fp4_shadow::{
    SHADOW_MX4_ENTRY, SHADOW_NV4_MAX, SHADOW_NV4_PACK, SHADOW_SMEM, SHADOW_SRC, SHADOW_THREADS,
    ShadowReq, plan_reqs as shadow_plan_reqs, shadow_req,
};
use tessera_steps::mx4_kn::{
    CS_COUNT_ENTRY, CS_PACK_ENTRY, CS_SRC, CS_THREADS, CS_TILE_ROWS, Mx4Kind, Mx4KnReq,
    REPACK_ENTRY, REPACK_SRC, REPACK_THREADS, cs_plan, cs_req, plan_reqs, req_of, spans_overlap,
};

type Key = (Mx4Kind, u64, usize, u32, u32, u32);
type ShadowKey = (
    ShadowFormat,
    u64,
    u64,
    u64,
    u64,
    usize,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
);

pub(crate) struct ShadowEntry<D: Device> {
    buf: DeviceBuffer<D>,
    spans: [(u64, usize); 4],
}

/// Caches GPU repacks for MXFP4 weights and FP4 shadows.
pub(crate) struct Mx4KnCache<D: Device> {
    pub(crate) kernel: Option<D::Kernel>,
    cs_count_k: Option<D::Kernel>,
    cs_pack_k: Option<D::Kernel>,
    sh_mx4_k: Option<D::Kernel>,
    sh_nv4_max_k: Option<D::Kernel>,
    sh_nv4_pack_k: Option<D::Kernel>,
    pub(crate) entries: HashMap<Key, Option<DeviceBuffer<D>>>,
    pub(crate) shadows: HashMap<ShadowKey, ShadowEntry<D>>,
    reqs: Vec<Mx4KnReq>,
    pub(crate) shadow_reqs: Vec<ShadowReq>,
    by_plan: HashMap<u64, (Vec<Mx4KnReq>, Vec<ShadowReq>)>,
    pub(crate) mx4_gen: u64,
    pub(crate) shadow_gen: u64,
}

crate::device_default!(
    Mx4KnCache,
    kernel,
    cs_count_k,
    cs_pack_k,
    sh_mx4_k,
    sh_nv4_max_k,
    sh_nv4_pack_k,
    entries,
    shadows,
    reqs,
    shadow_reqs,
    by_plan,
    mx4_gen,
    shadow_gen
);

fn slot_offset(slot: Slot, skip: usize) -> usize {
    slot.at(skip).saturating_sub(slot.start())
}

fn shadow_key(r: &ShadowReq, ptr: &impl Fn(Slot) -> u64) -> ShadowKey {
    let w = ptr(r.spec.weight);
    let su = r.spec.su.map_or(0, |s| {
        ptr(s) + slot_offset(s, r.spec.su_first * r.k as usize) as u64
    });
    let sv = r.spec.sv.map_or(0, |s| {
        ptr(s) + slot_offset(s, r.spec.sv_first * r.n as usize) as u64
    });
    let sg = r.spec.signs.map_or(0, ptr);
    (
        r.spec.format,
        w,
        su,
        sv,
        sg,
        r.out_bytes,
        r.count,
        r.n,
        r.k,
        r.k4,
        r.book,
        r.flags(),
    )
}

fn shadow_spans(
    r: &ShadowReq,
    ptr: &impl Fn(Slot) -> u64,
    span: &impl Fn(Slot) -> usize,
) -> [(u64, usize); 4] {
    let one = |opt: Option<Slot>| opt.map_or((0, 0), |s| (ptr(s), span(s)));
    [
        (ptr(r.spec.weight), span(r.spec.weight)),
        one(r.spec.su),
        one(r.spec.sv),
        one(r.spec.signs),
    ]
}

fn any_overlap(spans: &[(u64, usize); 4], base: u64, len: usize) -> bool {
    spans
        .iter()
        .any(|&(s, b)| b > 0 && spans_overlap(s, b, base, len))
}

impl<D: Device> Mx4KnCache<D> {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.shadows.is_empty()
    }
    pub(crate) fn bind_plan(&mut self, plan: &Plan) {
        (self.reqs, self.shadow_reqs) = (plan_reqs(plan), shadow_plan_reqs(plan));
        if plan.id != 0 {
            self.by_plan
                .insert(plan.id, (self.reqs.clone(), self.shadow_reqs.clone()));
        }
    }
    pub(crate) fn bind_cached_plan(&mut self, plan: &Plan) {
        if let Some((r, s)) = (plan.id != 0).then(|| self.by_plan.get(&plan.id)).flatten() {
            self.reqs.clone_from(r);
            self.shadow_reqs.clone_from(s);
        } else {
            self.bind_plan(plan);
        }
    }
    pub(crate) fn forget_plan(&mut self, id: u64) {
        self.by_plan.remove(&id);
    }
    pub(crate) fn ptr_kind(&self, kind: Mx4Kind, src_ptr: u64, slot: Slot) -> u64 {
        let req = match kind {
            Mx4Kind::Kn => req_of(slot),
            Mx4Kind::Cs => cs_req(slot),
        };
        req.and_then(|r| {
            self.entries
                .get(&(kind, src_ptr, r.bytes, r.count, r.n, r.k))
        })
        .and_then(|v| v.as_ref())
        .map_or(0, DeviceBuffer::device_ptr)
    }
    pub(crate) fn ptr_shadow(&self, spec: &Fp4ShadowArg, ptr: impl Fn(Slot) -> u64) -> u64 {
        shadow_req(*spec)
            .and_then(|r| self.shadows.get(&shadow_key(&r, &ptr)))
            .map_or(0, |e| e.buf.device_ptr())
    }
    pub(crate) fn bytes(&self) -> u64 {
        let kn: u64 = self
            .entries
            .values()
            .flatten()
            .map(|b| b.size() as u64)
            .sum();
        let sh: u64 = self.shadows.values().map(|e| e.buf.size() as u64).sum();
        kn.saturating_add(sh)
    }
    fn keys(&self, ptr: impl Fn(Slot) -> u64) -> HashSet<Key> {
        self.reqs
            .iter()
            .map(|r| (r.kind, ptr(r.slot), r.bytes, r.count, r.n, r.k))
            .collect()
    }
    fn shadow_keys(&self, ptr: impl Fn(Slot) -> u64) -> HashSet<ShadowKey> {
        self.shadow_reqs
            .iter()
            .map(|r| shadow_key(r, &ptr))
            .collect()
    }
    pub(crate) fn take_overlapping(&mut self, base: u64, len: usize) -> Vec<DeviceBuffer<D>> {
        let mut out: Vec<DeviceBuffer<D>> = self
            .entries
            .extract_if(|&(_, s, b, ..), _| spans_overlap(s, b, base, len))
            .filter_map(|(_, v)| v)
            .collect();
        out.extend(
            self.shadows
                .extract_if(|_, e| any_overlap(&e.spans, base, len))
                .map(|(_, e)| e.buf),
        );
        out
    }
}

/// The kernel in `slot`, compiled on first use.
fn compiled<'a, D: Device>(
    slot: &'a mut Option<D::Kernel>,
    src: &'static str,
    entry: &'static str,
) -> Result<&'a D::Kernel, Error> {
    if slot.is_none() {
        *slot = Some(cached_source::<D>(src, entry)?);
    }
    Ok(slot.as_ref().expect("compiled above"))
}

fn decode_counts(raw: &[u8]) -> [u32; 4] {
    let (c, _) = raw.as_chunks::<4>();
    std::array::from_fn(|i| u32::from_le_bytes(c[i]))
}

fn prefix_sum_tiles(tile_bytes: &mut [u8]) -> u32 {
    let mut cur = 0u32;
    for chunk in tile_bytes.as_chunks_mut::<4>().0 {
        let n = u32::from_le_bytes(*chunk);
        *chunk = cur.to_le_bytes();
        cur = cur.saturating_add(n);
    }
    cur
}

fn check_shadow_spans(r: &ShadowReq, span_of: &impl Fn(Slot) -> usize) -> Result<(), Error> {
    if span_of(r.spec.weight) < 16 {
        return Err(GpuError::Gpu("fp4 shadow weight buffer too small").into());
    }
    if let Some(su) = r.spec.su {
        let off = slot_offset(su, r.spec.su_first * r.k as usize);
        let need = su.form.bytes(r.count as usize * r.k as usize);
        if span_of(su).saturating_sub(off) < need {
            return Err(GpuError::Gpu("fp4 shadow su buffer too small").into());
        }
    }
    if let Some(sv) = r.spec.sv {
        let off = slot_offset(sv, r.spec.sv_first * r.n as usize);
        let need = sv.form.bytes(r.count as usize * r.n as usize);
        if span_of(sv).saturating_sub(off) < need {
            return Err(GpuError::Gpu("fp4 shadow sv buffer too small").into());
        }
    }
    if let Some(sg) = r.spec.signs
        && span_of(sg) < sg.bytes()
    {
        return Err(GpuError::Gpu("fp4 shadow signs buffer too small").into());
    }
    Ok(())
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Mx4KnCache<D> {
    pub(crate) fn ensure_with(
        &mut self,
        ctx: &D,
        ptr_of: impl Fn(Slot) -> u64,
        span_of: impl Fn(Slot) -> usize,
        mut on_repack: impl FnMut() -> Result<(), Error>,
        mut allow_cs: impl FnMut((u64, u64)) -> bool,
    ) -> Result<bool, Error> {
        let mut ran = false;
        let mut cs_scratch: Option<DeviceBuffer<D>> = None;
        let reqs = self.reqs.clone();
        for r in reqs {
            if span_of(r.slot) < r.bytes {
                if r.kind == Mx4Kind::Cs {
                    continue;
                }
                return Err(GpuError::Gpu("mxfp4 repack requires contiguous weight").into());
            }
            let src = ptr_of(r.slot);
            let key = (r.kind, src, r.bytes, r.count, r.n, r.k);
            if self.entries.contains_key(&key) {
                continue;
            }
            if D::BACKEND != Backend::Cuda {
                return Err(GpuError::Gpu("mxfp4 repack requires CUDA").into());
            }
            if !ran {
                on_repack()?;
            }
            match r.kind {
                Mx4Kind::Kn => self.pack_kn(ctx, src, key, r)?,
                Mx4Kind::Cs => {
                    let dst = self.pack_cs(ctx, src, r, &mut cs_scratch, &mut allow_cs)?;
                    self.entries.insert(key, dst);
                }
            }
            ran = true;
        }
        let sreqs = self.shadow_reqs.clone();
        let mut max_buf: Option<DeviceBuffer<D>> = None;
        for r in sreqs {
            check_shadow_spans(&r, &span_of)?;
            let key = shadow_key(&r, &ptr_of);
            if self.shadows.contains_key(&key) {
                continue;
            }
            if D::BACKEND != Backend::Cuda {
                return Err(GpuError::Gpu("fp4 shadow requires CUDA").into());
            }
            if !ran {
                on_repack()?;
            }
            let spans = shadow_spans(&r, &ptr_of, &span_of);
            self.pack_shadow(ctx, key, spans, r, &mut max_buf)?;
            ran = true;
        }
        if ran {
            ctx.finish()?;
        }
        Ok(ran)
    }

    fn pack_shadow(
        &mut self,
        ctx: &D,
        key: ShadowKey,
        spans: [(u64, usize); 4],
        r: ShadowReq,
        max_buf: &mut Option<DeviceBuffer<D>>,
    ) -> Result<(), Error> {
        let (_, w_ptr, su_ptr, sv_ptr, sg_ptr, ..) = key;
        let dst = DeviceBuffer::<D>::alloc(ctx, r.out_bytes)?;
        let across = (r.n as usize / 128) * (r.k as usize / 128);
        let flags = r.flags();
        match r.spec.format {
            ShadowFormat::Mxfp4p => {
                let k = compiled::<D>(&mut self.sh_mx4_k, SHADOW_SRC, SHADOW_MX4_ENTRY)?;
                let mut a = KernelArgs::new();
                a.device_ptr(w_ptr)
                    .device_ptr(su_ptr)
                    .device_ptr(sv_ptr)
                    .device_ptr(sg_ptr)
                    .device_ptr(dst.device_ptr())
                    .u32(r.n)
                    .u32(r.k)
                    .u32(r.k4)
                    .u32(r.book)
                    .u32(flags);
                launch_grid(
                    ctx,
                    k,
                    across,
                    r.count as usize,
                    SHADOW_THREADS,
                    SHADOW_SMEM,
                    &mut a,
                )?;
            }
            ShadowFormat::Nvfp4 => {
                if max_buf.is_none() {
                    *max_buf = Some(DeviceBuffer::<D>::alloc(ctx, 4)?);
                }
                let mb = max_buf.as_ref().expect("allocated above").device_ptr();
                ctx.upload(mb, &[0u8; 4])?;
                let k_max = compiled::<D>(&mut self.sh_nv4_max_k, SHADOW_SRC, SHADOW_NV4_MAX)?;
                let mut ma = KernelArgs::new();
                ma.device_ptr(w_ptr)
                    .device_ptr(su_ptr)
                    .device_ptr(sv_ptr)
                    .device_ptr(sg_ptr)
                    .device_ptr(mb)
                    .u32(r.n)
                    .u32(r.k)
                    .u32(r.k4)
                    .u32(r.book)
                    .u32(flags);
                launch_grid(ctx, k_max, across, 1, SHADOW_THREADS, SHADOW_SMEM, &mut ma)?;
                ctx.finish()?;
                let mut raw = [0u8; 4];
                ctx.download(mb, &mut raw)?;
                let head = ShadowReq::nvfp4_head(f32::from_bits(u32::from_le_bytes(raw)));
                ctx.upload(dst.device_ptr(), &head.to_le_bytes())?;
                let k_pack = compiled::<D>(&mut self.sh_nv4_pack_k, SHADOW_SRC, SHADOW_NV4_PACK)?;
                let mut pa = KernelArgs::new();
                pa.device_ptr(w_ptr)
                    .device_ptr(su_ptr)
                    .device_ptr(sv_ptr)
                    .device_ptr(sg_ptr)
                    .device_ptr(dst.device_ptr())
                    .u32(r.n)
                    .u32(r.k)
                    .u32(r.k4)
                    .u32(r.book)
                    .u32(flags)
                    .bytes(&head.to_le_bytes());
                launch_grid(ctx, k_pack, across, 1, SHADOW_THREADS, SHADOW_SMEM, &mut pa)?;
            }
        }
        self.shadows.insert(key, ShadowEntry { buf: dst, spans });
        Ok(())
    }

    fn pack_kn(&mut self, ctx: &D, src: u64, key: Key, r: Mx4KnReq) -> Result<(), Error> {
        let dst = DeviceBuffer::<D>::alloc(ctx, r.bytes)?;
        let k = compiled::<D>(&mut self.kernel, REPACK_SRC, REPACK_ENTRY)?;
        let across = (r.n as usize / 8).div_ceil(4) * (r.k as usize / 32);
        let mut a = KernelArgs::new();
        a.device_ptr(src)
            .device_ptr(dst.device_ptr())
            .u32(r.n)
            .u32(r.k);
        launch_grid(ctx, k, across, r.count as usize, REPACK_THREADS, 0, &mut a)?;
        self.entries.insert(key, Some(dst));
        Ok(())
    }

    fn pack_cs(
        &mut self,
        ctx: &D,
        src: u64,
        r: Mx4KnReq,
        cs_scratch: &mut Option<DeviceBuffer<D>>,
        allow_cs: &mut impl FnMut((u64, u64)) -> bool,
    ) -> Result<Option<DeviceBuffer<D>>, Error> {
        let tiles_per_exp = (r.n as usize).div_ceil(CS_TILE_ROWS as usize);
        let Some((num_tiles, need_scratch)) = (r.count as usize)
            .checked_mul(tiles_per_exp)
            .and_then(|t| t.checked_add(4)?.checked_mul(4).map(|b| (t, b)))
        else {
            return Ok(None);
        };
        if cs_scratch.as_ref().is_none_or(|b| b.size() < need_scratch) {
            *cs_scratch = None;
            if !allow_cs((0, need_scratch as u64)) {
                return Ok(None);
            }
            *cs_scratch = DeviceBuffer::<D>::alloc(ctx, need_scratch).ok();
        }
        let Some(b) = cs_scratch.as_ref() else {
            return Ok(None);
        };
        let (scratch_ptr, scratch_sz) = (b.device_ptr(), b.size() as u64);
        ctx.upload(scratch_ptr, &[0u8; 16])?;
        let count_k = compiled::<D>(&mut self.cs_count_k, CS_SRC, CS_COUNT_ENTRY)?;
        let mut a = KernelArgs::new();
        a.device_ptr(src)
            .device_ptr(scratch_ptr)
            .u32(r.count)
            .u32(r.n)
            .u32(r.k);
        launch_grid(ctx, count_k, num_tiles, 1, CS_THREADS, 0, &mut a)?;
        ctx.finish()?;
        let mut raw = vec![0u8; need_scratch];
        ctx.download(scratch_ptr, &mut raw)?;
        let counts = decode_counts(&raw[..16]);
        let total_ovf = prefix_sum_tiles(&mut raw[16..]);
        let Some((alloc, ovf_cap)) = (total_ovf == counts[2])
            .then(|| cs_plan(r.count, r.n, r.k, counts))
            .flatten()
        else {
            return Ok(None);
        };
        let Some(dst) = allow_cs((alloc as u64, scratch_sz))
            .then(|| DeviceBuffer::<D>::alloc(ctx, alloc).ok())
            .flatten()
        else {
            return Ok(None);
        };
        ctx.upload(scratch_ptr + 16, &raw[16..])?;
        let pack_k = compiled::<D>(&mut self.cs_pack_k, CS_SRC, CS_PACK_ENTRY)?;
        let mut pa = KernelArgs::new();
        pa.device_ptr(src)
            .device_ptr(dst.device_ptr())
            .device_ptr(scratch_ptr + 16)
            .u32(r.count)
            .u32(r.n)
            .u32(r.k)
            .u32(ovf_cap);
        launch_grid(ctx, pack_k, num_tiles, 1, CS_THREADS, 0, &mut pa)?;
        ctx.finish()?;
        Ok(Some(dst))
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub(crate) fn mx4_ptr(&self, kind: Mx4Kind, slot: Slot) -> u64 {
        let src = device_buf::<D>(self.base.held.get(slot)).device_ptr() + slot.start() as u64;
        self.mx4_kn.ptr_kind(kind, src, slot)
    }
    pub(crate) fn shadow_ptr(&self, spec: &Fp4ShadowArg) -> u64 {
        let h = &self.base.held;
        self.mx4_kn.ptr_shadow(spec, |s| {
            device_buf::<D>(h.get(s)).device_ptr() + s.start() as u64
        })
    }
    pub(crate) fn ensure_mx4_kn(&mut self, mut sum: Grid<'_>) -> Result<(), Error> {
        let epoch = self.base.held.mx4_gen();
        if epoch != self.mx4_kn.mx4_gen {
            self.remove_caches(|_| true, |_, _| false, &mut sum)?;
            self.mx4_kn.mx4_gen = epoch;
        }
        let sh_epoch = self.base.held.shadow_gen();
        if sh_epoch != self.mx4_kn.shadow_gen {
            self.remove_caches(|_| false, |_, _| true, &mut sum)?;
            self.mx4_kn.shadow_gen = sh_epoch;
        }
        let mut delta_kn = 0u64;
        let mut delta_sh = 0u64;
        if !self.mx4_kn.reqs.is_empty() || !self.mx4_kn.shadow_reqs.is_empty() {
            let keys = self.active_kn();
            delta_kn = keys
                .iter()
                .filter(|k| k.0 == Mx4Kind::Kn && !self.mx4_kn.entries.contains_key(*k))
                .map(|k| k.2 as u64)
                .sum();
            let skeys = self.active_shadows();
            delta_sh = skeys
                .iter()
                .filter(|k| !self.mx4_kn.shadows.contains_key(*k))
                .map(|k| k.5 as u64)
                .sum();
            let delta = delta_kn.saturating_add(delta_sh);
            if delta > 0 {
                let need = self
                    .base
                    .held
                    .total()
                    .saturating_add(self.pager_vram())
                    .saturating_add(self.base.stage)
                    .saturating_add(self.extra_bytes())
                    .saturating_add(delta);
                if self.base.try_reserve(need).is_err() || delta_sh > 0 {
                    // Pause before trim frees idle tap/stash under budget.
                    pause_grid(&mut sum)?;
                    sum = None;
                    self.trim_mx4_kn(&mut sum)?;
                    self.check_var_budget(delta)?;
                }
                if delta_sh > 0 {
                    let used = self
                        .base
                        .held
                        .total()
                        .saturating_add(self.pager_vram())
                        .saturating_add(self.base.stage)
                        .saturating_add(self.extra_bytes())
                        .saturating_add(self.base.peer_charge())
                        .saturating_add(delta_kn);
                    let need = usize::try_from(delta_sh).unwrap_or(usize::MAX);
                    tessera_run::held::check_repack_alloc(
                        used,
                        need,
                        self.base.budget(),
                        self.ctx.unified(),
                    )?;
                }
            }
        }
        let beside = self.pager_vram();
        let base_used = self
            .base
            .held
            .total()
            .saturating_add(beside)
            .saturating_add(self.base.stage)
            .saturating_add(self.extra_bytes())
            .saturating_add(delta_kn)
            .saturating_add(delta_sh);
        let mut cs_spent = 0u64;
        let base = &self.base;
        let h = &self.base.held;
        let res = self.mx4_kn.ensure_with(
            self.ctx,
            |s| device_buf::<D>(h.get(s)).device_ptr() + s.start() as u64,
            |s| h.get(s).bytes().saturating_sub(s.start()),
            || pause_grid(&mut sum),
            |(perm, temp)| {
                let next = cs_spent.saturating_add(perm);
                let ok = base
                    .try_reserve(base_used.saturating_add(next).saturating_add(temp))
                    .is_ok();
                if ok {
                    cs_spent = next;
                }
                ok
            },
        );
        self.sync_ledger();
        res?;
        Ok(())
    }
    fn active_kn(&self) -> HashSet<Key> {
        // Failed binds can leave fewer slots than the plan references.
        if self.dirty {
            return HashSet::new();
        }
        self.mx4_kn
            .keys(|s| device_buf::<D>(self.base.held.get(s)).device_ptr() + s.start() as u64)
    }
    fn active_shadows(&self) -> HashSet<ShadowKey> {
        if self.dirty {
            return HashSet::new();
        }
        self.mx4_kn
            .shadow_keys(|s| device_buf::<D>(self.base.held.get(s)).device_ptr() + s.start() as u64)
    }
    pub(crate) fn has_idle_kn(&self) -> bool {
        if self.mx4_kn.is_empty() {
            return false;
        }
        let active = self.active_kn();
        let active_sh = self.active_shadows();
        self.mx4_kn.entries.keys().any(|key| !active.contains(key))
            || self
                .mx4_kn
                .shadows
                .keys()
                .any(|key| !active_sh.contains(key))
    }
    pub(crate) fn trim_mx4_kn(&mut self, sum: &mut Grid<'_>) -> Result<(), Error> {
        if self.mx4_kn.is_empty() {
            return Ok(());
        }
        let active = self.active_kn();
        let active_sh = self.active_shadows();
        self.remove_caches(
            |key| !active.contains(key),
            |key, _| !active_sh.contains(key),
            sum,
        )
    }
    pub(crate) fn invalidate_slot(
        &mut self,
        slot: Slot,
        off: usize,
        len: usize,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        let name = slot.form.name();
        let kn = !self.mx4_kn.entries.is_empty() && matches!(name, "mxfp4" | "mxfp4p");
        let sh = !self.mx4_kn.shadows.is_empty()
            && self.base.held.is_weight_slot(slot)
            && tessera_steps::fp4_shadow::source_form(name);
        if kn || sh {
            let p = device_buf::<D>(self.base.held.get(slot)).device_ptr()
                + (slot.start() + off) as u64;
            self.remove_caches(
                |&(_, s, b, ..)| kn && spans_overlap(s, b, p, len),
                |_, e| sh && any_overlap(&e.spans, p, len),
                sum,
            )?;
        }
        Ok(())
    }
    pub(crate) fn invalidate_mx4_kn(
        &mut self,
        span: Option<(u64, usize)>,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        self.remove_caches(
            |&(_, s, b, ..)| span.is_none_or(|(base, len)| spans_overlap(s, b, base, len)),
            |_, e| span.is_none_or(|(base, len)| any_overlap(&e.spans, base, len)),
            sum,
        )
    }
    pub(crate) fn remove_caches(
        &mut self,
        drop_kn: impl Fn(&Key) -> bool,
        drop_sh: impl Fn(&ShadowKey, &ShadowEntry<D>) -> bool,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        let hit_kn = self.mx4_kn.entries.keys().any(&drop_kn);
        let hit_sh = self.mx4_kn.shadows.iter().any(|(k, v)| drop_sh(k, v));
        if hit_kn || hit_sh {
            pause_grid(sum)?;
            self.clear_graphs()?;
            self.finish_ctx()?;
            if hit_kn {
                self.mx4_kn.entries.retain(|k, _| !drop_kn(k));
            }
            if hit_sh {
                self.mx4_kn.shadows.retain(|k, v| !drop_sh(k, v));
            }
            self.sync_ledger();
        }
        Ok(())
    }
}
