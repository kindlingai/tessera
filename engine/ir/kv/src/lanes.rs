//! Host page tables and two-tier sparse KV mapping.

use crate::Error;
use crate::flight::{Flights, Move};
use crate::tiering::{EVICT_COLD, Load, Room, Spot, Tiering};
use std::ops::Range;

/// Page-table bit selecting pinned host RAM (`TIER_HOST = 1` in `kept.h`).
const TIER_HOST_BIT: u32 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loc {
    Vram(u32),
    Host(u32),
    /// Reads use this VRAM page while it copies out.
    Leaving(u32),
}

impl Loc {
    fn entry(self) -> u32 {
        match self {
            Self::Vram(p) | Self::Leaving(p) => p,
            Self::Host(p) => TIER_HOST_BIT | p,
        }
    }
}

/// Levels of the VRAM pages outside `busy` that may leave.
fn levels<'a>(
    loc: &'a [Option<Loc>],
    busy: [&'a [u32]; 2],
    priority: &'a [u8],
) -> impl Fn(u32) -> Option<u8> + 'a {
    move |p| match loc.get(p as usize).copied().flatten() {
        Some(Loc::Vram(_)) if !busy.iter().any(|b| b.contains(&p)) => {
            Some(priority.get(p as usize).copied().unwrap_or(EVICT_COLD))
        }
        _ => None,
    }
}

/// Maps logical pool pages to VRAM or host KV pages.
struct TierMap {
    loc: Vec<Option<Loc>>,
    vram_free: Vec<u32>,
    host_free: Vec<u32>,
    flights: Flights,
    policy: Box<dyn Tiering>,
    vram_cap: usize,
    host_cap: usize,
    table_stale: bool,
}

impl TierMap {
    fn new(
        index_pages: usize,
        vram_pages: usize,
        host_pages: usize,
        policy: Box<dyn Tiering>,
    ) -> Self {
        Self {
            loc: vec![None; index_pages],
            vram_free: (0..vram_pages as u32).rev().collect(),
            host_free: (0..host_pages as u32).rev().collect(),
            flights: Flights::default(),
            policy,
            vram_cap: vram_pages,
            host_cap: host_pages,
            table_stale: false,
        }
    }

    fn reset(&mut self) {
        self.loc.fill(None);
        self.vram_free = (0..self.vram_cap as u32).rev().collect();
        self.host_free = (0..self.host_cap as u32).rev().collect();
        self.flights = Flights::default();
        self.policy.clear();
        self.table_stale = false;
    }

    fn release(&mut self, freed: &[u32]) {
        for &p in freed {
            if let Some(loc) = self.loc.get_mut(p as usize).and_then(Option::take) {
                match loc {
                    Loc::Vram(v) => self.vram_free.push(v),
                    Loc::Host(h) => self.host_free.push(h),
                    Loc::Leaving(_) => self.flights.free(p),
                }
            }
        }
        self.policy.freed(freed);
    }

    fn at(&self, p: u32) -> Option<Loc> {
        self.loc.get(p as usize).copied().flatten()
    }

    fn entry(&self, p: u32) -> u32 {
        self.at(p).map_or(0, Loc::entry)
    }

    /// Moves each copied page to its host page.
    fn land<E: From<Error>>(
        &mut self,
        move_pages: &mut impl FnMut(Move, &[(u32, u32)]) -> Result<bool, E>,
    ) -> Result<bool, E> {
        if self.flights.is_empty() {
            return Ok(false);
        }
        if !move_pages(Move::Settle, &[])? {
            return Err(Error::TierFull.into());
        }
        for leaving in self.flights.land() {
            self.vram_free.push(leaving.vram);
            match leaving.live {
                true => self.loc[leaving.page as usize] = Some(Loc::Host(leaving.host)),
                false => self.host_free.push(leaving.host),
            }
        }
        self.table_stale = true;
        Ok(true)
    }

    /// The policy's victims among VRAM pages outside `busy`.
    fn victims(&mut self, short: usize, busy: [&[u32]; 2], priority: &[u8]) -> Vec<u32> {
        let level = levels(&self.loc, busy, priority);
        self.policy.victims(short, self.host_free.len(), &level)
    }

    /// Starts demotes of `picked` pages beside the next step.
    fn depart<E: From<Error>>(
        &mut self,
        picked: Vec<u32>,
        move_pages: &mut impl FnMut(Move, &[(u32, u32)]) -> Result<bool, E>,
    ) -> Result<(), E> {
        let mut left = Vec::with_capacity(picked.len());
        let mut pairs = Vec::with_capacity(picked.len());
        let mut unused = Vec::new();
        for p in picked {
            if let Some(Loc::Vram(v)) = self.at(p) {
                if let Some(h) = self.host_free.pop() {
                    left.push(p);
                    pairs.push((v, h));
                } else {
                    unused.push(p);
                }
            }
        }
        if !unused.is_empty() {
            self.policy.restore(&unused);
        }
        if pairs.is_empty() {
            return Ok(());
        }
        match move_pages(Move::Depart, &pairs) {
            Ok(true) => {}
            res => {
                for &(_, h) in pairs.iter().rev() {
                    self.host_free.push(h);
                }
                self.policy.restore(&left);
                return match res {
                    Ok(false) => Err(Error::TierFull.into()),
                    Err(err) => Err(err),
                    Ok(true) => unreachable!(),
                };
            }
        }
        for (&p, &(v, h)) in left.iter().zip(&pairs) {
            self.loc[p as usize] = Some(Loc::Leaving(v));
            self.flights.depart(p, v, h);
        }
        Ok(())
    }

    fn ensure_vram<E: From<Error>>(
        &mut self,
        alloc_pages: &[u32],
        write_pages: &[u32],
        priority: &[u8],
        move_pages: &mut impl FnMut(Move, &[(u32, u32)]) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let _ = self.land(move_pages)?;
        let mut fresh = Vec::new();
        let mut to_promote = Vec::new();
        for &p in alloc_pages.iter().chain(write_pages) {
            if self.at(p).is_none() && !fresh.contains(&p) {
                fresh.push(p);
            }
        }
        for &p in write_pages {
            if let Some(Loc::Host(h)) = self.at(p)
                && !to_promote.iter().any(|&(q, _)| q == p)
            {
                to_promote.push((p, h));
            }
        }
        let keep = self.policy.reserve(fresh.len() + to_promote.len());
        let rank = |p: u32| priority.get(p as usize).copied().unwrap_or(EVICT_COLD);
        let mut host = Vec::new();
        for (idx, at) in self.loc.iter().enumerate() {
            let p = idx as u32;
            if matches!(at, Some(Loc::Host(_))) && !write_pages.contains(&p) {
                host.push((p, rank(p)));
            }
        }
        // Promoted pages leave the reserve free.
        let room = Room {
            need: fresh.len() + to_promote.len() + keep,
            vram_free: self.vram_free.len(),
            host_free: self.host_free.len(),
        };
        let promoted = {
            let level = levels(&self.loc, [write_pages, &[]], priority);
            self.policy.promotes(room, &level, &host)
        };
        for p in promoted {
            if let Some(Loc::Host(h)) = self.at(p) {
                to_promote.push((p, h));
            }
        }
        let need = fresh.len() + to_promote.len();
        if self.vram_free.len() < need {
            let short = need - self.vram_free.len();
            let picked = self.victims(short, [write_pages, &[]], priority);
            let mut victims = Vec::with_capacity(picked.len());
            for p in picked {
                if let Some(Loc::Vram(v)) = self.at(p) {
                    victims.push((p, v));
                }
            }
            let pages: Vec<u32> = victims.iter().map(|&(p, _)| p).collect();
            if self.vram_free.len() + victims.len() < need || self.host_free.len() < victims.len() {
                self.policy.restore(&pages);
                return Err(Error::TierFull.into());
            }
            if !victims.is_empty() {
                let mut pairs = Vec::with_capacity(victims.len());
                for &(_, v) in &victims {
                    let h = self.host_free.pop().expect("checked host_free");
                    pairs.push((v, h));
                }
                match move_pages(Move::Demote, &pairs) {
                    Ok(true) => {}
                    res => {
                        for &(_, h) in pairs.iter().rev() {
                            self.host_free.push(h);
                        }
                        self.policy.restore(&pages);
                        return match res {
                            Ok(false) => Err(Error::TierFull.into()),
                            Err(err) => Err(err),
                            Ok(true) => unreachable!(),
                        };
                    }
                }
                for (&(p, v), &(_, h)) in victims.iter().zip(&pairs) {
                    self.loc[p as usize] = Some(Loc::Host(h));
                    self.vram_free.push(v);
                }
                self.table_stale = true;
            }
        }
        if !to_promote.is_empty() {
            if self.vram_free.len() < to_promote.len() {
                return Err(Error::TierFull.into());
            }
            let mut pairs = Vec::with_capacity(to_promote.len());
            for &(_, h) in &to_promote {
                let v = self.vram_free.pop().expect("checked vram_free");
                pairs.push((v, h));
            }
            match move_pages(Move::Promote, &pairs) {
                Ok(true) => {}
                res => {
                    for &(v, _) in pairs.iter().rev() {
                        self.vram_free.push(v);
                    }
                    return match res {
                        Ok(false) => Err(Error::TierFull.into()),
                        Err(err) => Err(err),
                        Ok(true) => unreachable!(),
                    };
                }
            }
            for (&(p, _), &(v, _)) in to_promote.iter().zip(&pairs) {
                self.loc[p as usize] = Some(Loc::Vram(v));
                self.policy.placed(p);
            }
            self.table_stale = true;
        }
        for p in fresh {
            let v = self.vram_free.pop().ok_or(Error::TierFull)?;
            self.loc[p as usize] = Some(Loc::Vram(v));
            self.policy.placed(p);
        }
        let short = keep.saturating_sub(self.vram_free.len());
        let depart = if short > 0 {
            // This step uses its new and promoted pages.
            let mut placed = alloc_pages.to_vec();
            placed.extend(to_promote.iter().map(|&(p, _)| p));
            let picked = self.victims(short, [write_pages, &placed], priority);
            self.depart(picked, move_pages)
        } else {
            Ok(())
        };
        // Slower ranks still read the promoted host pages.
        self.host_free.extend(to_promote.iter().map(|&(_, h)| h));
        depart?;
        Ok(std::mem::take(&mut self.table_stale))
    }
}

/// One page table with a dirty entry range per slot.
#[derive(Clone)]
struct Table {
    entries: Vec<u32>,
    dirty: Vec<Range<usize>>,
    width: usize,
}

impl Table {
    fn new(entries: Vec<u32>, slots: usize) -> Self {
        let width = entries.len() / slots;
        Self {
            entries,
            dirty: vec![0..width; slots],
            width,
        }
    }

    fn mark(&mut self, s: usize, add: Range<usize>) {
        let cur = &mut self.dirty[s];
        if cur.start >= cur.end {
            *cur = add;
        } else {
            *cur = cur.start.min(add.start)..cur.end.max(add.end);
        }
    }

    /// Sets each entry to `want(index)` and marks changes.
    fn fill(&mut self, want: impl Fn(usize) -> u32) {
        for s in 0..self.dirty.len() {
            let base = s * self.width;
            let mut lo = self.width;
            let mut hi = 0;
            for i in 0..self.width {
                let value = want(base + i);
                if self.entries[base + i] != value {
                    self.entries[base + i] = value;
                    lo = lo.min(i);
                    hi = i + 1;
                }
            }
            if lo < hi {
                self.mark(s, lo..hi);
            }
        }
    }

    fn set(&mut self, s: usize, pages: &[u32]) {
        let lane = &mut self.entries[s * self.width..][..pages.len()];
        let mut lo = pages.len();
        let mut hi = 0;
        for (i, (&old, &new)) in lane.iter().zip(pages).enumerate() {
            if old != new {
                lo = lo.min(i);
                hi = i + 1;
            }
        }
        if lo < hi {
            lane[lo..hi].copy_from_slice(&pages[lo..hi]);
            self.mark(s, lo..hi);
        }
    }

    fn pending<'a>(&'a self, base: usize, out: &mut Vec<(u32, &'a [u32])>) {
        for (s, range) in self.dirty.iter().enumerate() {
            if range.start < range.end {
                let start = s * self.width + range.start;
                let end = s * self.width + range.end;
                out.push(((base + start) as u32, &self.entries[start..end]));
            }
        }
    }

    fn apply(&mut self, start: usize, values: &[u32]) {
        let end = start + values.len();
        if values.is_empty() || end > self.entries.len() || self.entries[start..end] == values[..] {
            return;
        }
        self.entries[start..end].copy_from_slice(values);
        let mut pos = start;
        while pos < end {
            let s = pos / self.width;
            let lo = pos % self.width;
            let stop = ((s + 1) * self.width).min(end);
            self.mark(s, lo..lo + (stop - pos));
            pos = stop;
        }
    }

    fn take_dirty(&mut self) -> Vec<(usize, Vec<u8>)> {
        let mut out = Vec::new();
        for (s, range) in self.dirty.iter_mut().enumerate() {
            if range.start >= range.end {
                continue;
            }
            let r = std::mem::replace(range, 0..0);
            let start = s * self.width + r.start;
            let end = s * self.width + r.end;
            let bytes: Vec<u8> = self.entries[start..end]
                .iter()
                .flat_map(|p| p.to_le_bytes())
                .collect();
            out.push((start * 4, bytes));
        }
        out
    }
}

/// A snapshot of the page tables changed by `Lanes::set`.
pub struct LanesSnapshot {
    table: Table,
    index_table: Option<Table>,
}

/// Each slot's lane names its pages, in order.
pub struct Lanes {
    /// Rows per page.
    pub page: usize,
    /// Physical pages in the KV VRAM pool.
    pool: usize,
    /// Physical pages in the split index VRAM pool, or zero.
    index_pool: usize,
    table: Table,
    index_table: Option<Table>,
    tier: Option<TierMap>,
}

impl Lanes {
    /// Captures the page tables before a transactional page update.
    pub fn snapshot(&self) -> LanesSnapshot {
        LanesSnapshot {
            table: self.table.clone(),
            index_table: self.index_table.clone(),
        }
    }

    /// Restores a snapshot captured by `snapshot`.
    pub fn restore(&mut self, snapshot: LanesSnapshot) {
        self.table = snapshot.table;
        self.index_table = snapshot.index_table;
    }

    /// Page table for `slots`, backed by `pool` physical pages.
    pub fn new(page: usize, entries: usize, slots: usize, pool: usize) -> Self {
        let pool = pool.max(1);
        let table = match slots > 1 && pool < entries {
            true => vec![0; entries],
            false => (0..entries as u32).collect(),
        };
        Self {
            page,
            pool,
            index_pool: 0,
            table: Table::new(table, slots),
            index_table: None,
            tier: None,
        }
    }

    /// Split page tables for sparse KV and dense index.
    pub fn new_split(
        page: usize,
        entries: usize,
        slots: usize,
        kv_pool: usize,
        index_pool: usize,
    ) -> Self {
        let mut out = Self::new(page, entries, slots, kv_pool);
        out.index_pool = index_pool.max(1);
        out.index_table = Some(Table::new(vec![0; entries], slots));
        out
    }

    /// Whether dense index keys have a separate VRAM pool.
    pub fn split(&self) -> bool {
        self.index_table.is_some()
    }

    /// Whether `TIER_HOST` mapping is active.
    pub fn tiered(&self) -> bool {
        self.tier.is_some()
    }

    /// Physical VRAM page backing logical `page`, if resident in VRAM.
    pub fn vram_page(&self, page: u32) -> Option<u32> {
        match &self.tier {
            None => Some(page),
            Some(t) => match t.at(page) {
                Some(Loc::Vram(v) | Loc::Leaving(v)) => Some(v),
                _ => None,
            },
        }
    }

    /// Enables `TIER_HOST` mapping backed by `host_pages` pinned host pages.
    pub fn enable_tier(&mut self, host_pages: usize, policy: Box<dyn Tiering>) {
        if self.pool > 0 && host_pages > 0 {
            let cap = self.tier_cap(host_pages);
            self.tier = Some(TierMap::new(cap, self.pool, host_pages, policy));
        }
    }

    /// The tier policy's level for a lane's page.
    pub fn class(&self, spot: Spot, slots: usize) -> u8 {
        let load = Load {
            pages: self.pool,
            slots,
        };
        self.tier
            .as_ref()
            .map_or(EVICT_COLD, |t| t.policy.class(spot, load))
    }

    /// Maximum logical pages `TIER_HOST` can expose.
    pub fn tier_limit(&self) -> usize {
        if self.index_pool > 0 {
            self.index_pool
        } else {
            self.table.entries.len()
        }
    }

    /// Logical page capacity with `vram_pages` and `host_pages`.
    pub fn tier_cap_for(&self, vram_pages: usize, host_pages: usize) -> usize {
        let limit = self.tier_limit();
        if host_pages >= limit {
            limit
        } else {
            let slots = self.table.dirty.len();
            limit.min(vram_pages + host_pages.saturating_sub(slots))
        }
    }

    /// Logical page capacity with `host_pages` pinned host pages.
    pub fn tier_cap(&self, host_pages: usize) -> usize {
        self.tier_cap_for(self.pool, host_pages)
    }

    /// Physical pages in the KV VRAM pool.
    pub fn kv_pages(&self) -> usize {
        self.pool
    }

    /// Physical pages in the pinned host KV pool, or zero.
    pub fn host_pages(&self) -> usize {
        self.tier.as_ref().map_or(0, |t| t.host_cap)
    }

    /// Physical pages in the logical pool.
    pub fn pages(&self) -> usize {
        match &self.tier {
            Some(t) => self.tier_cap(t.host_cap),
            None => self.pool,
        }
    }

    /// Updates physical pool size after a dynamic KV resize.
    pub fn set_pool(&mut self, pool: usize) {
        self.pool = pool.max(1);
    }

    /// Whether slots share fewer physical pages than full capacity.
    pub fn shared(&self) -> bool {
        self.pool < self.table.entries.len() || self.index_table.is_some()
    }

    /// Resets the table to its initial page map.
    pub fn reset(&mut self) {
        if let Some(t) = &mut self.tier {
            t.reset();
        }
        if let Some(idx) = &mut self.index_table {
            idx.fill(|_| 0);
        }
        let multi = self.table.dirty.len() > 1;
        let shared = (multi && self.pool < self.table.entries.len())
            || self.index_table.is_some()
            || self.tier.is_some();
        self.table.fill(|i| if shared { 0 } else { i as u32 });
    }

    /// Maps slot zero linearly across the pool. Returns usable rows.
    pub fn map_solo(&mut self) -> usize {
        self.reset();
        let count = self.pool.min(self.table.width);
        if let Some(t) = &mut self.tier {
            for p in 0..count {
                if let (Some(slot), Some(v)) = (t.loc.get_mut(p), t.vram_free.pop()) {
                    *slot = Some(Loc::Vram(v));
                }
            }
        }
        let pages: Vec<u32> = (0..count as u32).collect();
        self.set(0, &pages);
        count * self.page
    }

    /// Releases freed pool pages from the host-tier map.
    pub fn release_freed(&mut self, freed: &[u32]) {
        if let Some(t) = &mut self.tier {
            t.release(freed);
        }
    }

    /// Ensures written pages live in VRAM, demoting lower-priority pages.
    pub fn ensure_vram<E: From<Error>>(
        &mut self,
        alloc_pages: &[u32],
        write_pages: &[u32],
        priority: &[u8],
        move_pages: &mut impl FnMut(Move, &[(u32, u32)]) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let Some(t) = &mut self.tier else {
            return Ok(false);
        };
        t.ensure_vram(alloc_pages, write_pages, priority, move_pages)
    }

    /// Writes a slot's pages into KV and index tables.
    pub fn set(&mut self, slot: u32, pages: &[u32]) {
        let s = slot as usize;
        if let Some(idx) = &mut self.index_table {
            idx.set(s, pages);
        }
        match &self.tier {
            Some(t) => {
                let entries: Vec<u32> = pages.iter().map(|&p| t.entry(p)).collect();
                self.table.set(s, &entries);
            }
            None => self.table.set(s, pages),
        }
    }

    /// Dirty patches to broadcast. Index table entries follow KV entries.
    pub fn pending(&self) -> Vec<(u32, &[u32])> {
        let mut out = Vec::new();
        self.table.pending(0, &mut out);
        if let Some(idx) = &self.index_table {
            idx.pending(self.table.entries.len(), &mut out);
        }
        out
    }

    /// Applies rank 0's patches to the local tables.
    pub fn apply(&mut self, patches: &[(u32, Vec<u32>)]) {
        let len = self.table.entries.len();
        for (offset, values) in patches {
            let start = *offset as usize;
            match (start.checked_sub(len), &mut self.index_table) {
                (None, _) => self.table.apply(start, values),
                (Some(at), Some(idx)) => idx.apply(at, values),
                (Some(_), None) => {}
            }
        }
    }

    /// Dirty KV table `(byte_offset, bytes)` slices to upload.
    pub fn take_dirty(&mut self) -> Vec<(usize, Vec<u8>)> {
        self.table.take_dirty()
    }

    /// Dirty index table `(byte_offset, bytes)` slices to upload.
    pub fn take_index_dirty(&mut self) -> Vec<(usize, Vec<u8>)> {
        self.index_table
            .as_mut()
            .map_or_else(Vec::new, Table::take_dirty)
    }

    /// Authoritative page-table slice for `slot`.
    pub fn slot_entries(&self, slot: u32) -> &[u32] {
        let w = self.table.width;
        let base = slot as usize * w;
        self.table.entries.get(base..base + w).unwrap_or(&[])
    }
}

/// Segment-safe layer-major remote KV offset map.
pub struct RemoteLayout {
    layers: std::collections::HashMap<u32, (u64, usize, u64)>,
    span: u64,
    pages: usize,
}

impl RemoteLayout {
    /// Builds remote byte offsets for `(index, pbytes)` layers within `cap`.
    pub fn build(layers_in: &[(u32, usize)], pages: usize, span: u64, cap: u64) -> Option<Self> {
        if pages == 0 || span == 0 || layers_in.is_empty() {
            return None;
        }
        let mut ordered = layers_in.to_vec();
        ordered.sort_unstable_by_key(|&(i, _)| i);
        let mut layers = std::collections::HashMap::with_capacity(ordered.len());
        let mut cur = 0u64;
        for (index, pbytes) in ordered {
            let pb = pbytes as u64;
            if pb == 0 || pb > span {
                return None;
            }
            let per_seg = span / pb;
            let full = (pages as u64).checked_mul(pb)?;
            let base = if full <= span {
                if (cur % span) + full > span {
                    cur = cur.checked_next_multiple_of(span)?;
                }
                let b = cur;
                cur = cur.checked_add(full)?;
                b
            } else {
                cur = cur.checked_next_multiple_of(span)?;
                let b = cur;
                cur = cur.checked_add((pages as u64).div_ceil(per_seg).checked_mul(span)?)?;
                b
            };
            if cur > cap {
                return None;
            }
            layers.insert(index, (base, pbytes, per_seg));
        }
        Some(Self {
            layers,
            span,
            pages,
        })
    }

    pub fn pbytes(&self, index: u32) -> Option<usize> {
        self.layers.get(&index).map(|&(_, pb, _)| pb)
    }

    pub fn offset(&self, index: u32, page: u32) -> Option<(u64, usize)> {
        let &(base, pbytes, per_seg) = self.layers.get(&index)?;
        let p = page as u64;
        if p as usize >= self.pages {
            return None;
        }
        let off = if (self.pages as u64).saturating_mul(pbytes as u64) <= self.span {
            base + p * pbytes as u64
        } else {
            base + (p / per_seg) * self.span + (p % per_seg) * pbytes as u64
        };
        Some((off, pbytes))
    }

    /// Coalesces adjacent `(local_off, remote_page)` runs within segments.
    pub fn coalesced_ops(
        &self,
        index: u32,
        pairs: &[(usize, u32)],
    ) -> Option<Vec<(usize, u64, usize)>> {
        let mut out: Vec<(usize, u64, usize)> = Vec::with_capacity(pairs.len());
        for &(lo, rp) in pairs {
            let (roff, len) = self.offset(index, rp)?;
            if let Some(last) = out.last_mut()
                && last.0 + last.2 == lo
                && last.1 + last.2 as u64 == roff
                && (last.1 / self.span) == (roff / self.span)
            {
                last.2 += len;
            } else {
                out.push((lo, roff, len));
            }
        }
        Some(out)
    }

    /// Plans deduplicated sparse remote row reads and rewritten `stage_ids`.
    pub fn plan_sparse(&self, q: &SparseQuery<'_>) -> Option<SparseRowPlan> {
        let pbytes = self.pbytes(q.index)?;
        if q.page_rows == 0 || !q.page_rows.is_power_of_two() || !pbytes.is_multiple_of(q.page_rows)
        {
            return None;
        }
        let row_bytes = pbytes / q.page_rows;
        let shift = q.page_rows.trailing_zeros();
        let row_mask = (q.page_rows as u32) - 1;
        let total = q.rows.checked_mul(q.picks)?;
        let mut stage_ids = vec![u32::MAX; total];
        let mut refs: Vec<(usize, u64)> = Vec::new();
        let mut uniq: Vec<u64> = Vec::new();
        for r in 0..q.rows {
            let slot = *q.slots.get(r)?;
            let pos = *q.positions.get(r)?;
            let pt =
                q.pt.iter()
                    .find(|(s, _)| *s == slot)
                    .map_or(&[][..], |(_, e)| e.as_slice());
            let (from, to, tree) = match q.vis {
                SparseVis::Window {
                    before,
                    after,
                    keys,
                } => {
                    let from = pos.saturating_sub(before);
                    let to = if pos.saturating_add(after) < keys {
                        pos + after + 1
                    } else {
                        keys
                    };
                    (from, to, None)
                }
                SparseVis::Tree {
                    back_win,
                    keys,
                    meta,
                } => {
                    let from = if back_win < u32::MAX && pos > back_win {
                        pos - back_win
                    } else {
                        0
                    };
                    let base = *meta.get(r * 3)?;
                    let lo = *meta.get(r * 3 + 1)? as u64;
                    let hi = *meta.get(r * 3 + 2)? as u64;
                    (from, keys, Some((base, lo | (hi << 32))))
                }
            };
            let row_off = r * q.picks;
            for p in 0..q.picks {
                let idx = row_off + p;
                let c = *q.ids.get(idx)?;
                if c < from || c >= to || c >= 0x8000_0000 {
                    continue;
                }
                if let Some((base, anc)) = tree
                    && c >= base
                {
                    let off = c - base;
                    if off >= 64 || ((anc >> off) & 1) == 0 {
                        continue;
                    }
                }
                let e = pt.get((c >> shift) as usize).copied().unwrap_or(0);
                if (e & TIER_HOST_BIT) == 0 {
                    stage_ids[idx] = c;
                } else {
                    let key = (((e & !TIER_HOST_BIT) as u64) << shift) | ((c & row_mask) as u64);
                    refs.push((idx, key));
                    uniq.push(key);
                }
            }
        }
        if uniq.is_empty() {
            return Some(SparseRowPlan {
                stage_ids,
                stage_rows: 0,
                row_bytes,
                ops: Vec::new(),
            });
        }
        uniq.sort_unstable();
        uniq.dedup();
        let mut slot_map: Vec<u32> = Vec::with_capacity(uniq.len());
        let mut ops: Vec<(usize, u64, usize)> = Vec::with_capacity(uniq.len());
        let mut cur_slot = 0usize;
        let max_gap_bytes = q.max_gap.saturating_mul(row_bytes) as u64;
        for &key in &uniq {
            let rp = (key >> shift) as u32;
            let in_page = (key & row_mask as u64) as usize;
            let (poff, _) = self.offset(q.index, rp)?;
            let roff = poff + (in_page * row_bytes) as u64;
            if let Some(last) = ops.last_mut()
                && (last.1 / self.span) == (roff / self.span)
                && roff >= last.1 + last.2 as u64
                && roff - (last.1 + last.2 as u64) <= max_gap_bytes
                && ((roff - (last.1 + last.2 as u64)) as usize).is_multiple_of(row_bytes)
            {
                let gap = (roff - (last.1 + last.2 as u64)) as usize;
                cur_slot += gap / row_bytes;
                last.2 += gap + row_bytes;
            } else {
                ops.push((q.kv_base + cur_slot * row_bytes, roff, row_bytes));
            }
            slot_map.push(cur_slot as u32);
            cur_slot += 1;
        }
        for (idx, key) in refs {
            let i = uniq.binary_search(&key).expect("collected");
            stage_ids[idx] = 0x8000_0000 | slot_map[i];
        }
        Some(SparseRowPlan {
            stage_ids,
            stage_rows: cur_slot,
            row_bytes,
            ops,
        })
    }
}

/// Visibility rules for sparse remote row selection.
pub enum SparseVis<'a> {
    Window {
        before: u32,
        after: u32,
        keys: u32,
    },
    Tree {
        back_win: u32,
        keys: u32,
        meta: &'a [u32],
    },
}

/// Inputs for planning one layer's sparse remote row reads.
pub struct SparseQuery<'a> {
    pub index: u32,
    pub page_rows: usize,
    pub rows: usize,
    pub picks: usize,
    pub ids: &'a [u32],
    pub slots: &'a [u32],
    pub positions: &'a [u32],
    pub vis: SparseVis<'a>,
    pub pt: &'a [(u32, Vec<u32>)],
    pub kv_base: usize,
    pub max_gap: usize,
}

/// CPU-planned sparse remote row fetch for one attention layer.
pub struct SparseRowPlan {
    pub stage_ids: Vec<u32>,
    pub stage_rows: usize,
    pub row_bytes: usize,
    pub ops: Vec<(usize, u64, usize)>,
}

/// Compacts active remote page-table entries to dense `0..m` indices.
pub fn compact_remote_table(slots: &[(u32, &[u32], usize)]) -> (Vec<u32>, Vec<(u32, Vec<u32>)>) {
    let mut ids: Vec<u32> = Vec::new();
    for &(_, entries, used) in slots {
        for &e in entries.iter().take(used) {
            if (e & TIER_HOST_BIT) != 0 {
                ids.push(e & !TIER_HOST_BIT);
            }
        }
    }
    if ids.is_empty() {
        return (Vec::new(), Vec::new());
    }
    ids.sort_unstable();
    ids.dedup();
    let mut updates = Vec::with_capacity(slots.len());
    for &(slot, entries, used) in slots {
        let mut out = entries[..used.min(entries.len())].to_vec();
        for e in &mut out {
            if (*e & TIER_HOST_BIT) != 0 {
                let h = *e & !TIER_HOST_BIT;
                let idx = ids.binary_search(&h).expect("collected above") as u32;
                *e = TIER_HOST_BIT | idx;
            }
        }
        updates.push((slot, out));
    }
    (ids, updates)
}
