//! Tiered KV spill, restore, and page copy helpers for `MtpDrafter`.

use super::MtpDrafter;
use tessera_engine_hooks::Error;

impl MtpDrafter {
    /// Copies leading rows of shared KV pages on this drafter.
    pub(crate) fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error> {
        self.core
            .runner
            .copy_kept_pages(page, copies, None)?
            .then_some(())
            .ok_or(Error::RowPlace)
    }

    /// Attaches a tiered KV store to the MTP drafter.
    pub fn set_kv_store(&mut self, cfg: &tessera_kv::KvConfig) -> Result<(), Error> {
        if cfg.disabled || cfg.tiers.is_empty() {
            self.core.disk = None;
            return Ok(());
        }
        let page = self
            .core
            .lanes
            .as_ref()
            .map(|l| l.page)
            .ok_or(Error::RowPlace)?;
        let (r, n) = (self.core.runner.plan().rank, self.core.runner.plan().ranks);
        let meta = self
            .core
            .runner
            .kept_page_meta(page)
            .ok_or(Error::RowPlace)?;
        let d = tessera_kv::DiskKv::open_config(cfg, r, n, page, &meta).ok_or(Error::RowPlace)?;
        self.core.disk = Some(d.map_err(Error::Store)?);
        Ok(())
    }

    /// Spills full shifted MTP KV pages for `slot`.
    pub(crate) fn spill_kv(
        &mut self,
        kept: Option<&tessera_engine_hooks::Kept>,
        slot: u32,
        history: &[u32],
        mtp_valid: usize,
    ) {
        let n = mtp_valid.min(history.len().saturating_sub(1));
        if n == 0 {
            return;
        }
        let (Some(disk), Some(kept)) = (self.core.disk.as_mut(), kept) else {
            return;
        };
        if let Some(pages) = kept.pages(slot) {
            let pairs = disk.spill_pairs(pages, &history[1..1 + n]);
            if !pairs.is_empty() {
                let run = &mut self.core.runner;
                let _ = disk.save_pairs(&pairs, Error::Store, |p, g, b| {
                    run.download_kept_pages(p, g, b)?
                        .then_some(())
                        .ok_or(Error::RowPlace)
                });
            }
        }
    }

    /// Local MTP KV store prefix match past `skip`: `(vram_pages, hit_pages)`.
    pub(crate) fn kv_prefix_local(&self, tokens: &[u32], skip: usize) -> Option<(usize, usize)> {
        let d = self.core.disk.as_ref()?;
        if tokens.len() <= 1 {
            return Some((skip / d.page, 0));
        }
        let (vram, keys) = d.missing_keys(&tokens[1..], skip);
        Some((vram, d.prefix(&keys)))
    }

    /// Loads `count` shifted MTP KV pages past `vram` into `pages`.
    pub(crate) fn load_kv_pages(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
    ) -> Result<usize, Error> {
        let Some(disk) = self.core.disk.as_mut() else {
            return Ok(0);
        };
        let Some(shifted) = tokens.get(1..) else {
            return Ok(0);
        };
        let run = &mut self.core.runner;
        disk.load_pages_for(pages, shifted, vram, count, Error::Store, |p, g, b| {
            run.upload_kept_pages(p, g, b)?
                .then_some(())
                .ok_or(Error::RowPlace)
        })
    }
}
