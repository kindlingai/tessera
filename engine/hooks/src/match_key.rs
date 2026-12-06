use crate::VisualPrompt;
use sha2::{Digest, Sha256};

/// Builds match-only keys for retained rows.
pub fn match_key(tokens: &[u32], visual: Option<&VisualPrompt>) -> Option<Vec<u128>> {
    let mut key: Vec<u128> = tokens.iter().copied().map(u128::from).collect();
    let Some(visual) = visual else {
        return Some(key);
    };
    if visual.hidden == 0 || visual.spans.is_empty() {
        return None;
    }
    let mut end = 0;
    for span in &visual.spans {
        let pos = span.pos as usize;
        let len = span.len as usize;
        if pos < end || len == 0 || span.pos.checked_add(span.len).is_none() {
            return None;
        }
        end = pos.checked_add(len)?;
        if pos >= tokens.len() {
            break;
        }
        let off = (span.embed_off as usize).checked_mul(visual.hidden)?;
        let count = len.checked_mul(visual.hidden)?;
        let rows = visual.embeddings.get(off..off.checked_add(count)?)?;
        let mut hash = Sha256::new();
        hash.update(visual.hidden.to_le_bytes());
        for n in [span.len, span.grid_h, span.grid_w, span.row_stride] {
            hash.update(n.to_le_bytes());
        }
        let mut bytes = [0; 1024];
        for chunk in rows.chunks(bytes.len() / 4) {
            let buf = &mut bytes[..chunk.len() * 4];
            for (dst, value) in buf.chunks_exact_mut(4).zip(chunk) {
                dst.copy_from_slice(&value.to_bits().to_le_bytes());
            }
            hash.update(buf);
        }
        let digest = hash.finalize();
        // Tag visual rows outside the text domain.
        let tag = (u128::from_le_bytes(digest[..16].try_into().expect("digest prefix"))
            & !(u32::MAX as u128))
            | (1 << 127);
        for token in &mut key[pos..end.min(tokens.len())] {
            *token |= tag;
        }
    }
    Some(key)
}

impl crate::Kept {
    /// Keeps a slot's rows pinned for exact-tail adoption.
    pub fn finish_exact(&mut self, slot: u32, history: Vec<u32>) {
        self.finish_exact_prompt(slot, history, None, 0);
    }

    /// Keeps a slot's exact tail and optional prompt-boundary checkpoint.
    pub fn finish_exact_prompt(
        &mut self,
        slot: u32,
        history: Vec<u32>,
        prompt_len: Option<usize>,
        written: usize,
    ) {
        let snaps = prompt_len.into_iter().map(|p| (p, 0)).collect();
        self.finish_exact_snaps(slot, history, snaps, written);
    }

    /// Keeps a slot's exact tail and boundary state checkpoints.
    pub fn finish_exact_snaps(
        &mut self,
        slot: u32,
        history: Vec<u32>,
        snaps: Vec<(usize, u32)>,
        written: usize,
    ) {
        self.finish_exact_drop(slot, history, snaps, (0, written));
    }

    /// Like `finish_exact_snaps`, but the tail keys `drop` extra tokens.
    pub fn finish_exact_drop(
        &mut self,
        slot: u32,
        history: Vec<u32>,
        snaps: Vec<(usize, u32)>,
        (drop, written): (usize, usize),
    ) {
        self.finish_exact_key(
            slot,
            history.into_iter().map(u128::from).collect(),
            snaps,
            (drop, written),
        );
    }
}
