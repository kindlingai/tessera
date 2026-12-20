//! Process-wide byte ledger shared across live runners.

use std::sync::{Mutex, OnceLock};

struct Entries {
    /// Live `(backend, bytes)` by slot, `None` when released.
    slots: Vec<Option<(&'static str, u64)>>,
    /// Free slot indices for reuse.
    free: Vec<usize>,
}

fn global() -> &'static Mutex<Entries> {
    static LEDGER: OnceLock<Mutex<Entries>> = OnceLock::new();
    LEDGER.get_or_init(|| {
        Mutex::new(Entries {
            slots: Vec::new(),
            free: Vec::new(),
        })
    })
}

fn intern(backend: &str) -> &'static str {
    match backend {
        "host" => "host",
        "cuda" => "cuda",
        "rocm" => "rocm",
        "metal" => "metal",
        "intel" => "intel",
        _ => "other",
    }
}

/// One live runner's reservation in the process-wide byte ledger.
pub struct Lease {
    id: usize,
    backend: &'static str,
}

impl Lease {
    /// Claims a ledger slot on `backend` for a live runner.
    pub fn claim(backend: &str) -> Self {
        let backend = intern(backend);
        let mut g = global().lock().unwrap_or_else(|e| e.into_inner());
        let id = match g.free.pop() {
            Some(at) => {
                g.slots[at] = Some((backend, 0));
                at
            }
            None => {
                g.slots.push(Some((backend, 0)));
                g.slots.len() - 1
            }
        };
        Self { id, backend }
    }

    /// Updates this runner's reserved bytes.
    pub fn set(&self, bytes: u64) {
        let mut g = global().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(self.id) {
            *slot = Some((self.backend, bytes));
        }
    }

    /// Bytes reserved by other live runners on this backend.
    pub fn others(&self) -> u64 {
        let g = global().lock().unwrap_or_else(|e| e.into_inner());
        let mut sum = 0u64;
        for (i, slot) in g.slots.iter().enumerate() {
            if i != self.id
                && let Some((be, bytes)) = *slot
                && be == self.backend
            {
                sum = sum.saturating_add(bytes);
            }
        }
        sum
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut g = global().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(self.id) {
            *slot = None;
            g.free.push(self.id);
        }
    }
}
