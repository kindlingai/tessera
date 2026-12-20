//! Process-wide byte ledger shared across live runners.

use crate::Error;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Default)]
struct Entries {
    /// Live `(backend, bytes)` by slot, `None` when released.
    slots: Vec<Option<(&'static str, u64)>>,
    /// Free slot indices for reuse.
    free: Vec<usize>,
}

/// Shared reservation ledger keyed by backend.
#[derive(Default)]
pub struct Ledger {
    inner: Mutex<Entries>,
}

fn global() -> Arc<Ledger> {
    static LEDGER: OnceLock<Arc<Ledger>> = OnceLock::new();
    Arc::clone(LEDGER.get_or_init(|| Arc::new(Ledger::default())))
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

fn sum_others(g: &Entries, id: usize, backend: &'static str) -> u64 {
    let mut sum = 0u64;
    for (i, slot) in g.slots.iter().enumerate() {
        if i != id
            && let Some((be, bytes)) = *slot
            && be == backend
        {
            sum = sum.saturating_add(bytes);
        }
    }
    sum
}

impl Ledger {
    /// Claims a slot on `backend` in this ledger.
    pub fn claim(self: &Arc<Self>, backend: &str) -> Lease {
        let backend = intern(backend);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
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
        Lease {
            ledger: Arc::clone(self),
            id,
            backend,
        }
    }
}

/// One live runner's reservation in the byte ledger.
pub struct Lease {
    ledger: Arc<Ledger>,
    id: usize,
    backend: &'static str,
}

impl Lease {
    /// Claims a slot on `backend` in the global ledger.
    pub fn claim(backend: &str) -> Self {
        global().claim(backend)
    }

    /// Updates this runner's reserved bytes.
    pub fn set(&self, bytes: u64) {
        let mut g = self.ledger.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(self.id) {
            *slot = Some((self.backend, bytes));
        }
    }

    /// Bytes currently reserved by this runner.
    pub fn get(&self) -> u64 {
        let g = self.ledger.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.slots
            .get(self.id)
            .and_then(|s| s.map(|(_, b)| b))
            .unwrap_or(0)
    }

    /// Atomically checks `budget` and raises this slot to `bytes`.
    pub fn try_reserve(&self, bytes: u64, budget: Option<u64>) -> Result<u64, Error> {
        let mut g = self.ledger.inner.lock().unwrap_or_else(|e| e.into_inner());
        let others = sum_others(&g, self.id, self.backend);
        if let Some(limit) = budget {
            let planned = bytes.saturating_add(others);
            if planned > limit {
                return Err(Error::OverBudget {
                    planned,
                    budget: limit,
                });
            }
        }
        let slot = &mut g.slots[self.id];
        let prev = slot.map_or(0, |(_, b)| b);
        *slot = Some((self.backend, prev.max(bytes)));
        Ok(prev)
    }

    /// Bytes reserved by other live runners on this backend.
    pub fn others(&self) -> u64 {
        let g = self.ledger.inner.lock().unwrap_or_else(|e| e.into_inner());
        sum_others(&g, self.id, self.backend)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut g = self.ledger.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(self.id) {
            *slot = None;
            g.free.push(self.id);
        }
    }
}
