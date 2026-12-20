//! `machine`: the device and memory of this machine.

use crate::size::specs;
use serde_json::json;
use tessera_recipe::v2::{self, Bundle};
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Sink, Task};

/// Print this machine's device, memory and free memory.
#[derive(Task)]
#[task(example = "show the hardware and memory of this machine")]
pub struct Machine {}

/// Bytes as GiB, to one decimal place.
fn gb(bytes: u64) -> f64 {
    (bytes as f64 * 10.0 / (1u64 << 30) as f64).round() / 10.0
}

/// Free device bytes, aligned with `size::room`.
pub(crate) fn free_bytes(specs: &crate::size::Specs) -> Option<u64> {
    match specs.integrated {
        true => Some(crate::size::room(specs)),
        false => specs.free,
    }
}

/// Caps `m.room_bytes` to a `TESSERA_MEMORY` byte budget.
pub(crate) fn cap_room(m: &mut v2::Machine, memory: tessera_engine::Memory) {
    if let tessera_engine::Memory::Bytes(budget) = memory {
        m.room_bytes = m.room_bytes.min(budget);
    }
}

/// Builds a v2 machine description from probed hardware specs.
pub(crate) fn v2_machine(
    specs: &crate::size::Specs,
    nodes: Option<u32>,
    fabric: Option<String>,
    bundle: Option<&Bundle>,
    memory: tessera_engine::Memory,
) -> Result<v2::Machine, tessera_recipe::Error> {
    let want_backend = bundle.and_then(|b| b.spec_backend.as_deref());
    let switched = want_backend.is_some_and(|b| b != specs.backend);
    let backend = want_backend.unwrap_or(&specs.backend).to_string();
    let synth = match switched {
        true => Some(synthetic(&backend, "", None, specs.host[0])?),
        false => None,
    };
    let shares = match &synth {
        Some(s) => s.shares_host_memory,
        None => specs.integrated,
    };
    let (device_arch, device) = match switched {
        true => (String::new(), String::new()),
        false => (
            crate::source::kindling_arch(&backend, &specs.arch).into(),
            specs.name.clone(),
        ),
    };
    let nodes = nodes
        .or_else(|| bundle.and_then(|b| b.spec_count).map(|n| n as u32))
        .unwrap_or(1)
        .max(1);
    let (dev_mem, room) = match synth {
        Some(s) if s.shares_host_memory => (s.device_memory_bytes, s.room_bytes),
        _ => (specs.memory, crate::size::room(specs)),
    };
    let mut m = v2::Machine {
        backend,
        device_arch,
        device,
        nodes,
        fabric,
        shares_host_memory: shares,
        device_memory_bytes: dev_mem,
        host_memory_bytes: specs.host[0],
        room_bytes: room,
        host_room_bytes: specs.host[1],
        reserve_bytes: None,
        tesserax: crate::source::release().map(String::from),
    };
    cap_room(&mut m, memory);
    Ok(m)
}

/// A machine for `backend` with `bytes` of memory, from `resolve.js`.
pub(crate) fn synthetic(
    backend: &str,
    arch: &str,
    shares: Option<bool>,
    bytes: u64,
) -> Result<v2::Machine, tessera_recipe::Error> {
    v2::synthetic_machine(&v2::Synthetic {
        backend: backend.into(),
        device_arch: arch.into(),
        memory_gib: bytes as f64 / (1u64 << 30) as f64,
        shares_host_memory: shares,
        ..Default::default()
    })
}

impl Run<()> for Machine {
    fn run(self, _: (), sink: &mut dyn Sink) -> Result<(), Error> {
        let settings = tessera_frontend_settings::read();
        let specs = specs(&settings);
        let v2m = v2_machine(&specs, None, None, None, settings.memory)
            .map_err(crate::source::Stop::from)?;
        let classified = v2::classify(&v2m).map_err(crate::source::Stop::from)?;
        let free = free_bytes(&specs);
        sink.record(json!({
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "device": specs.name,
            "backend": specs.backend,
            "device_arch": specs.arch,
            "driver": specs.driver,
            "shares_host_memory": specs.integrated,
            "device_memory_gb": gb(specs.memory),
            "device_free_gb": free.map(gb),
            "host_memory_gb": gb(specs.host[0]),
            "host_available_gb": gb(specs.host[1]),
            "ram_step": classified.ram_step,
            "class": classified.class,
        }));
        Ok(())
    }
}

crate::task::cli_entry!("machine": Machine, crate::task::OnMachine, false);
