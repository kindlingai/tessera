//! Host memory pressure and other users of a GPU.

use std::fmt::Write;

/// How hard the OS works to find free memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Normal,
    High,
    Critical,
}

/// Host memory pressure, with the numbers behind its level.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Memory {
    pub level: Option<Level>,
    /// PSI `some` and `full` avg10, in percent.
    pub stall: Option<[f64; 2]>,
    /// Pages swapped out while sampled, without PSI.
    pub swapped: Option<u64>,
    /// Bytes free without swapping.
    pub available: Option<u64>,
}

/// One other process on the same device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Process {
    pub pid: u32,
    pub name: Option<String>,
}

/// One look at the machine. `None` is unknown.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub memory: Memory,
    pub others: Option<Vec<Process>>,
}

/// A device that may share the machine with other work.
pub trait Pressure {
    /// Other processes on this device, without this one.
    fn others(&self) -> Option<Vec<Process>> {
        None
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            memory: memory(),
            others: self.others(),
        }
    }
}

/// A device whose backend cannot list other users.
pub struct Unshared;
impl Pressure for Unshared {}

impl Snapshot {
    /// One line per problem, none when normal or unknown.
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        let level = self.memory.level.unwrap_or(Level::Normal);
        if level > Level::Normal {
            let word = if level == Level::Critical {
                "critical"
            } else {
                "high"
            };
            let why = self.memory.reason();
            out.push(format!(
                "warning: memory pressure is {word}{why}; load may be slow"
            ));
        }
        if let Some(others) = self.others.as_deref().filter(|o| !o.is_empty()) {
            let (noun, verb) = match others.len() {
                1 => ("process", "is"),
                _ => ("processes", "are"),
            };
            let mut list = String::new();
            for (at, p) in others.iter().enumerate() {
                let sep = if at == 0 { "" } else { ", " };
                let _ = write!(list, "{sep}{}", p.pid);
                if let Some(name) = &p.name {
                    let _ = write!(list, " {name}");
                }
            }
            let n = others.len();
            out.push(format!(
                "warning: {n} other {noun} {verb} using this GPU (pids {list}); \
                 load and first compile may be slow"
            ));
        }
        out
    }
}

impl Memory {
    /// The numbers behind the level, in parentheses.
    fn reason(&self) -> String {
        let mut parts = Vec::new();
        if let Some([some, full]) = self.stall {
            parts.push(format!("PSI some {some:.0}%, full {full:.0}%"));
        }
        if let Some(pages) = self.swapped {
            parts.push(format!("{pages} pages swapped out"));
        }
        if let Some(bytes) = self.available {
            parts.push(format!("{:.1} GB available", bytes as f64 / 1e9));
        }
        match parts.is_empty() {
            true => String::new(),
            false => format!(" ({})", parts.join(", ")),
        }
    }
}

/// `some` and `full` avg10 from `/proc/pressure/memory` text.
pub(crate) fn psi_stall(text: &str) -> Option<[f64; 2]> {
    let avg10 = |kind: &str| {
        let line = text.lines().find_map(|l| l.strip_prefix(kind))?;
        let field = line
            .split_whitespace()
            .find_map(|f| f.strip_prefix("avg10="))?;
        field.parse::<f64>().ok()
    };
    Some([avg10("some ")?, avg10("full ")?])
}

/// The level PSI stall shows, after Android's lmkd defaults.
pub(crate) fn psi_level([some, full]: [f64; 2]) -> Level {
    // lmkd: 700 ms per 1 s fully stalled is critical.
    if full >= 70.0 {
        return Level::Critical;
    }
    // lmkd: 70 ms per 1 s partly stalled is pressure.
    if full > 0.0 || some >= 7.0 {
        return Level::High;
    }
    Level::Normal
}

/// The level `kern.memorystatus_vm_pressure_level` names.
pub(crate) fn darwin_level(raw: u64) -> Option<Level> {
    match raw {
        1 => Some(Level::Normal),
        2 => Some(Level::High),
        4 => Some(Level::Critical),
        _ => None,
    }
}

/// One `/proc/vmstat` counter, by name.
pub(crate) fn vmstat(text: &str, name: &str) -> Option<u64> {
    let line = text
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))?;
    line.trim().parse().ok()
}

/// Host memory pressure now.
pub fn memory() -> Memory {
    let available = Some(crate::platform::host_available()).filter(|&b| b > 0);
    if let Some(level) = darwin_level(darwin_raw()) {
        let level = Some(level);
        return Memory {
            level,
            available,
            ..Memory::default()
        };
    }
    let psi = std::fs::read_to_string("/proc/pressure/memory").ok();
    if let Some(stall) = psi.as_deref().and_then(psi_stall) {
        let (level, stall) = (Some(psi_level(stall)), Some(stall));
        return Memory {
            level,
            stall,
            swapped: None,
            available,
        };
    }
    let swapped = swap_delta();
    Memory {
        level: swapped.map(|p| if p > 0 { Level::High } else { Level::Normal }),
        stall: None,
        swapped,
        available,
    }
}

/// `kern.memorystatus_vm_pressure_level`, or zero off macOS.
fn darwin_raw() -> u64 {
    #[cfg(target_os = "macos")]
    return crate::platform::sysctl(c"kern.memorystatus_vm_pressure_level");
    #[cfg(not(target_os = "macos"))]
    0
}

/// Pages swapped out over lmkd's 1 s PSI window.
fn swap_delta() -> Option<u64> {
    let read = || vmstat(&std::fs::read_to_string("/proc/vmstat").ok()?, "pswpout");
    let before = read()?;
    std::thread::sleep(std::time::Duration::from_secs(1));
    Some(read()?.saturating_sub(before))
}
