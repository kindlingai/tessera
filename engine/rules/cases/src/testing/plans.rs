//! Plan checks from JSON tables. Nothing runs.

use crate::testing::case::{Graph, PinSet};
use crate::testing::test_platform;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;
use tessera_graph::DimName;
use tessera_lower::{Backend, Compute, Device, Plan, Platform, Settings, Step, kept, lower};

/// One file: graphs by name, and rows sorted by name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    graphs: BTreeMap<String, Graph>,
    plans: Vec<Row>,
}

/// Checks `want` on each graph, chip and size.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    name: String,
    graphs: Vec<String>,
    /// Names in `chips.json`.
    chips: Vec<String>,
    /// Dim name to one size or a list.
    sizes: BTreeMap<String, Sizes>,
    /// Null keeps the device pins.
    pins: Option<PinSet>,
    #[serde(default)]
    compute: Compute,
    #[serde(default)]
    knobs: Vec<String>,
    layout: Option<String>,
    want: Vec<Want>,
    /// What the row shows, if its name does not say.
    #[serde(default)]
    note: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Sizes {
    One(u64),
    Each(Vec<u64>),
}

/// Picks a step. `*` is the backend name.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Pick {
    Rule(String),
    Kernel(String),
    /// The start of a rule name or a kernel name.
    Prefix(String),
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Want {
    /// The kernel names of all steps, in order.
    Kernels(Vec<String>),
    First(Pick),
    Has(Pick),
    Lacks(Pick),
    /// The entry of the first step that `Pick` matches.
    Entry(Pick, String),
    /// Some step has this entry.
    Uses(String),
    /// A launch size of the first step that `Pick` matches.
    Size {
        of: Pick,
        at: usize,
        is: usize,
    },
}

/// A test GPU. The arch sets its matrix tiles.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chip {
    backend: String,
    arch: String,
    /// KiB of group memory.
    kib: usize,
    units: Option<usize>,
    bandwidth: Option<f64>,
    integrated: Option<bool>,
    memory_gib: Option<u64>,
}

static CHIPS: LazyLock<BTreeMap<String, Chip>> =
    LazyLock::new(|| serde_json::from_str(include_str!("chips.json")).expect("chips.json parses"));

impl Chip {
    fn platform(&self) -> Result<Platform, String> {
        let backend = Backend::named(&self.backend);
        let backend = backend.ok_or_else(|| format!("no backend named {}", self.backend))?;
        let mut p = test_platform(backend.name(), &self.arch, self.kib << 10);
        if let Some(units) = self.units {
            p.units = units;
        }
        if let Some(bandwidth) = self.bandwidth {
            p.bandwidth = bandwidth;
        }
        if let Some(integrated) = self.integrated {
            p.integrated = integrated;
        }
        if let Some(gib) = self.memory_gib {
            p.memory = gib << 30;
        }
        Ok(p)
    }
}

impl Pick {
    fn hits(&self, step: &Step, backend: &str) -> bool {
        let full = |name: &str| name.replace('*', backend);
        match self {
            Pick::Rule(rule) => step.rule == full(rule),
            Pick::Kernel(name) => step.kernel.name() == full(name),
            Pick::Prefix(start) => {
                let start = full(start);
                step.rule.starts_with(&start) || step.kernel.name().starts_with(&start)
            }
        }
    }
}

impl Want {
    fn holds(&self, plan: &Plan, backend: &str) -> bool {
        let find = |pick: &Pick| plan.steps.iter().find(|s| pick.hits(s, backend));
        match self {
            Want::Kernels(names) => {
                let got = plan.steps.iter().map(|s| s.kernel.name().to_string());
                got.eq(names.iter().map(|n| n.replace('*', backend)))
            }
            Want::First(pick) => plan.steps.first().is_some_and(|s| pick.hits(s, backend)),
            Want::Has(pick) => find(pick).is_some(),
            Want::Lacks(pick) => find(pick).is_none(),
            Want::Entry(pick, entry) => find(pick).is_some_and(|s| *s.kernel.entry() == **entry),
            Want::Uses(entry) => plan.steps.iter().any(|s| *s.kernel.entry() == **entry),
            Want::Size { of, at, is } => {
                find(of).is_some_and(|s| s.kernel.sizes().get(*at) == Some(is))
            }
        }
    }
}

impl Row {
    /// Every combination of the listed sizes.
    fn grid(&self) -> Result<Vec<Vec<(DimName, u64)>>, String> {
        let mut grid = vec![Vec::new()];
        for (name, sizes) in &self.sizes {
            let dim = DimName::parse(name);
            if matches!(dim, DimName::Named(_)) {
                return Err(format!("no built-in dim named {name}"));
            }
            let sizes = match sizes {
                Sizes::One(size) => std::slice::from_ref(size),
                Sizes::Each(sizes) => sizes.as_slice(),
            };
            let mut next = Vec::new();
            for at in &grid {
                for &size in sizes {
                    let mut at = at.clone();
                    at.push((dim, size));
                    next.push(at);
                }
            }
            grid = next;
        }
        Ok(grid)
    }

    fn device(&self, platform: Platform) -> Result<Device, String> {
        let base = Device::guess(&Settings::default()).on(platform);
        let mut dev = base.with_compute(self.compute);
        if let Some(pins) = &self.pins {
            dev = dev.pinned(pins.pins()?);
        }
        if let Some(layout) = &self.layout {
            dev.kept = kept::named(layout).ok_or_else(|| format!("no layout {layout}"))?;
        }
        for knob in &self.knobs {
            dev.knobs.parse(knob)?;
        }
        Ok(dev)
    }

    /// Adds each want that does not hold to `failed`.
    fn check(&self, table: &Table, failed: &mut Vec<String>) -> Result<(), String> {
        let grid = self.grid()?;
        let empty = self.graphs.is_empty() || self.chips.is_empty() || self.want.is_empty();
        if empty || grid.is_empty() {
            return Err("graphs, chips, sizes and want must not be empty".into());
        }
        for name in &self.graphs {
            let graph = table.graphs.get(name);
            let graph = graph
                .ok_or_else(|| format!("no graph named {name}"))?
                .build();
            for chip in &self.chips {
                let mock = CHIPS.get(chip);
                let mock = mock.ok_or_else(|| format!("no chip named {chip} in chips.json"))?;
                let dev = self.device(mock.platform()?)?;
                for sizes in &grid {
                    let at = format!("{} {}: {name} on {chip} at {sizes:?}", self.name, self.note);
                    let plan = lower(&graph, 0, sizes, &dev).map_err(|e| format!("{at}: {e}"))?;
                    let mut got = Vec::new();
                    for s in &plan.steps {
                        got.push(format!("{}:{}", s.kernel.name(), s.kernel.entry()));
                    }
                    for want in &self.want {
                        if !want.holds(&plan, &mock.backend) {
                            failed.push(format!("{at}: wants {want:?}, got {got:?}"));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Checks each JSON table in `dir`.
pub fn check(dir: &Path) {
    let mut failed: Vec<String> = tessera_lower::knob_faults();
    let listing = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut files = 0;
    for item in listing {
        let path = item.expect("a directory entry").path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        files += 1;
        let file = path.display();
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
        let table: Table = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        for pair in table.plans.windows(2) {
            let (a, b) = (&pair[0].name, &pair[1].name);
            assert!(a < b, "{file}: plan {b} must sort after {a}");
        }
        for name in table.graphs.keys() {
            let used = table.plans.iter().any(|row| row.graphs.contains(name));
            assert!(used, "{file}: no plan uses graph {name}");
        }
        for row in &table.plans {
            if let Err(e) = row.check(&table, &mut failed) {
                failed.push(format!("{}: {e}", row.name));
            }
        }
    }
    assert!(files > 0, "{} has no JSON tables", dir.display());
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
