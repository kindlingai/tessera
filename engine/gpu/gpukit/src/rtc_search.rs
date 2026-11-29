//! Folders where a toolkit may keep its runtime compiler library.

use std::path::{Path, PathBuf};

/// Target folder names under a toolkit root on this CPU.
#[cfg(target_arch = "aarch64")]
const ARCHES: &[&str] = &["sbsa-linux", "aarch64-linux"];
#[cfg(target_arch = "x86_64")]
const ARCHES: &[&str] = &["x86_64-linux"];
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const ARCHES: &[&str] = &[];

/// One place a toolkit root can be.
pub(crate) enum Root {
    Fixed(&'static str),
    /// Folders `<parent>/<prefix><version>`, newest first.
    Versions {
        parent: &'static str,
        prefix: &'static str,
    },
}

pub(crate) struct Search {
    /// Names the toolkit in messages.
    pub(crate) noun: &'static str,
    /// Variables that name a root, tried first.
    pub(crate) env: &'static [&'static str],
    pub(crate) roots: &'static [Root],
    /// Library folders in a root. `{arch}` is each target name.
    pub(crate) subdirs: &'static [&'static str],
}

pub(crate) fn expand(root: &Path, subdirs: &[&str], arches: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for sub in subdirs {
        if !sub.contains("{arch}") {
            out.push(root.join(sub));
            continue;
        }
        for arch in arches {
            out.push(root.join(sub.replace("{arch}", arch)));
        }
    }
    out
}

fn version_key(name: &str) -> Vec<u32> {
    name.split('.').map_while(|p| p.parse().ok()).collect()
}

/// Lists `<parent>/<prefix><version>` folders, newest version first.
pub(crate) fn versions(parent: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut found: Vec<(Vec<u32>, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        let key = version_key(rest);
        if !key.is_empty() {
            found.push((key, entry.path()));
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().map(|(_, path)| path).collect()
}

impl Search {
    fn root_paths(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for var in self.env {
            match std::env::var(var) {
                Ok(dir) if !dir.is_empty() => out.push(PathBuf::from(dir)),
                _ => {}
            }
        }
        for root in self.roots {
            match root {
                Root::Fixed(dir) => out.push(PathBuf::from(dir)),
                Root::Versions { parent, prefix } => {
                    out.extend(versions(Path::new(parent), prefix))
                }
            }
        }
        out
    }

    /// Library folders that exist, in search order.
    pub(crate) fn dirs(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = Vec::new();
        for root in self.root_paths() {
            for dir in expand(&root, self.subdirs, ARCHES) {
                if dir.is_dir() && !out.contains(&dir) {
                    out.push(dir);
                }
            }
        }
        out
    }

    /// Words the failure: what was tried, and the fix.
    pub(crate) fn failure(&self, libs: &[&str], dirs: &[PathBuf], cause: Option<&str>) -> String {
        let mut msg = format!("tried {} on the library path; ", libs.join(", "));
        if dirs.is_empty() {
            msg += &format!("{} folder missing", self.noun);
        } else {
            let list: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
            msg += &format!("looked in {}", list.join(", "));
        }
        if let Some(cause) = cause {
            msg += &format!("; last error: {cause}");
        }
        let var = self.env.first().copied().unwrap_or("LD_LIBRARY_PATH");
        msg + &format!("; set {var} or LD_LIBRARY_PATH to the {}", self.noun)
    }
}
