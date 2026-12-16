//! The fetch step alone, small enough to copy to another machine.

#[path = "../fetch.rs"]
mod fetch;
#[path = "../patterns.rs"]
#[allow(dead_code)]
mod patterns;

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

/// The corpus folder.
pub fn corpus() -> std::path::PathBuf {
    let home = std::env::var_os("HOME").expect("HOME is set");
    std::path::Path::new(&home).join(".cache/tessera/weightmap-corpus")
}

fn main() -> Result<(), Failure> {
    fetch::run()
}
