//! Measures weight name rules over a header-only checkpoint corpus.

mod conventions;
mod cover;
mod fetch;
mod matcher;
mod names;
mod patterns;

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

/// The corpus folder.
pub fn corpus() -> std::path::PathBuf {
    let home = std::env::var_os("HOME").expect("HOME is set");
    std::path::Path::new(&home).join(".cache/tessera/weightmap-corpus")
}

fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["fetch"] => fetch::run(),
        ["cover", work] => cover::run(work.as_ref()),
        ["cover-one", dir] => cover::one(dir.as_ref()),
        ["names", report] => names::run(report.as_ref()),
        ["match", out] => matcher::compare(out.as_ref()),
        _ => Err("usage: fetch | cover <work dir> | names <report.json>".into()),
    }
}
