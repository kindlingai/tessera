use crate::rtc_search::{expand, versions};
use std::path::Path;

#[test]
fn sorts_newest_first() {
    let root = std::env::temp_dir().join(format!("rtc-search-{}", std::process::id()));
    for name in [
        "cuda-12.9",
        "cuda-13.0",
        "cuda-9.2",
        "cuda",
        "cuda-x",
        "other-14.0",
    ] {
        std::fs::create_dir_all(root.join(name)).unwrap();
    }
    let found = versions(&root, "cuda-");
    std::fs::remove_dir_all(&root).unwrap();
    let names: Vec<_> = found
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    assert_eq!(names, ["cuda-13.0", "cuda-12.9", "cuda-9.2"]);
}

#[test]
fn expands_arch_folders() {
    let dirs = expand(
        Path::new("/r"),
        &["lib64", "targets/{arch}/lib"],
        &["a", "b"],
    );
    let want = ["/r/lib64", "/r/targets/a/lib", "/r/targets/b/lib"];
    assert_eq!(dirs, want.map(Path::new));
}
