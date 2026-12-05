//! Name checks for generated kernel source.

/// Words OpenCL C reserves as address-space or function qualifiers.
const RESERVED: [&str; 10] = [
    "constant",
    "global",
    "kernel",
    "local",
    "packed",
    "pipe",
    "private",
    "read_only",
    "read_write",
    "write_only",
];

/// Scalar types the kernel printer writes before a declared name.
const TYPES: [&str; 4] = ["bool", "f32", "u32", "u64"];

/// Declarations in `source` that bind an OpenCL C reserved word.
pub fn opencl_reserved(source: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut tokens = source
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|token| !token.is_empty());
    while let Some(ty) = tokens.next() {
        let Some(name) = tokens.next() else {
            break;
        };
        if TYPES.contains(&ty) && RESERVED.contains(&name.trim_start_matches('_')) {
            found.push(format!("{ty} {name}"));
        }
    }
    found
}
