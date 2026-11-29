use crate::{Catalog, Miss};

/// Families come by alias, and picks by memory.
#[test]
fn finds_and_picks() {
    let catalog = Catalog::embedded().unwrap();
    let family = catalog.find("start a Qwen 27B model").unwrap();
    assert_eq!(family.family, "qwen3.8-27b");
    assert!(catalog.find("gemma 3").is_none());
    assert!(catalog.find("").is_none());
    let bytes = family.picks[0].needs.bytes;
    assert!(family.pick("0.4.8", bytes).is_ok());
    assert_eq!(
        family.pick("0.4.8", bytes - 1).err(),
        Some(Miss::Memory(bytes))
    );
    assert_eq!(family.pick("0.0.9", bytes).err(), Some(Miss::Version));
}
