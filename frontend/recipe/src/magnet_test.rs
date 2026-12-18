use crate::loader::{Entry, find_entry};
use crate::magnet::{find_entry_by_magnet, magnets_match};
use serde_json::json;

#[test]
fn p2p_catalog() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let v2 = "12200123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let b32 = "AERUKZ4JVPG66AJDIVTYTK6N54ASGRLH";
    let m_a = format!("magnet:?xt=urn:btmh:{v2}&dn=a&tr=https%3A%2F%2Fa.example");
    let m_b = format!("magnet:?dn=b&xt=urn:btmh:{}", v2.to_ascii_uppercase());
    let m_v1 = format!("magnet:?xt=urn:btih:{commit}&dn=v1");
    let m_b32 = format!("magnet:?xt=urn:btih:{b32}&dn=v1-b");
    let m_hyb = format!("magnet:?xt=urn:btih:{commit}&xt=urn:btmh:{v2}");
    assert!(magnets_match(&m_a, &m_b) && magnets_match(&m_v1, &m_b32));
    assert!(magnets_match(&m_hyb, &m_a) && magnets_match(&m_hyb, &m_b32));
    assert!(!magnets_match(&m_a, "magnet:?xt=urn:btmh:1220ff"));

    let entries: Vec<Entry> = serde_json::from_value(json!([
        {"name": "no-type", "revision": "main", "source": {"repo": "org/untyped"}},
        {"name": "dual", "revision": "main", "source": {"repo": "org/dual", "magnet": m_a}},
        {"name": "p2p-only", "revision": "v1", "source": {"type": "p2p", "magnet": m_b}},
        {"name": "p2p-v1", "revision": "", "source": {"type": "p2p", "magnet": m_v1}}
    ]))
    .unwrap();
    let hit = |r, m| find_entry(&entries, (r, commit), m).unwrap();
    assert_eq!(
        hit("org/untyped", None),
        ("no-type".into(), Some("main".into()))
    );
    assert_eq!(hit("org/dual", None), ("dual".into(), Some("main".into())));
    assert_eq!(
        find_entry_by_magnet(&entries, &m_a, Some("v1"), None).unwrap(),
        ("p2p-only".into(), Some("v1".into()))
    );
    assert_eq!(
        find_entry_by_magnet(&entries, &m_b32, None, None).unwrap(),
        ("p2p-v1".into(), None)
    );
    let miss = "magnet:?xt=urn:btih:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    assert_eq!(
        find_entry_by_magnet(&entries, miss, None, Some("p2p-v1")).unwrap(),
        ("p2p-v1".into(), None)
    );
    assert!(find_entry_by_magnet(&entries, &m_a, Some("v99"), None).is_err());
}
