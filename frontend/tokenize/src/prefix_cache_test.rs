use super::{hf::Hf, prefix_cache::PrefixCache};
use serde_json::{Value, json};

fn document(normalizer: Value, norm: bool, longer: &str) -> Value {
    let tok = |id: u32, s: &str, norm: bool| {
        json!({"id": id, "content": s, "special": true, "normalized": norm,
            "single_word": false, "lstrip": false, "rstrip": false})
    };
    json!({
        "version": "1.0", "normalizer": normalizer, "pre_tokenizer": {"type": "Whitespace"},
        "added_tokens": [tok(8, "<|end|>", false), tok(11, "<|user|>", norm), tok(12, longer, norm)],
        "model": {"type": "BPE", "ignore_merges": false, "merges": [["a", "b"]],
            "vocab": {"a": 0, "b": 1, "ab": 2, "c": 3, "d": 4,
                "x": 5, "y": 6, "\u{FDD0}": 7, "é": 9, "中": 10}},
    })
}

#[test]
fn prefix_cache_cut() {
    let sys = "ab c d ".repeat(350);
    let [first, text] = ["<|end|>", "<a b"].map(|t| format!("{sys}<|user|>{t}"));
    for (normalizer, longer, cut) in [
        (Value::Null, "<|user|>x", Some(sys.len())),
        (
            json!({"type": "Sequence", "normalizers": []}),
            "<|user|>x",
            Some(sys.len()),
        ),
        (json!({"type": "Lowercase"}), "<|user|>x", None),
        (Value::Null, "d <|user|>x", None),
    ] {
        let raw = document(normalizer, true, longer).to_string();
        let tok = tokenizers::Tokenizer::from_bytes(raw).unwrap();
        let cache = PrefixCache::new(&tok);
        cache.encode(&tok, false, &first).unwrap();
        assert_eq!(cache.lookup_prefix(false, &text).map(|h| h.cut), cut);
        let fresh = tok.encode(text.as_str(), false).unwrap();
        assert_eq!(cache.encode(&tok, false, &text).unwrap(), fresh.get_ids());
    }
}

#[test]
fn prefix_cache_bit_exact() {
    let raw = document(Value::Null, false, "<|user|>x").to_string();
    let open = || {
        let mut hf = Hf::from_json(raw.as_bytes()).unwrap();
        hf.read_marks('\u{FDD0}', '\u{FDD1}').unwrap();
        hf
    };
    let cached = open();
    let sys = format!("{}<|end|><|user|>é中ab ", "ab c d ".repeat(350));
    let [t1, t3] = ["a b", "d c ab"].map(|t| format!("{sys}x y<|end|><|user|>{t}"));
    for p in [&t1, &t1, &format!("{t1}<|end|><|user|>c d é中 ab"), &t3] {
        assert_eq!(cached.encode(p).unwrap(), open().encode(p).unwrap());
    }
    let t4 = format!("{sys}a\u{FDD1}b\u{FDD0}<|end|><|user|>x\u{FDD1}y");
    for p in [&t4, &format!("{t4}<|end|><|user|>ab")] {
        let fresh = open().encode_marked(p).unwrap();
        assert_eq!(cached.encode_marked(p).unwrap(), fresh);
    }
}
