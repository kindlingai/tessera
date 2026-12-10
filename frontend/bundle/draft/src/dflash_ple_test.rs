use crate::dflash_ple::resolve_target_vocab as resolve;
use tessera_engine::dflash::TargetVocab;

#[test]
fn target_vocab_resolution() {
    let d = tessera_testkit::Scratch::new("tv-res");
    let (tgt, drf, f) = (d.join("tgt"), d.join("drf"), "t/v.safetensors");
    let put = |p: std::path::PathBuf, b: &[u8]| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b).unwrap();
        p
    };
    let base = put(tgt.join("dense/exlr8-vocab.safetensors"), b"stock-vocab");
    let over = put(drf.join(f), b"override-vocab");
    let hb = "8cdbbb887e6604579c05941332ebc06ccea9c25e1769ed663a3db2d28015ee31";
    let ho = "5e18054ddb1d27cab7a67ac326d1f29869915398aaed33f622bb960f6bef3447";
    put(
        tgt.join("hashes/dense/exlr8-vocab.safetensors.sha256"),
        hb.as_bytes(),
    );
    let mk = |file: &str, sha256: &str, base_sha256: &str| TargetVocab {
        file: file.into(),
        sha256: sha256.into(),
        base_sha256: base_sha256.into(),
    };
    assert_eq!(resolve(&tgt, &drf, &drf, &mk(f, ho, hb)).unwrap(), over);
    assert_eq!(std::fs::read(&base).unwrap(), b"stock-vocab");
    let sub = drf.join("drafter");
    put(sub.join(f), b"drafter-own-vocab");
    assert_eq!(resolve(&tgt, &sub, &drf, &mk(f, ho, hb)).unwrap(), over);
    let z = "0".repeat(64);
    for (tv, w) in [
        (mk(f, ho, &z), "base"),
        (mk(f, &z, hb), "override"),
        (mk("x", ho, hb), "not found"),
    ] {
        let msg = resolve(&tgt, &drf, &drf, &tv).unwrap_err().to_string();
        assert!(msg.contains(w), "{msg}");
    }
}

#[test]
fn read_d2t_checks() {
    use crate::dflash_ple::read_d2t;
    use tessera_checkpoint::{Error, Offer, Slice};
    struct E;
    impl Offer for E {
        fn slices(&self) -> Vec<Slice> {
            Vec::new()
        }
        fn floats(&self, _: &str) -> Result<Vec<f32>, Error> {
            unreachable!()
        }
        fn float_rows(&self, _: &str, _: (usize, usize)) -> Result<Vec<f32>, Error> {
            unreachable!()
        }
        fn packed(&self, _: &str) -> Result<Vec<u8>, Error> {
            unreachable!()
        }
    }
    let d = tessera_testkit::Scratch::new("d2t");
    let put = |dt: &str, raw: &[u8]| {
        let s = format!(
            r#"{{"d2t":{{"dtype":"{dt}","shape":[3],"data_offsets":[0,{}]}}}}"#,
            raw.len()
        );
        let mut h = s.into_bytes();
        h.resize(h.len().next_multiple_of(8), b' ');
        std::fs::write(
            d.join("d2t.safetensors"),
            [(h.len() as u64).to_le_bytes().as_slice(), &h, raw].concat(),
        )
        .unwrap();
    };
    let b = |xs: &[u32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let i = |xs: &[i32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let l = |xs: &[i64]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    for (dt, raw, ok) in [
        ("U32", b(&[2, 9, 15]), Some(vec![2, 9, 15])),
        ("I32", i(&[1, 4, 8]), Some(vec![1, 4, 8])),
        ("I32", i(&[1, -1, 8]), None),
        ("I64", l(&[0, 7, 14]), Some(vec![0, 7, 14])),
    ] {
        put(dt, &raw);
        assert_eq!(read_d2t(&d, &E, 3, 16).ok(), ok);
    }
    put("U32", &b(&[2, 9, 15]));
    assert!(read_d2t(&d, &E, 3, 15).is_err() && read_d2t(&d, &E, 4, 16).is_err());
}
