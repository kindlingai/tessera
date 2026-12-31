use super::*;
use std::fs;
use tessera_engine::nemotron_h;
use tessera_testkit::Scratch;

#[test]
fn sequence_files() {
    let dir = Scratch::new("seqs");
    let base = dir.canonicalize().unwrap();
    let path = base.join("seqs.json");
    let file = base.join("ids");
    fs::create_dir(base.join("sub")).unwrap();
    fs::write(&file, "1,2,3\n").unwrap();
    let list = json!([{"file":"./ids","label":1,"tokens":3,"start":1,"end":3}]);
    let wrapped = json!({"pairs":"pairs.json","pairs_sha256":"hash","seqs":list});
    for doc in [list, wrapped] {
        fs::write(&path, doc.to_string()).unwrap();
        let mut seq = sequences(&path).unwrap().pop().unwrap();
        assert_eq!(seq.read(&base).unwrap(), [1, 2, 3]);
        for bad in [
            file.clone(),
            "sub/../ids".into(),
            "../ids".into(),
            "".into(),
        ] {
            seq.file = bad;
            assert!(seq.read(&base).is_err());
        }
    }
    assert!(bounded(&base, PAYLOAD).is_err());
    assert!(bounded(&file, 5).is_err());
    File::create(&path).unwrap().set_len(MANIFEST + 1).unwrap();
    assert!(sequences(&path).is_err());
}

#[test]
fn saved_sums() {
    let dir = Scratch::new("sums");
    let out = dir.join("sums.json");
    let mut g = nemotron_h::stepper(&nemotron_h::Config::small());
    let (_, mut sums) = steer::capture(&mut g).unwrap();
    sums.values[1] = -1.25;
    sums.count = [2., 3.];
    save(&out, &sums, [2, 8, 32], None, Some("set")).unwrap();
    let meta: Value = serde_json::from_slice(&fs::read(out).unwrap()).unwrap();
    assert_eq!(
        meta,
        json!({
            "file":"sums.bin","dtype":"float64-le","sums":{"shape":[2,8,32],"offset":0},
            "count":{"shape":[2],"offset":4096},"hidden_size":32,"layer_count":4,
            "chat_template_sha256":null,"weight_set":"set"
        })
    );
    let data = fs::read(dir.join("sums.bin")).unwrap();
    assert_eq!(data.len(), 4112);
    assert_eq!(data[8..16], (-1.25f64).to_le_bytes());
    assert_eq!(
        data[4096..],
        [2f64, 3.].map(f64::to_le_bytes).as_flattened()[..]
    );
}

#[test]
fn probe_math() {
    use super::math::{
        CachedFit, CachedRun, Stream, algebra, cos_sim, cross_layer, pca_2d, token_align,
    };
    let ra = CachedRun {
        id: 1,
        tokens: vec![1, 2],
        pieces: vec!["a".into(), "b".into()],
        layers: 2,
        hidden: 2,
        attn: vec![1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0],
        ffn: vec![0.0, 1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0],
    };
    let rb = CachedRun {
        id: 2,
        tokens: vec![1, 3],
        pieces: vec!["a".into(), "c".into()],
        layers: 2,
        hidden: 2,
        attn: vec![1.0, 0.0, 0.0, 1.0, -2.0, 0.0, 0.0, -2.0],
        ffn: vec![0.0, 1.0, 1.0, 0.0, 0.0, -2.0, -2.0, 0.0],
    };
    assert_eq!(ra.vec(0, 0, Stream::Combined), vec![0.5, 0.5]);
    assert_eq!(ra.vec(0, 1, Stream::Residual), vec![2.0, 2.0]);
    assert_eq!(token_align(&ra, &rb, 0, Stream::Combined).len(), 2);
    assert_eq!(cross_layer(&ra, &rb, 1, 1, Stream::Combined).len(), 2);
    assert_eq!(
        pca_2d(&ra, &rb, 0, Stream::Combined)["a"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let fa = CachedFit {
        id: 1,
        mode: "rotate".into(),
        scope: "full".into(),
        layers: vec![0],
        alphas: vec![1.0],
        dirs: vec![vec![0.6, 0.8]],
    };
    let fb = CachedFit {
        id: 2,
        mode: "rotate".into(),
        scope: "full".into(),
        layers: vec![0],
        alphas: vec![1.0],
        dirs: vec![vec![1.0, 0.0]],
    };
    let (orth, _) = algebra("orthogonalize", &fa, &fb, 0.5, 0.5, 3);
    assert!(cos_sim(&orth.unwrap().dirs[0], &fb.dirs[0]).abs() < 1e-5);
}
