use super::math::{
    CachedFit, CachedRun, Stream, algebra, cos_sim, cross_layer, pca_2d, token_align,
};

#[test]
fn probe_math() {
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
