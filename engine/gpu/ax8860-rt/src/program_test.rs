use crate::program::layout;

#[test]
fn layers_share_kernels() {
    let layers = [4, 1, 2, 1, 3].repeat(3);
    let kernels = [&[0, 5][..], &layers, &[6, 0]].concat();
    let layout = layout(&kernels);
    assert_eq!(layout.block, [0, 5, 4, 1, 2, 1, 3, 6]);
    // The last kernel is before its place in the block.
    assert_eq!(layout.steps.len(), 4);
    let mut order = Vec::new();
    for step in &layout.steps {
        assert!(step.is_sorted_by(|a, b| a.0 < b.0));
        order.extend(
            step.iter()
                .map(|&(command, launch)| (layout.block[command], launch)),
        );
    }
    let launches: Vec<_> = kernels.into_iter().zip(0..).collect();
    assert_eq!(order, launches);
}
