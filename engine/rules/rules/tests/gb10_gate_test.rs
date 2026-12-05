use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, EntryKind, Role, TensorType};
use tessera_lower::{Compute, Device, Pins, Platform, Settings, Source, Step, form, lower};
use tessera_rules as _;
use tessera_testkit::graphs::floats;
use tessera_trace::{Linear, Model, PathSeg};

/// Six 4 MB sibling weights stream on GB10, like serving.
#[test]
fn gb10_sibling_rows() {
    let mut gb10 = Platform::host(tessera_lower::Limits::assumed());
    (gb10.backend, gb10.arch, gb10.name) = ("cuda".into(), "sm_121".into(), "NVIDIA GB10".into());
    (gb10.units, gb10.row.as_mut().expect("row").mxfp8_tile) = (48, Some([16, 8, 32]));
    let pins = Pins::all(form::named("mxfp8").expect("mxfp8"));
    let dev = Device::guess(&Settings::default()).on(gb10);
    let dev = dev.pinned(pins).with_compute(Compute::Bf16);
    let m = Model::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 2048)]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let ty = TensorType::new([Hidden, Hidden], DType::F32);
    let w = |i| Linear::of(m.weight(&[PathSeg::Field(format!("p{i}"))], ty.clone()));
    let out = (1..6).fold(x.matmul(&w(0)), |a, i| a.concat(&x.matmul(&w(i))));
    let g = m.finish([(Role::Logits, &out)]);
    let fused = |s: &Step| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry.contains("_r8_m"));
    let plan = |rows| lower(&g, 0, &[(Rows, rows)], &dev);
    let any = |rows| plan(rows).expect("lowers").steps.iter().any(fused);
    assert!(!any(2) && !any(4) && any(8));
}
