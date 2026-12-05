//! CUDA parity of MXINT8 weight matmuls with the host.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{Dim, DimName::Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32};

/// Decode, verify and prefill rows match the host.
#[test]
fn cuda_mxint8_parity() {
    let cuda = |s: &Settings| s.gpu() == Some(Backend::Cuda);
    let Some(settings) = runs().into_iter().find(cuda).filter(|_| picked().is_some()) else {
        return;
    };
    let form = named("mxint8").expect("mxint8 form");
    let mut rng = Noise(0x1A78_0001);
    let dev = Device::guess(&settings).pinned(Pins::all(form));
    // 288 has 297-byte rows: no 8-byte row alignment.
    for (k, n) in [(2048u64, 4096u64), (8192, 256), (4096, 2048), (288, 144)] {
        let g = linear(&[Dim::bounded(Rows, 1024)], k, n);
        let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        for m in [1u64, 2, 4, 8, 24, 64, 1024] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let xs = (0..m * k).map(|_| rng.draw()).collect();
            let x = Tensor::f32(vec![m as usize, k as usize], xs);
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos >= 0.9999, "mxint8 {m}x{n}x{k}: cos={cos}");
        }
    }
}
