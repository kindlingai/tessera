//! Tests for packed E4M3 `fp8_row_rms` lowering and CPU widening parity.

use tessera_cuda_ds41_route as _;
use tessera_kernels as _;

use tessera_graph::{Bf16, DType, DimName::Rows, E4M3, Graph};
use tessera_lower::form::{BF16_FORM, Pins, named};
use tessera_lower::{Device, Plan, Settings, lower};
use tessera_rule_cases::testing::cuda::{find_step, gb10_dev};
use tessera_testkit::Noise;

fn fp8_rms_graph(layers: u64, slot: u64, heads: u64, hdim: u64, own_lo: Option<u64>) -> Graph {
    use tessera_graph::{
        Dim, DimExpr, Entry, EntryKind, Op, Output, Role, Row, Stage, TensorType, View,
    };
    use tessera_testkit::graphs::{push_input, push_node};
    let (co, r, tot) = (DimExpr::Const, DimExpr::from(Rows), layers * heads * hdim);
    let ft = |ds| TensorType::new(ds, DType::F32);
    let (mut g, mut ins) = (Graph::new(vec![Dim::bounded(Rows, 4096)]), Vec::new());
    let ple = push_input(&mut g, &mut ins, ft(vec![r.clone(), co(tot)]), Role::Ple);
    let w = push_input(
        &mut g,
        &mut ins,
        ft(vec![co(heads), co(hdim)]),
        Role::Tokens,
    );
    let mut node = |o, a, s| push_node(&mut g, o, a, ft(s));
    let slice = |axis, start, len| {
        Op::View(View::Slice {
            axis,
            start: co(start),
            len: co(len),
        })
    };
    let (src, rd) = match own_lo {
        Some(lo) => (
            node(slice(0, lo, 4), vec![ple], vec![co(4), co(tot)]),
            co(4),
        ),
        None => (ple, r),
    };
    let sl = if layers > 1 {
        let hd = heads * hdim;
        node(slice(1, slot * hd, hd), vec![src], vec![rd.clone(), co(hd)])
    } else {
        src
    };
    let hsh = vec![rd, co(heads), co(hdim)];
    let rsh = node(
        Op::View(View::Reshape(hsh.clone().into())),
        vec![sl],
        hsh.clone(),
    );
    let rms = node(
        Op::Row(Row(vec![Stage::Rms { eps: f32::EPSILON }])),
        vec![rsh],
        hsh.clone(),
    );
    let out = node(Op::Row(Row(vec![Stage::Mul])), vec![rms, w], hsh);
    let outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs,
    });
    g
}

#[test]
fn fp8_row_rms_parity() {
    use tessera_interp::{Tensor, run};
    use tessera_run::open;
    let (f96, f4) = (
        named("fp8_row96_bf16").unwrap(),
        named("fp8_row4_bf16").unwrap(),
    );
    let pin = |f| {
        let p = Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM);
        gb10_dev(BF16_FORM).pinned(p.ple(f))
    };
    let check_e = |p: &Plan, want: &str| {
        let src = find_step(p, "cuda_fp8_row_rms").kernel.source();
        assert_eq!((p.steps.len(), src.entry()), (1, want));
    };
    let (dev96, g96) = (pin(f96), fp8_rms_graph(4, 2, 16, 96, None));
    for rows in [1u64, 7, 8, 64, 4096] {
        let p = lower(&g96, 0, &[(Rows, rows)], &dev96).unwrap();
        let meta = (p.inputs[0].form.name(), p.inputs[0].bytes());
        assert_eq!(meta, ("fp8_row96_bf16", rows as usize * 6272));
        check_e(&p, "tessera_fp8_row96_rms");
    }
    let g_own = fp8_rms_graph(4, 1, 16, 96, Some(4));
    check_e(
        &lower(&g_own, 0, &[(Rows, 8)], &dev96).unwrap(),
        "tessera_fp8_row96_rms",
    );
    let g4 = fp8_rms_graph(2, 1, 4, 4, None);
    check_e(
        &lower(&g4, 0, &[(Rows, 7)], &pin(f4)).unwrap(),
        "tessera_fp8_row_rms_generic",
    );
    let mut off = dev96.clone();
    off.knobs.parse("cuda_fp8_row_rms:enabled=0").unwrap();
    let p_off = lower(&g96, 0, &[(Rows, 8)], &off).unwrap();
    let no_fused = p_off
        .steps
        .iter()
        .all(|s| s.kernel.name() != "cuda_fp8_row_rms");
    let has_widen = p_off.steps.iter().any(|s| s.kernel.name() == "widen");
    assert!(no_fused && has_widen);
    // CPU packed Widen matches F32 within 1 ULP.
    let host_s = Settings::default();
    let hdev = Device::guess(&host_s).pinned(Pins::default().ple(f96));
    for rows in [1usize, 7, 8, 64] {
        let pl = lower(&g96, 0, &[(Rows, rows as u64)], &hdev).unwrap();
        let meta = (pl.inputs[0].form.name(), pl.inputs[0].bytes());
        assert_eq!(meta, ("fp8_row96_bf16", rows * 6272));
        let mut raw = vec![0u8; rows * 6272];
        for h in 0..rows * 64 {
            let o = h * 98;
            let sc = Bf16::from(0.05 + (h % 11) as f32 * 0.03).0.to_le_bytes();
            for d in 0..96 {
                raw[o + d] = E4M3::from(((h * 7 + d * 3) % 29) as f32 * 0.2 - 2.8).0;
            }
            raw[o + 96..o + 98].copy_from_slice(&sc);
        }
        let ple_f32 = Tensor::f32(vec![rows, 6144], f96.unpack_all(&raw));
        let mut rng = Noise(0x51C0 ^ rows as u64);
        let wv: Vec<f32> = (0..1536).map(|_| rng.draw() * 0.5 + 0.75).collect();
        let w = Tensor::f32(vec![16, 96], wv);
        let want = run(&g96, &[], 0, &[ple_f32, w.clone()]).unwrap()[0]
            .view()
            .to_f32()
            .unwrap();
        let mut rt = open(pl.clone(), &host_s).unwrap();
        rt.write_at(pl.inputs[0], 0, &raw).unwrap();
        rt.write(pl.inputs[1], w.view()).unwrap();
        rt.submit(0..pl.steps.len()).unwrap();
        let out = rt.read(pl.outputs[0].slot).unwrap();
        let got = out.view().to_f32().unwrap();
        let diff = |(a, b): (&f32, &f32)| (a.to_bits() as i32 - b.to_bits() as i32).unsigned_abs();
        let ulp = want.iter().zip(&got).map(diff).max().unwrap_or(0);
        assert!(ulp <= 1, "rows={rows} max_ulp={ulp}");
    }
}
