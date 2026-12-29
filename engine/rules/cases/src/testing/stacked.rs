//! Stacked matmul graphs with optional slice and permute views.

use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, Port, Role, TensorType, View,
    Weight,
};
use tessera_testkit::graphs::push_node;

/// Batches, n, k, x width, x offset, flags, x dtype.
pub type Spec = (u64, u64, u64, u64, u64, bool, bool, bool, DType);
const F32: DType = DType::F32;

/// A tensor type of `dtype` over `dims`.
pub fn ty(dtype: DType, dims: Vec<DimExpr>) -> TensorType {
    TensorType::new(dims, dtype)
}

/// Three dims.
pub fn d3(a: impl Into<DimExpr>, b: impl Into<DimExpr>, c: impl Into<DimExpr>) -> Vec<DimExpr> {
    vec![a.into(), b.into(), c.into()]
}

/// Pushes a permute view of `x`.
pub fn perm(g: &mut Graph, x: NodeId, order: Vec<u32>, dt: DType, dims: Vec<DimExpr>) -> NodeId {
    push_node(g, Op::View(View::Permute(order)), vec![x], ty(dt, dims))
}

/// Pushes a reshape view of `x` to `t`.
pub fn rsh(g: &mut Graph, x: NodeId, t: TensorType) -> NodeId {
    push_node(g, Op::View(View::Reshape(t.shape.clone())), vec![x], t)
}

/// Pushes weight 0 of type `t`.
pub fn add_w(g: &mut Graph, t: TensorType) -> NodeId {
    g.weights.push(Weight {
        path: vec![],
        ty: t.clone(),
    });
    push_node(g, Op::Weight(0), vec![], t)
}

/// Adds a step entry reading `ins` and writing `node`.
pub fn finish(g: &mut Graph, ins: Vec<TensorType>, node: NodeId) {
    let role = Role::Tokens;
    let inputs = ins.into_iter().map(|ty| Port { role, ty }).collect();
    let outputs = vec![Output { role, node }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs,
    });
}

/// A stacked matmul graph for `s`.
pub fn stacked_graph(s: Spec) -> Graph {
    let (b, n, k, xw, xo, sw, pin, pout, dt) = s;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let (wr, wc) = if sw { (k, n) } else { (n, k) };
    let wl = add_w(&mut g, ty(F32, vec![(b * wr).into(), wc.into()]));
    let xd = |w: u64| if pin { d3(Rows, b, w) } else { d3(b, Rows, w) };
    let in_ty = ty(dt, xd(xw));
    let inp = Op::Input { entry: 0, port: 0 };
    let mut x = push_node(&mut g, inp, vec![], in_ty.clone());
    if xw != k || xo != 0 {
        let sl = Op::View(View::Slice {
            axis: 2,
            start: xo.into(),
            len: k.into(),
        });
        x = push_node(&mut g, sl, vec![x], ty(dt, xd(k)));
    }
    if pin {
        x = perm(&mut g, x, vec![1, 0, 2], dt, d3(b, Rows, k));
    }
    let mut w = rsh(&mut g, wl, ty(F32, d3(b, wr, wc)));
    if sw {
        w = perm(&mut g, w, vec![0, 2, 1], F32, d3(b, n, k));
    }
    let mut out = push_node(&mut g, Op::Matmul, vec![x, w], ty(F32, d3(b, Rows, n)));
    if pout {
        out = perm(&mut g, out, vec![1, 0, 2], F32, d3(Rows, b, n));
    }
    finish(&mut g, vec![in_ty], out);
    g
}

/// Checks Metal 4 MXFP8 stacked prefill lowering and fallbacks.
pub fn mxfp8_prefill_lowers() {
    use crate::testing::metal::apple;
    use crate::testing::{m4_pro, m5_max, names, trellis};
    use tessera_lower::form::{BF16_FORM, named};
    use tessera_lower::{Compute, Device, Pins, lower};
    use tessera_run_device::testing::host;
    use tessera_testkit::graphs::{Stacked, stacked};

    let form = named("mxfp8").unwrap();
    let mut tx_p = m5_max();
    tx_p.limits.msl_bfloat = true;
    let dev = Device::guess(&host())
        .on(tx_p.clone())
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let g_woa = stacked(&Stacked {
        batches: 8,
        block_rows: 1024,
        width: 4096,
        start: 0,
        len: 1024,
        extra_k: 0,
        turned: false,
        rows_first: true,
        out_rows_first: true,
        max_rows: 2048,
    });
    let entries = |p: &tessera_lower::Plan| trellis::entries(p, |_| true);
    let check_plan = |d: &Device, m: u64, want_k: &[&str], want_e: &[&str], tag: &str| {
        let p = lower(&g_woa, 0, &[(Rows, m)], d).unwrap();
        assert_eq!(names(&p), want_k, "{tag} m={m}");
        assert_eq!(entries(&p), want_e, "{tag} m={m}");
    };
    let deq_k = ["tmm_cast_bf16", "mm_metal_dequant", "stacked_metal_bf16"];
    for (m, want_entry) in [
        (1u64, "st_mx_m1_c2"),
        (6, "st_mx_m6_c2"),
        (7, "st_mx_m7_c2"),
        (16, "st_mx_m8_c2"),
        (24, "st_mx_m8_c2"),
        (28, "st_mx_m8_c2"),
        (32, "st_mx_m8_c2"),
    ] {
        check_plan(&dev, m, &["stacked_metal_mxfp8"], &[want_entry], "m5_max");
    }
    for (m, want_tx) in [
        (56u64, "st_tx_nt_bf16"),
        (64, "st_tx_nt_bf16"),
        (2048, "st_tx_nt_bf16_64x128"),
    ] {
        check_plan(
            &dev,
            m,
            &deq_k,
            &["tmm_cast_bf16", "mm_dequant_mxfp8_bf16", want_tx],
            "m5_max",
        );
    }
    // Verify M5 Ultra lowering for decode, MTP, and prefill.
    let mut g17d = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    g17d.limits.msl_bfloat = true;
    g17d.limits.tensor_ops = true;
    let dev_g17d = Device::guess(&host())
        .on(g17d.clone())
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    for (m, want_entry) in [(1u64, "st_mx_m1_c2"), (4, "st_mx_m4_c2")] {
        check_plan(
            &dev_g17d,
            m,
            &["stacked_metal_mxfp8"],
            &[want_entry],
            "g17d",
        );
    }
    for (m, want_entry) in [
        (5u64, "st_tx_nt_mx8_8x64_b32s"),
        (8, "st_tx_nt_mx8_8x64_b32s"),
        (16, "st_tx_nt_mx8_16x64_b32s"),
        (24, "st_tx_nt_mx8_24x64_b32s"),
    ] {
        check_plan(
            &dev_g17d,
            m,
            &["stacked_metal_mxfp8", "block_metal_reduce"],
            &[want_entry, "bm_reduce"],
            "g17d",
        );
    }
    for (m, want_entry) in [
        (32u64, "st_tx_nt_mx8_32x64_b32"),
        (48, "st_tx_nt_mx8_48x64_b32"),
        (64, "st_tx_nt_mx8_64x64_b32"),
        (72, "st_tx_nt_mx8_72x64_b32"),
        (80, "st_tx_nt_mx8_80x64_b32"),
        (96, "st_tx_nt_mx8_96x64_b32"),
    ] {
        check_plan(
            &dev_g17d,
            m,
            &[
                "st_cast_bf16_pad",
                "stacked_metal_mxfp8",
                "block_metal_reduce",
            ],
            &["st_cast_bf16_pad", want_entry, "bm_reduce"],
            "g17d",
        );
    }
    check_plan(
        &dev_g17d,
        2048,
        &deq_k[1..],
        &["mm_dequant_mxfp8_bf16", "st_tx_nt_f32x_128x256"],
        "g17d",
    );
    // Partial tiles and knob overrides select the matching kernels.
    for (m, knob, kernel, steps) in [
        (2000u64, "tx_tile_mode=2", "st_tx_nt_bf16_128x128_8sg", 3),
        (2048, "tx_tile_mode=1", "st_tx_nt_bf16_128x128_8sg", 3),
        (2, "mx_direct_max_rows=1", "st_tx_nt_mx8_8x64_b32s", 2),
        (48, "mx_tx_pipe=1", "st_tx_nt_mx8_48x64_ks2_se", 2),
        (48, "mx_tx_pipe=0", "st_tx_nt_mx8_64x64_ks2", 2),
    ] {
        let tuned = crate::testing::tuned(&dev_g17d, &[format!("stacked_metal:{knob}")]);
        let got = entries(&lower(&g_woa, 0, &[(Rows, m)], &tuned).unwrap());
        assert!(
            got.contains(&kernel) && got.len() == steps,
            "{knob} m={m}: {got:?}"
        );
    }
    // Verify BF16 prefill with F32 and BF16 inputs.
    for turned in [false, true] {
        let g_bf = stacked(&Stacked {
            batches: 8,
            block_rows: if turned { 4096 } else { 1024 },
            width: if turned { 1024 } else { 4096 },
            start: 0,
            len: 1024,
            extra_k: 0,
            turned,
            rows_first: true,
            out_rows_first: true,
            max_rows: 2048,
        });
        let want_k = if turned {
            "stacked_metal_t_bf16"
        } else {
            "stacked_metal_bf16"
        };
        let want_e = if turned {
            "st_tx_t_bf16_128x128_8sg"
        } else {
            "st_tx_nt_bf16_128x128_8sg"
        };
        let dev_f32x = Device::guess(&host())
            .on(g17d.clone())
            .pinned(Pins::all(BF16_FORM))
            .with_compute(Compute::Bf16);
        // Only turned weights need the F32 cast.
        let (want_fk, want_fe) = if turned {
            (vec!["tmm_cast_bf16", want_k], vec!["tmm_cast_bf16", want_e])
        } else {
            (vec![want_k], vec!["st_tx_nt_f32x_128x256"])
        };
        let pf = lower(&g_bf, 0, &[(Rows, 2048)], &dev_f32x).unwrap();
        assert_eq!(names(&pf), want_fk, "f32x turned={turned}");
        assert_eq!(entries(&pf), want_fe, "f32x turned={turned}");
        let g_bf_in = stacked_graph((8, 1024, 4096, 4096, 0, turned, true, true, DType::Bf16));
        let pb = lower(&g_bf_in, 0, &[(Rows, 2048)], &dev_f32x).unwrap();
        assert_eq!(names(&pb), [want_k], "bf16x turned={turned}");
        assert_eq!(entries(&pb), [want_e], "bf16x turned={turned}");
    }
    let dev_m4 = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    let pm4 = lower(&g_woa, 0, &[(Rows, 64)], &dev_m4).unwrap();
    assert!(!entries(&pm4).contains(&"st_tx_nt_bf16"));
    let dev_ex = Device::guess(&host()).on(tx_p).pinned(Pins::all(form));
    let pex = lower(&g_woa, 0, &[(Rows, 64)], &dev_ex).unwrap();
    assert!(!entries(&pex).contains(&"st_tx_nt_bf16"));
}

/// Checks Metal 4 MXFP8 stacked prefill parity against CPU reference.
pub fn mxfp8_prefill_parity() {
    use crate::testing::{gpu_runs, rounded, run_floats, trellis};
    use tessera_interp::run;
    use tessera_lower::form::named;
    use tessera_lower::{Backend, Compute, Device, Pins, lower};
    use tessera_testkit::graphs::{Stacked, stacked};
    use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let (b, l, w_dim) = (8usize, 64usize, 256usize);
    let form = named("mxfp8").unwrap();
    let mut draws = Noise(913);
    let w = draws.tensor(vec![b * l, w_dim]);
    let weights = [rounded(form, &w)];
    let dev = Device::guess(&settings)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    for rows_first in [false, true] {
        let g = stacked(&Stacked {
            batches: b as u64,
            block_rows: l as u64,
            width: w_dim as u64,
            start: 0,
            len: l as u64,
            extra_k: 0,
            turned: false,
            rows_first,
            out_rows_first: rows_first,
            max_rows: 128,
        });
        for m in [16u64, 24, 32, 48, 64, 70] {
            let (a, c) = if rows_first {
                (m as usize, b)
            } else {
                (b, m as usize)
            };
            let x = draws.tensor(vec![a, c, w_dim]);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            if dev.platform.limits.tensor_ops {
                if dev.platform.arch == "applegpu_g17d" && m <= 64 {
                    let want_entry = match m {
                        ..=32 => "st_tx_nt_mx8_32x64_ks2",
                        33..=48 => "st_tx_nt_mx8_48x64_ks2_se",
                        _ => "st_tx_nt_mx8_64x64_ks2",
                    };
                    assert_eq!(
                        trellis::entries(&plan, |_| true),
                        [want_entry, "bm_reduce"],
                        "m={m} perm={rows_first}"
                    );
                } else if m >= 64 {
                    assert_eq!(
                        trellis::entries(&plan, |_| true),
                        ["tmm_cast_bf16", "mm_dequant_mxfp8_bf16", "st_tx_nt_bf16"],
                        "m={m} perm={rows_first}"
                    );
                }
            }
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let got = run_floats(plan, &settings, &weights, std::slice::from_ref(&x));
            let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
            assert!(got.iter().all(|v| v.is_finite()), "non-finite m={m}");
            let off = max_abs_diff(got, want);
            assert!(
                off < 5e-2 && cosine_f32(got, want) > 0.9999,
                "m={m} perm={rows_first} off={off:e}"
            );
        }
    }
}
