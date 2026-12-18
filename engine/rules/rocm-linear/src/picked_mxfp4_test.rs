use crate::picked_mxfp4::rocm_mx4_source;
use crate::rocm_test::{
    GpuEnv, assert_bad_knobs, cases, dev_on, draw_vec, fixed_rocm, gpu_env, knobbed, low,
    rdna3_platform, row_stage, step_names,
};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Graph, Op, PathSeg, Placement, Port, Role, Select, Stage, TensorType,
    View,
};
use tessera_interp::{Tensor, run};
use tessera_kernel_registry::module::bare_bounds;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Pins, Weight};
use tessera_run::open;
use tessera_testkit::graphs::{push_node, push_picked_entry};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn mx4_pins(bf16: bool) -> Pins {
    let f = if bf16 { BF16_FORM } else { F32_FORM };
    let mx4 = named("mxfp4").unwrap();
    Pins::default().pin("w", mx4).activations(f).outputs(f)
}

fn port(role: Role, ty: TensorType) -> Port {
    Port { role, ty }
}

fn input_node(g: &mut Graph, port_id: u32, ty: TensorType) -> tessera_graph::NodeId {
    push_node(
        g,
        Op::Input {
            entry: 0,
            port: port_id,
        },
        vec![],
        ty,
    )
}

fn mx4_graph(d: [u64; 6], f: (bool, bool, bool, f32, bool)) -> Graph {
    let ([ex, tk, n, k, stride, off], (rep, bf16, ep, clamp, mix)) = (d, f);
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let (r, t) = (DimExpr::from(Rows), DimExpr::Const(tk));
    let (nd, kd) = (DimExpr::Const(n), DimExpr::Const(k));
    let ty = |s| TensorType::new(s, dt);
    let x_sh = if rep {
        vec![r.clone(), kd.clone()]
    } else {
        vec![r.clone(), t.clone(), kd.clone()]
    };
    let (x_ty, id_ty) = (
        ty(x_sh),
        TensorType::new(vec![r.clone(), t.clone()], DType::U32),
    );
    let (x, ids) = (
        input_node(&mut g, 0, x_ty.clone()),
        input_node(&mut g, 1, id_ty.clone()),
    );
    let ex_d = DimExpr::Const(ex);
    let mut w_ty = ty(vec![ex_d.clone(), DimExpr::Const(stride), kd.clone()]);
    if ep {
        w_ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    let path = vec![PathSeg::Field("w".into())];
    g.weights.push(tessera_graph::Weight {
        path,
        ty: w_ty.clone(),
    });
    let mut w = push_node(&mut g, Op::Weight(0), vec![], w_ty);
    if stride != n || off != 0 {
        let sl = View::Slice {
            axis: 1,
            start: DimExpr::Const(off),
            len: nd.clone(),
        };
        w = push_node(
            &mut g,
            Op::View(sl),
            vec![w],
            ty(vec![ex_d, nd.clone(), kd.clone()]),
        );
    }
    let pk_ty = ty(vec![r.clone(), t.clone(), nd.clone(), kd]);
    let wp = push_node(&mut g, Op::Select(Select::Gather), vec![w, ids], pk_ty);
    let o_ty = ty(vec![r.clone(), t.clone(), nd.clone()]);
    let mut out = push_node(&mut g, Op::Matmul, vec![x, wp], o_ty.clone());
    if clamp >= 0.0 {
        if clamp > 0.0 {
            let s1 = row_stage(&mut g, Stage::Scale(clamp.recip()), vec![out], o_ty.clone());
            let th = row_stage(&mut g, Stage::Act(Act::Tanh), vec![s1], o_ty.clone());
            out = row_stage(&mut g, Stage::Scale(clamp), vec![th], o_ty.clone());
        }
        let rl = row_stage(&mut g, Stage::Act(Act::Relu), vec![out], o_ty.clone());
        out = row_stage(&mut g, Stage::Mul, vec![rl, rl], o_ty);
    }
    let (xp, ip) = (port(Role::Logits, x_ty), port(Role::Tokens, id_ty));
    if mix {
        let g_ty = ty(vec![r.clone(), t]);
        let gw = input_node(&mut g, 2, g_ty.clone());
        out = push_node(&mut g, Op::Mix(1), vec![out, gw], ty(vec![r, nd]));
        push_picked_entry(&mut g, xp, ip, out);
        g.entries[0].inputs.push(port(Role::Logits, g_ty));
    } else {
        push_picked_entry(&mut g, xp, ip, out);
    }
    g
}

fn as_bf16(t: &Tensor) -> Tensor {
    let bytes = BF16_FORM.pack(&t.view().to_f32().unwrap());
    Tensor::from_bytes(t.shape.clone(), DType::Bf16, &bytes)
}

fn check_mx4_case(
    env: &GpuEnv,
    ci: usize,
    dims: [u64; 6],
    flags: (bool, bool, bool, f32, bool),
    toks: usize,
    ep: Option<(usize, usize)>,
    oob: u8,
) {
    let mx4 = named("mxfp4").unwrap();
    let ([ex, tk, _, k, stride, _], (rep, bf16, _, _, mix)) = (dims, flags);
    let (tk_u, k_u, st_u) = (tk as usize, k as usize, stride as usize);
    let (rows, x_rows) = (toks * tk_u, if rep { toks } else { toks * tk_u });
    let (first, loc) = ep.map_or((0, ex as usize), |(r, rk)| {
        (rk * ex as usize / r, ex as usize / r)
    });
    let mut rng = Noise(2000 + ci as u64 * 31);
    let bytes = mx4.pack(&draw_vec(loc * st_u * k_u, 0.35, 0.0, &mut rng));
    let w_u = mx4.unpack_all(&bytes);
    let act = if bf16 { BF16_FORM } else { F32_FORM };
    let x_v = act.roundtrip(&draw_vec(x_rows * k_u, 0.5, 0.0, &mut rng));
    let x_sh = if rep {
        vec![toks, k_u]
    } else {
        vec![toks, tk_u, k_u]
    };
    let ids: Vec<u32> = (0..rows)
        .map(|r| match oob {
            0 => (r * 3 % loc) as u32,
            1 if r % 3 == 0 => first.saturating_sub(1) as u32,
            1 if r % 5 == 0 => (first + loc + 1) as u32,
            1 => (first + r % loc) as u32,
            _ => (first + loc + r % 3) as u32,
        })
        .collect();
    let mut ins = vec![Tensor::f32(x_sh, x_v), Tensor::u32(vec![toks, tk_u], ids)];
    if mix {
        let gv = act.roundtrip(&draw_vec(rows, 0.4, 0.3, &mut rng));
        ins.push(Tensor::f32(vec![toks, tk_u], gv));
    }
    let mut dev = dev_on(&env.platform, mx4_pins(bf16));
    if let Some((ranks, rk)) = ep {
        dev = dev.ranked(vec![0; ranks]).as_rank(rk as u32);
    }
    let plan = low(&mx4_graph(dims, flags), toks as u64, &dev);
    let want_n = if mix {
        "rocm_picked_mxfp4_mix"
    } else {
        "rocm_picked_mxfp4"
    };
    assert_eq!(step_names(&plan), [want_n], "case {ci}");
    let mut rt = open(plan, &env.settings).unwrap();
    rt.load_weight(0, &Weight::Packed(mx4, bytes)).unwrap();
    let gpu_ins: Vec<Tensor> = ins
        .iter()
        .enumerate()
        .map(|(i, t)| {
            if bf16 && i != 1 {
                as_bf16(t)
            } else {
                t.clone()
            }
        })
        .collect();
    let views: Vec<_> = gpu_ins.iter().map(Tensor::view).collect();
    let got = rt.run(&views).unwrap().remove(0).view().to_f32().unwrap();
    if oob == 2 {
        assert!(got.iter().all(|&v| v == 0.0), "case {ci} OOB!=0");
        return;
    }
    let g_ref = mx4_graph(dims, (rep, false, false, flags.3, mix));
    let mut full_w = vec![0.0f32; ex as usize * st_u * k_u];
    full_w[first * st_u * k_u..][..w_u.len()].copy_from_slice(&w_u);
    let w_ref = Tensor::f32(vec![ex as usize, st_u, k_u], full_w);
    let want = run(&g_ref, &[w_ref], 0, &ins).unwrap()[0]
        .view()
        .to_f32()
        .unwrap();
    let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
    let tol = if bf16 { 1.5 } else { 5e-2 };
    assert!(
        cos > 0.9999 && diff < tol,
        "case {ci}: cos={cos:.6} diff={diff:e}"
    );
}

fn check_mx4_edges(env: &GpuEnv) {
    let mx4 = named("mxfp4").unwrap();
    let e2m1 = [
        0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut w_raw = vec![0.0f32; 2 * 8 * 128];
    w_raw[..16].copy_from_slice(&e2m1);
    w_raw[128 + 32] = 2.0f32.powi(-96);
    let mut bytes = mx4.pack(&w_raw);
    let blk = |eb: u8, nb: u8| {
        let mut b = [nb; 17];
        b[0] = eb;
        b
    };
    let rb = 4 * 17;
    bytes[2 * rb + 17..2 * rb + 34].copy_from_slice(&blk(0x00, 0x66));
    bytes[3 * rb + 34..3 * rb + 51].copy_from_slice(&blk(0xFF, 0x66));
    bytes[4 * rb + 34..4 * rb + 51].copy_from_slice(&blk(0xFF, 0x00));
    let mut x_v = vec![0.0f32; 128];
    (0..16).for_each(|i| x_v[i] = (i + 1) as f32);
    x_v[32] = 2.0f32.powi(125);
    x_v[64..96].fill(1.0);
    let g = mx4_graph([2, 2, 8, 128, 8, 0], (true, false, false, -1.0, false));
    let dev = dev_on(&env.platform, mx4_pins(false));
    let mut rt = open(low(&g, 1, &dev), &env.settings).unwrap();
    rt.load_weight(0, &Weight::Packed(mx4, bytes)).unwrap();
    let x_t = Tensor::f32(vec![1, 128], x_v);
    let id_t = Tensor::u32(vec![1, 2], vec![0, 0]);
    let got = rt
        .run(&[x_t.view(), id_t.view()])
        .unwrap()
        .remove(0)
        .view()
        .to_f32()
        .unwrap();
    let want0: f32 = e2m1
        .iter()
        .enumerate()
        .map(|(i, &v)| v * (i + 1) as f32)
        .sum();
    assert_eq!((got[0], got[1], got[2]), (want0, 2.0f32.powi(29), 0.0));
    assert!(got[3].is_infinite() && got[3] > 0.0 && got[4].is_nan());
}

fn check_mx4_lowers() {
    assert_eq!(bare_bounds(rocm_mx4_source(), Backend::Rocm), 0);
    assert_bad_knobs(&[
        "rocm_picked_mxfp4:waves_per_eu=0",
        "rocm_picked_mxfp4:cols_per_wave=5",
    ]);
    let rdna = rdna3_platform();
    for bf16 in [false, true] {
        let dev = dev_on(&rdna, mx4_pins(bf16));
        let g_up = mx4_graph(
            [512, 10, 4096, 768, 4096, 0],
            (true, bf16, false, 16.0, false),
        );
        let p_up = low(&g_up, 1, &dev);
        let (e_up, t_up) = fixed_rocm(p_up.steps[0].kernel.source());
        assert!(step_names(&p_up) == ["rocm_picked_mxfp4"] && e_up == "rocm_mx4_r4");
        assert!(t_up.contains("#define MX4_NT 1") && t_up.contains("#define ROCM_MX4_WAVES 8"));
        let g_dn = mx4_graph(
            [512, 10, 768, 4096, 768, 0],
            (false, bf16, false, -1.0, true),
        );
        let p_dn = low(&g_dn, 1, &dev);
        let e_dn = fixed_rocm(p_dn.steps[0].kernel.source()).0;
        assert!(step_names(&p_dn) == ["rocm_picked_mxfp4_mix"] && e_dn == "rocm_mx4_mix_r1");
        let g_nar = mx4_graph([32, 4, 64, 2048, 64, 0], (true, bf16, false, -1.0, false));
        assert_eq!(
            fixed_rocm(low(&g_nar, 1, &dev).steps[0].kernel.source()).0,
            "rocm_mx4_nar4"
        );
        let specs = [
            "rocm_picked_mxfp4:cols_per_wave=2",
            "rocm_picked_mxfp4:waves_per_eu=6",
            "rocm_picked_mxfp4:nt=0",
        ];
        let (e2, t2) = fixed_rocm(
            low(&g_up, 1, &knobbed(dev, &specs)).steps[0]
                .kernel
                .source(),
        );
        assert!(
            e2 == "rocm_mx4_r2"
                && t2.contains("#define ROCM_MX4_WAVES 6")
                && !t2.contains("#define MX4_NT")
        );
    }
    let mut cdna = rdna;
    (cdna.arch, cdna.limits.lanes) = ("gfx942".into(), 64);
    let g = mx4_graph([8, 2, 64, 128, 64, 0], (true, false, false, -1.0, false));
    assert!(
        !step_names(&low(&g, 1, &dev_on(&cdna, mx4_pins(false)))).contains(&"rocm_picked_mxfp4")
    );
}

#[test]
fn rocm_mx4_lowers() {
    check_mx4_lowers();
}

#[test]
fn rocm_mx4_parity() {
    let Some(env) = gpu_env(91) else { return };
    let list = cases![
        ([8, 4, 67, 32, 80, 7], (true, false, false, -1.0, false), 2usize, None, 0u8);
        ([8, 10, 131, 768, 140, 5], (true, false, false, 16.0, false), 1, None, 0);
        ([8, 10, 131, 768, 131, 0], (true, true, false, 16.0, false), 2, None, 0);
        ([8, 4, 65, 992, 65, 0], (true, false, false, 0.0, false), 1, None, 0);
        ([8, 4, 65, 1056, 65, 0], (false, true, false, 0.0, false), 2, None, 0);
        ([16, 4, 64, 2080, 72, 4], (true, false, true, 16.0, false), 1, Some((4, 2)), 1);
        ([16, 10, 768, 4096, 768, 0], (false, false, false, -1.0, true), 1, None, 0);
        ([16, 4, 131, 1056, 140, 3], (false, true, true, -1.0, true), 2, Some((4, 1)), 1);
        ([16, 4, 67, 576, 67, 0], (true, false, true, -1.0, true), 1, Some((4, 2)), 2);
    ];
    for (ci, &(d, f, t, ep, oob)) in list.iter().enumerate() {
        check_mx4_case(&env, ci, d, f, t, ep, oob);
    }
    check_mx4_edges(&env);
}
