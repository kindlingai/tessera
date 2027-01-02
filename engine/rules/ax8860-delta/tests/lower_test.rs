//! Simulator parity and refusal tests for conv, delta, and ssm.

use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, check_ragged_kept as check, device};
use tessera_ax8860_delta as _;
use tessera_graph::{DType, Dim, DimName::Context, DimName::Rows, DimName::Seqs, Graph};
use tessera_interp::Tensor;
use tessera_lower::{Pins, Plan, form, form::BF16_FORM, lower};
use tessera_testkit::graphs::*;

fn u32_t(v: &[u32]) -> Tensor {
    Tensor::u32(vec![v.len()], v.to_vec())
}

fn run(p: &mut Parity, n: u64, at: usize, (sl, ps): (&[u32], &[u32]), rule: &str, tol: f64) {
    let sz = [(Seqs, n), (Rows, sl.len() as u64)];
    let mut ins = p.inputs(&sz);
    if at == 5 {
        scale_delta(&mut ins);
    }
    (ins[at], ins[at + 1]) = (u32_t(sl), u32_t(ps));
    assert!(p.step(&sz, &ins, &[rule]) < tol);
}

fn check_long(g: &Graph, rule: &str, [at, big, alt]: [u32; 3]) {
    let mut p = Parity::new(g, bf16_pins());
    let (a_sl, a_ps): (Vec<_>, Vec<_>) = (0..alt).map(|i| (i % 2, i / 2)).unzip();
    for (sl, ps) in [
        (vec![1u32; big as usize], (0..big).collect()),
        (vec![1; 17], (big..big + 17).collect()),
        (a_sl, a_ps),
        (vec![1], vec![big + 17]),
    ] {
        run(&mut p, 2, at as usize, (&sl, &ps), rule, 0.04);
    }
}

fn mk_d([seqs, mr, heads, kv_heads, dk, dv]: [u64; 6], decay: Decay) -> Graph {
    delta_rule(&DeltaRule {
        seqs,
        context: 64,
        max_rows: Some(mr),
        heads,
        kv_heads,
        dk,
        dv,
        decay,
        taps: 0,
    })
}

fn mk_c(max_rows: u64, width: u64, taps: u64, dilation: u32, dynamic: bool, weight: bool) -> Graph {
    conv_rows(&ConvRows {
        max_rows,
        width,
        taps,
        dilation,
        dynamic,
        weight,
        post: ConvPost::Plain,
    })
}

#[test]
fn conv_rules() {
    let bp = bf16_pins();
    for (w, dy, dil, wt, pins, tol) in [
        (24, false, 1, true, Pins::default(), 1e-4),
        (32, true, 2, false, bp.clone(), 0.02),
        (64, false, 3, true, bp.clone().outputs(BF16_FORM), 0.03),
    ] {
        let g = mk_c(8, w, 3, dil, dy, wt);
        check(&g, 1 + usize::from(!wt), "ax8860_conv", pins, tol, !dy);
    }
    let (g8, d8) = (mk_c(256, 8192, 4, 3, false, true), device(bp));
    let _ = [9, 256].map(|r| lower(&g8, 0, &[(Seqs, 16), (Rows, r)], &d8).unwrap());
    let g = mk_c(512, 32, 4, 3, false, true);
    check_long(&g, "ax8860_conv", [1, 512, 256]);
}

#[test]
fn delta_rules() {
    let (d, bp) = (device(Pins::default()), bf16_pins());
    for (dec, h, kv, pins, tol, pk) in [
        (Decay::Scalar, 2, 1, Pins::default(), 1e-4, true),
        (Decay::Vector, 4, 2, bp.clone(), 0.03, false),
    ] {
        let g = mk_d([4, 8, h, kv, 16, 20], dec);
        check(&g, 5, "ax8860_delta", pins, tol, pk);
    }
    let g = delta_hh(4, [2, 1, 16, 20], 2, false);
    check(&g, 5, "ax8860_delta", bp, 0.03, false);
    assert!(lower(&delta_hh(4, [2, 1, 16, 20], 2, true), 0, &[(Rows, 2)], &d).is_err());
    let f16 = device(Pins::all(form::named("f16").unwrap()));
    let lead = [Dim::fixed(Seqs, 1), Dim::bounded(Context, 64)];
    assert!(lower(&delta(&lead, [4, 2, 128]), 0, &[(Context, 4)], &f16).is_err());
}

fn scale_delta(ins: &mut [Tensor]) {
    for (i, f) in [(1, 0.1f32), (3, -0.2), (4, 0.2)] {
        let v = ins[i].floats().unwrap().iter().map(|x| x.abs() * f);
        ins[i] = Tensor::f32(ins[i].shape.clone(), v.collect());
    }
}

#[test]
fn delta_wy_rules() {
    let (bp, rules) = (bf16_pins(), &["ax8860_conv", "ax8860_delta"][..]);
    let lead = [Dim::fixed(Seqs, 1), Dim::bounded(Context, 64)];
    let gf = delta(&lead, [4, 2, 128]);
    for (pins, ns, tol) in [
        (bp.clone(), &[17u64, 4][..], 0.03),
        (Pins::default(), &[16], 1e-4),
    ] {
        let mut pf = Parity::new(&gf, pins);
        for &n in ns {
            let mut ins = pf.inputs(&[(Context, n)]);
            scale_delta(&mut ins);
            assert!(pf.step(&[(Context, n)], &ins, rules) < tol);
        }
    }
    let g = mk_d([2, 256, 4, 2, 128, 128], Decay::Scalar);
    assert!(lower(&g, 0, &[(Seqs, 2), (Rows, 256)], &device(bp)).is_ok());
    // Correlated keys (beta=1, C=64) check WY block inversion.
    for (dec, dk, dv) in [(Decay::Scalar, 128u64, 128), (Decay::Vector, 64, 64)] {
        let gc = mk_d([1, 64, 4, 2, dk, dv], dec);
        let mut pc = Parity::new(&gc, bf16_pins());
        let mut ins = pc.inputs(&[(Seqs, 1), (Rows, 64)]);
        let mut kv = ins[1].floats().unwrap().to_vec();
        for row in kv.chunks_mut(dk as usize) {
            row.iter_mut().for_each(|v| *v = 0.72 + 0.65 * *v);
            let nrm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            row.iter_mut().for_each(|v| *v /= nrm);
        }
        ins[1] = Tensor::f32(ins[1].shape.clone(), kv);
        for (i, v) in [(3, -0.02f32), (4, 1.0)] {
            let len = ins[i].floats().unwrap().len();
            ins[i] = Tensor::f32(ins[i].shape.clone(), vec![v; len]);
        }
        (ins[5], ins[6]) = (u32_t(&[0; 64]), u32_t(&(0..64u32).collect::<Vec<_>>()));
        assert!(pc.step(&[(Seqs, 1), (Rows, 64)], &ins, &["ax8860_delta"]) < 0.02);
    }
    for (mr, dec) in [(64, Decay::Vector), (128, Decay::Scalar)] {
        let g = mk_d([2, mr, 4, 2, 128, 128], dec);
        check_long(&g, "ax8860_delta", [5, mr as u32, 16]);
    }
    let g = mk_d([16, 16, 4, 2, 32, 32], Decay::Scalar);
    let mut gb = g.clone();
    gb.entries[0].inputs[..5]
        .iter_mut()
        .for_each(|x| x.ty.dtype = DType::Bf16);
    let mut p = Parity::new(&g, bf16_pins().outputs(BF16_FORM));
    p.planned = &gb;
    let s8 = &[0, 1, 2, 3, 4, 5, 6, 7][..];
    for c in [
        (s8, &[0; 8][..]),
        (s8, &[0, 1, 1, 1, 1, 1, 1, 1]),
        (&[7, 1, 7, 2, 3, 4, 5, 6], &[0, 2, 1, 2, 2, 2, 2, 2]),
        (&[0, 1, 0, 2], &[2, 3, 0, 3]),
        (&[9; 10], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        (&[9; 10], &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]),
    ] {
        run(&mut p, 16, 5, c, "ax8860_delta", 0.03);
    }
    let (s0, s1) = ([(Seqs, 16), (Rows, 8)], [(Seqs, 16), (Rows, 2)]);
    let (mut i0, mut i1) = (p.inputs(&s0), p.inputs(&s1));
    scale_delta(&mut i0);
    scale_delta(&mut i1);
    let (p0, p1) = (&[1, 2, 1, 3, 4, 5, 6, 7], &[0, 4, 1, 0, 4, 4, 4, 4]);
    (i0[5], i0[6], i1[5], i1[6]) = (u32_t(p0), u32_t(p1), u32_t(&[1, 3]), u32_t(&[2, 1]));
    let m = [true, false, true, true, false, false, false, false];
    assert!(p.peek_commit([&s0, &s1], [&i0, &i1], 5, &m, "ax8860_delta") < 0.03);
}

#[test]
fn ssm_rules() {
    let mk = |max_rows, context, heads, state_dim| {
        ssm_scan(&SsmScan {
            seqs: 4,
            context,
            max_rows,
            heads,
            groups: 2,
            state_dim,
            head_dim: 20,
        })
    };
    let (rag, d) = (mk(Some(8), 0, 4, 12), device(Pins::default()));
    check(&rag, 5, "ax8860_ssm", Pins::default(), 1e-4, true);
    check(&rag, 5, "ax8860_ssm", bf16_pins(), 0.03, false);
    let pl = |r| lower(&rag, 0, &[(Seqs, 4), (Rows, r)], &d).unwrap();
    let (p1, p2, p4) = (pl(1), pl(2), pl(4));
    let iso = |poison: f32| {
        let (mut bd, mut par) = (Board::default(), Parity::new(&rag, Pins::default()));
        let mut go = |p: &Plan, sl: &[u32], ps: &[u32], bad: usize| {
            let mut v = par.inputs(&[(Seqs, 4), (Rows, sl.len() as u64)]);
            if bad < sl.len() {
                let mut x = v[0].floats().unwrap().to_vec();
                let w = x.len() / sl.len();
                x[bad * w..(bad + 1) * w].fill(poison);
                v[0] = Tensor::f32(v[0].shape.clone(), x);
            }
            (v[5], v[6]) = (u32_t(sl), u32_t(ps));
            p.outputs[0].slot.form.unpack_all(&bd.run(p, &[], &v)[0])
        };
        let _ = go(&p2, &[0, 0], &[0, 1], 9);
        let (o2, mut o1) = (go(&p2, &[1, u32::MAX], &[0, 0], 1), go(&p1, &[0], &[2], 9));
        let o4 = go(&p4, &[0, 1, 0, 0], &[0, 0, 1, 1], 1);
        let w = o4.len() / 4;
        assert!(o2[o2.len() / 2..].iter().all(|&v| v == 0.0) && o4[2 * w..3 * w] == o4[3 * w..]);
        o1.extend([&o4[2 * w..3 * w], &go(&p2, &[1, 0], &[0, 3], 9)].concat());
        assert!(o1.iter().all(|v| v.is_finite()));
        o1.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let clean = iso(0.25);
    assert_eq!((iso(f32::INFINITY), iso(f32::NAN)), (clean.clone(), clean));
    let fwd = mk(None, 128, 8, 16);
    for (pins, ctx, tol) in [(Pins::default(), 13u64, 1e-4), (bf16_pins(), 16, 0.03)] {
        let mut pf = Parity::new(&fwd, pins);
        let mut fi = pf.inputs(&[(Seqs, 2), (Context, ctx)]);
        let decs = fi[3].floats().unwrap().iter().map(|v| -v.abs() * 0.3);
        fi[3] = Tensor::f32(fi[3].shape.clone(), decs.collect());
        assert!(pf.step(&[(Seqs, 2), (Context, ctx)], &fi, &["ax8860_ssm"]) < tol);
    }
    let f16 = Pins::default().outputs(form::named("f16").unwrap());
    assert!(lower(&fwd, 0, &[(Seqs, 1), (Context, 128)], &device(bf16_pins())).is_ok());
    assert!(lower(&fwd, 0, &[(Seqs, 1), (Context, 4)], &device(f16)).is_err());
}
