use super::fuse_ar::{bind_args, direct_slot};
use tessera_gpukit::launch::Bound;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Arg, Extent, Slot};

fn ptr(b: Bound<'_>) -> u64 {
    let Bound::Pointer(p) = b else {
        panic!("expected Pointer")
    };
    p
}

#[test]
fn direct_binds() {
    // Three-slot direct schedule avoids consecutive and wrap-around reuse.
    for count in [2usize, 3, 4, 5, 17, 278] {
        let sched: Vec<usize> = (0..count).map(|i| direct_slot(i, count)).collect();
        assert!(sched.windows(2).all(|w| w[0] != w[1]), "count {count}");
        assert_ne!(sched[count - 1], sched[0]);
        assert!(sched.iter().all(|&s| s < 3), "count {count}");
    }
    let other = Slot::floats(2, 64);
    let target = Slot {
        form: BF16_FORM,
        offset: 64,
        ..Slot::floats(1, 128)
    };
    let zero = Extent::Fixed(0);
    let args = [
        Arg::Buffer(other, zero),
        Arg::Buffer(target, Extent::Fixed(16)),
        Arg::Mx4Kn(other),
        Arg::Mx4Cs(other),
    ];
    let face = Some((target, 0x8000_0000));
    let scale = |s: Slot| (s.buffer as u64 + 1) * 0x1000;
    let base = |s: Slot| s.buffer as u64;
    let kn = |kind, s: Slot| match kind {
        tessera_steps::mx4_kn::Mx4Kind::Kn => (s.buffer as u64 + 1) * 0x9000,
        tessera_steps::mx4_kn::Mx4Kind::Cs => 0,
    };
    let bound = bind_args(&args, face, scale, base, kn).unwrap();
    let ptrs: Vec<u64> = bound.bound().map(ptr).collect();
    assert_eq!(ptrs, vec![0x3000, 0x8000_0000 + 32, 0x1_b000, 0]);
    assert!(bind_args(&[Arg::Mx4Kn(other)], None, scale, base, |_, _| 0).is_err());
}

#[test]
fn split_gather_rows_overlap() {
    use super::{Runner, replay_test::*};
    use crate::tiny_test::{TinyDevice, make_plan, step_of};
    use tessera_engine_settings::Settings;
    use tessera_lower::kernels::{GatherRows, Map, MapStage, ReduceScatter};
    use tessera_lower::{KernelRef, form::F32_FORM};
    use tessera_mem::DType;
    use tessera_steps::hazard::COMM_LANE as C;

    let (_guard, ctx) = lanes_ctx();
    let (ol, f, w) = (|s| KernelRef::new(OneLaunch(s)), Slot::floats, DType::F32);
    let gr = |len| {
        KernelRef::new(GatherRows {
            start: 0,
            len,
            wire: w,
            bf16: false,
        })
    };
    let go = |r: &Runner<TinyDevice>, s: &mut SplitMockSum| {
        s.events.clear();
        arm(ctx, 0, 0);
        let out = r.launch_all(0..6, Some(s), false);
        out.map_err(|e| e.into_error()).unwrap();
    };
    let s1 = vec![
        step_of(0, ol("prep"), vec![f(0, 128)], f(1, 128)),
        step_of(C, gr(128), vec![f(1, 128)], f(2, 256)),
        step_of(0, ol("route"), vec![f(0, 128)], f(3, 16)),
        step_of(C, gr(16), vec![f(3, 16)], f(4, 32)),
        step_of(0, ol("sh"), vec![f(2, 256)], f(7, 16)),
        step_of(0, ol("join"), vec![f(4, 32), f(7, 16)], f(8, 16)),
    ];
    let p = make_plan(vec![1024; 9], s1);
    let r = Runner::<TinyDevice>::new(p, &Settings::default()).unwrap();
    let mut sum = SplitMockSum {
        ctx,
        allow_split: true,
        allow_norm: false,
        allow_gr_split: true,
        direct: None,
        events: vec![],
    };
    go(&r, &mut sum);
    let ks: Vec<_> = sum.events.iter().map(|e| (e.0, e.1)).collect();
    let w4 = [
        ("gr_send", 0),
        ("gr_wait", 0),
        ("gr_send", 0),
        ("gr_wait", 0),
    ];
    assert_eq!(ks, w4);
    let e = &sum.events;
    assert_eq!((e[0].2, e[2].2), (e[1].2, e[3].2));
    assert!(
        ctx.state()
            .events
            .iter()
            .all(|x| !x.starts_with("la") || x.ends_with(":0"))
    );
    sum.allow_gr_split = false;
    go(&r, &mut sum);
    assert!(sum.events.iter().all(|e| e.0 == "gather_rows" && e.1 == C));
    // RS+add+norm redirect forwards scratch pointer to split GatherRows.
    let rs = KernelRef::new(ReduceScatter {
        start: 0,
        total: 128,
        wire: w,
        bf16: false,
    });
    let (ms, f2) = (vec![MapStage::Add], vec![F32_FORM; 2]);
    let add = KernelRef::new(Map(ms, vec![None], f2, F32_FORM, false));
    let norm = KernelRef::new(NormLaunch("block_norm", 4, 16, 1e-6f32.to_bits()));
    let s2 = vec![
        step_of(C, rs, vec![f(0, 128)], f(1, 64)),
        step_of(C, add, vec![f(1, 64), f(2, 64)], f(3, 64)),
        step_of(C, norm, vec![f(3, 64), f(4, 16)], f(2, 64)),
        step_of(C, gr(64), vec![f(2, 64)], f(5, 128)),
        step_of(0, ol("indep"), vec![f(6, 16)], f(7, 16)),
        step_of(0, ol("use"), vec![f(5, 128), f(7, 16)], f(8, 16)),
    ];
    let mut rp = make_plan(vec![512; 9], s2);
    rp.ranks = 2;
    let rr = Runner::<TinyDevice>::new(rp, &Settings::default()).unwrap();
    (sum.allow_norm, sum.allow_gr_split) = (true, true);
    go(&rr, &mut sum);
    let t = 0x7000_0000;
    let w3 = [("rs_norm", C, t), ("gr_send", 0, t), ("gr_wait", 0, t)];
    assert_eq!(sum.events, w3);
}
