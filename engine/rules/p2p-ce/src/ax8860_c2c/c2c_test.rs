use super::{Ax8860C2c as C2c, CollectiveOp as Op, *};
use ax_sim::link::Fabric;
use ax_tinyc::asm::{ChipAddress, read_axmodel};
use tessera_lower::Knobs;
use tessera_mem::DType::{Bf16, F16, F32};

fn rng(mut s: u64) -> impl FnMut(usize) -> usize {
    move |n| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 32) as usize) % n
    }
}

fn enc(v: &[f32], dt: DType) -> Vec<u8> {
    let f = |x: &f32| x.to_le_bytes()[usize::from(dt == Bf16) * 2..].to_vec();
    v.iter().flat_map(f).collect()
}

fn dec(b: &[u8], dt: DType) -> Vec<f32> {
    let f2 = |&c: &[u8; 2]| f32::from_le_bytes([0, 0, c[0], c[1]]);
    let f4 = |&c: &[u8; 4]| f32::from_le_bytes(c);
    match dt {
        Bf16 => b.as_chunks::<2>().0.iter().map(f2).collect(),
        _ => b.as_chunks::<4>().0.iter().map(f4).collect(),
    }
}

fn ca(s: &str, chip: u8) -> ChipAddress {
    let name = s.into();
    ChipAddress { name, chip }
}

fn fake(a: &ChipAddress) -> Option<u64> {
    Some(0x2000_0000 + u64::from(a.chip) * 0x1000 + u64::from(a.name == "out") * 0x100)
}

#[test]
fn ring_collectives_parity() {
    use Op::*;
    let add = |w: &mut [f32], v: &[f32]| w.iter_mut().zip(v).for_each(|(a, b)| *a += b);
    // 96-byte shard (3 x 32B lines) tests asymmetric split.
    for (r, ch, dt) in [(2, 1, Bf16), (2, 2, F32), (4, 1, F32), (4, 2, Bf16)] {
        let (sh, bc) = (if dt == Bf16 { 48 } else { 24 }, Broadcast { root: r - 1 });
        let n = r * sh;
        for op in [AllReduce, AllGather, ReduceScatter, bc] {
            let cfgs = C2c::ring_configs(op, r, n, dt, ch, 32);
            let mut fab = Fabric::new(&C2c::compile_ring(&cfgs).unwrap()).unwrap();
            let in_n = if op == AllGather { sh } else { n };
            let out_n = if op == ReduceScatter { sh } else { n };
            for l in 0..3usize {
                let mut want = vec![0.0f32; n];
                for c in 0..r {
                    let v: Vec<_> = (0..in_n).map(|i| (l * 17 + c * 5 + i % 6) as f32).collect();
                    match op {
                        AllReduce | ReduceScatter => add(&mut want, &v),
                        AllGather => want[c * sh..][..sh].copy_from_slice(&v),
                        Broadcast { root } if c == root => want = v.clone(),
                        _ => {}
                    }
                    *fab.buffer(c, "x").unwrap() = enc(&v, dt);
                    *fab.buffer(c, "out").unwrap() = enc(&vec![-999.0; out_n], dt);
                }
                fab.run(1, &mut rng((l * 17 + r * 3 + ch) as u64)).unwrap();
                for c in 0..r {
                    let a = usize::from(op == ReduceScatter) * c * sh;
                    assert_eq!(dec(fab.buffer(c, "out").unwrap(), dt), want[a..a + out_n]);
                }
            }
        }
    }
}

#[test]
fn resident_session_race() {
    const RES: &str = "kernel c2c_res\nparam rank = 0\ncores 1\nresident {\n\
        run ar = \"allreduce.axk\" (rank = rank, ranks = 4, elems = 64, channels = 2, fp32 = 1, chunk = 32)\n}\n";
    let (src, u) = (
        C2c::resident_source(RES).unwrap(),
        C2c::unresolved_addresses,
    );
    let cd = ["rank=0", "command_chain=1"];
    let mut r = src.module(&cd).unwrap();
    assert!(!u(&r).is_empty() && C2c::bind_module(&mut r, |_| None).is_err());
    assert!(C2c::bind_module(&mut r, fake).is_ok() && write_axmodel(&r).is_ok());
    let ccmds = src.commands(&cd).unwrap();
    let c0 = &ccmds.commands[0];
    let e = |i, f: fn(&_) -> _| C2c::launch_tensors(c0, i, &[0x2000], f).is_err();
    assert!(e(&[], fake) && e(&[0x1001], fake) && e(&[0x1000], |_| None));
    let ok = C2c::launch_tensors(c0, &[0x1000], &[0x2000], fake).unwrap();
    assert_eq!(ok.len(), 2 + c0.remote.len());
    #[cfg(feature = "ax8860")]
    {
        use std::sync::{Arc, atomic::AtomicU64, atomic::Ordering::Relaxed};
        use tessera_ax8860_rt::session::{Block, Host, Task};
        struct H(ax_sim::exec::Memory, AtomicU64);
        impl Host for H {
            fn alloc(&self, w: usize) -> Result<(u64, u64), String> {
                let b = self.0.alloc(4 * w as u64, 32, false)?;
                self.1.store(b.0, Relaxed);
                Ok((b.0, b.1 as u64))
            }
            fn free(&self, b: Block) {
                let _ = self.0.free(b.device);
            }
            fn launch(&self, _: &[Block], _: &[Block]) -> Result<Box<dyn Task>, String> {
                Err("unused".into())
            }
        }
        let h = Arc::new(H(ax_sim::exec::Memory::new(), AtomicU64::new(0)));
        let sess = Session::new(h.clone(), ccmds, 1, Stay::default()).unwrap();
        let c = &sess.commands().commands[0];
        let entry = C2c::resident_entry(c, &[0x1000], &[0x2000], vec![], fake).unwrap();
        let want: Vec<_> = ok.iter().flat_map(|a| (a / 32).to_le_bytes()).collect();
        let _chain = sess.chain(&[vec![entry]]).unwrap();
        let mut raw = vec![0u8; want.len()];
        h.0.read(h.1.load(Relaxed), &mut raw).unwrap();
        assert_eq!(raw, want);
        let _ = |d: &Driver, s: &Source| C2c::open_resident(d, s, &[], Stay::default(), |_| None);
    }
    let d: Vec<_> = (0..4).map(|r| format!("rank={r}")).collect();
    let cmds: Vec<_> = d.iter().map(|s| src.commands(&[s]).unwrap()).collect();
    let mods: Vec<_> = d.iter().map(|s| src.module(&[s]).unwrap()).collect();
    let val = |s: usize, c: usize, i: usize| ((s + 1) * 100 + c * 7 + i % 5) as f32;
    let check = |ch: &mut ax_sim::link::Chips, c: usize, s: usize| -> Result<(), String> {
        let got = dec(ch.buffer(c, "out").ok_or("out")?, F32);
        let ok = (0..64).all(|i| got[i] == (0..4).map(|r| val(s, r, i)).sum::<f32>());
        ok.then_some(()).ok_or("bad".into())
    };
    for seed in 0..40u64 {
        let mut fab = Fabric::new(&mods).unwrap();
        let _ = ["x", "out", "table ar"].map(|n| fab.chips().add_buffer(n, 256));
        let (mut st, mut pick) = ([(0usize, false); 4], rng(seed + 9001));
        let mut host = |chips: &mut ax_sim::link::Chips| -> Result<(), String> {
            let c = pick(4);
            let (step, busy) = st[c];
            if step == 3 || (busy && chips.buffer(c, "done").ok_or("d")?[8] != (step + 1) as u8) {
                return Ok(());
            }
            if busy {
                check(chips, c, step)?;
                st[c] = (step + 1, false);
                return Ok(());
            }
            let x: Vec<_> = (0..64).map(|i| val(step, c, i)).collect();
            *chips.buffer(c, "x").ok_or("x")? = enc(&x, F32);
            *chips.buffer(c, "out").ok_or("out")? = enc(&[-777.0; 64], F32);
            let (cmd, ci) = (&cmds[c], &cmds[c].commands[0]);
            let io = [ca("x", c as u8), ca("out", c as u8)];
            let mut rows = Vec::new();
            for a in io.iter().chain(&ci.remote) {
                rows.extend(chips.address(c, a).ok_or("a")?.to_le_bytes());
            }
            chips.buffer(c, "table ar").ok_or("tbl")?[..rows.len()].copy_from_slice(&rows);
            let ta = chips.address(c, &ca("table ar", c as u8)).ok_or("t")?;
            let mut w = vec![0u32; cmd.words as usize];
            (w[0], w[1], w[2]) = (1, u32::from(step + 1 < 3), (step + 1) as u32);
            w[ci.table as usize..][..2].copy_from_slice(&[ta as u32, (ta >> 32) as u32]);
            ci.select.iter().for_each(|&sel| w[sel as usize] = 1);
            *chips.buffer(c, "command").ok_or("cmd")? =
                w.into_iter().flat_map(u32::to_le_bytes).collect();
            st[c].1 = true;
            Ok(())
        };
        fab.run_with_host(1, &mut rng(seed), &mut host).unwrap();
        for (c, &(s, b)) in st.iter().enumerate() {
            assert!(s + usize::from(b) == 3 && (!b || check(fab.chips(), c, s).is_ok()));
        }
    }
    let (k, ar, bc) = (Knobs::default(), Op::AllReduce, Op::Broadcast { root: 0 });
    let tuned = |n, r| RingConfig::tuned(ar, 0, 4, n, Bf16, &k, "AX8860P", r);
    let mut cfg = tuned(4096, 16);
    assert!(cfg.channels == 2 && cfg.chunk_bytes == 4 << 20 && tuned(64, 1).channels == 1);
    assert!(C2c::eligible(cfg, &k, "AX8860P", 16).unwrap());
    let mut bad = C2c::ring_configs(ar, 4, 256, Bf16, 2, 1024);
    let mut mods = C2c::compile_ring(&bad).unwrap();
    bad[2].channels = 1;
    let e1 = C2c::validate_ring(&bad).is_err();
    (bad[2].channels, bad[2].rank) = (2, 1);
    assert!(e1 && C2c::validate_ring(&bad).is_err());
    assert!(C2c::compile_rank(RingConfig { dtype: F16, ..cfg }).is_err());
    let models = C2c::bind_ring(&mut mods, |_, a| fake(a)).unwrap();
    for (m, b) in mods.iter().zip(&models) {
        assert!(u(m).is_empty() && read_axmodel(b).unwrap().link == m.link);
    }
    cfg.elems = 1 << 20;
    let (mut c1, mut c2) = (cfg, cfg);
    (c1.channels, c2.op) = (1, bc);
    let est = |c| C2c::estimate_us(c).unwrap();
    assert!(AX8860_LANES == 16 && est(cfg) < est(c1) && est(c2) > est(cfg));
    let _: fn(&tessera_lower::Tree) -> bool = C2c::can_lower;
}
