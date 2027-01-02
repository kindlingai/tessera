use tessera_engine_comm::{pack_wire, summed, summed_into, wire_dtype};
use tessera_mem::DType;

#[test]
fn summed_rank_order() {
    // Non-associative values verify exact left-to-right rank order.
    let order = [[1e8f32, -1e8], [1.0, 1e8], [-1e8, 1.0], [2.0, -1.0]];
    let got = summed(order.iter().map(|p| &p[..]), |x| x);
    assert_eq!(got, [2.0, 0.0]);

    for k in [1usize, 2, 3, 4, 5, 8, 10] {
        for len in [0usize, 1, 4095, 4096, 4097, 9000] {
            let parts: Vec<Vec<f32>> = (0..k)
                .map(|r| {
                    (0..len)
                        .map(|i| ((i * 13 + r * 31) as f32) * 0.003 - 10.0)
                        .collect()
                })
                .collect();
            let got = summed(parts.iter().map(Vec::as_slice), |x| (x * 0.5).round());
            let mut want: Vec<f32> = parts[0].iter().map(|&x| (x * 0.5).round()).collect();
            for p in &parts[1..] {
                for (a, &b) in want.iter_mut().zip(p) {
                    *a += (b * 0.5).round();
                }
            }
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits(), "k={k} len={len}");
            }
        }
    }
    // Bit-exact parity for pack_wire and summed_bytes across all float wires.
    let raw: Vec<Vec<f32>> = (0..4)
        .map(|r| {
            (0..2053)
                .map(|i| ((i * 17 + r * 29) as f32) * 0.01 - 10.0)
                .collect()
        })
        .collect();
    let f32_bytes: Vec<Vec<u8>> = raw
        .iter()
        .map(|v| v.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    for wire in [DType::F32, DType::Bf16, DType::F16, DType::Fp8] {
        let wd = wire_dtype(DType::F32, wire);
        let packed: Vec<Vec<u8>> = f32_bytes
            .iter()
            .map(|b| pack_wire(b, DType::F32, wire).unwrap_or_else(|| b.clone()))
            .collect();
        let refs: Vec<&[u8]> = packed.iter().map(Vec::as_slice).collect();
        let want = summed(raw.iter().map(Vec::as_slice), |x| wire.round(x));
        let mut got_f32 = vec![0u8; (2053 - 17) * 4];
        summed_into(&refs, wd, 17..2053, false, &mut got_f32);
        let got_vals: Vec<f32> = got_f32
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        for (a, b) in got_vals.iter().zip(&want[17..]) {
            assert_eq!(a.to_bits(), b.to_bits(), "wire={wire:?}");
        }
        let mut got_bf16 = vec![0u8; 2053 * 2];
        summed_into(&refs, wd, 0..2053, true, &mut got_bf16);
        let want_bf16 = pack_wire(
            &want
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
            DType::F32,
            DType::Bf16,
        )
        .unwrap();
        assert_eq!(got_bf16, want_bf16, "bf16 out wire={wire:?}");
    }
    // IEEE 754 binary16 for 1.5 and -2.0.
    let f16_in: Vec<u8> = [0x3e00u16, 0xc000u16]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    for (src, wire) in [
        (DType::F16, DType::Bf16),
        (DType::F16, DType::Fp8),
        (DType::F16, DType::F16),
        (DType::F16, DType::F32),
    ] {
        let wd = wire_dtype(src, wire);
        let packed = pack_wire(&f16_in, src, wire).unwrap_or_else(|| f16_in.clone());
        let mut out = [0u8; 8];
        summed_into(&[&packed, &packed], wd, 0..2, false, &mut out);
        let vals: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(vals, [3.0, -4.0], "src={src:?} wire={wire:?}");
    }
    assert_eq!(wire_dtype(DType::U32, DType::Bf16), DType::U32);
    assert_eq!(pack_wire(&[0; 4], DType::U32, DType::Bf16), None);
    assert_eq!(wire_dtype(DType::Fp8, DType::Bf16), DType::Fp8);
    assert_eq!(pack_wire(&[0; 2], DType::Fp8, DType::Bf16), None);
}

#[cfg(unix)]
#[test]
fn shm_bus_exchange() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;
    use tessera_engine_comm::{
        Blocking, Error, Memory, RoundLimit, ShmBus, ShmConfig, Transport, exchange_regions,
    };

    struct FlagGuard(Arc<AtomicBool>);
    impl Transport for FlagGuard {
        fn rank(&self) -> u32 {
            0
        }
        fn ranks(&self) -> u32 {
            2
        }
        fn alive(&self) -> bool {
            self.0.load(Ordering::Acquire)
        }
        fn exchange(&mut self, _: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
            Ok(vec![])
        }
    }

    fn open<G: Transport + Send>(
        n: u32,
        cfg: ShmConfig,
        guard: &(impl Fn(Blocking<Memory>) -> Option<G> + Sync),
    ) -> Vec<ShmBus<G>> {
        let links = Memory::ranks(n, &exchange_regions(n, 4096));
        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for link in links {
                hs.push(s.spawn(move || {
                    let mut boot = Blocking::new(link, 4096, Duration::from_secs(10));
                    let bus = ShmBus::connect_with(&mut boot, cfg, RoundLimit::default()).unwrap();
                    match guard(boot) {
                        Some(g) => bus.with_guard(g),
                        None => bus,
                    }
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }
    let no_guard = |_: Blocking<Memory>| -> Option<tessera_engine_comm::Sockets> { None };
    let cfg = ShmConfig {
        slot_bytes: 4096,
        fast_spins: 16,
        ..ShmConfig::default()
    };
    let mut buses = open(4, cfg, &Some);
    std::thread::scope(|s| {
        for (r, mut bus) in buses.drain(..).enumerate() {
            s.spawn(move || {
                let big = vec![r as u8 + 1; 10_000 + r * 300];
                let got = bus.exchange(&big).unwrap();
                for (k, part) in got.iter().enumerate() {
                    assert_eq!((part.len(), part[0]), (10_000 + k * 300, k as u8 + 1));
                }
                let mut seen = Vec::new();
                bus.exchange_view(&[r as u8 + 10; 32], &mut |parts| {
                    seen = parts.iter().map(|p| p.to_vec()).collect();
                })
                .unwrap();
                assert_eq!((seen.len(), seen[3][0]), (4, 13));
            });
        }
    });
    // Four ranks keep 16 MiB slots by default.
    let mut auto = open(4, ShmConfig::default(), &Some);
    assert_eq!(auto[0].slot_bytes(), 16 << 20);
    std::thread::scope(|s| {
        for (r, mut bus) in auto.drain(..).enumerate() {
            s.spawn(move || {
                assert_eq!(bus.exchange(&[r as u8]).unwrap(), [[0], [1], [2], [3]]);
            });
        }
    });
    // Last-round close race: peer publishes then disconnects before read.
    let alive = Arc::new(AtomicBool::new(true));
    let mut pair = open(
        2,
        ShmConfig {
            slot_bytes: 4096,
            fast_spins: 0,
            ..ShmConfig::default()
        },
        &|_| Some(FlagGuard(alive.clone())),
    );
    let (mut r0, mut r1) = (pair.remove(0), pair.remove(0));
    std::thread::scope(|s| {
        let flag = alive.clone();
        let t1 = s.spawn(move || {
            let got = r1.exchange(&[7, 8]).unwrap();
            drop(r1);
            flag.store(false, Ordering::Release);
            got
        });
        assert_eq!(r0.exchange(&[5, 6]).unwrap(), [[5, 6], [7, 8]]);
        assert_eq!(t1.join().unwrap(), [[5, 6], [7, 8]]);
    });
    // Idle rank 0 after wait_limit without guard still succeeds.
    let short = ShmConfig {
        slot_bytes: 4096,
        wait_limit: Some(Duration::from_millis(60)),
        ..ShmConfig::default()
    };
    let mut idle = open(2, short, &no_guard);
    let (mut r0, mut r1) = (idle.remove(0), idle.remove(0));
    std::thread::scope(|s| {
        let t1 = s.spawn(move || r1.exchange(&[9, 10]).unwrap());
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(r0.exchange(&[3, 4]).unwrap(), [[3, 4], [9, 10]]);
        assert_eq!(t1.join().unwrap(), [[3, 4], [9, 10]]);
    });
    // Stalled follower after rank 0 begins hits actual wait_limit.
    let mut trio = open(3, short, &no_guard);
    let mut t0 = trio.remove(0);
    let err = t0.exchange(&[1, 2]).unwrap_err();
    assert!(matches!(err, Error::Link(ref msg) if msg.contains("within 60 ms")));
    drop(trio);
    // Caught panic in exchange_view marks closed on next call.
    let mut pair = open(2, cfg, &no_guard);
    let (mut p0, mut p1) = (pair.remove(0), pair.remove(0));
    std::thread::scope(|s| {
        let t1 = s.spawn(move || {
            assert_eq!(p1.exchange(&[1]).unwrap(), [[0], [1]]);
            p1.exchange(&[2])
        });
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = p0.exchange_view(&[0], &mut |_| panic!("boom"));
        }));
        assert!(panicked.is_err() && p0.exchange(&[3]).is_err());
        assert!(matches!(t1.join().unwrap(), Err(Error::Link(_))));
    });
}
