use super::shard::scatter_packed_shards;
use crate::{PleConfig, PleRowFormat, PleShard, PleStore, PleTable, Row};
use tessera_graph::{Bf16, E4M3};
use tessera_mem::{form::Form, ple::FP8_ROW96_BF16};
use tessera_testkit::Scratch;

#[test]
fn fp8_row_packed_parity() {
    let dir = Scratch::new("ple-fp8-packed");
    let (heads, dim, stride, total) = (16usize, 96usize, 128usize, 80usize);
    let tables: Vec<_> = (0..4usize)
        .map(|t| {
            let path = dir.join(format!("l{t}.bin"));
            let mut raw = vec![0u8; total * stride];
            for r in 0..total {
                let off = r * stride;
                let s = ((r % 7) as f32 - 3.0) * 0.05 + 0.02 * (t + 1) as f32;
                let s = if r % 9 == 0 { 0.0 } else { s };
                for d in 0..dim {
                    let v = (((r * 17 + d * 7 + t * 5) % 31) as f32 - 15.0) * 0.25;
                    raw[off + d] = E4M3::from(v).0;
                }
                raw[off + dim..off + dim + 2].copy_from_slice(&Bf16::from(s).0.to_le_bytes());
            }
            std::fs::write(&path, &raw).unwrap();
            let mul = vec![101 + t as i64 * 2, 211 + t as i64 * 2, 307 + t as i64 * 2];
            PleTable {
                shards: vec![PleShard::new(path, 0, total as u64)],
                format: PleRowFormat::Fp8RowScale { stride },
                multipliers: mul,
                offsets: (0..heads as i64).map(|h| h * 5).collect(),
                vocab_sizes: vec![5i64; heads],
                token_map: None,
                row_dim: None,
                cache_rows: None,
                trellis: None,
            }
        })
        .collect();
    let mut cfg = PleConfig {
        tables,
        pad_token: 0,
        stop_at_eos: false,
        row_dim: dim,
        cache_rows: 32,
    };
    assert_eq!(cfg.packed_form(), Some("fp8_row96_bf16"));
    let open = |c: &PleConfig| PleStore::open(c.clone()).unwrap();
    let (mut rs, mut ps) = (open(&cfg), open(&cfg));
    ps.set_packed_prefetch(true);
    assert_eq!(ps.packed_row_bytes(), 6272);
    let mk = |n| {
        let f = |i| Row {
            slot: 0,
            token: ((i * 7 + 3) % 64) as u32,
            position: i as u32,
        };
        (0..n).map(f).collect::<Vec<_>>()
    };
    let rev: &[u32] = &[7, 6, 5, 4, 3, 2, 1, 0];
    for (n, filled, own, inv) in [
        (1, 1, None, None),
        (7, 8, None, None),
        (8, 8, None, Some(rev)),
        (64, 64, Some((32, 64)), None),
        (3, 8, Some((4, 8)), None),
        (4096, 4096, None, None),
    ] {
        let rows = mk(n);
        if n == 64 {
            ps.set_hint(rows.clone());
            ps.start_hint_owned(|k| k, |_| own);
        }
        let want = rs.fill_owned_inv(&rows, filled, own, inv).unwrap();
        let raw = ps.fill_packed(&rows, filled, own, inv).unwrap();
        assert_eq!(raw.len(), own.map_or(filled, |(a, b)| b - a) * 6272);
        assert!(n != 4096 || raw.len() == 25_690_112);
        let got = FP8_ROW96_BF16.unpack_all(&raw);
        let wf = want.floats().unwrap();
        assert!(got.iter().zip(wf).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    let rows7 = mk(7);
    let (mut r0, mut r1) = (open(&cfg), open(&cfg));
    r0.set_rank_shard(0, 2);
    r1.set_rank_shard(1, 2);
    let parts = [
        r0.fill_packed_shard(&rows7, 7, 0, 2).unwrap(),
        r1.fill_packed_shard(&rows7, 7, 1, 2).unwrap(),
    ];
    let (meta, rb) = r0.packed_layout();
    let full = scatter_packed_shards(meta, &parts, (7, 8), rb, 2).unwrap();
    let w8 = open(&cfg).fill(&rows7, 8).unwrap();
    assert_eq!(FP8_ROW96_BF16.unpack_all(&full), w8.floats().unwrap());
    let base_b = cfg.host_bytes();
    cfg.set_cache_rows(0);
    assert_eq!(cfg.host_bytes(), base_b);
    cfg.set_cache_rows(1024);
    assert!(cfg.tables.iter().all(|t| t.cache_rows == Some(128)));
    cfg.set_cache_mib(1);
    assert!(cfg.host_bytes() <= (1 << 20));
}
