use super::moe_decode::{dec_pick, push_dec_prune};
use super::moe_prefill::{pf_pick, push_pf_prune};
use super::moe_split::{
    DecodeKnobs, PickedTrellisReduce, PickedTrellisSplit, pre_entry_row, reduce_load, split_load,
};
use tessera_lower::form::named;
use tessera_lower::sites::Coded;

fn sample_site(turned: bool, post: u32, x_bf16: bool, y_bf16: bool, o_bf16: bool) -> Coded {
    let form = named("trellis_k3_pmcgx").unwrap();
    Coded {
        rows: 8,
        n: 1024,
        k: 2048,
        count: 8,
        repeat: 4,
        first: 0,
        su_first: 0,
        sv_first: 0,
        turned,
        post,
        cap: 0.0,
        form,
        x_bf16,
        y_bf16,
        o_bf16,
    }
}

#[test]
fn split_reduce_load_stages() {
    let sk_u = PickedTrellisSplit {
        site: sample_site(false, 0, false, false, false),
        bits: 3,
        book: 2,
        ks: 2,
        dk: DecodeKnobs {
            chunk: None,
            min_blocks: Some(8),
            gen_min_blocks: Some(13),
            evict: None,
            pf_min_blocks: None,
        },
    };
    let split = |site| split_load(&PickedTrellisSplit { site, ..sk_u }, 0).unwrap();
    let lu = split(sk_u.site);
    assert_eq!((lu.reads.len(), lu.written), (3, (4 * 8 * 1024 * 2) as f64));
    let turned_post0 = sample_site(true, 0, true, false, false);
    let turned_post2 = sample_site(true, 2, true, true, true);
    let (lt0, lt2) = (split(turned_post0), split(turned_post2));
    // Producer reads X, W, IDs, and SU only.
    assert_eq!(
        (lt0.reads.len(), &lt0.reads, lt0.written),
        (4, &lt2.reads, lt2.written)
    );
    // Reduce reads partials, IDs, SV, and post extra.
    let base = PickedTrellisReduce {
        site: sk_u.site,
        ks: 2,
        min_blocks: None,
    };
    let red = |site| reduce_load(&PickedTrellisReduce { site, ..base }, 0).unwrap();
    let (r0, r2, r7) = (
        red(turned_post0),
        red(turned_post2),
        red(sample_site(true, 7, true, true, true)),
    );
    assert_eq!((r0.reads.len(), r2.reads.len(), r7.reads.len()), (3, 4, 4));
    assert_eq!(
        (r0.written, r2.written, r7.written),
        (
            (4 * 8 * 1024) as f64,
            (2 * 8 * 1024) as f64,
            (2 * 8 * 1024) as f64,
        )
    );
    assert_eq!(r2.reads[3], (2 * 8 * 1024) as f64);
    assert_eq!(r7.reads[3], (2 * 8 * 1024) as f64);
}

/// Uniform q7x decode, prefill, and picked entries.
#[test]
fn q7x_entries() {
    let tags = [(3, "k0p75"), (4, "k1"), (5, "k1p25")];
    let chk = |defs: &[(&str, usize)], pfx: &str, k4: u32| {
        let get = |k: &str| defs.iter().find(|d| d.0 == k).map(|d| d.1);
        assert_eq!(get(&format!("{pfx}_ONLY_BOOK")), Some(6));
        assert_eq!(get(&format!("{pfx}_ONLY_K2")), Some(k4 as usize));
        assert_eq!(get(&format!("{pfx}_ONLY_K")), None);
    };
    let pf_slots = ["pf_fc1", "pf_fc1f1", "pf_fc1f2", "pf_dn1", "pf_dn2"];
    for (k4, tag) in tags {
        for (slot, kind) in ["fc1", "down_s", "down_d"].iter().enumerate() {
            let (e, k2, _) = dec_pick(slot, &[(k4, 6); 3]);
            assert_eq!(
                (e, k2),
                (format!("dec_{kind}_{tag}_q7x_v3").as_str(), false)
            );
            let mut defs = Vec::new();
            push_dec_prune(&mut defs, e);
            chk(&defs, "DEC", k4);
        }
        for (slot, pfx) in pf_slots.iter().enumerate() {
            for (mx8, sfx) in [(true, ""), (false, "_f16")] {
                let (e, k2, _) = pf_pick(slot, &[(k4, 6); 3], mx8, 64);
                assert_eq!((e, k2), (format!("{pfx}_{tag}_q7x{sfx}").as_str(), false));
                let mut defs = Vec::new();
                push_pf_prune(&mut defs, e);
                chk(&defs, "PF", k4);
            }
        }
    }
    assert_eq!(dec_pick(0, &[(3, 6), (5, 6), (4, 6)]).0, "dec_fc1_q7x_v3");
    for (bm, nt) in [(64, 8), (128, 16)] {
        for (k4, tag) in tags {
            let row = pre_entry_row(bm, false, true, 6, k4);
            assert_eq!(row[0], format!("ptr_pre{nt}_{tag}_q7x_t"));
        }
        let f16 = pre_entry_row(bm, true, true, 6, 4);
        assert_eq!(f16[0], format!("ptr_pre{nt}_q7x_f16"));
    }
}
