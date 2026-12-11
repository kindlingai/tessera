//! End-to-end MLA tree-mask verification and snapshot KV compaction parity.

use tessera_engine::testing::{open_engine, row};
use tessera_engine::{Engine, Row};
use tessera_engine_hooks::{Hooks, Pick, VerifyOut};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Pins, Recipe, Settings, kept};
use tessera_models::mla::{self, Config, RotatedMoe};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};

fn make_meta(base: u32, parents: &[i32]) -> Vec<u32> {
    let mut masks = vec![0u64; parents.len()];
    for (i, &p) in parents.iter().enumerate() {
        let anc = if p < 0 { 0u64 } else { masks[p as usize] };
        masks[i] = anc | (1u64 << i);
    }
    let mut out = Vec::with_capacity(parents.len() * 3);
    for m in masks {
        out.extend_from_slice(&[base, m as u32, (m >> 32) as u32]);
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0f32, |acc, (&x, &y)| {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        acc.max((x - y).abs())
    })
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn prefill_rows(prompt: &[u32]) -> Vec<Row> {
    prompt
        .iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, i as u32))
        .collect()
}

fn run_linear_path(
    g: &Graph,
    w: &[Tensor],
    ctx: usize,
    recipe: &Recipe,
    settings: &Settings,
    prompt: &[u32],
    branch: &[u32],
) -> (Engine, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut eng = open_engine(g, w, ctx, recipe, settings);
    eng.fill(&prefill_rows(prompt)).unwrap();
    let base = prompt.len() as u32;
    let mut logits_out = Vec::with_capacity(branch.len());
    let mut taps_out = Vec::with_capacity(branch.len());
    for (d, &tok) in branch.iter().enumerate() {
        let r = [row(0, tok, base + d as u32)];
        let (logits, _) = eng.last_logits(&r).unwrap();
        logits_out.push(logits);
        let (_, taps) = eng.step_taps(&r).unwrap();
        taps_out.push(taps);
    }
    (eng, logits_out, taps_out)
}

fn check_tree_layout(settings: &Settings, layout: &'static dyn tessera_lower::kept::Layout) {
    let mut cfg = Config::glm53_small();
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = 32;
    cfg.stack.taps = vec![2];
    cfg.tree_verify = true;
    let g = mla::stepper::<RotatedMoe>(&cfg);
    let w = weights(&g, &mut Noise(19));
    let ctx = 32usize;
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        kept: layout,
        ..Recipe::default()
    };

    let prompt = [3u32, 9, 4, 11, 2, 7];
    let base = prompt.len() as u32;
    // Branching 7-node tree across 3 distinct branches (depths 0..=3).
    let parents = [-1i32, 0, 0, 1, 1, 2, 4];
    let depths = [0u32, 1, 1, 2, 2, 2, 3];
    let tokens = [5u32, 12, 14, 1, 8, 6, 13];
    let tree_rows: Vec<Row> = tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, base + i as u32))
        .collect();
    let rope_pos: Vec<u32> = depths.iter().map(|&d| base + d).collect();
    let meta = make_meta(base, &parents);

    let mut eng = open_engine(&g, &w, ctx, &recipe, settings);
    assert!(eng.has_tree_verify());
    eng.fill(&prefill_rows(&prompt)).unwrap();

    let host_picks = vec![Pick::Host; tokens.len()];
    let (out, taps) = eng
        .step_tree_verify(&tree_rows, &rope_pos, &meta, &host_picks, true)
        .unwrap();
    let VerifyOut::Logits(tree_logits, vocab) = out else {
        panic!("expected host logits");
    };
    let tap_w = cfg.stack.hidden as usize;
    let tree_taps = taps
        .expect("taps")
        .into_host(eng.runner(), tap_w)
        .expect("host taps");
    assert_eq!(tree_logits.len(), tokens.len() * vocab);
    assert_eq!(tree_taps.len(), tokens.len() * tap_w);

    // Compare every tree node against independent linear target runs.
    let branches: [&[usize]; 3] = [&[0, 1, 4, 6], &[0, 1, 3], &[0, 2, 5]];
    let mut ref_a = None;
    for (bi, &path) in branches.iter().enumerate() {
        let b_toks: Vec<u32> = path.iter().map(|&i| tokens[i]).collect();
        let (ref_eng, ref_logits, ref_taps) =
            run_linear_path(&g, &w, ctx, &recipe, settings, &prompt, &b_toks);
        for (d, &node) in path.iter().enumerate() {
            let got_l = &tree_logits[node * vocab..(node + 1) * vocab];
            let l_err = max_diff(got_l, &ref_logits[d]);
            assert!(l_err <= 5e-4, "node {node} logits err {l_err}");
            let got_t = &tree_taps[node * tap_w..(node + 1) * tap_w];
            let t_err = max_diff(got_t, &ref_taps[d]);
            assert!(t_err <= 5e-4, "node {node} taps err {t_err}");
        }
        if bi == 0 {
            ref_a = Some(ref_eng);
        }
    }

    // Greedy Pick::Top mode must match exact argmax of tree logits.
    let mut eng_top = open_engine(&g, &w, ctx, &recipe, settings);
    eng_top.fill(&prefill_rows(&prompt)).unwrap();
    let top_picks = vec![Pick::Top; tokens.len()];
    let (top_out, _) = eng_top
        .step_tree_verify(&tree_rows, &rope_pos, &meta, &top_picks, false)
        .unwrap();
    let VerifyOut::Ids(top_ids) = top_out else {
        panic!("expected greedy ids");
    };
    for node in 0..tokens.len() {
        let want = argmax(&tree_logits[node * vocab..(node + 1) * vocab]);
        assert_eq!(top_ids[node], want, "greedy mismatch at node {node}");
    }

    // Compact accepted branch A ([0, 1, 4, 6]) in place.
    let src_pos = [base, base + 1, base + 4, base + 6];
    let dst_pos = [base, base + 1, base + 2, base + 3];
    eng.compact_kv(&[0, 0, 0, 0], &src_pos, &dst_pos).unwrap();

    // Decode 3 follow-up linear tokens and verify parity with ref_a.
    let mut ref_a = ref_a.unwrap();
    for (k, &tok) in [10u32, 15, 4].iter().enumerate() {
        let pos = base + 4 + k as u32;
        let r = [row(0, tok, pos)];
        let (got_l, _) = eng.last_logits(&r).unwrap();
        let (want_l, _) = ref_a.last_logits(&r).unwrap();
        let err = max_diff(&got_l, &want_l);
        assert!(err <= 1e-4, "post-compact step {k} err {err}");
        assert_eq!(argmax(&got_l), argmax(&want_l));
    }

    // Verify odd-length compaction pads cleanly with u32::MAX no-ops.
    eng_top
        .compact_kv(
            &[0, 0, 0],
            &[base, base + 1, base + 3],
            &[base, base + 1, base + 2],
        )
        .unwrap();
}

#[test]
fn mla_tree_shards() {
    use tessera_graph::{
        EntryKind, MoeShard, Parts, Role, own_rows, own_rows_attn, shard_mode, trim, verify,
    };
    let parts = Parts::even(2);
    for (taps, host) in [(vec![], false), (vec![2], false), (vec![2], true)] {
        let mut cfg = Config::glm53_small();
        cfg.stack.taps = taps;
        cfg.tree_verify = true;
        let g = if host {
            mla::stepper_host_embed::<RotatedMoe>(&cfg)
        } else {
            mla::stepper::<RotatedMoe>(&cfg)
        };
        verify(&g).expect("tree mla verifies");
        let tree_at = g
            .entries
            .iter()
            .position(|e| {
                e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == Role::TreeMeta)
            })
            .expect("tree entry");
        let comp_at = g
            .entries
            .iter()
            .position(|e| {
                e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == Role::CompactSrc)
            })
            .expect("compact entry");
        assert!(tree_at > 0 && comp_at > tree_at);
        let tr = trim(&trim(&g, 0).expect("trim 0"), tree_at).expect("trim tree");
        for mode in [MoeShard::Tp, MoeShard::Ep] {
            let sh = shard_mode(&tr, &parts, &|_, _, _, _| true, mode).expect("shard tree mla");
            verify(&sh.graph).expect("sharded tree mla verifies");
            if mode == MoeShard::Ep {
                verify(&own_rows(&sh.graph).expect("own_rows")).expect("own_rows verifies");
                verify(&own_rows_attn(&sh.graph).expect("own_rows_attn"))
                    .expect("own_rows_attn verifies");
            }
        }
    }
}

#[test]
fn mla_tree_parity() {
    for settings in runs() {
        check_tree_layout(&settings, kept::DENSE);
        check_tree_layout(&settings, &kept::PAGED16);
    }
}
