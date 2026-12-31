//! Attention of ragged rows over kept rows, in key blocks.

use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Mask;
use tessera_lower::{Draft, Load, Ops, T, Tree, sites::Attend};

static KERNEL: Axk = Axk::including(
    include_str!("attention.axk"),
    &[("ids.axk", include_str!("ids.axk"))],
);
/// Keys of one product.
const PRODUCT_KEYS: usize = 128;
/// Products of one segment, if OCM has space.
const SEGMENT_PRODUCTS: usize = 8;
/// Bytes of one OCM beat.
const BEAT_BYTES: usize = 32;

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Attend = tree.site(at)?;
    let rows = site.rows?;
    let a = &site.sizes;
    // The kernel does not read a page table.
    if a.mask != Mask::Causal || a.kept.run(a.context) < a.context {
        return None;
    }
    if rows.iter().any(|&t| tree.node(t).form.name() != "u32") {
        return None;
    }
    let from = [site.q, site.k, site.v, rows[0], rows[1]];
    let reads = from.map(|t| tree.node(t).form);
    let form = tree.node(at).form;
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let keys = a.keys.most().min(a.context);
    let cores = if a.heads < 4 { 1 } else { 4 };
    let params = [
        ("n_cores", cores),
        ("batch", a.queries),
        ("heads", a.heads),
        ("kv_heads", a.kv_heads),
        ("width", a.width),
        ("slots", a.seqs),
        ("context", a.context),
        ("keys", keys),
        ("fp32_queries", fp32(reads[0])?),
        ("fp32_keys", fp32(reads[1])?),
        ("fp32_values", fp32(reads[2])?),
        ("fp32_results", fp32(form)?),
    ];
    let consts = [("scale", Const::Value(site.scale))];
    let products = keys.div_ceil(PRODUCT_KEYS).min(SEGMENT_PRODUCTS);
    // The rows of a pass share each read.
    let halves = std::iter::successors(Some(a.queries), |n| (*n > 1).then_some(n / 2));
    let text = halves.into_iter().find_map(|rows| {
        let mut params = params.to_vec();
        params.push(("rows", rows));
        KERNEL.largest_with(tree, &params, &consts, "products", products)
    });
    let (text, _) = text?;
    let kept = a.segments * keys * a.kv_heads * a.width;
    let len = site.out();
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            reads[0].bytes(len) as f64,
            reads[1].bytes(kept) as f64,
            reads[2].bytes(kept) as f64,
        ],
        trip: Ops {
            float: (4 * PRODUCT_KEYS) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (len * keys).div_ceil(PRODUCT_KEYS * cores) as f64,
        group: 1,
        threads: cores,
        written: form.bytes(len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_attention",
        text,
        sizes: a.sizes(),
        work: len * keys,
        reads: reads.to_vec(),
        writes: vec![form],
        load,
    };
    Some(vec![Draft::new(kernel, from, len)])
}

tessera_lower::rule!("ax8860_attention", propose, lacks = LACKS);
