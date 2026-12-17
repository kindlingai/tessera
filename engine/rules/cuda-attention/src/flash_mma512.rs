//! Split-D tensor-core whole-sequence attention for D=256 and D=512.

use super::flash_mma::{bf16_qkv, whole_launch};
use super::{LOCAL, io_match};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::{
    Attn, ByBackend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Source, Step, T, Tree, sites,
};

const ENTRY_256: &str = "tessera_flash_mma256";
const ENTRY_512: &str = "tessera_flash_mma512";

tessera_device::device_module!(
    flash512_text = Cuda("flash_mma512.cu", include_str!("flash_mma512.cu"), LOCAL)
);

tessera_kernel_registry::knob_table! {
    kernel "flash_mma256" as Flash256MmaTune;
    warps = 8, knob 2..=8;
    block_keys = 32, knob 16..=64;
    min_blocks, knob 1..=4, unset;
    warps = 4, rows 1..=128;
}

tessera_kernel_registry::knob_table! {
    kernel "flash_mma512" as Flash512MmaTune;
    min_blocks, knob 1..=2, unset;
}

fn split_d(width: usize) -> usize {
    width / 128
}

fn block_rows(width: usize, warps: usize) -> usize {
    (warps / split_d(width)) * 16
}

fn smem_bytes(width: usize, warps: usize, bk: usize) -> usize {
    2 * bk * width * 2 + warps * bk * 64
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.a.width == 256 { "flash_mma256" } else { "flash_mma512" },
    sizes = self.a.sizes(),
    work = self.a.seqs * self.a.heads * self.a.queries * self.a.seen() * self.a.width,
    accepts = input > 2 || form.name() == "bf16",
    emits = io_match(self.y_bf16, form),
    needs = fm_needs(self),
    order = Order::PerConfig,
    source = fm_source(self),
    launches = fm_launches,
    load = fm_load,
    load_key = tessera_lower::load_key((
        self.a.load_key(), self.scale.to_bits(), (self.warps, self.block_keys), self.min_blocks, self.y_bf16
    )),
    unproven,
)]
struct FlashMmaSplit {
    a: Attn,
    scale: f32,
    warps: usize,
    block_keys: usize,
    min_blocks: Option<u32>,
    y_bf16: bool,
}

fn fm_needs(k: &FlashMmaSplit) -> Needs {
    Needs {
        dynamic_shared: smem_bytes(k.a.width, k.warps, k.block_keys),
        bf16_tile: true,
        ..needs(Backend::Cuda, 0, 32 * k.warps)
    }
}

fn fm_source(k: &FlashMmaSplit) -> Source {
    let mut defs = vec![
        ("FM_D", k.a.width),
        ("FM_WARPS", k.warps),
        ("FM_BK", k.block_keys),
    ];
    defs.extend(k.min_blocks.map(|v| ("FLASH512_MIN_BLOCKS", v as usize)));
    let text = cuda_prefixed(flash512_text(), io_defs(defs, false, k.y_bf16, false));
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: if k.a.width == 256 {
            ENTRY_256
        } else {
            ENTRY_512
        },
    }
}

fn fm_groups(k: &FlashMmaSplit) -> usize {
    k.a.queries.div_ceil(block_rows(k.a.width, k.warps))
}

fn fm_load(k: &FlashMmaSplit, len: usize) -> Option<Load> {
    let a = &k.a;
    let threads = 32 * k.warps;
    let bq = block_rows(a.width, k.warps);
    let blocks = fm_groups(k) * a.heads * a.seqs;
    let keys = a.seen() as f64;
    let side = (a.kv_heads * a.width) as f64;
    let sweeps = fm_groups(k) as f64;
    let bytes = 2.0 * 2.0 * keys * side * sweeps * a.seqs as f64;
    let per_t = |v: f64| v / threads as f64;
    Some(Load {
        threads: blocks * threads,
        group: threads,
        group_bytes: smem_bytes(a.width, k.warps, k.block_keys) as f64,
        trips: (keys / k.block_keys as f64).ceil().max(1.0),
        trip: Ops {
            bf16_flops: per_t((4 * bq * k.block_keys * a.width) as f64),
            special: per_t((bq * k.block_keys) as f64),
            float: per_t((3 * bq * k.block_keys) as f64),
            loads: 8.0,
            ..Ops::default()
        },
        reads: vec![2.0 * len as f64, bytes / 2.0, bytes / 2.0],
        written: (if k.y_bf16 { 2 } else { 4 } * len) as f64,
        flight: 16.0,
    })
}

fn fm_launches(k: &FlashMmaSplit, step: &Step) -> Vec<Launch> {
    whole_launch(&k.a, &k.scale, step, fm_groups(k), 32 * k.warps)
}

/// Whole 16-bit D=256 or D=512 sequences on tensor cores.
fn check_width(tree: &Tree, at: T, width: usize) -> Option<Result<Vec<Draft>, String>> {
    let site = tree
        .site::<sites::Attend>(at)
        .filter(|s| s.packed.is_none() && s.rows.is_none())?;
    let a = site.sizes;
    if a.width != width {
        return None;
    }
    if let Err(e) = bf16_qkv(&site) {
        return Some(Err(e));
    }
    if a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) {
        return Some(Err(format!(
            "{} heads over {} key heads",
            a.heads, a.kv_heads
        )));
    }
    if a.keys.runtime() && a.seqs > 1 {
        return None;
    }
    let target = tessera_lower::plan_target(tree, a.seqs * a.queries);
    let (warps, block_keys, min_blocks) = if width == 256 {
        let tune = Flash256MmaTune::at(&tree.knobs, target);
        (
            tune.warps(),
            tune.block_keys(),
            tune.min_blocks().map(|v| v as u32),
        )
    } else {
        let tune = Flash512MmaTune::at(&tree.knobs, target);
        (8, 16, tune.min_blocks().map(|v| v as u32))
    };
    let sd = split_d(width);
    let chunks = width / 8;
    let threads = 32 * warps;
    if !warps.is_multiple_of(sd)
        || !block_keys.is_multiple_of(16)
        || threads < chunks
        || !threads.is_multiple_of(chunks)
        || !block_keys.is_multiple_of(threads / chunks)
    {
        return Some(Err(format!(
            "warps={warps} block_keys={block_keys} invalid for D={width}"
        )));
    }
    let kernel = FlashMmaSplit {
        a,
        scale: site.scale,
        warps,
        block_keys,
        min_blocks,
        y_bf16: a.out_form.name() == "bf16",
    };
    let draft = Draft::new(
        kernel,
        [Read::Node(site.q), Read::Node(site.k), Read::Node(site.v)],
        a.seqs * site.out(),
    );
    Some(Ok(vec![draft]))
}

fn check_256(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_width(tree, at, 256)
}

fn check_512(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_width(tree, at, 512)
}

cuda_rule!("flash_mma256", check = check_256);
cuda_rule!("flash_mma512", check = check_512);
