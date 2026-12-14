//! ROCm BF16 WMMA whole-sequence attention for D=64, 128, and 512.

use tessera_device::{Backend, cuda_prefixed, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Attn, ByBackend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree, sites,
};

mod base {
    use super::check_site;
    use tessera_lower::{Draft, T, Tree};

    tessera_registry::kernel_base! {
        abstract {}
        concrete {
            t128: RFLASH_T128 = 128;
            t256: RFLASH_T256 = 256;
        }
    }

    pub fn check(tree: &Tree, at: T, _: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        check_site(tree, at)
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["t128", "t256"]
    }
}

tessera_lower::kernel_module! {
    file = "flash_mma/flash_mma.cu",
    base = base,
    rule = "rocm_flash_mma",
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.a.width == 512 { "rocm_flash_mma512" } else { "rocm_flash_mma" },
    sizes = self.a.sizes(),
    work = self.a.seqs * self.a.heads * self.a.queries * self.a.seen() * self.a.width,
    accepts = rf_accepts,
    emits = rf_emits,
    needs = rf_needs(self),
    order = Order::PerConfig,
    source = rf_source(self),
    launches = rf_launches,
    load = rf_load,
    load_key = tessera_lower::load_key((self.a.load_key(), self.scale.to_bits(), self.y_bf16)),
    unproven,
)]
struct RocmFlashMma {
    a: Attn,
    scale: f32,
    y_bf16: bool,
}

impl RocmFlashMma {
    fn is_wide(&self) -> bool {
        self.a.width == 512
    }

    fn bq(&self) -> usize {
        if self.is_wide() { 32 } else { 64 }
    }

    fn bk(&self) -> usize {
        if self.is_wide() { 16 } else { 32 }
    }

    fn threads(&self) -> usize {
        if self.is_wide() { 256 } else { 128 }
    }

    fn smem(&self) -> usize {
        match self.a.width {
            64 => 16_384,
            128 => 32_768,
            _ => 57_344,
        }
    }

    fn entry(&self) -> &'static str {
        if self.is_wide() {
            "tessera_rocm_flash_mma512"
        } else {
            "tessera_rocm_flash_mma"
        }
    }
}

fn rf_accepts(_: &RocmFlashMma, input: usize, form: &dyn Stored) -> bool {
    input > 2 || form.name() == "bf16"
}

fn rf_emits(k: &RocmFlashMma, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn rf_needs(k: &RocmFlashMma) -> Needs {
    Needs {
        tile: true,
        ..needs(Backend::Rocm, k.smem(), k.threads())
    }
}

fn rf_source(k: &RocmFlashMma) -> Source {
    let defs = io_defs(
        [
            ("RFLASH_D", k.a.width),
            ("RFLASH_T128", 128),
            ("RFLASH_T256", 256),
        ],
        false,
        k.y_bf16,
        false,
    );
    let text = cuda_prefixed(tessera_device::module_text(&MODULE), defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: k.entry(),
    }
}

fn rf_groups(k: &RocmFlashMma) -> usize {
    k.a.queries.div_ceil(k.bq())
}

fn rf_load(k: &RocmFlashMma, len: usize) -> Option<Load> {
    let a = &k.a;
    let threads = k.threads();
    let (bq, bk) = (k.bq() as f64, k.bk() as f64);
    let blocks = rf_groups(k) * a.heads * a.seqs;
    let keys = a.seen() as f64;
    let bytes = 4.0 * keys * (a.kv_heads * a.width) as f64 * rf_groups(k) as f64 * a.seqs as f64;
    let per_t = |v: f64| v / threads as f64;
    Some(Load {
        threads: blocks * threads,
        group: threads,
        group_bytes: k.smem() as f64,
        trips: (keys / bk).ceil().max(1.0),
        trip: Ops {
            bf16_flops: per_t(4.0 * bq * bk * a.width as f64),
            special: per_t(bq * bk),
            float: per_t(3.0 * bq * bk),
            loads: 8.0,
            ..Ops::default()
        },
        reads: vec![2.0 * len as f64, bytes / 2.0, bytes / 2.0],
        written: (if k.y_bf16 { 2 } else { 4 } * len) as f64,
        flight: 16.0,
    })
}

fn rf_launches(k: &RocmFlashMma, step: &Step) -> Vec<Launch> {
    let a = &k.a;
    let buffers = [step.read(0), step.read(1), step.read(2), step.out()];
    let args = buffers
        .into_iter()
        .chain([Arg::value(&k.scale)])
        .chain(a.args())
        .chain(a.reach())
        .collect();
    let shape = Shape::Grid {
        across: rf_groups(k),
        down: a.heads * a.seqs,
        threads: k.threads(),
    };
    vec![Launch { args, shape }]
}

/// Whole 16-bit sequences on ROCm WMMA tiles.
fn check_site(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site = tree
        .site::<sites::Attend>(at)
        .filter(|s| s.packed.is_none() && s.rows.is_none())?;
    let a = site.sizes;
    if !matches!(a.width, 64 | 128 | 512)
        || a.queries == 0
        || a.seqs == 0
        || a.heads == 0
        || a.queries > u32::MAX as usize
        || a.keys.most() > u32::MAX as usize
        || a.seen() > u32::MAX as usize
        || a.seqs.checked_mul(a.heads).is_none_or(|g| g > 65_535)
    {
        return None;
    }
    for (what, form) in [
        ("query", site.q_form),
        ("key", a.k_form),
        ("value", a.v_form),
    ] {
        if form.name() != "bf16" {
            return Some(Err(format!("{what} form {} (requires bf16)", form.name())));
        }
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
    let kernel = RocmFlashMma {
        a,
        scale: site.scale,
        y_bf16: a.out_form.name() == "bf16",
    };
    let draft = Draft::new(
        kernel,
        [Read::Node(site.q), Read::Node(site.k), Read::Node(site.v)],
        a.seqs * site.out(),
    );
    Some(Ok(vec![draft]))
}
