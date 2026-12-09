//! Streaming ROCm decode matmul for `fp8_g128` weights.

use tessera_device::{Backend, needs, rocm_rule};
use tessera_graph::{Op, Order};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const SRC: &str = include_str!("fp8_g128.cu");
const FLAG_X_BF16: u32 = 1 << 0;
const FLAG_Y_BF16: u32 = 1 << 1;
const WMMA_SMEM: usize = 4 * 16 * 128 * 2 + 16 * 132 * 4;
const WMMA_THREADS: usize = 128;

tessera_device::device_module!(rocm_text = Rocm("rocm_fp8_g128.kernel", SRC, &[]));

tessera_registry::knob_table! {
    kernel "rocm_fp8_g128" as Tune;
    warps = 4, knob 1..=8;
    rn, knob 1..=4, dynamic;
    nt_min_mib = 32, knob 0..=4096;
    wmma_min_m = 5, knob 1..=17;
}

/// ROCm streaming and FP16-WMMA `fp8_g128` decode matmul kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_fp8_g128",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = kernel_needs(self),
    accepts = kernel_accepts,
    emits = kernel_emits,
    source = kernel_source(self),
    launches = kernel_launches,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.flags,
        self.warps,
        self.rn,
        self.nt_min_mib,
        self.wmma,
    )),
)]
struct RocmFp8G128 {
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    warps: usize,
    rn: usize,
    nt_min_mib: usize,
    wmma: bool,
    form: &'static dyn Stored,
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn x_form_ok(bf16: bool, form: &dyn Stored) -> bool {
    form.name()
        == if bf16 {
            BF16_FORM.name()
        } else {
            F32_FORM.name()
        }
}

fn kernel_accepts(k: &RocmFp8G128, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_form_ok(k.flags & FLAG_X_BF16 != 0, form),
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn kernel_emits(k: &RocmFp8G128, form: &dyn Stored) -> bool {
    x_form_ok(k.flags & FLAG_Y_BF16 != 0, form)
}

fn kernel_smem(k: &RocmFp8G128) -> usize {
    if k.wmma {
        WMMA_SMEM
    } else if k.m == 1 {
        256 * 4 + k.warps * 264 * 4
    } else {
        256 * 4
    }
}

fn kernel_needs(k: &RocmFp8G128) -> Needs {
    let threads = if k.wmma { WMMA_THREADS } else { k.warps * 32 };
    Needs {
        tile: k.wmma,
        ..needs(Backend::Rocm, kernel_smem(k), threads)
    }
}

fn kernel_source(k: &RocmFp8G128) -> Source {
    let defs = [
        ("ROCM_FG128_WARPS", k.warps),
        ("ROCM_FG128_RN", k.rn),
        ("ROCM_FG128_NT_MIB", k.nt_min_mib),
    ];
    let entry = if k.wmma {
        "rocm_fp8_g128_wmma"
    } else {
        match k.m {
            1 => "rocm_fp8_g128_r1",
            2 => "rocm_fp8_g128_r2",
            3..=4 => "rocm_fp8_g128_r4",
            5..=8 => "rocm_fp8_g128_r8",
            _ => "rocm_fp8_g128_r16",
        }
    };
    Source::rocm(tessera_device::cuda_prefixed(rocm_text(), defs), entry)
}

fn kernel_shape(k: &RocmFp8G128) -> Shape {
    if k.wmma {
        return Shape::Grid {
            across: k.n.div_ceil(16),
            down: 1,
            threads: WMMA_THREADS,
        };
    }
    Shape::Grid {
        across: k.n.div_ceil(k.warps * k.rn),
        down: 1,
        threads: k.warps * 32,
    }
}

fn kernel_launches(k: &RocmFp8G128, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(step, &[k.m, k.n, k.k], kernel_shape(k));
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn kernel_load(k: &RocmFp8G128, _: usize) -> Option<Load> {
    let x_w = if (k.flags & FLAG_X_BF16) != 0 { 2 } else { 4 };
    let y_w = if (k.flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    let (across, threads, trips) = if k.wmma {
        (k.n.div_ceil(16), WMMA_THREADS, (k.k / 512) as f64)
    } else {
        (
            k.n.div_ceil(k.warps * k.rn),
            k.warps * 32,
            (k.k / 128) as f64,
        )
    };
    Some(Load {
        threads: across * threads,
        group: threads,
        trips,
        trip: Ops {
            float: (k.m * k.rn * 4) as f64,
            int: (k.rn * 2) as f64,
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![k.form.bytes(k.n * k.k) as f64, (k.m * k.k * x_w) as f64],
        written: (k.m * k.n * y_w) as f64,
        flight: 512.0,
        group_bytes: kernel_smem(k) as f64,
    })
}

fn is_rdna_wmma(chip: &str) -> bool {
    chip.starts_with("gfx11") || chip.starts_with("gfx12")
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x_t, w_t] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w_t) {
        return None;
    }
    let w_node = tree.node(w_t);
    if w_node.form.name() != "fp8_g128" {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if k == 0 || !k.is_multiple_of(128) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x_t).form)?;
    let y_bf16 = plain_bf16(writable(node.form))?;
    let x_elems = tree.elements(x_t);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    if m == 0 || m > 16 || tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    let flags = if x_bf16 { FLAG_X_BF16 } else { 0 } | if y_bf16 { FLAG_Y_BF16 } else { 0 };
    let tune = Tune::at(
        &tree.knobs,
        Target {
            rows: m as u64,
            chip: &tree.chip,
        },
    );
    let nt_min_mib = tune.nt_min_mib();
    let wmma = m >= tune.wmma_min_m() && k.is_multiple_of(512) && is_rdna_wmma(&tree.chip);
    let w_bytes = (n as u64)
        .saturating_mul((k / 128) as u64)
        .saturating_mul(132);
    let large_nt = nt_min_mib > 0 && w_bytes >= ((nt_min_mib as u64) << 20);
    let rn = if wmma || m >= 5 {
        1
    } else {
        tune.rn(|| {
            if m == 1 && large_nt && k.is_multiple_of(1024) {
                1
            } else {
                4
            }
        })
    };
    Some(vec![Draft::new(
        RocmFp8G128 {
            m,
            n,
            k,
            flags,
            warps: if wmma { 4 } else { tune.warps() },
            rn,
            nt_min_mib,
            wmma,
            form: w_node.form,
        },
        [x_t, w_t],
        m * n,
    )])
}

rocm_rule!("rocm_fp8_g128", propose);
