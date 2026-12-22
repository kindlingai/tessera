//! Wide-vocabulary CUDA argmax (`k == 1`) kernel rule.

use crate::kit::{kernel_file, plan_target};
use tessera_device::{Backend, needs};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Step, T, Tree, load_key, sites,
};

tessera_lower::knob_table! {
    kernel "cuda_argmax" as TargetTune;
    target_ctas = 1024, knob 1..=4096;
}

kernel_file! {
    kernel = "cuda_argmax",
    file = "cuda_argmax.cu",
    rule = "cuda_argmax",
    check = propose_argmax,
    concrete {
        warps: ROUTE_ARGMAX_WARPS = 4, knob 1..=32;
    }
}

fn form_is_bf16(name: &str) -> Option<bool> {
    match name {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn form_name(bf16: bool) -> &'static str {
    if bf16 {
        BF16_FORM.name()
    } else {
        F32_FORM.name()
    }
}

/// One group scans one stripe of a row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.entry(),
    sizes = [self.rows, self.width, self.parts],
    work = self.rows * if self.merge { self.parts } else { self.width },
    guess = GUESS * 0.1,
    accepts = input == 0 && form.name() == if self.merge { "u32" } else { form_name(self.bf16) },
    emits = tessera_kernels::argmax::u32_out,
    needs = needs(Backend::Cuda, self.threads / 32 * 8, self.threads),
    source = PORT.source(self.tune, self.entry()),
    launches = argmax_launches,
    load = argmax_load,
    load_key = load_key((self.rows, self.width, self.parts, self.tune, self.merge, self.bf16)),
    pdl,
)]
struct WideArgmax {
    rows: usize,
    width: usize,
    first: usize,
    whole: usize,
    parts: usize,
    threads: usize,
    bf16: bool,
    merge: bool,
    tune: base::Tune,
}

impl WideArgmax {
    fn entry(self) -> &'static str {
        if self.merge {
            "cuda_argmax_merge_v1"
        } else if self.bf16 {
            "cuda_argmax_bf16_v1"
        } else {
            "cuda_argmax_f32_v1"
        }
    }
}

fn argmax_launches(k: &WideArgmax, step: &Step) -> Vec<Launch> {
    let groups = if k.merge { 1 } else { k.parts };
    let shape = Shape::grid((k.rows * groups, 1), k.threads);
    vec![Launch::plain(
        step,
        &[k.width, k.parts, k.first, k.whole],
        shape,
    )]
}

fn argmax_load(k: &WideArgmax, _: usize) -> Option<Load> {
    let pairs = k.rows * k.parts;
    let (groups, read, written, bytes) = if k.merge {
        (k.rows, pairs * 8, k.rows * 4, 8)
    } else {
        let read = k.rows * k.width * if k.bf16 { 2 } else { 4 };
        (pairs, read, pairs * if k.parts == 1 { 4 } else { 8 }, 16)
    };
    let threads = groups * k.threads;
    Some(Load {
        threads,
        group: k.threads,
        trips: read.div_ceil(threads * bytes) as f64,
        trip: Ops {
            loads: 1.0,
            fresh: 1.0,
            width: bytes as f64,
            int: if k.merge {
                5.0
            } else if k.bf16 {
                64.0
            } else {
                32.0
            },
            ..Ops::default()
        },
        reads: vec![read as f64],
        written: written as f64,
        flight: bytes as f64,
        group_bytes: (k.threads / 32 * 8) as f64,
    })
}

fn propose_argmax(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    // Leave the small router's rows to the wave kernels.
    if k != 1 || width <= 2048 || rows == 0 || first.checked_add(width)? > whole {
        return None;
    }
    u32::try_from(whole).ok()?;
    rows.checked_mul(width)?.checked_mul(4)?;
    let bf16 = form_is_bf16(tree.node(x).form.name())?;
    let target = plan_target(tree, rows);
    let tune = port.tune(&tree.knobs, &target);
    let target_cfg = TargetTune::at(&tree.knobs, target);
    let threads = tune.warps() * 32;
    let tiles = width.div_ceil(threads * if bf16 { 8 } else { 4 });
    let parts = target_cfg.target_ctas().div_ceil(rows).min(tiles);
    let groups = rows.checked_mul(parts)?;
    i32::try_from(groups).ok()?;
    groups.checked_mul(threads)?.checked_mul(16)?;
    let scan = WideArgmax {
        rows,
        width,
        first,
        whole,
        parts,
        threads,
        bf16,
        merge: false,
        tune,
    };
    if parts == 1 {
        return Some(Ok(vec![Draft::new(scan, [x], rows)]));
    }
    let merge = WideArgmax {
        merge: true,
        ..scan
    };
    Some(Ok(vec![
        Draft::new(scan, [x], groups * 2),
        Draft::new(merge, [Read::Draft(0)], rows),
    ]))
}
