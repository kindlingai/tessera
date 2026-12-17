//! Native SIMD CPU RMSNorm and fused add+RMSNorm rules.

use tessera_codegen::prelude::*;
use tessera_graph::Stage;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Shape, Source, Step, T, Term, Tree, ZoneKind, sites,
};

/// Native CPU entry signature for RMSNorm.
#[kernel]
fn cpu_rms_norm(
    x: Buf<F32>,
    w: Buf<F32>,
    out: BufMut<F32>,
    rows: u32,
    width: u32,
    strip: u32,
    eps: f32,
    weighted: u32,
) {
    if gid() >= rows * width + strip + weighted + (x[0] + w[0] + out[0] + eps) as u32 {
        return;
    }
}

/// Native CPU entry signature for fused add+RMSNorm.
#[kernel]
fn cpu_add_rms_norm(
    a: Buf<F32>,
    b: Buf<F32>,
    w: Buf<F32>,
    out: BufMut<F32>,
    sum_out: BufMut<F32>,
    rows: u32,
    width: u32,
    strip: u32,
    eps: f32,
    flags: u32,
) {
    if gid()
        >= rows * width + strip + flags + (a[0] + b[0] + w[0] + out[0] + sum_out[0] + eps) as u32
    {
        return;
    }
}

tessera_lower::knob_table! {
    kernel "cpu_rms_norm" as NormTune;
    par_elems = 262_144, knob 16_384..=4_194_304;
    groups = 16, knob 1..=64;
}

/// Adaptive row strip avoiding Rayon overhead on small launches.
fn row_strip(rows: usize, width: usize, par_elems: usize, groups: usize) -> usize {
    if rows * width < par_elems {
        rows.max(1)
    } else {
        rows.div_ceil(groups.max(1)).clamp(1, 64)
    }
}

/// Rows scaled by their root mean square and optional gains.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_rms_norm",
    sizes = [self.rows, self.width],
    work = self.rows * self.width,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = form.name() == "f32",
    source = Source::named(cpu_rms_norm_ir(), "cpu_rms_norm"),
    launches = norm_launches,
)]
struct RmsNorm {
    rows: usize,
    width: usize,
    strip: usize,
    eps: f32,
    weighted: bool,
}

fn norm_launches(k: &RmsNorm, step: &Step) -> Vec<Launch> {
    let strip = k.strip.max(1);
    let shape = Shape::Grid {
        across: k.rows.div_ceil(strip),
        down: 1,
        threads: 1,
    };
    let w = if k.weighted {
        step.read(1)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        w,
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::count(strip),
        Arg::value(&k.eps),
        Arg::count(usize::from(k.weighted)),
    ];
    vec![Launch { args, shape }]
}

/// Fused elementwise add and RMSNorm with optional saved sum.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_add_rms_norm",
    sizes = [self.rows, self.width],
    work = self.rows * self.width * 2,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = form.name() == "f32",
    source = Source::named(cpu_add_rms_norm_ir(), "cpu_add_rms_norm"),
    launches = add_norm_launches,
)]
struct AddRmsNorm {
    rows: usize,
    width: usize,
    strip: usize,
    eps: f32,
    weighted: bool,
    save_sum: bool,
}

fn add_norm_launches(k: &AddRmsNorm, step: &Step) -> Vec<Launch> {
    let strip = k.strip.max(1);
    let shape = Shape::Grid {
        across: k.rows.div_ceil(strip),
        down: 1,
        threads: 1,
    };
    let w = if k.weighted {
        step.read(2)
    } else {
        step.read(0)
    };
    let sum_out = if k.save_sum {
        step.out_at(1)
    } else {
        step.out()
    };
    let flags = usize::from(k.weighted) | (usize::from(k.save_sum) << 2);
    let args = vec![
        step.read(0),
        step.read(1),
        w,
        step.out(),
        sum_out,
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::count(strip),
        Arg::value(&k.eps),
        Arg::count(flags),
    ];
    vec![Launch { args, shape }]
}

fn propose_rms(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let (eps, weighted) = site.rms()?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    let rows = site.len / site.width;
    let target = tessera_lower::module::Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = NormTune::at(&tree.knobs, target);
    let kernel = RmsNorm {
        rows,
        width: site.width,
        strip: row_strip(rows, site.width, tune.par_elems(), tune.groups()),
        eps,
        weighted,
    };
    let mut reads = vec![site.x];
    if let Some((w, _)) = site.operand {
        reads.push(w);
    }
    Some(vec![Draft::new(kernel, reads, site.len)])
}

fn propose_add_rms(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let (eps, weighted) = site.rms()?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    let sum = site.x;
    let sum_node = tree.node(sum);
    if sum_node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = sum_node.args.as_slice() else {
        return None;
    };
    let (a, b) = (*a, *b);
    if tree.elements(a) != site.len || tree.elements(b) != site.len {
        return None;
    }
    if tree.node(a).form.name() != "f32" || tree.node(b).form.name() != "f32" {
        return None;
    }
    let save_sum = tree.root(sum);
    if save_sum && sum_node.form.name() != "f32" {
        return None;
    }
    let mut reads = vec![a, b];
    if let Some((w, _)) = site.operand {
        if tree.node(w).form.name() != "f32" {
            return None;
        }
        reads.push(w);
    }
    let rows = site.len / site.width;
    let target = tessera_lower::module::Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = NormTune::at(&tree.knobs, target);
    let kernel = AddRmsNorm {
        rows,
        width: site.width,
        strip: row_strip(rows, site.width, tune.par_elems(), tune.groups()),
        eps,
        weighted,
        save_sum,
    };
    let mut draft = Draft::new(kernel, reads, site.len);
    if save_sum {
        draft = draft.also(sum, site.len);
    }
    Some(vec![draft])
}

tessera_lower::rule!("cpu_rms_norm", propose_rms);
tessera_lower::rule!("cpu_add_rms_norm", propose_add_rms);
