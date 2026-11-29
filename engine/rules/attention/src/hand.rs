//! Ragged recurrence kernels that a backend writes by hand.

use tessera_device::f32_only;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Tree, sites,
};

/// One backend's delta rule kernels and their group shapes.
#[derive(Debug)]
pub struct DeltaKernels {
    pub name: &'static str,
    pub source: fn(&'static str) -> Source,
    pub lacks: &'static [Backend],
    pub guess: f64,
    /// Decode, then chunk entries for 128 and 64 keys.
    pub entries: [&'static str; 3],
    /// Threads and value columns per group: decode, then chunks.
    pub groups: [[usize; 2]; 2],
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kernels.name,
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = self.kernels.guess,
    accepts = delta_accepts,
    emits = f32_only,
    needs = delta_needs(self),
    order = Order::PerConfig,
    source = (self.kernels.source)(self.entry),
    launches = delta_launches,
    commit = delta_commit,
    no_spare,
)]
struct HandDelta {
    site: sites::Delta,
    keeping: Keeping,
    entry: &'static str,
    dec_f4: bool,
    kernels: &'static DeltaKernels,
}

fn delta_accepts(_: &HandDelta, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn delta_group(k: &HandDelta) -> [usize; 2] {
    k.kernels.groups[usize::from(!k.dec_f4)]
}

fn delta_needs(k: &HandDelta) -> Needs {
    let chunk = if k.dec_f4 { 16 } else { 8 };
    Needs {
        lanes: 32,
        group_bytes: (chunk * k.site.key_width * 2 + 65) * 4,
        group_threads: delta_group(k)[0],
        compiler: true,
        lacks: k.kernels.lacks,
        ..Needs::default()
    }
}

fn delta_launches(k: &HandDelta, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let [threads, cols] = delta_group(k);
    let mut args: Vec<Arg> = (0..8).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(k.keeping.rows(d.rows)),
        Arg::count(usize::from(k.keeping != Keeping::Peeks)),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: d.seqs * d.heads * d.width.div_ceil(cols),
            down: 1,
            threads,
        },
    }]
}

fn delta_commit(k: &HandDelta) -> Option<KernelRef> {
    k.keeping.twin(|keeping| HandDelta { keeping, ..*k })
}

/// The delta rule at `at` on f32 rows, with `kernels`.
pub fn propose_delta(kernels: &'static DeltaKernels, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    let (idx, [slots, positions]) = site.state?;
    let dec_f4 = site.rows.most() <= 16 && site.key_width == 128 && site.width.is_multiple_of(16);
    let entry = match (site.key_width, dec_f4) {
        (128, true) => kernels.entries[0],
        (128, false) => kernels.entries[1],
        (64, _) => kernels.entries[2],
        _ => return None,
    };
    if !site.width.is_multiple_of(8) || site.width == 0 || site.kv_heads == 0 {
        return None;
    }
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    for r in site.reads {
        if tree.node(r).form.name() != "f32" {
            return None;
        }
    }
    let len = site.out();
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = HandDelta {
        site,
        keeping: tree.keeping(),
        entry,
        dec_f4,
        kernels,
    };
    Some(vec![Draft::new(kernel, reads, len)])
}
