//! NPU rules for causal depthwise conv, gated delta, and SSM.

mod conv;
mod delta;
mod ssm;

use tessera_ax8860_axk::{AxKernel, KeptKernel, KeptOut, fp32_flag, pick_cores};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Tree};

pub(crate) const BEAT_BYTES: usize = 32;
pub(crate) const WIDTH_STEP: usize = 16;
pub(crate) const MAX_SLOTS: usize = 1 << 23;

/// Validated I/O forms and state metadata for scan rules.
pub(crate) struct ScanSetup {
    pub forms: [&'static dyn Stored; 5],
    pub flags: [usize; 6],
    pub ragged: bool,
    pub keeping: Option<Keeping>,
    pub copy_state: usize,
    pub cores: usize,
    pub rows_total: usize,
    pub state_copies: usize,
}

pub(crate) fn scan_setup(
    tree: &Tree,
    reads: [T; 5],
    out: T,
    state: Option<(u32, [T; 2])>,
    [seqs, batch, heads, core_heads, max_cores]: [usize; 5],
) -> Option<ScanSetup> {
    let forms = reads.map(|t| tree.node(t).form);
    let flags = [
        fp32_flag(forms[0])?,
        fp32_flag(forms[1])?,
        fp32_flag(forms[2])?,
        fp32_flag(forms[3])?,
        fp32_flag(forms[4])?,
        fp32_flag(tree.node(out).form)?,
    ];
    if let Some((_, [sl, pos])) = state
        && (seqs >= MAX_SLOTS
            || tree.node(sl).form.name() != "u32"
            || tree.node(pos).form.name() != "u32")
    {
        return None;
    }
    let ragged = state.is_some();
    let keeping = state.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let cores = pick_cores(heads, core_heads, max_cores);
    let rows_total = if ragged { batch } else { seqs * batch };
    let active = if seqs == 1 { 1 } else { batch };
    let state_copies = active + if copy_state == 1 { seqs } else { 0 };
    Some(ScanSetup {
        forms,
        flags,
        ragged,
        keeping,
        copy_state,
        cores,
        rows_total,
        state_copies,
    })
}

/// Compiles the commit variant when `keeping == Some(Keeping::Peeks)`.
pub(crate) fn compile_commit<const N: usize>(
    base: [(&'static str, usize); N],
    copy_idx: usize,
    keeping: Option<Keeping>,
    mut compile: impl FnMut(&[(&'static str, usize)]) -> Option<&'static str>,
) -> Option<Option<&'static str>> {
    if keeping != Some(Keeping::Peeks) {
        return Some(None);
    }
    let mut commit_p = base;
    commit_p[copy_idx].1 = 0;
    Some(Some(compile(&commit_p)?))
}

/// Halves tile and segment sizes until `fit` builds.
pub(crate) fn shrink_fit(
    tile: usize,
    seg: usize,
    mut fit: impl FnMut(usize, usize) -> Option<&'static str>,
) -> Option<&'static str> {
    let mut t = tile.next_multiple_of(WIDTH_STEP);
    while t >= WIDTH_STEP {
        let mut s = seg.max(1);
        loop {
            if let Some(text) = fit(t, s) {
                return Some(text);
            }
            if s == 1 {
                break;
            }
            s /= 2;
        }
        t = (t / 2 / WIDTH_STEP) * WIDTH_STEP;
    }
    None
}

/// A streaming kernel with optional ragged kept state.
pub(crate) struct Stream {
    pub name: &'static str,
    pub text: &'static str,
    pub commit_text: Option<&'static str>,
    pub keeping: Option<Keeping>,
    pub sizes: Vec<usize>,
    pub work: usize,
    pub inputs: Vec<T>,
    /// Bytes of each input stream the cost model counts.
    pub streamed: Vec<usize>,
    /// Kept state index with its slot and position nodes.
    pub state: Option<(u32, [T; 2])>,
    /// Elements of kept f32 state the kernel reads and writes.
    pub state_elems: usize,
    /// Float ops in one trip of eight lanes.
    pub trip_float: usize,
    pub lane_work: usize,
    pub cores: usize,
    pub out: &'static dyn Stored,
    pub out_len: usize,
}

pub(crate) fn stream_draft(tree: &Tree, s: Stream) -> Vec<Draft> {
    let mut reads: Vec<Read> = s.inputs.iter().copied().map(Read::Node).collect();
    let mut read_forms: Vec<&'static dyn Stored> =
        s.inputs.iter().map(|&t| tree.node(t).form).collect();
    let mut read_bytes: Vec<f64> = s.streamed.iter().map(|&b| b as f64).collect();
    let mut writes = vec![s.out];
    let mut state_bytes = 0;
    if let Some((idx, [sl, pos])) = s.state {
        reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
        read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
        writes.push(F32_FORM);
        state_bytes = F32_FORM.bytes(s.state_elems);
    }
    read_bytes.push(state_bytes as f64);
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            float: s.trip_float as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: s.lane_work.div_ceil(8 * s.cores) as f64,
        group: 1,
        threads: s.cores,
        written: (s.out.bytes(s.out_len) + state_bytes) as f64,
        ..Load::default()
    };
    let base = AxKernel {
        name: s.name,
        text: s.text,
        sizes: s.sizes,
        work: s.work,
        reads: read_forms,
        writes,
        load,
    };
    let kernel = KeptKernel {
        base,
        kept_out: s.keeping.map_or(KeptOut::None, KeptOut::Single),
        skip_tail: 0,
        commit_text: s.commit_text,
    };
    vec![Draft::new(kernel, reads, s.out_len)]
}
