//! Fused clamped-ReLU^2 and wide-residual NVFP4 tiled pack kernels.

use super::nvfp4::PackMode;
use super::nvfp4_fuse::{
    is_bf16, is_io_form, is_output, pack_grid, pack_launch, pack_traffic, pick_mode,
};
use tessera_cuda_linear::check_grid;
use tessera_cuda_mhc::{WideNormKind, match_wide_norm};
use tessera_device::{Backend, form_bf16, needs};
use tessera_graph::{Act, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, ToArg, Tree,
    knob_table, load_key, plan_target,
};

const NV4_FUSE_EXT_SRC: &str = include_str!("nvfp4_fuse_ext.cu");
const REG_MAX_K: usize = 8192;
const SMEM_MAX_K: usize = 24_576;
const WIDE_DUAL_REG_MAX_K: usize = 4096;
const LOCAL: &[(&str, &str)] = &[("nvfp4_common.cuh", super::nvfp4::NVFP4_COMMON_CUH)];

tessera_device::device_module!(
    nv4_fuse_ext_cuda,
    nv4_fuse_ext_source_with = Cuda("nvfp4_fuse_ext.kernel", NV4_FUSE_EXT_SRC, LOCAL)
);

knob_table! {
    kernel "nvfp4_fuse" as Nv4FuseTune;
    relu2 = 1, knob 0..=1;
    wide = 1, knob 0..=1;
    wide_skip_bf16 = 1, knob 0..=1;
}

fn pack_needs(mode: PackMode, smem: usize, dyn_smem: usize, threads: usize) -> Needs {
    match mode {
        PackMode::Tiled | PackMode::DynTiled => Needs {
            mxfp8_tile: true,
            dynamic_shared: dyn_smem,
            ..needs(Backend::Cuda, smem, threads)
        },
        PackMode::Bf16Tiled => Needs {
            bf16_tile: true,
            dynamic_shared: dyn_smem,
            ..needs(Backend::Cuda, smem, threads)
        },
        _ => unreachable!(),
    }
}

/// Unwraps an unshared `cap * tanh(x / cap)` softcap.
fn match_softcap(tree: &Tree, at: T) -> Option<(T, f32)> {
    if tree.root(at) || !is_io_form(plain(tree.node(at).form)) {
        return None;
    }
    let Term::Stage(Stage::Scale(cap)) = tree.node(at).term else {
        return None;
    };
    let &[s] = tree.inner(tree.node(at).args[0], &Term::Stage(Stage::Act(Act::Tanh)))? else {
        return None;
    };
    let Term::Stage(Stage::Scale(inv)) = tree.node(s).term else {
        return None;
    };
    let ok = !tree.root(s)
        && is_io_form(plain(tree.node(tree.node(at).args[0]).form))
        && is_io_form(plain(tree.node(s).form))
        && cap > 0.0
        && cap.is_finite()
        && (inv * cap - 1.0).abs() <= 1e-5;
    ok.then_some((tree.node(s).args[0], cap))
}

/// Matches `Mul(r, r)` over `Relu(x)` or `Relu(cap * tanh(x / cap))`.
fn match_relu2_input(tree: &Tree, x_t: T, m: usize, k: usize) -> Option<(T, bool, bool, u32)> {
    let n = tree.node(x_t);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 || n.args[0] != n.args[1] {
        return None;
    }
    let out_form = plain(n.form);
    if !is_io_form(out_form) {
        return None;
    }
    let r = n.args[0];
    if is_output(tree, r) || !tree.joins_square(r) {
        return None;
    }
    let rn = tree.node(r);
    if rn.term != Term::Stage(Stage::Act(Act::Relu)) || rn.args.len() != 1 {
        return None;
    }
    if !is_io_form(plain(rn.form)) {
        return None;
    }
    let (src, clamp_bits) = match match_softcap(tree, rn.args[0]) {
        Some((s, cap)) => (s, cap.to_bits()),
        None => (rn.args[0], 0u32),
    };
    let sf = plain(tree.node(src).form);
    if !is_io_form(sf) || tree.elements(src) != m * k || tree.node(src).shape != n.shape {
        return None;
    }
    Some((src, is_bf16(sf), is_bf16(out_form), clamp_bits))
}

/// Geometry and output format for a fused NVFP4 pack launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PackCfg {
    pub m: usize,
    pub k: usize,
    pub mode: PackMode,
    pub words: usize,
    pub scale: Option<f32>,
    pub shadow: bool,
}

#[derive(Clone, Copy, Debug)]
enum PackExtOp {
    Relu2 {
        x_bf16: bool,
        out_bf16: bool,
        clamp_bits: u32,
    },
    Wide {
        kind: WideNormKind,
        streams: usize,
        bf16: u16,
        keep_norm: bool,
    },
}

#[derive(Clone, Copy, Debug)]
struct Nv4PackExt {
    cfg: PackCfg,
    op: PackExtOp,
}

impl Nv4PackExt {
    fn vec8(&self) -> bool {
        self.cfg.k.is_multiple_of(8)
            && match self.op {
                PackExtOp::Relu2 { .. } => self.cfg.mode == PackMode::DynTiled,
                PackExtOp::Wide { .. } => {
                    matches!(self.cfg.mode, PackMode::Tiled | PackMode::DynTiled)
                }
            }
    }

    fn threads(&self) -> usize {
        if !self.vec8() {
            return 256;
        }
        let d_vec = self.cfg.k / 8;
        match self.op {
            PackExtOp::Relu2 { .. } => {
                if d_vec <= 512 {
                    d_vec.next_multiple_of(32).max(256)
                } else {
                    512
                }
            }
            PackExtOp::Wide { .. } => {
                if d_vec <= 768 {
                    d_vec.next_multiple_of(32).max(256)
                } else {
                    512
                }
            }
        }
    }

    fn relu2_cache(&self, out_bf16: bool) -> usize {
        if self.cfg.mode != PackMode::DynTiled {
            0
        } else if self.cfg.k <= REG_MAX_K {
            1
        } else if out_bf16 && self.cfg.k <= SMEM_MAX_K {
            2
        } else {
            0
        }
    }

    fn entry(&self) -> &'static str {
        match self.op {
            PackExtOp::Relu2 { .. } => pick_mode(
                self.cfg.mode,
                "tessera_nvfp4_pack_relu2_tiled",
                "tessera_nvfp4_pack_relu2_dyn",
                "tessera_nvfp4_pack_relu2_bf16",
            ),
            PackExtOp::Wide { .. } => match self.cfg.mode {
                PackMode::Tiled => "tessera_nvfp4_pack_wide_tiled",
                PackMode::DynTiled => "tessera_nvfp4_pack_wide_dyn",
                _ => unreachable!(),
            },
        }
    }

    fn defs(&self) -> Vec<(&'static str, usize)> {
        let vec8 = self.vec8();
        let threads = self.threads();
        let tiles_per_trip = if vec8 { threads / 16 } else { threads / 32 };
        match self.op {
            PackExtOp::Relu2 {
                out_bf16,
                clamp_bits,
                ..
            } => {
                let mut d = vec![
                    ("NV4E_KIND", pick_mode(self.cfg.mode, 1, 2, 3)),
                    ("NV4E_THREADS", threads),
                    ("NV4E_VEC8", usize::from(vec8)),
                    ("NV4E_CLAMP_BITS", clamp_bits as usize),
                    ("NV4E_OUT_BF16", usize::from(out_bf16)),
                ];
                if self.cfg.mode == PackMode::DynTiled {
                    let cache = self.relu2_cache(out_bf16);
                    d.push(("NV4E_CACHE", cache));
                    if cache == 1 {
                        let trips = self.cfg.k.div_ceil(128).div_ceil(tiles_per_trip).max(1);
                        d.push(("NV4E_TRIPS", trips));
                    }
                }
                d
            }
            PackExtOp::Wide {
                kind,
                bf16,
                keep_norm,
                ..
            } => {
                let kind_id = match self.cfg.mode {
                    PackMode::Tiled => 4,
                    PackMode::DynTiled => 5,
                    _ => unreachable!(),
                };
                let max_k = if kind.is_dual() {
                    WIDE_DUAL_REG_MAX_K
                } else {
                    REG_MAX_K
                };
                let cache = usize::from(self.cfg.k <= max_k);
                let trips = if cache == 1 {
                    self.cfg.k.div_ceil(128).div_ceil(tiles_per_trip).max(1)
                } else {
                    1
                };
                vec![
                    ("NV4E_KIND", kind_id),
                    ("NV4E_THREADS", threads),
                    ("NV4E_VEC8", usize::from(vec8)),
                    ("NV4E_CACHE", cache),
                    ("NV4E_TRIPS", trips),
                    ("NV4W_HAS_WRITE", usize::from(kind.has_write())),
                    ("NV4W_DUAL", usize::from(kind.is_dual())),
                    ("NV4W_KEEP_NORM", usize::from(keep_norm)),
                    ("NV4W_BF_MASK", usize::from(bf16)),
                ]
            }
        }
    }

    fn smem(&self) -> usize {
        let nw = self.threads() / 32;
        match self.op {
            PackExtOp::Relu2 { .. } => {
                if self.cfg.mode == PackMode::DynTiled {
                    nw * 4
                } else {
                    0
                }
            }
            PackExtOp::Wide { kind, .. } => {
                let extra =
                    usize::from(kind.is_dual()) + usize::from(self.cfg.mode == PackMode::DynTiled);
                (4 * 8 + nw * (1 + extra)) * 4
            }
        }
    }

    fn dyn_smem(&self) -> usize {
        match self.op {
            PackExtOp::Relu2 { out_bf16, .. } if self.relu2_cache(out_bf16) == 2 => self.cfg.k * 2,
            _ => 0,
        }
    }

    fn grid(&self) -> Shape {
        match self.op {
            PackExtOp::Relu2 { .. } if self.cfg.mode == PackMode::DynTiled => {
                let m_pad = self.cfg.m.div_ceil(256) * 256;
                Shape::grid((m_pad, 1), self.threads())
            }
            PackExtOp::Relu2 { .. } => pack_grid(self.cfg.mode, self.cfg.m, self.cfg.k),
            PackExtOp::Wide { .. } => {
                let m_pad = self.cfg.m.div_ceil(256) * 256;
                Shape::grid((m_pad, 1), self.threads())
            }
        }
    }

    fn wide_launches(
        &self,
        step: &Step,
        kind: WideNormKind,
        streams: usize,
        keep_norm: bool,
    ) -> Vec<Launch> {
        let mut slot = 1usize;
        let out_norm = if keep_norm {
            let a = step.out_at(slot);
            slot += 1;
            a
        } else {
            step.out_at(0)
        };
        let out_a = if kind.is_dual() {
            let a = step.out_at(slot);
            slot += 1;
            a
        } else {
            step.out_at(0)
        };
        let (has_emit, w_scale, max_forget, eps_a, eps_b) = kind.params();
        let s_out = if has_emit {
            step.out_at(slot)
        } else {
            step.out_at(0)
        };
        let mut args = match kind {
            WideNormKind::ReadNorm(_) => vec![
                step.read(0),
                step.read(0),
                step.read(0),
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(1),
                step.read(2),
            ],
            WideNormKind::WriteReadNorm { .. } => vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(4),
                step.read(5),
                step.read(4),
                step.read(5),
            ],
            WideNormKind::WriteReadNorm2 { .. } => (0..8).map(|i| step.read(i)).collect(),
        };
        args.extend([
            step.out_at(0),
            out_norm,
            out_a,
            s_out,
            self.cfg.m.arg(),
            streams.arg(),
            self.cfg.k.arg(),
            w_scale.arg(),
            max_forget.arg(),
            eps_a.arg(),
            eps_b.arg(),
            usize::from(has_emit).arg(),
        ]);
        if let Some(s) = self.cfg.scale {
            args.push(Arg::value(&s));
        }
        vec![Launch {
            args,
            shape: self.grid(),
        }]
    }

    fn wide_traffic(&self, kind: WideNormKind, streams: usize, bf16: u16, keep_norm: bool) -> Load {
        let bytes =
            |bit: u8, elems: usize| (elems * if ((bf16 >> bit) & 1) != 0 { 2 } else { 4 }) as f64;
        let (m, k) = (self.cfg.m, self.cfg.k);
        let (rd, rs) = (m * k, m * streams * k);
        let rd_s = bytes(0, rs);
        let pack_w = (self.cfg.words * 4) as f64;
        let wn = if keep_norm {
            bytes(kind.norm_bit(), rd)
        } else {
            0.0
        };
        let ws = kind.emit_bit().map_or(0.0, |bit| bytes(bit, rs));
        let (reads, written) = match kind {
            WideNormKind::ReadNorm(_) => (vec![rd_s, bytes(2, k)], pack_w + wn),
            WideNormKind::WriteReadNorm { .. } => {
                (vec![rd_s, bytes(1, rd), bytes(5, k)], pack_w + wn + ws)
            }
            WideNormKind::WriteReadNorm2 { .. } => (
                vec![rd_s, bytes(1, rd), bytes(5, k), bytes(7, k)],
                pack_w + wn + bytes(9, rd) + ws,
            ),
        };
        let group = self.threads();
        let trips = if self.vec8() {
            (k / 8).div_ceil(group).max(1) as f64
        } else {
            k.div_ceil(128) as f64 / 8.0
        };
        Load {
            group,
            threads: m * group,
            group_bytes: self.smem() as f64,
            trips: 1.0,
            trip: Ops {
                float: trips * (streams as f64 * 8.0 + 16.0),
                loads: trips * (streams as f64 + 1.0),
                stores: trips * (streams as f64 + 1.0 + f64::from(u8::from(keep_norm))),
                fresh: 0.75,
                width: 12.0,
                shared: 2.0,
                ..Ops::default()
            },
            reads,
            written,
            flight: 16.0,
        }
    }
}

impl Kernel for Nv4PackExt {
    fn name(&self) -> &'static str {
        match (self.cfg.shadow, self.op) {
            (true, PackExtOp::Relu2 { .. }) => pick_mode(
                self.cfg.mode,
                "trellis_nvfp4_shadow_pack_relu2_tiled",
                "trellis_nvfp4_shadow_pack_relu2_dyn",
                "trellis_nvfp4_shadow_pack_relu2_bf16",
            ),
            (false, PackExtOp::Relu2 { .. }) => pick_mode(
                self.cfg.mode,
                "cuda_nvfp4_pack_relu2_tiled",
                "cuda_nvfp4_pack_relu2_dyn",
                "cuda_nvfp4_pack_relu2_bf16",
            ),
            (true, PackExtOp::Wide { kind, .. }) => match (self.cfg.mode, kind) {
                (PackMode::Tiled, WideNormKind::ReadNorm(_)) => {
                    "trellis_nvfp4_shadow_pack_wide_rn_tiled"
                }
                (PackMode::DynTiled, WideNormKind::ReadNorm(_)) => {
                    "trellis_nvfp4_shadow_pack_wide_rn_dyn"
                }
                (PackMode::Tiled, WideNormKind::WriteReadNorm { .. }) => {
                    "trellis_nvfp4_shadow_pack_wide_wr_tiled"
                }
                (PackMode::DynTiled, WideNormKind::WriteReadNorm { .. }) => {
                    "trellis_nvfp4_shadow_pack_wide_wr_dyn"
                }
                (PackMode::Tiled, WideNormKind::WriteReadNorm2 { .. }) => {
                    "trellis_nvfp4_shadow_pack_wide_wr2_tiled"
                }
                (PackMode::DynTiled, WideNormKind::WriteReadNorm2 { .. }) => {
                    "trellis_nvfp4_shadow_pack_wide_wr2_dyn"
                }
                _ => unreachable!(),
            },
            (false, PackExtOp::Wide { kind, .. }) => match (self.cfg.mode, kind) {
                (PackMode::Tiled, WideNormKind::ReadNorm(_)) => "cuda_nvfp4_pack_wide_rn_tiled",
                (PackMode::DynTiled, WideNormKind::ReadNorm(_)) => "cuda_nvfp4_pack_wide_rn_dyn",
                (PackMode::Tiled, WideNormKind::WriteReadNorm { .. }) => {
                    "cuda_nvfp4_pack_wide_wr_tiled"
                }
                (PackMode::DynTiled, WideNormKind::WriteReadNorm { .. }) => {
                    "cuda_nvfp4_pack_wide_wr_dyn"
                }
                (PackMode::Tiled, WideNormKind::WriteReadNorm2 { .. }) => {
                    "cuda_nvfp4_pack_wide_wr2_tiled"
                }
                (PackMode::DynTiled, WideNormKind::WriteReadNorm2 { .. }) => {
                    "cuda_nvfp4_pack_wide_wr2_dyn"
                }
                _ => unreachable!(),
            },
        }
    }

    fn source(&self) -> Source {
        nv4_fuse_ext_source_with(self.entry(), self.defs())
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        match self.op {
            PackExtOp::Relu2 { x_bf16, .. } => pack_launch(
                step,
                &[self.cfg.m, self.cfg.k, usize::from(x_bf16)],
                self.grid(),
                self.cfg.scale,
            ),
            PackExtOp::Wide {
                kind,
                streams,
                keep_norm,
                ..
            } => self.wide_launches(step, kind, streams, keep_norm),
        }
    }

    fn shape(&self) -> Option<Shape> {
        Some(self.grid())
    }

    fn sizes(&self) -> Vec<usize> {
        match self.op {
            PackExtOp::Relu2 { .. } => vec![self.cfg.m, self.cfg.k],
            PackExtOp::Wide { streams, .. } => vec![self.cfg.m, streams, self.cfg.k],
        }
    }

    fn work(&self, _len: usize) -> f64 {
        let mk = self.cfg.m as f64 * self.cfg.k as f64;
        match self.op {
            PackExtOp::Relu2 { clamp_bits, .. } => mk * if clamp_bits != 0 { 6.0 } else { 3.0 },
            PackExtOp::Wide { streams, .. } => mk * streams as f64 * 4.0,
        }
    }

    fn guess(&self) -> f64 {
        GUESS * 0.08
    }

    fn order(&self) -> Order {
        Order::PerConfig
    }

    fn needs(&self) -> Needs {
        pack_needs(self.cfg.mode, self.smem(), self.dyn_smem(), self.threads())
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match self.op {
            PackExtOp::Relu2 { x_bf16, .. } => input == 0 && x_accepts(x_bf16, form),
            PackExtOp::Wide { kind, bf16, .. } => {
                input < kind.input_count() && form_bf16(form) == Some(((bf16 >> input) & 1) != 0)
            }
        }
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        x_accepts(false, form)
    }

    fn emits_at(&self, output: usize, form: &dyn Stored) -> bool {
        if output == 0 {
            return self.emits(form);
        }
        match self.op {
            PackExtOp::Relu2 { .. } => false,
            PackExtOp::Wide {
                kind,
                bf16,
                keep_norm,
                ..
            } => kind
                .output_bf16(output, keep_norm, bf16)
                .is_some_and(|bf| form_bf16(form) == Some(bf)),
        }
    }

    fn shared(&self) -> bool {
        matches!(self.op, PackExtOp::Relu2 { .. })
    }

    fn load(&self, _len: usize) -> Option<Load> {
        let mut load = match self.op {
            PackExtOp::Relu2 {
                x_bf16, clamp_bits, ..
            } => {
                let ex = if x_bf16 { 2 } else { 4 };
                let trip = Ops {
                    float: 12.0,
                    special: if clamp_bits != 0 { 4.0 } else { 0.0 },
                    loads: 1.0,
                    stores: 1.0,
                    fresh: 1.0,
                    width: 12.0,
                    ..Ops::default()
                };
                pack_traffic(
                    self.grid(),
                    self.smem() + self.dyn_smem(),
                    trip,
                    vec![(self.cfg.m * self.cfg.k * ex) as f64],
                    (self.cfg.words, (4 * ex) as f64),
                )
            }
            PackExtOp::Wide {
                kind,
                streams,
                bf16,
                keep_norm,
            } => self.wide_traffic(kind, streams, bf16, keep_norm),
        };
        let needs = self.needs();
        load.group_bytes = (needs.group_bytes + needs.dynamic_shared) as f64;
        Some(load)
    }

    fn load_key(&self) -> Option<u64> {
        let c = (
            self.cfg.m,
            self.cfg.k,
            self.cfg.words,
            self.cfg.mode,
            self.cfg.scale.map(f32::to_bits),
        );
        Some(match self.op {
            PackExtOp::Relu2 {
                x_bf16,
                out_bf16,
                clamp_bits,
            } => load_key((0u8, c, x_bf16, out_bf16, clamp_bits)),
            PackExtOp::Wide {
                kind,
                streams,
                bf16,
                keep_norm,
            } => load_key((1u8, kind.tag(), c, streams, bf16, keep_norm)),
        })
    }
}

fn try_pack_relu2(tree: &Tree, x_t: T, cfg: PackCfg) -> Option<Draft> {
    let (src, x_bf16, out_bf16, clamp_bits) = match_relu2_input(tree, x_t, cfg.m, cfg.k)?;
    let kernel = Nv4PackExt {
        cfg,
        op: PackExtOp::Relu2 {
            x_bf16,
            out_bf16,
            clamp_bits,
        },
    };
    check_grid(kernel.grid())?;
    Some(Draft::new(kernel, [src], cfg.words))
}

fn try_pack_wide(
    tree: &Tree,
    at: T,
    x_t: T,
    covered: &[T],
    cfg: PackCfg,
    allow_skip: bool,
) -> Option<Draft> {
    if !matches!(cfg.mode, PackMode::Tiled | PackMode::DynTiled) {
        return None;
    }
    let hit = match_wide_norm(tree, x_t, at, cfg.m, cfg.k)?;
    let live = is_output(tree, x_t) || tree.appends(x_t);
    let skip = !live
        && allow_skip
        && !covered.is_empty()
        && tree.readers_of(x_t).iter().all(|u| covered.contains(u));
    let keep_norm = !skip;
    let at_wf = covered
        .iter()
        .copied()
        .chain(std::iter::once(at))
        .find_map(|u| {
            let n = tree.node(u);
            (n.term == Term::Op(tessera_graph::Op::Matmul))
                .then(|| n.args.get(1).map(|&w| tree.node(w).form.name()))
                .flatten()
        });
    let dup_sibling = keep_norm
        && at_wf.is_some_and(|wf| {
            let need_128 = wf != "nvfp4";
            tree.readers_of(x_t).iter().any(|&u| {
                !covered.contains(&u)
                    && tree.node(u).term == Term::Op(tessera_graph::Op::Matmul)
                    && tree.node(u).args.first() == Some(&x_t)
                    && tree
                        .node(u)
                        .args
                        .get(1)
                        .is_some_and(|&w| tree.node(w).form.name() == wf)
                    && (!need_128
                        || tree
                            .node(u)
                            .shape
                            .last()
                            .is_some_and(|&n| n >= 128 && n.is_multiple_of(128)))
            })
        });
    if dup_sibling {
        return None;
    }
    let (extra_a, extra_s) = hit.kind.extra_nodes();
    let kernel = Nv4PackExt {
        cfg,
        op: PackExtOp::Wide {
            kind: hit.kind,
            streams: hit.streams,
            bf16: hit.bf16,
            keep_norm,
        },
    };
    check_grid(kernel.grid())?;
    let mut draft = Draft::new(kernel, hit.reads, cfg.words);
    if keep_norm {
        draft = draft.also(x_t, cfg.m * cfg.k);
    }
    if let Some(norm_a) = extra_a {
        draft = draft.also(norm_a, cfg.m * cfg.k);
    }
    if let Some(write_id) = extra_s {
        draft = draft.also(write_id, cfg.m * hit.streams * cfg.k);
    }
    Some(draft)
}

/// Tries fusing clamped-ReLU^2 or wide-residual RMSNorm into NVFP4 pack.
pub(crate) fn try_fused_pack_ext(
    tree: &Tree,
    at: T,
    x_t: T,
    covered: &[T],
    cfg: PackCfg,
) -> Option<Draft> {
    let tune = Nv4FuseTune::at(&tree.knobs, plan_target(tree, cfg.m));
    if tune.relu2() != 0
        && let Some(d) = try_pack_relu2(tree, x_t, cfg)
    {
        return Some(d);
    }
    if tune.wide() != 0 {
        return try_pack_wide(tree, at, x_t, covered, cfg, tune.wide_skip_bf16() != 0);
    }
    None
}
