//! Exact BF16 head argmax over an INT4 screen, on CUDA.

use tessera_graph::{Op, Order, Role};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree, load_key, sites,
};
use tessera_mem::screen::{GROUP, NAME, dot_slack, err_step};

const LANES: usize = 32;
/// INT4 record bytes per element.
const SCREEN: f64 = 0.5 + 3.0 / GROUP as f64;
/// Elements one warp pass covers, eight per lane.
const PASS: usize = 8 * LANES;

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            warps: DH_WARPS = 8, knob 1..=32;
            rows: DH_ROWS = 8, knob 1..=32;
            tile: DH_TILE = 256, knob 1..=u32::MAX as u64;
            unroll: DH_UNROLL = 4, knob 1..=32;
            vrows: DH_VROWS = 4, knob 1..=32;
            fin_warps: DH_FIN_WARPS = 8, knob 1..=32;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["warps", "rows", "tile", "unroll", "vrows", "fin_warps"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::propose(tree, at, port)
    }
}

tessera_lower::knob_table! {
    kernel "dualhead" as Share;
    // Expected candidate share per input row, per mille.
    cand = 56, knob 0..=1000;
}

tessera_lower::kernel_module! {
    file = "dualhead.cu",
    base = base,
    rule = "cuda_screened_head",
}

/// The screen's kernel: plans holding it pick through the screen.
pub const SCREEN_KERNEL: &str = "cuda_dh_screen";

/// One stage of the screened head.
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
enum Stage {
    /// Bounds zero when not exact.
    Screen,
    /// Folds tile pairs: (from floors, to values).
    Fold(bool, bool),
    Rescore,
    /// Every logit, BF16 when set.
    Logits(bool),
}

/// A stage at the sizes every stage shares.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Kernel)]
#[launch(
    name = self.name(),
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    order = Order::PerConfig,
    accepts = self.accepts(input, form),
    emits = self.emits(form),
    needs = self.needs(),
    source = PORT.source(self.tune, self.entry()),
    launches = head_launches,
    load = Some(self.load()),
    load_key = load_key(self),
    unproven,
)]
struct Head {
    stage: Stage,
    rows: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    exact: bool,
    /// Expected candidate share per row, per mille.
    share: usize,
    tune: base::Tune,
}

impl Head {
    fn at(self, stage: Stage) -> Self {
        Self { stage, ..self }
    }

    fn tiles(&self) -> usize {
        self.n.div_ceil(self.tune.tile())
    }

    fn threads(&self) -> usize {
        match self.stage {
            Stage::Fold(..) => self.tune.fin_warps() * LANES,
            _ => self.tune.warps() * LANES,
        }
    }

    fn name(&self) -> &'static str {
        match self.stage {
            Stage::Screen => SCREEN_KERNEL,
            Stage::Fold(..) => "cuda_dh_fold",
            Stage::Rescore => "cuda_dh_rescore",
            Stage::Logits(_) => "cuda_dh_logits",
        }
    }

    fn entry(&self) -> &'static str {
        &self.name()["cuda_".len()..]
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match (self.stage, input) {
            (Stage::Fold(..), 0) | (Stage::Rescore, 2 | 3) => form.name() == "u32",
            (Stage::Fold(..), _) => false,
            (_, 0) => form_bf16(form) == Some(self.x_bf16),
            (_, 1) => form.name() == NAME,
            _ => false,
        }
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        match self.stage {
            Stage::Logits(y_bf16) => form_bf16(form) == Some(y_bf16),
            _ => form.name() == "u32",
        }
    }

    fn needs(&self) -> Needs {
        let norms = match self.stage {
            Stage::Screen => self.rows * self.k / GROUP * 4,
            _ => 0,
        };
        Needs {
            dynamic_shared: norms,
            ..PORT.module.needs(0, self.threads())
        }
    }

    /// Expected BF16 passes: one per row group holding a candidate.
    fn rescored(&self) -> f64 {
        let (group, keep) = (self.tune.rows(), 1.0 - self.share as f64 / 1000.0);
        let full = (self.rows / group) as f64 * (1.0 - keep.powi(group as i32));
        full + 1.0 - keep.powi((self.rows % group) as i32)
    }

    /// Bytes per head element the screen and rescore read.
    fn reads(&self) -> f64 {
        SCREEN * self.rows.div_ceil(self.tune.rows()) as f64 + 2.0 * self.rescored()
    }

    fn load(&self) -> Load {
        let (rows, n, k) = (self.rows as f64, self.n as f64, self.k as f64);
        let x = rows * k * if self.x_bf16 { 2.0 } else { 4.0 };
        let (bounds, pairs) = (4.0 * rows * n, 8.0 * rows * self.tiles() as f64);
        let passes = self.rows.div_ceil(self.tune.rows()) as f64;
        let (groups, reads, written) = match self.stage {
            Stage::Screen => (
                self.tiles(),
                vec![x, n * k * SCREEN * passes],
                bounds + pairs,
            ),
            Stage::Fold(..) => (self.rows, vec![pairs], 4.0 * rows),
            Stage::Rescore => (
                self.tiles(),
                vec![x, bounds, 2.0 * n * k * self.rescored()],
                pairs,
            ),
            Stage::Logits(_) => (
                self.n.div_ceil(self.tune.warps()),
                vec![x, 2.0 * n * k * passes],
                bounds,
            ),
        };
        Load {
            threads: groups * self.threads(),
            group: self.threads(),
            trips: (self.tune.tile() / self.tune.warps() * self.k / PASS) as f64,
            reads,
            written,
            flight: 16.0,
            ..Load::default()
        }
    }
}

fn head_launches(h: &Head, s: &Step) -> Vec<Launch> {
    let counts = |v: &[usize]| v.iter().map(|&c| Arg::count(c)).collect::<Vec<_>>();
    let (mut args, grid) = match h.stage {
        Stage::Screen => {
            let mut a = vec![s.read(0), s.read(1), s.out()];
            a.extend(counts(&[h.rows, h.n, h.k, usize::from(h.x_bf16)]));
            let on = f32::from(u8::from(h.exact));
            a.extend([
                Arg::value(&(on * err_step())),
                Arg::value(&(on * dot_slack(h.k))),
            ]);
            (a, (h.tiles(), 1))
        }
        Stage::Fold(floors, values) => {
            let skip = usize::from(floors) * h.rows * h.n;
            let mut a = vec![s.read(0), s.out()];
            a.extend(counts(&[h.rows, h.n, h.tiles(), skip, usize::from(values)]));
            (a, (h.rows, 1))
        }
        Stage::Rescore => {
            let a = vec![s.read(0), s.read(1), s.read(2), s.read(3), s.out()];
            (a, (h.tiles(), 1))
        }
        Stage::Logits(_) => {
            let a = vec![s.read(0), s.read(1), s.out()];
            (a, (h.n.div_ceil(h.tune.warps()), 1))
        }
    };
    if matches!(h.stage, Stage::Rescore | Stage::Logits(_)) {
        args.extend(counts(&[h.rows, h.n, h.k, usize::from(h.x_bf16)]));
    }
    if let Stage::Logits(y_bf16) = h.stage {
        args.push(Arg::count(usize::from(y_bf16)));
    }
    let shape = Shape::grid(grid, h.threads());
    vec![Launch { args, shape }]
}

/// The screened weight, input and sizes of matmul `mat`.
fn screened(tree: &Tree, mat: T, port: &'static base::Port) -> Result<(T, T, Head), String> {
    let node = tree.node(mat);
    let (x, w) = (node.args[0], node.args[1]);
    if !tree.leaf(w) {
        return Err("weight is not a leaf".into());
    }
    let x_bf16 = form_bf16(tree.node(x).form).ok_or("input is not f32 or bf16")?;
    let [n, k] = tree.node(w).shape[..] else {
        return Err("weight is not 2D".into());
    };
    let rows = tree.elements(x) / k.max(1);
    let fits = |v: usize| u32::try_from(v).is_ok();
    if k == 0 || !k.is_multiple_of(PASS) || rows == 0 || !fits(n * rows) || !fits(rows * k) {
        return Err(format!("{rows}x{k} by {n}x{k} is outside the kernels"));
    }
    let tune = port.tune(&tree.knobs, &target(tree, rows));
    let stage = Stage::Screen;
    // MTP drafts read tapped rows and skip the exact rescore.
    let exact = !matches!(tree.g.nodes[tree.node(x).from.0 as usize].op, Op::Input { entry, port }
        if tree.g.entries[entry as usize].inputs[port as usize].role == Role::Taps);
    Ok((
        x,
        w,
        Head {
            stage,
            rows,
            n,
            k,
            x_bf16,
            exact,
            share: Share::of(&tree.knobs).cand(),
            tune,
        },
    ))
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    if tree.node(at).term == Term::Op(Op::Matmul) {
        let y_bf16 = form_bf16(tree.node(at).form)
            .filter(|_| tree.node(tree.node(at).args[1]).form.name() == NAME)?;
        return Some(screened(tree, at, port).map(|(x, w, h)| {
            let len = h.rows * h.n;
            vec![Draft::new(h.at(Stage::Logits(y_bf16)), [x, w], len)]
        }));
    }
    let sites::Top {
        x: mat,
        rows,
        width,
        k: top_k,
        first,
        whole,
    } = tree.site(at)?;
    // BF16 logits would round ties that the f32 rescore separates.
    let matmul = !tree.root(mat)
        && tree.node(mat).term == Term::Op(Op::Matmul)
        && tree.node(mat).form.name() == "f32";
    if top_k != 1 || !matmul || tree.node(tree.node(mat).args[1]).form.name() != NAME {
        return None;
    }
    Some(screened(tree, mat, port).and_then(|(x, w, h)| {
        if h.rows != rows || h.n != width || first != 0 || whole != width {
            return Err("the pick covers part of the head".into());
        }
        // Past this, screen and candidates outread the BF16 rows.
        if rows > LANES || (h.exact && h.reads() >= 2.0) {
            return Err(format!("{rows} rows: the BF16 head reads less"));
        }
        let (x, w, tiles) = (Read::Node(x), Read::Node(w), h.tiles());
        let screen = [Read::Draft(0)];
        let first = Draft::new(h, [x, w], rows * (h.n + 2 * tiles));
        let guess = Draft::new(h.at(Stage::Fold(true, false)), screen, rows);
        if !h.exact {
            return Ok(vec![first, guess]);
        }
        let reads = [x, w, screen[0], Read::Draft(1)];
        Ok(vec![
            first,
            Draft::new(h.at(Stage::Fold(true, true)), screen, rows),
            Draft::new(h.at(Stage::Rescore), reads, 2 * rows * tiles),
            Draft::new(h.at(Stage::Fold(false, false)), [Read::Draft(2)], rows),
        ])
    }))
}

/// Whether a plain float form is BF16.
fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// The plan target for `rows` on the tree's chip.
fn target<'a>(tree: &'a Tree<'_>, rows: usize) -> Target<'a> {
    Target {
        rows: rows as u64,
        chip: &tree.chip,
    }
}
