//! A matmul with one thread per output column.

use crate::product::{Product, Variant, place};
use tessera_codegen::ir::{BinOp, Body, Expr, Intrinsic, Stmt};
use tessera_codegen::prelude::*;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::kernels::finish;
use tessera_lower::sites::Matmul;
use tessera_lower::{Backend, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree, knob};

/// Rows a thread sums: each row keeps one sum.
pub(crate) const THIN_ROWS: usize = 32;

knob!("thin", "max_rows", 1, 64);
knob!("thin", "split", 0, 1);

/// The same product as `Matmul`, its rows split when many.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed(self.kind()),
    sizes = self.product.sizes(),
    work = self.product.work(),
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    order = Order::PerConfig,
    // The text holds the stages. The name hashes the text.
    source = self.product.source(self.tree(), self.kind()),
    launches = thin_launches,
    shape = Shape::Line(self.product.n * self.chunks()),
    load = thin_load,
    load_key = self.key(),
    unproven,
)]
pub(crate) struct Thin {
    pub product: Product,
    pub rows_cap: usize,
    /// Each thread sums `rows_cap` rows of one column.
    pub split: bool,
}

/// One thread per column with one sum per row.
#[kernel]
fn thin(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    n: u32,
    k: u32,
    #[build] m: usize,
    #[build] rows_cap: usize,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= n {
        return;
    }
    let mut sums = local::<f32>(rows_cap);
    for row in 0..m as u32 {
        sums[row as usize] = 0.0;
    }
    for i in 0..k {
        let c = w[gid() as u64 * k as u64 + i as u64];
        for row in 0..m as u32 {
            sums[row as usize] += x[(row * k + i) as u64] * c;
        }
    }
}

/// `thin` for many rows: each thread sums `rows` rows.
#[kernel]
fn thin_split(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    m: u32,
    n: u32,
    k: u32,
    #[build] rows: usize,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let col = gid() % n;
    let base = gid() / n * rows as u32;
    if base >= m {
        return;
    }
    let mut sums = local::<f32>(rows);
    for r in 0..rows as u32 {
        sums[r as usize] = 0.0;
    }
    for i in 0..k {
        let c = w[col as u64 * k as u64 + i as u64];
        for r in 0..rows as u32 {
            // Rows past the end repeat the last row.
            let mut row = base + r;
            if row >= m {
                row = m - 1;
            }
            sums[r as usize] += x[row as u64 * k as u64 + i as u64] * c;
        }
    }
}

impl Thin {
    fn kind(&self) -> &'static str {
        match self.split {
            true => "thin_split",
            false => "thin",
        }
    }

    fn key(&self) -> u64 {
        match self.split {
            true => self.product.key_with((self.rows_cap, self.kind())),
            false => self.product.key_with(self.rows_cap),
        }
    }

    /// Row chunks, each with a thread per column.
    fn chunks(&self) -> usize {
        match self.split {
            true => self.product.m.div_ceil(self.rows_cap),
            false => 1,
        }
    }

    /// Variant key shared by IR and loop-trip caches.
    fn variant(&self) -> Variant {
        let rows = match self.split {
            true => 0,
            false => self.product.m,
        };
        self.product.variant(self.kind(), rows, 0, self.rows_cap)
    }

    /// The kernel with the chain's operands and its stores added.
    fn tree(&self) -> Body {
        let Product {
            m,
            x_form,
            form,
            out_form,
            ..
        } = self.product;
        let rows_cap = self.rows_cap;
        if self.split {
            let build = || thin_split_ir(rows_cap, x_form, form, out_form);
            let mut body = self.product.tree(self.variant(), build);
            body.stmts.push(self.split_rows());
            return body;
        }
        let mut body = self.product.tree(self.variant(), || {
            thin_ir(m, rows_cap, x_form, form, out_form)
        });
        let gid = Expr::Call(Intrinsic::Gid, Vec::new());
        body.stmts.push(self.product.rows("row", "sums", gid));
        body
    }

    /// Each chunk row below `m`, through the stages.
    fn split_rows(&self) -> Stmt {
        let row = Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("r"));
        let sum = Expr::index(Expr::var("sums"), Expr::var("r"));
        let at = place(row.clone(), Expr::var("col"));
        Stmt::For {
            var: "r".into(),
            from: Expr::Int(0),
            to: Expr::Int(self.rows_cap as i64),
            step: Expr::Int(1),
            unroll: 0,
            body: vec![Stmt::If {
                cond: Expr::bin(BinOp::Lt, row, Expr::var("m")),
                then: finish(&self.product.after, sum, at),
                els: Vec::new(),
            }],
        }
    }
}

/// One thread per column loops over all of `k`.
fn thin_load(k: &Thin, _: usize) -> Option<Load> {
    let Product {
        m,
        n,
        k: depth,
        form,
        out_form,
        ..
    } = k.product;
    let mut reads = k.product.read_bytes();
    // Each chunk after the first streams `w` again.
    let again = (1..k.chunks()).map(|_| form.bytes(n * depth) as f64);
    reads.splice(2..2, again);
    Some(Load {
        threads: n * k.chunks(),
        group: 256,
        trips: depth as f64,
        trip: k.product.trip(k.variant(), || k.tree()),
        reads,
        written: out_form.bytes(m * n) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn thin_launches(k: &Thin, step: &Step) -> Vec<Launch> {
    let Product { m, n, k: depth, .. } = k.product;
    let shape = k.shape().expect("a line");
    match k.split {
        true => k.product.launch(step, &[m, n, depth], shape),
        false => k.product.launch(step, &[n, depth], shape),
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let max_rows = tree.knobs.get("thin", "max_rows").unwrap_or(THIN_ROWS);
    // Tiles take many rows where the lanes fit them.
    let wide = tree.lanes != tree.tile_lanes;
    let splits = tree.knobs.get("thin", "split").map_or(wide, |v| v != 0);
    let keep = |m: &Matmul| m.picked.is_none() && (splits || m.m <= max_rows);
    let (product, reads) = Product::find_if(tree, at, keep)?;
    let len = product.outputs();
    let split = product.m > max_rows;
    let rows_cap = match split {
        true => max_rows,
        false => product.m.max(THIN_ROWS),
    };
    let thin = Thin {
        product,
        rows_cap,
        split,
    };
    // A thread's index is 32 bits wide.
    u32::try_from(thin.product.n.checked_mul(thin.chunks())?).ok()?;
    Some(vec![Draft::new(thin, reads, len)])
}

tessera_lower::rule!("thin", propose);

/// A dot product per output on devices without tile kernels.
#[kernel]
fn row_dot(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    len: u32,
    n: u32,
    k: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    let row = (gid() / n) as u64 * k as u64;
    let col = (gid() % n) as u64 * k as u64;
    let mut sum = 0.0f32;
    for i in 0..k as u64 {
        sum += x[row + i] * w[col + i];
    }
}

#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.0.form.suffixed("row_dot"),
    sizes = self.0.sizes(),
    work = self.0.work(),
    accepts = self.0.accepts(input, form),
    emits = self.0.emits(form),
    needs = Needs::text(),
    source = self.0.source(self.tree(), "row_dot"),
    launches = row_dot_launches,
    shape = Shape::Line(self.0.outputs()),
    load = row_dot_load,
    load_key = self.0.load_key(),
    unproven,
)]
struct RowDot(Product);

impl RowDot {
    fn variant(&self) -> Variant {
        self.0.variant("row_dot", 0, 0, 0)
    }

    fn tree(&self) -> Body {
        let p = &self.0;
        let mut body = p.tree(self.variant(), || row_dot_ir(p.x_form, p.form, p.out_form));
        let at = Expr::Call(Intrinsic::Gid, Vec::new());
        body.stmts.extend(finish(&p.after, Expr::var("sum"), at));
        body
    }
}

fn row_dot_launches(k: &RowDot, step: &Step) -> Vec<Launch> {
    let p = &k.0;
    p.launch(step, &[p.outputs(), p.n, p.k], k.shape().expect("a line"))
}

fn row_dot_load(k: &RowDot, _: usize) -> Option<Load> {
    let p = &k.0;
    Some(Load {
        threads: p.outputs(),
        group: 256,
        trips: p.k as f64,
        trip: p.trip(k.variant(), || k.tree()),
        reads: p.read_bytes(),
        written: p.out_form.bytes(p.outputs()) as f64,
        ..Load::default()
    })
}

fn propose_row_dot(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find_if(tree, at, |p| {
        p.picked.is_none()
            && p.m
                .checked_mul(p.n)
                .is_some_and(|n| u32::try_from(n).is_ok())
    })?;
    if product.near.is_some() {
        return None;
    }
    let len = product.outputs();
    Some(vec![Draft::new(RowDot(product), reads, len)])
}

const ROW_DOT_LACKS: &[Backend] = Backend::Intel.others();

tessera_device::device_rule!(ROW_DOT_LACKS, "row_dot", propose_row_dot);
