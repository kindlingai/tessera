//! Dense projections with direct weights and a shared input.
use tessera_device::form_bf16;
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{Arg, Draft, Kernel, Launch, Read, Shape, Step, T, Term, Tree};

pub struct MatmulSite {
    pub x_t: T,
    pub w_t: T,
    pub form: &'static dyn Stored,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub x_bf16: bool,
    pub y_bf16: bool,
}

pub fn match_matmul(tree: &Tree, at: T, form_name: &str, k_mult: usize) -> Option<MatmulSite> {
    match_matmul_with(tree, at, |f| f.name() == form_name, k_mult)
}

pub fn match_matmul_with(
    tree: &Tree,
    at: T,
    weight: impl Fn(&dyn Stored) -> bool,
    k_mult: usize,
) -> Option<MatmulSite> {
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
    if !weight(w_node.form) {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if k == 0 || !k.is_multiple_of(k_mult) {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x_t).form)?;
    let y_bf16 = form_bf16(writable(node.form))?;
    let x_elems = tree.elements(x_t);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    if tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    Some(MatmulSite {
        x_t,
        w_t,
        form: w_node.form,
        m,
        n,
        k,
        x_bf16,
        y_bf16,
    })
}

/// Writes of a projection group, starting at the covering node.
pub struct Projections {
    slots: [(T, T); 4],
    widths: [usize; 4],
    count: usize,
}

impl MatmulSite {
    /// Group matching projections without delaying any consumer.
    pub fn projections(&self, tree: &Tree, at: T, tile: Option<usize>) -> Projections {
        let mut group = Projections {
            slots: [(at, self.w_t); 4],
            widths: [self.n, 0, 0, 0],
            count: 1,
        };
        let Some(tile) = tile.filter(|&w| w > 0 && self.n.is_multiple_of(w)) else {
            return group;
        };
        let scale = tree.input_scale(self.w_t);
        for &t in tree.users(self.x_t).iter().rev() {
            if t.0 >= at.0
                || tree.outputs.iter().any(|(o, _)| *o == t)
                || tree.users(t).first().is_some_and(|u| u.0 <= at.0)
                || group.slots[group.count - 1].0 == t
            {
                continue;
            }
            let Some(site) = match_matmul(tree, t, self.form.name(), 1) else {
                continue;
            };
            if site.x_t != self.x_t
                || site.k != self.k
                || site.n == 0
                || !site.n.is_multiple_of(tile)
                || site.y_bf16 != self.y_bf16
                || tree.node(t).form.name() != tree.node(at).form.name()
                || tree.compute_at(t) != tree.compute_at(at)
                || tree.input_scale(site.w_t) != scale
            {
                continue;
            }
            group.slots[group.count] = (t, site.w_t);
            group.widths[group.count] = site.n;
            group.count += 1;
            if group.count == group.slots.len() {
                break;
            }
        }
        group
    }
}

impl Projections {
    /// Widths enter both the launch and load key.
    pub fn widths(&self) -> [usize; 4] {
        self.widths
    }

    /// Check 32-bit dimensions and addressable tensor sizes.
    pub fn checked_width(&self, m: usize, k: usize) -> Option<usize> {
        let n = self
            .widths
            .into_iter()
            .try_fold(0usize, usize::checked_add)?;
        if [m, n, self.widths[0], k]
            .iter()
            .any(|&v| v == 0 || v > u32::MAX as usize)
        {
            return None;
        }
        n.checked_mul(k)?.checked_add(self.count * 4)?;
        m.checked_mul(k.max(n))?.checked_mul(4)?;
        Some(n)
    }

    /// Each direct matrix has its own format header.
    pub fn weight_bytes(&self, form: &dyn Stored, k: usize) -> usize {
        self.widths[..self.count]
            .iter()
            .map(|&n| form.bytes(n * k))
            .sum()
    }

    /// Read a single input and one matrix per output.
    pub fn draft(&self, kernel: impl Kernel + 'static, x: Read, m: usize) -> Draft {
        let reads =
            std::iter::once(x).chain(self.slots[..self.count].iter().map(|s| Read::Node(s.1)));
        let mut d = Draft::new(kernel, reads, m * self.widths[0]);
        for i in 1..self.count {
            d = d.also(self.slots[i].0, m * self.widths[i]);
        }
        d
    }

    /// Unused argument slots alias the first pair.
    pub fn launch(
        step: &Step,
        [m, k]: [usize; 2],
        widths: [usize; 4],
        flags: u32,
        multi: bool,
        grid: Shape,
    ) -> Launch {
        let mut args = vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(m),
            Arg::count(widths[0]),
            Arg::count(k),
            Arg::value(&flags),
        ];
        if multi {
            for (i, &n) in widths.iter().enumerate().skip(1) {
                let j = if n > 0 { i } else { 0 };
                args.extend([step.read(1 + j), step.out_at(j), Arg::count(n)]);
            }
        }
        Launch { args, shape: grid }
    }
}
