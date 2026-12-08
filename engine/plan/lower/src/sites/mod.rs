//! Patterns rules recognize at tree nodes, one type each.

mod attend;
mod chain;
mod coded;
mod gather;
mod matmul;
mod near;
mod stage;
mod top;

pub use attend::{Attend, Delta, GroupIndex, Ssm};
pub use chain::Chain;
pub use coded::{Coded, group_launch, group_load};
pub use gather::Gather;
pub use matmul::{After, Finished, Matmul, Picked, Rotated, Unscaled};
pub use near::Near;
pub use stage::{PostGateNorm, Stage};
pub use top::Top;

use crate::Compute;
use crate::rule::{Read, gather};
use crate::select::Home;
use crate::tree::{T, Term, Tree};
use tessera_graph::{
    Composite, Graph, NodeId, Number, Op, Region as Marked, Stage as Step, body_hash, value,
};

/// A pattern a rule asks for at a node.
pub trait Pattern: Sized {
    fn find(tree: &Tree, at: T) -> Option<Self>;
}

/// A traced region, met at its last output.
#[derive(Clone, Debug)]
pub struct Region {
    /// The values it reads, weights included, in first-read order.
    pub inputs: Vec<T>,
    /// Its outputs in the order the composite returns them.
    pub outputs: Vec<T>,
    /// Elements of the node met.
    pub len: usize,
    /// Kept rows its launches append to.
    pub kept: Vec<Appended>,
    /// Per rotated input: its place, then `suh` and `svh`.
    pub parts: Vec<(usize, [T; 2])>,
    /// Each sum across ranks inside it, in order.
    pub sums: Vec<T>,
}

/// Kept rows a region appends to, in `Read::Kept` numbering.
#[derive(Clone, Copy, Debug)]
pub struct Appended {
    pub index: u32,
    /// Slots, rows per slot, and elements per row.
    pub slots: usize,
    pub context: usize,
    pub width: usize,
    /// The places in `inputs` of the slot and position ids.
    pub by: [Option<usize>; 2],
}

impl Pattern for Region {
    fn find(tree: &Tree, at: T) -> Option<Self> {
        // Sums stay with the engine.
        Self::of(tree, at, None).filter(|r| r.sums.is_empty())
    }
}

impl Region {
    /// Its inputs, then its kept rows.
    pub fn reads(&self) -> Vec<Read> {
        let inputs = self.inputs.iter().map(|t| Read::Node(*t));
        let kept = self.kept.iter().map(|k| Read::Kept(k.index));
        inputs.chain(kept).collect()
    }

    /// The innermost region met at `at`, of `kind` if given.
    pub fn of(tree: &Tree, at: T, kind: Option<Composite>) -> Option<Self> {
        let region = tree
            .regions_at(at)
            .iter()
            .map(|&i| &tree.g.regions[i])
            .find(|r| kind.is_none_or(|k| r.kind == k))?;
        let inputs: Option<Vec<T>> = region.inputs.iter().map(|i| tree.of(*i)).collect();
        let outputs: Option<Vec<T>> = region.outputs.iter().map(|o| tree.of(*o)).collect();
        let (inputs, outputs) = (inputs?, outputs?);
        let inside = tree.inside(at, &inputs);
        // A cover computes only what lies below its node.
        if !outputs.iter().all(|o| inside.contains(o)) {
            return None;
        }
        let (mut kept, mut parts, mut sums): (_, Vec<(usize, [T; 2])>, _) =
            (Vec::new(), Vec::new(), Vec::new());
        for n in inside {
            let node = tree.node(n);
            if node.term == Term::Stage(Step::AllReduce) {
                sums.push(n);
            }
            // Gathers and row-ownership crossings stay with the engine.
            if matches!(
                node.term,
                Term::Stage(Step::AllGather | Step::ReduceScatter | Step::GatherRows)
            ) {
                return None;
            }
            for a in &node.args {
                if !tree.leaf(*a) || inputs.contains(a) {
                    continue;
                }
                // A rotated input brings its scales.
                let (place, part) = scale(tree, &inputs, *a)?;
                if let Some((_, scales)) = parts.iter_mut().find(|(p, _)| *p == place) {
                    scales[part] = *a;
                } else {
                    parts.push((place, [*a; 2]));
                }
            }
            if let Term::Op(Op::Append(index)) = node.term {
                let (_, _, context) = tree.kept_layout(index)?;
                let place = |a: &T| inputs.iter().position(|i| i == a);
                kept.push(Appended {
                    index,
                    slots: node.shape[0],
                    context,
                    width: node.shape[2..].iter().product(),
                    by: [place(&node.args[1]), place(&node.args[2])],
                });
            }
        }
        kept.sort_by_key(|k| k.index);
        Some(Self {
            inputs,
            outputs,
            len: tree.elements(at),
            kept,
            parts,
            sums,
        })
    }
}

/// The input `t` scales, and which scale it is.
fn scale(tree: &Tree, inputs: &[T], t: T) -> Option<(usize, usize)> {
    let Term::Leaf(Home::Part(weight, part @ 1..)) = tree.node(t).term else {
        return None;
    };
    let codes = Term::Leaf(Home::Part(weight, 0));
    let place = inputs.iter().position(|i| tree.node(*i).term == codes)?;
    Some((place, part as usize - 1))
}

/// The composite, ports and values a rule reads.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    /// The rule that reads the composite.
    pub rule: &'static str,
    pub name: &'static str,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    pub values: &'static [&'static str],
    /// Integer values, read from an op's count.
    pub counts: &'static [&'static str],
    /// Each `body_hash` the rule is verified against.
    pub bodies: &'static [u64],
}

impl Want {
    /// Why `body` is outside `bodies`, if it is.
    fn unverified(&self, body: u64) -> Option<String> {
        let (rule, name) = (self.rule, self.name);
        let why = format!("rule `{rule}` is not verified for body {body:#018x} of `{name}`");
        (!self.bodies.contains(&body)).then_some(why)
    }

    /// Value `name` of `r`, read as `kind` through `get`.
    fn read<X>(
        &self,
        (g, r): (&Graph, &Marked),
        name: &str,
        (kind, get): (&str, fn(Number) -> Option<X>),
    ) -> Result<X, String> {
        let found = value(g, r, name)?;
        let (rule, composite) = (self.rule, self.name);
        get(found).ok_or_else(|| {
            format!(
                "rule `{rule}` wants value `{name}` of `{composite}` as a {kind}, found {found:?}"
            )
        })
    }
}

gather! {
    /// Every want linked into this binary.
    #[gather]
    pub static WANTS: scattered_collect::ScatteredSlice<Want>;
}

/// Declares a `Want` constant and registers it.
#[macro_export]
macro_rules! want {
    (
        $(#[$meta:meta])*
        $vis:vis const $id:ident = $rule:literal reads $name:literal {
            inputs: [$($input:literal),* $(,)?],
            outputs: [$($output:literal),* $(,)?],
            values: [$($value:literal),* $(,)?],
            $(counts: [$($count:literal),* $(,)?],)?
            bodies: [$($body:literal),* $(,)?] $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis const $id: $crate::sites::Want = $crate::sites::Want {
            rule: $rule,
            name: $name,
            inputs: &[$($input),*],
            outputs: &[$($output),*],
            values: &[$($value),*],
            counts: &[$($($count),*)?],
            bodies: &[$($body),*],
        };
        const _: () = {
            $crate::rule::scatter! {
                #[scatter($crate::sites::WANTS)]
                static WANT: $crate::sites::Want = $id;
            }
        };
    };
}

const FLOAT: (&str, fn(Number) -> Option<f32>) = ("float", Number::float);
const COUNT: (&str, fn(Number) -> Option<u64>) = ("count", Number::count);

/// A named composite met at its last output.
#[derive(Clone, Debug)]
pub struct Named<const I: usize, const O: usize, const V: usize, const C: usize> {
    /// One node per wanted input, in the want's order.
    pub inputs: [T; I],
    /// One node per wanted output, in the want's order.
    pub outputs: [T; O],
    /// One value per wanted value, in the want's order.
    pub values: [f32; V],
    /// One count per wanted count, in the want's order.
    pub counts: [u64; C],
    /// The precision all its nodes share, if one.
    pub compute: Option<Compute>,
}

fn place(want: &Want, kind: &str, declared: &[String], name: &str) -> usize {
    let lost = || panic!("composite `{}` does not declare {kind} `{name}`", want.name);
    declared.iter().position(|d| d == name).unwrap_or_else(lost)
}

fn must<X>(read: Result<X, String>) -> X {
    read.unwrap_or_else(|why| panic!("{why}"))
}

fn sized<X, const N: usize>(want: &Want, kind: &str, found: Vec<X>) -> [X; N] {
    let name = want.name;
    let lost = |_| panic!("the rule reads {N} {kind} of `{name}`");
    found.try_into().unwrap_or_else(lost)
}

impl<const I: usize, const O: usize, const V: usize, const C: usize> Named<I, O, V, C> {
    /// The composite `want` names, met at `at`.
    pub fn find(tree: &Tree, at: T, want: &Want) -> Option<Self> {
        let regions = tree.regions_at(at).iter().map(|&i| &tree.g.regions[i]);
        let (region, named) = regions
            .filter_map(|r| Some((r, r.named.as_ref()?)))
            .find(|(_, n)| n.name == want.name)?;
        // Inside nodes lower an unlisted or changed body.
        if !want.bodies.contains(&named.body) || body_hash(tree.g, region) != named.body {
            return None;
        }
        let node = |ids: &[NodeId], kind: &str, declared: &[String], name: &str| {
            tree.of(ids[place(want, kind, declared, name)])
        };
        let inputs = want.inputs.iter();
        let inputs = inputs.map(|n| node(&region.inputs, "input", &named.inputs, n));
        let outputs = want.outputs.iter();
        let outputs = outputs.map(|n| node(&region.outputs, "output", &named.outputs, n));
        let (inputs, outputs): (Option<Vec<T>>, Option<Vec<T>>) =
            (inputs.collect(), outputs.collect());
        let at = (tree.g, region);
        let values = want.values.iter().map(|n| must(want.read(at, n, FLOAT)));
        let counts = want.counts.iter().map(|n| must(want.read(at, n, COUNT)));
        let (values, counts): (Vec<f32>, Vec<u64>) = (values.collect(), counts.collect());
        Some(Self {
            inputs: sized(want, "inputs", inputs?),
            outputs: sized(want, "outputs", outputs?),
            values: sized(want, "values", values),
            counts: sized(want, "counts", counts),
            compute: tree.compute_in(region),
        })
    }
}

/// Why no region of `graphs` meets `want`, if none does.
pub fn unmet(want: &Want, graphs: &[&Graph]) -> Option<String> {
    let regions = graphs
        .iter()
        .flat_map(|g| g.regions.iter().map(move |r| (*g, r)));
    let mut named = regions
        .filter_map(|at| Some((at, at.1.named.as_ref()?)))
        .filter(|(_, n)| n.name == want.name)
        .peekable();
    if named.peek().is_none() {
        return Some(format!(
            "the models do not declare composite `{}`",
            want.name
        ));
    }
    for (at, n) in named {
        if let Some(why) = want.unverified(n.body) {
            return Some(why);
        }
        let values: Vec<String> = n.values.iter().map(|v| v.name.clone()).collect();
        let sides = [
            ("input", want.inputs, &n.inputs),
            ("output", want.outputs, &n.outputs),
            ("value", want.values, &values),
            ("value", want.counts, &values),
        ];
        for (kind, wanted, declared) in sides {
            if let Some(lost) = wanted.iter().find(|w| !declared.iter().any(|d| d == *w)) {
                let name = want.name;
                return Some(format!(
                    "composite `{name}` does not declare {kind} `{lost}`"
                ));
            }
        }
        let floats = want.values.iter().map(|v| want.read(at, v, FLOAT).err());
        let counts = want.counts.iter().map(|v| want.read(at, v, COUNT).err());
        if let Some(why) = floats.chain(counts).flatten().next() {
            return Some(why);
        }
    }
    None
}
