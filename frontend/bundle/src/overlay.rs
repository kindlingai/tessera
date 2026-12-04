//! Applies weight overlays to bundles: float merge or graph rewrite.

use crate::{Bundle, Failure, Stream, Weights, names};
use tessera_engine::form::BF16_FORM;
use tessera_engine::{Graph, Pins, Tensor, Weight, WeightShare};
use tessera_overlay::merge::{SliceOp, merge_weight, slice_grid};
use tessera_overlay::{OverlaySpec, Plan, flux2_targets, load_terms, plan};

fn resolve_targets(g: &Graph, stem: &str) -> Vec<(usize, SliceOp)> {
    if let Some(idx) = names::match_weight(g, stem) {
        return vec![(idx, SliceOp::Full)];
    }
    flux2_targets(stem)
        .into_iter()
        .filter_map(|(t, op)| names::match_weight(g, &t).map(|i| (i, op)))
        .collect()
}

struct OverlayStream {
    inner: Box<dyn Stream>,
    orig_count: usize,
    plan: Plan,
}

impl Stream for OverlayStream {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let p = &self.plan;
        let adj = |at: u32| {
            (!p.float_terms.contains_key(&(at as usize)))
                .then(|| shares(at))
                .flatten()
        };
        self.inner.stream(&adj, &mut |at, mut w| {
            let idx = at as usize;
            if let Some((file, name)) = p.replaces.get(&idx) {
                let vals = p.files[*file].floats(name)?;
                let shape = &p.shapes[idx];
                if p.float_terms.contains_key(&idx) {
                    w = Weight::Floats(Tensor::f32(shape.clone(), vals));
                } else {
                    let (s, v) = shares(at).map_or_else(
                        || (shape.clone(), vals.clone()),
                        |sh| slice_grid(&vals, shape, 1, sh),
                    );
                    return take(at, Weight::Floats(Tensor::f32(s, v)));
                }
            }
            if let Some(terms) = p.float_terms.get(&idx) {
                let loaded = load_terms(&p.files, terms)?;
                return take(at, merge_weight(w, &p.shapes[idx], &loaded, shares(at))?);
            }
            take(at, w)
        })?;
        for (i, src) in p.extra.iter().enumerate() {
            let at = (self.orig_count + i) as u32;
            let (shape, vals) = src.load(&p.files)?;
            let (s, v) = shares(at).map_or_else(
                || (shape.clone(), vals.clone()),
                |sh| slice_grid(&vals, &shape, 1, sh),
            );
            take(at, Weight::Floats(Tensor::f32(s, v)))?;
        }
        Ok(())
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        self.inner.i64s(name)
    }
}

/// Applies `specs` to `bundle`: float merge or quantized graph rewrite.
pub fn apply_overlays(mut bundle: Bundle, specs: &[OverlaySpec]) -> Result<Bundle, Failure> {
    if specs.is_empty() {
        return Ok(bundle);
    }
    let orig_count = bundle.graph.weights.len();
    let pins = bundle.pins.unwrap_or_else(|| Pins::all(BF16_FORM));
    let planned = plan(&bundle.graph, pins, specs, |stem| {
        resolve_targets(&bundle.graph, stem)
    })?;
    if !planned.graph_ops.is_empty() {
        bundle.graph = tessera_engine::apply_overlays(&bundle.graph, &planned.graph_ops)?;
    }
    bundle.pins = Some(planned.pins.clone());
    bundle.weights = match bundle.weights {
        Weights::Held(mut held) => {
            for (at, (file, name)) in &planned.replaces {
                let vals = planned.files[*file].floats(name)?;
                held[*at] = Weight::Floats(Tensor::f32(planned.shapes[*at].clone(), vals));
            }
            for (at, terms) in &planned.float_terms {
                let loaded = load_terms(&planned.files, terms)?;
                let prev = std::mem::replace(
                    &mut held[*at],
                    Weight::Floats(Tensor::f32(vec![0], Vec::new())),
                );
                held[*at] = merge_weight(prev, &planned.shapes[*at], &loaded, None)?;
            }
            for src in &planned.extra {
                let (s, v) = src.load(&planned.files)?;
                held.push(Weight::Floats(Tensor::f32(s, v)));
            }
            Weights::Held(held)
        }
        Weights::Streamed(inner) => Weights::Streamed(Box::new(OverlayStream {
            inner,
            orig_count,
            plan: planned,
        })),
    };
    Ok(bundle)
}
