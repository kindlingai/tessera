//! Explains, applies and measures recipes on a running generator.

use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;
use tessera_engine::turns::Asker;
use tessera_engine::{Asks, Engine, Graph, Launch, Op, PathSeg, Plan, Probe, Profile, Ranks};
use tessera_engine::{LAYOUTS, Recipe, Report, SITES, form, labels, layers};
use tessera_tasks::api::{Generator, Params, Step, Tune};

/// The body of an explain or apply request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ask {
    recipe: Recipe,
    /// Decode rows to lower. One by default.
    #[serde(default)]
    rows: Option<usize>,
    /// Prefill rows to lower. One step's chunk by default.
    #[serde(default)]
    prefill_rows: Option<usize>,
}

/// The last reload's recipe, time and error.
#[derive(Default)]
struct Reload {
    applying: bool,
    loads: u32,
    seconds: f64,
    error: Option<String>,
}

/// Shared by the HTTP routes and the generator loop.
pub(crate) struct Tuner {
    model: String,
    /// Prefill rows per step, for the prefill report.
    chunk: usize,
    /// Locked while it lowers: its device caches costs in place.
    probe: Mutex<Probe>,
    /// Each layer's blocks and weights, from the built graph.
    layers: Value,
    recipe: Mutex<Recipe>,
    pending: Mutex<Option<Recipe>>,
    reload: Mutex<Reload>,
    asker: Asker,
    /// Held while a measure runs, so the engine profiles.
    asks: Asks,
    /// Profiles the engine finishes, with their launch counts.
    profiles: (Mutex<Receiver<Ranks>>, Sender<Ranks>),
    /// Other ranks follow this one, so reloads are refused.
    ranked: bool,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The text of a caught panic.
fn panicked(e: Box<dyn std::any::Any + Send>) -> String {
    match (e.downcast_ref::<&str>(), e.downcast_ref::<String>()) {
        (Some(s), _) => s.to_string(),
        (_, Some(s)) => s.clone(),
        _ => "lowering panicked".into(),
    }
}

impl Tuner {
    pub(crate) fn new(
        model: &str,
        engine: &Engine,
        graph: &Graph,
        chunk: usize,
        recipe: &Recipe,
        (asker, asks): (Asker, Option<Asks>),
    ) -> Self {
        let (sender, profiles) = channel();
        Self {
            model: model.into(),
            chunk,
            probe: Mutex::new(engine.probe()),
            layers: layer_shapes(graph),
            recipe: Mutex::new(recipe.clone()),
            pending: Mutex::new(None),
            reload: Mutex::new(Reload::default()),
            asker,
            asks: asks.unwrap_or_default(),
            profiles: (Mutex::new(profiles), sender),
            ranked: false,
        }
    }

    /// The same tuner, refusing reloads when other ranks follow.
    pub(crate) fn ranked(mut self, ranked: bool) -> Self {
        self.ranked = ranked;
        self
    }

    /// Has `engine` hand its profiles here.
    pub(crate) fn attach(&self, engine: &mut Engine) {
        let sender = self.profiles.1.clone();
        let sink = move |ranks| {
            let _ = sender.send(ranks);
        };
        engine.profile_into(self.asks.clone(), Box::new(sink));
    }

    /// The recipe an apply waits with, if any.
    pub(crate) fn take(&self) -> Option<Recipe> {
        lock(&self.pending).take()
    }

    /// Records a reload. `engine` runs `recipe` now.
    pub(crate) fn loaded(
        &self,
        engine: &Engine,
        recipe: &Recipe,
        seconds: f64,
        error: Option<String>,
    ) {
        *lock(&self.probe) = engine.probe();
        *lock(&self.recipe) = recipe.clone();
        let mut reload = lock(&self.reload);
        reload.applying = false;
        reload.loads += 1;
        reload.seconds = seconds;
        reload.error = error;
    }

    /// The asked recipe, with the running rules and config.
    fn read(&self, ask: &[u8]) -> Result<(Recipe, [usize; 2]), String> {
        let ask: Ask = serde_json::from_slice(ask).map_err(|e| e.to_string())?;
        let mut recipe = ask.recipe;
        recipe.settle();
        let now = lock(&self.recipe);
        recipe.rules = now.rules.clone();
        recipe.config = now.config.clone();
        let prefill = ask.prefill_rows.unwrap_or(self.chunk);
        Ok((recipe, [ask.rows.unwrap_or(1), prefill]))
    }

    /// Decode and prefill reports for `recipe`.
    fn lowered(&self, recipe: &Recipe, [rows, prefill]: [usize; 2]) -> Result<Value, String> {
        let probe = lock(&self.probe);
        let mut out = json!({});
        for (key, launch) in [
            ("decode", Launch::Decode(rows)),
            ("prefill", Launch::Prefill(prefill)),
        ] {
            let tried = catch_unwind(AssertUnwindSafe(|| probe.explain(recipe, launch)));
            let lowered = tried.map_err(panicked)?.map_err(|e| e.to_string())?;
            out[key] = summary(&lowered.report, &lowered.plan);
            out[key]["spots"] = spots(probe.graph_of(&lowered), &lowered.plan, &lowered.report);
        }
        Ok(out)
    }
}

/// One report and plan as JSON.
fn summary(report: &Report, plan: &Plan) -> Value {
    let mut kernels: BTreeMap<(&str, String), usize> = BTreeMap::new();
    for step in &plan.steps {
        *kernels
            .entry((step.rule, step.kernel.name().to_string()))
            .or_default() += 1;
    }
    let mut counted = Vec::new();
    for ((rule, kernel), count) in kernels {
        counted.push(json!({"rule": rule, "kernel": kernel, "count": count}));
    }
    let mut findings = Vec::new();
    for f in &report.findings {
        let mut rejections = Vec::new();
        for r in &f.rejections {
            rejections.push(json!({"rule": r.rule, "reason": r.reason}));
        }
        findings.push(json!({
            "site": f.site, "rule": f.rule, "kernel": f.kernel, "count": f.count,
            "ms": f.ms, "region": f.region, "rejections": rejections,
        }));
    }
    json!({
        "label": report.label,
        "ops": report.total_ops,
        "ms": report.total_ms,
        "unused_favor": report.unused_favor,
        "weight_widens": report.weight_widens,
        "fallbacks": report.has_fallbacks(),
        "findings": findings,
        "kernels": counted,
        "bytes": bytes(plan),
    })
}

/// Kernels, proposing rules and written forms, by label.
fn spots(g: &Graph, plan: &Plan, report: &Report) -> Value {
    #[derive(Default)]
    struct Spot<'a> {
        kernels: BTreeMap<&'a str, usize>,
        rules: BTreeSet<&'a str>,
        forms: BTreeMap<&'a str, usize>,
        keys: BTreeMap<String, usize>,
        variants: Vec<Value>,
        steps: Vec<Value>,
    }
    let labels = labels(g);
    let mut out: BTreeMap<&str, Spot> = BTreeMap::new();
    for (at, rules) in &report.offered {
        let known = tessera_engine::rules();
        let named = rules.iter().filter(|r| known.iter().any(|k| k.name == **r));
        let spot = out.entry(labels[at.0 as usize].as_str()).or_default();
        spot.rules.extend(named);
    }
    for v in &report.variants {
        let mut ways = Vec::new();
        for (rule, kernels, ms, ops) in &v.ways {
            ways.push(json!({"rule": rule, "kernels": kernels, "ms": ms, "ops": ops}));
        }
        let spot = out.entry(labels[v.node.0 as usize].as_str()).or_default();
        let variant = json!({"site": v.site, "chosen": v.chosen, "ways": ways});
        spot.variants.push(variant);
    }
    for step in &plan.steps {
        let Some(at) = step.covers.first() else {
            continue;
        };
        let spot = out.entry(labels[at.0 as usize].as_str()).or_default();
        *spot.kernels.entry(step.kernel.name()).or_default() += 1;
        *spot.forms.entry(step.write.form.name()).or_default() += 1;
        *spot.keys.entry(Profile::key(step)).or_default() += 1;
        let mut ops = Vec::new();
        let mut wire = None;
        for &c in &step.covers {
            let n = g.node(c);
            ops.push(op_name(&n.op));
            wire = wire.or(n.numerics.and_then(|m| m.wire));
        }
        spot.steps.push(json!({
            "key": Profile::key(step), "rule": step.rule, "lane": step.lane,
            "ops": ops, "wire": wire.map(|w| format!("{w:?}")),
        }));
    }
    let mut json = serde_json::Map::new();
    for (label, s) in out {
        let spot = json!({
            "kernels": s.kernels, "rules": s.rules, "forms": s.forms, "variants": s.variants, "keys": s.keys, "steps": s.steps,
        });
        json.insert(label.into(), spot);
    }
    Value::Object(json)
}

/// A short name for `op`, or a row's stages.
fn op_name(op: &Op) -> String {
    let head = |text: String| text.split(['(', ' ', '{']).next().unwrap_or("").to_string();
    match op {
        Op::Row(row) => row
            .0
            .iter()
            .map(|s| head(format!("{s:?}")))
            .collect::<Vec<_>>()
            .join("+"),
        op => head(format!("{op:?}")),
    }
}

/// Each layer of `g` by number: its blocks and weights.
fn layer_shapes(g: &Graph) -> Value {
    let mut by: BTreeMap<u32, Value> = BTreeMap::new();
    for (k, i) in layers(g) {
        let layer = &g.regions[i];
        let mut blocks = Vec::new();
        for r in &g.regions {
            if layer.start <= r.start && r.end <= layer.end && r != layer {
                blocks.push(format!("{:?}", r.kind).to_lowercase());
            }
        }
        let mut weights = Vec::new();
        for n in &g.nodes[layer.start.0 as usize..layer.end.0 as usize] {
            for a in &n.args {
                if let Op::Weight(w) = g.node(*a).op {
                    weights.push(PathSeg::dotted(&g.weights[w as usize].path));
                }
            }
        }
        by.entry(k)
            .or_insert_with(|| json!({"index": k, "blocks": blocks, "weights": weights}));
    }
    json!(by.into_values().collect::<Vec<_>>())
}

/// Device bytes by use: weights, kept rows and the rest.
fn bytes(plan: &Plan) -> Value {
    let mut used = vec![0u8; plan.buffers.len()];
    for w in &plan.weights {
        used[w.slot.buffer as usize] = 1;
    }
    for (_, slot) in &plan.kept {
        used[slot.buffer as usize] = 2;
    }
    let mut sums = [0usize; 3];
    for (at, size) in plan.buffers.iter().enumerate() {
        sums[used[at] as usize] += size;
    }
    json!({"scratch": sums[0], "weights": sums[1], "kept": sums[2]})
}

impl Tune for Tuner {
    fn schema(&self) -> Value {
        let probe = lock(&self.probe);
        let pins = lock(&self.recipe).pins.clone();
        let mut forms = Vec::new();
        for f in form::LOADS.iter() {
            forms.push(json!({
                "name": f.name(), "dtype": format!("{:?}", f.dtype()),
                "stores": f.stores() && f.dtype().is_float(), "packs": f.packs(),
            }));
        }
        let mut knobs = Vec::new();
        for k in tessera_engine::knobs() {
            knobs.push(
                json!({"kernel": k.kernel, "name": k.name, "least": k.least, "most": k.most}),
            );
        }
        let mut weights = Vec::new();
        for w in &probe.graph().weights {
            weights.push(json!({
                "path": PathSeg::dotted(&w.path),
                "shape": w.ty.shape.to_string(),
                "form": pins.form(&w.path).name(),
            }));
        }
        let mut rules: Vec<&str> = tessera_engine::rules().iter().map(|r| r.name).collect();
        rules.sort_unstable();
        rules.dedup();
        let layouts: Vec<&str> = LAYOUTS.iter().map(|l| l.name()).collect();
        let sites: Vec<&str> = SITES.iter().map(|(name, _)| *name).collect();
        json!({
            "model": self.model,
            "device": probe.device(),
            "forms": forms,
            "sites": sites,
            "knobs": knobs,
            "rules": rules,
            "layouts": layouts,
            "weights": weights,
            "prefill_rows": self.chunk,
            "ranked": self.ranked,
            "layers": self.layers,
        })
    }

    fn recipe(&self) -> Value {
        let recipe = lock(&self.recipe).clone();
        let reload = lock(&self.reload);
        json!({
            "recipe": recipe,
            "applying": reload.applying,
            "loads": reload.loads,
            "seconds": reload.seconds,
            "error": reload.error,
        })
    }

    fn explain(&self, ask: &[u8]) -> Result<Value, String> {
        let (recipe, rows) = self.read(ask)?;
        self.lowered(&recipe, rows)
    }

    fn measure(
        &self,
        prompt: Vec<u32>,
        tokens: usize,
        generator: &dyn Generator,
    ) -> Result<Value, String> {
        let profiles = lock(&self.profiles.0);
        while profiles.try_recv().is_ok() {}
        let ticket = self.asks.hold();
        let (done, finished) = channel();
        let sink = move |step| match step {
            Step::Done { tokens, .. } => {
                let _ = done.send(tokens);
                false
            }
            _ => true,
        };
        let (start, prompt_tokens) = (Instant::now(), prompt.len());
        let params = Params {
            max_tokens: tokens,
            ..Params::default()
        };
        generator
            .generate(prompt, params, Box::new(sink))
            .map_err(|e| e.to_string())?;
        let made = finished.recv().map_err(|e| e.to_string())?;
        let seconds = start.elapsed().as_secs_f64();
        // Profiling stops at the engine's next step: wake it.
        drop(ticket);
        self.asker.asked();
        let ranks = profiles.recv().map_err(|e| e.to_string())?;
        // The slowest rank sets each key's time.
        let mut spent = serde_json::Map::new();
        let mut each = Vec::new();
        for profile in ranks.profiles.iter().flatten() {
            let mut mine = serde_json::Map::new();
            for (key, s) in &profile.spent {
                let attrs = s.attrs.map(|a| {
                    json!({
                        "regs": a.regs, "local": a.local_bytes, "shared": a.shared_bytes,
                        "ctas": a.ctas_per_sm,
                    })
                });
                let row = json!({"seconds": s.seconds, "count": s.count, "attrs": attrs});
                mine.insert(key.clone(), row.clone());
                let slower = spent
                    .get(key)
                    .is_none_or(|was| was["seconds"].as_f64() < Some(s.seconds));
                if slower {
                    spent.insert(key.clone(), row);
                }
            }
            each.push(Value::Object(mine));
        }
        Ok(json!({
            "launches": ranks.launches, "prompt_tokens": prompt_tokens, "tokens": made,
            "seconds": seconds, "spent": spent, "ranks": each,
        }))
    }

    fn apply(&self, ask: &[u8]) -> Result<Value, String> {
        if self.ranked {
            return Err("other ranks follow this one: restart every rank with the recipe".into());
        }
        let (recipe, rows) = self.read(ask)?;
        // A recipe that does not lower never reaches the engine.
        let lowered = self.lowered(&recipe, rows)?;
        {
            let mut reload = lock(&self.reload);
            if reload.applying {
                return Err("a reload is already running".into());
            }
            reload.applying = true;
        }
        *lock(&self.pending) = Some(recipe);
        self.asker.asked();
        Ok(json!({"applying": true, "lowered": lowered}))
    }
}

/// Opens under `recipe`, else under `current`. Returns the one used.
pub(crate) fn reopen(
    tuner: &Tuner,
    current: &Recipe,
    recipe: Recipe,
    open: impl Fn(&Recipe) -> Result<Engine, String>,
) -> Result<(Engine, Recipe), String> {
    let start = std::time::Instant::now();
    let tried = catch_unwind(AssertUnwindSafe(|| open(&recipe)));
    let failed = match tried.map_err(panicked) {
        Ok(Ok(engine)) => {
            tuner.loaded(&engine, &recipe, start.elapsed().as_secs_f64(), None);
            return Ok((engine, recipe));
        }
        Ok(Err(e)) | Err(e) => e,
    };
    eprintln!("tune: reload failed, keeping the last recipe: {failed}");
    let engine = open(current)?;
    tuner.loaded(
        &engine,
        current,
        start.elapsed().as_secs_f64(),
        Some(failed),
    );
    Ok((engine, current.clone()))
}
