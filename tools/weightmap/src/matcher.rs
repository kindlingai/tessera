//! Pairs graph weights with checkpoint tensors from a shared vocabulary.

use crate::conventions::{Split, splits};
use crate::patterns::read;
use crate::{Failure, corpus};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Segment spellings and the tokens they stand for. An empty list drops the segment.
const VOCAB: &[(&str, &[&str])] = &[
    ("model", &[]),
    ("language_model", &[]),
    ("layers", &[]),
    ("backbone", &[]),
    ("transformer", &[]),
    ("weight", &[]),
    ("self", &[]),
    ("proj", &[]),
    ("self_attn", &["attn"]),
    ("attention", &["attn"]),
    ("self_attention", &["attn"]),
    ("dsa", &["attn"]),
    ("kda", &["attn"]),
    ("mixer", &["attn", "mlp", "mamba"]),
    ("linear_attn", &["linear"]),
    ("ffn", &["mlp"]),
    ("feed_forward", &["mlp"]),
    ("moe", &["mlp"]),
    ("dense", &["mlp"]),
    ("block_sparse_moe", &["mlp"]),
    ("q_proj", &["q"]),
    ("wq", &["q"]),
    ("query", &["q"]),
    ("k_proj", &["k"]),
    ("wk", &["k"]),
    ("key", &["k"]),
    ("v_proj", &["v"]),
    ("wv", &["v"]),
    ("value", &["v"]),
    ("o_proj", &["o"]),
    ("wo", &["o"]),
    ("out_proj", &["o", "out"]),
    ("gate_proj", &["gate"]),
    ("w1", &["gate"]),
    ("gate", &["gate", "router"]),
    ("up_proj", &["up"]),
    ("w3", &["up"]),
    ("down_proj", &["down"]),
    ("w2", &["down"]),
    ("shared_experts", &["shared"]),
    ("shared_expert", &["shared"]),
    ("embed_tokens", &["embed"]),
    ("tok_embeddings", &["embed"]),
    ("wte", &["embed"]),
    ("embeddings", &["embed"]),
    ("embedding", &["embed"]),
    ("lm_head", &["head"]),
    ("input_layernorm", &["ln1"]),
    ("attn_norm", &["ln1"]),
    ("ln", &["ln1"]),
    ("post_attention_layernorm", &["ln2"]),
    ("mlp_norm", &["ln2"]),
    ("post", &["ln2"]),
    ("norm_f", &["norm"]),
    ("final_layernorm", &["norm"]),
    ("layernorm", &["norm"]),
    ("conv1d", &["conv"]),
    ("A_log", &["a_log"]),
    ("a_log", &["a_log"]),
    ("D", &["d"]),
    ("in_proj_a", &["a"]),
    ("in_proj_b", &["b"]),
    ("in_proj_z", &["z"]),
    ("wq_b", &["q"]),
    ("weights_proj", &["weights"]),
    ("indexers", &["indexer"]),
    ("e_score_correction_bias", &["bias"]),
    ("ple", &["per"]),
    ("ff", &["feedforward"]),
    ("fn_w", &["fn"]),
    ("o_norm", &["o_norm"]),
];

/// Endings of quantization companions; the loader pairs them.
const COMPANIONS: &[&str] = &[
    "weight_scale_inv", "weight_scale", "input_scale", "weight_scale_2", "scales", "biases",
    "qweight", "qzeros", "g_idx", "weight_shape", "weight_zero_point",
    "weight_global_scale", "input_global_scale", "k_scale", "v_scale",
];

/// The token sets of one name segment: one set per word, each set the word's spellings.
fn sets(seg: &str) -> Vec<BTreeSet<String>> {
    if let Some((_, t)) = VOCAB.iter().find(|(s, _)| *s == seg) {
        return match t.is_empty() {
            true => Vec::new(),
            false => vec![t.iter().map(|t| t.to_string()).collect()],
        };
    }
    if seg.contains('_') {
        let mut out = Vec::new();
        for part in seg.split('_') {
            out.extend(sets(part));
        }
        return out;
    }
    vec![BTreeSet::from([seg.to_string()])]
}

/// A graph segment's tokens: the first spelling of each word.
fn tokens(seg: &str) -> Vec<String> {
    let mut out = Vec::new();
    for set in sets(seg) {
        let first = VOCAB.iter().find_map(|(_, t)| t.iter().find(|t| set.contains(**t)).filter(|_| set.len() > 1));
        match first {
            Some(t) => out.push(t.to_string()),
            None => out.extend(set),
        }
    }
    out
}

/// Graph fields whose names differ from the shared words, as `group.field`.
const GRAPH_RENAMES: &[(&str, &str)] = &[("attn.norm", "ln1")];

/// Segments of other towers, outside the text graph.
const TOWERS: &[&str] = &[
    "visual", "vision_tower", "vision_model", "audio_tower", "embed_vision", "embed_audio",
    "vision_embedder", "multi_modal_projector", "mtp",
];

/// A name as layer index, expert index, and token sets per segment.
struct Words {
    layer: Option<usize>,
    expert: Option<usize>,
    segs: Vec<BTreeSet<String>>,
}

fn words(name: &str) -> Words {
    let (mut layer, mut expert) = (None, None);
    let mut segs = Vec::new();
    for seg in name.split('.') {
        if let Ok(n) = seg.parse::<usize>() {
            match layer {
                None => layer = Some(n),
                Some(_) => expert = Some(n),
            }
            continue;
        }
        segs.extend(sets(seg));
    }
    Words { layer, expert, segs }
}

/// Graph tokens found in the tensor, and tensor segments the graph does not name.
fn score(graph: &BTreeSet<String>, t: &Words) -> (usize, usize) {
    let all: BTreeSet<&String> = t.segs.iter().flatten().collect();
    let hit = graph.iter().filter(|g| all.contains(g)).count();
    let extra = t.segs.iter().filter(|s| s.is_disjoint(graph)).count();
    (hit, extra)
}

/// Whether the tensor names every token of the weight's role.
fn has_role(w: &Weight, t: &Words) -> bool {
    w.role.iter().all(|r| t.segs.iter().any(|s| s.contains(r)))
}

fn wide(shape: &[usize]) -> Vec<usize> {
    shape.iter().copied().filter(|n| *n > 1).collect()
}

fn fits(want: Option<&Vec<usize>>, have: &[usize]) -> bool {
    let Some(w) = want else {
        return true;
    };
    if wide(w) == wide(have) {
        return true;
    }
    w.len() == 2 && have.len() > 2 && w[0] == have[0] && w[1] == have[1..].iter().product::<usize>()
}

/// A graph weight: path, shape, and where it sits.
struct Weight {
    path: String,
    shape: Option<Vec<usize>>,
    group: String,
    index: Option<usize>,
    field: String,
    tokens: BTreeSet<String>,
    /// Tokens of the last segment; a tensor must have them all.
    role: BTreeSet<String>,
}

fn weight(path: &str, shape: Option<Vec<usize>>) -> Weight {
    let segs: Vec<&str> = path.split('.').collect();
    let at = segs.iter().position(|s| s.parse::<usize>().is_ok());
    let (group, index, field) = match at {
        Some(i) => (segs[..i].join("."), segs[i].parse().ok(), segs[i + 1..].join(".")),
        None => (String::new(), None, path.to_string()),
    };
    let mut tokens = BTreeSet::new();
    for seg in &segs {
        if seg.parse::<usize>().is_err() {
            tokens.extend(self::tokens(seg));
        }
    }
    let renamed = GRAPH_RENAMES.iter().find(|(from, _)| *from == format!("{group}.{field}"));
    if let Some((_, to)) = renamed {
        tokens.retain(|t| !field.split('.').any(|f| self::tokens(f).contains(t)));
        tokens.insert(to.to_string());
    }
    let last = match renamed {
        Some((_, to)) => to,
        None => segs.iter().rev().find(|s| s.parse::<usize>().is_err()).copied().unwrap_or(""),
    };
    let role = self::tokens(last).into_iter().collect();
    Weight { path: path.into(), shape, group, index, field, tokens, role }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    name: String,
    rows: Option<(usize, usize)>,
    parts: Vec<String>,
}

/// A checkpoint tensor's name and shape.
struct Named {
    name: String,
    shape: Vec<usize>,
}

struct Release {
    tensors: Vec<Named>,
    words: Vec<Words>,
}

impl Release {
    /// The best tensor among `pick`, or why none.
    fn best(&self, w: &Weight, pick: impl Fn(usize) -> bool, shape: Option<&Vec<usize>>) -> Result<usize, String> {
        let mut best: Vec<usize> = Vec::new();
        let mut top = (0, usize::MAX);
        for (i, t) in self.tensors.iter().enumerate() {
            if !pick(i) || !fits(shape, &t.shape) {
                continue;
            }
            if !has_role(w, &self.words[i]) {
                continue;
            }
            let (hit, extra) = score(&w.tokens, &self.words[i]);
            let key = (hit, usize::MAX - extra);
            let cur = (top.0, usize::MAX - top.1);
            if key > cur {
                top = (hit, extra);
                best = vec![i];
            } else if key == cur {
                best.push(i);
            }
        }
        match best.as_slice() {
            [one] => Ok(*one),
            [] => Err("none".into()),
            many => {
                let names: Vec<&str> = many.iter().take(3).map(|i| self.tensors[*i].name.as_str()).collect();
                Err(format!("ambiguous: {}", names.join(", ")))
            }
        }
    }
}

/// Maps each graph group's indices onto checkpoint layers: the layer set most weights agree on.
fn align(weights: &[Weight], r: &Release) -> BTreeMap<String, BTreeMap<usize, usize>> {
    let mut votes: BTreeMap<String, BTreeMap<Vec<usize>, usize>> = BTreeMap::new();
    let mut indices: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for w in weights {
        let Some(i) = w.index else {
            continue;
        };
        indices.entry(w.group.clone()).or_default().insert(i);
        if i != 0 {
            continue;
        }
        let mut found = BTreeSet::new();
        for (t, words) in r.tensors.iter().zip(&r.words) {
            let Some(l) = words.layer else {
                continue;
            };
            let shape = match words.expert {
                Some(_) => w.shape.as_ref().map(|s| s[1..].to_vec()),
                None => w.shape.clone(),
            };
            if has_role(w, words) && (words.expert.is_some() || fits(shape.as_ref(), &t.shape)) {
                found.insert(l);
            }
        }
        if !found.is_empty() {
            *votes.entry(w.group.clone()).or_default().entry(found.into_iter().collect()).or_default() += 1;
        }
    }
    let debug = std::env::var_os("WEIGHTMAP_DEBUG").is_some();
    let mut out = BTreeMap::new();
    for (group, idx) in indices {
        let mut best: Option<(&Vec<usize>, usize)> = None;
        if let Some(v) = votes.get(&group) {
            for (set, n) in v {
                if set.len() >= idx.len() && best.is_none_or(|(_, b)| *n > b) {
                    best = Some((set, *n));
                }
            }
        }
        if debug {
            eprintln!("{group}: {} indices, votes {:?}", idx.len(), votes.get(&group).map(|v| v.values().collect::<Vec<_>>()));
        }
        let map: BTreeMap<usize, usize> = match best {
            Some((set, _)) => idx.iter().copied().zip(set.iter().copied()).collect(),
            None => idx.iter().map(|i| (*i, *i)).collect(),
        };
        out.insert(group, map);
    }
    out
}

/// The splits field `w.field` belongs to, with its place.
fn split_of<'a>(w: &Weight, all: &'a [Split]) -> Vec<(&'a Split, usize, bool)> {
    let (field, bias) = match w.field.strip_suffix("_bias") {
        Some(f) => (f, true),
        None => (w.field.as_str(), false),
    };
    let last = field.rsplit('.').next().unwrap_or(field);
    let mut out = Vec::new();
    for s in all {
        for (at, alts) in s.fields.iter().enumerate() {
            if alts.split('|').any(|a| a == last) {
                out.push((s, at, bias));
            }
        }
    }
    out
}

fn claim(name: &str) -> Claim {
    Claim { name: name.into(), rows: None, parts: Vec::new() }
}

/// The match for every weight.
fn run(weights: &[Weight], r: &Release) -> Vec<Result<Claim, String>> {
    let layer_of = align(weights, r);
    let all = splits();
    let by_path: BTreeMap<&str, &Weight> = weights.iter().map(|w| (w.path.as_str(), w)).collect();
    let mut out = Vec::new();
    for w in weights {
        let layer = w.index.map(|i| layer_of[&w.group][&i]);
        let at = |i: usize| r.words[i].layer == layer && r.words[i].expert.is_none();
        let direct = r.best(w, at, w.shape.as_ref());
        if let Ok(i) = direct {
            out.push(Ok(claim(&r.tensors[i].name)));
            continue;
        }
        if let Some(c) = experts(w, r, layer) {
            out.push(Ok(c));
            continue;
        }
        let count = layer_of.get(&w.group).map_or(0, BTreeMap::len);
        if count > 1 && let Some(c) = layer_rows(w, r, count) {
            out.push(Ok(c));
            continue;
        }
        match split(w, r, layer, &all, &by_path) {
            Some(c) => out.push(Ok(c)),
            None => out.push(Err(direct.err().unwrap_or_default())),
        }
    }
    out
}

/// One tensor per expert, stacked.
fn experts(w: &Weight, r: &Release, layer: Option<usize>) -> Option<Claim> {
    let (count, one) = w.shape.as_ref()?.split_first()?;
    let one = one.to_vec();
    let first = r.best(w, |i| r.words[i].layer == layer && r.words[i].expert == Some(0), Some(&one)).ok()?;
    let stem = &r.tensors[first].name;
    let mut parts = Vec::new();
    for e in 0..*count {
        let mut segs: Vec<String> = stem.split('.').map(str::to_string).collect();
        let numbers: Vec<usize> = (0..segs.len()).filter(|i| segs[*i].parse::<usize>().is_ok()).collect();
        let at = *numbers.get(usize::from(layer.is_some()))?;
        segs[at] = e.to_string();
        let name = segs.join(".");
        let idx = r.tensors.iter().position(|t| t.name == name)?;
        if wide(&r.tensors[idx].shape) != wide(&one) {
            return None;
        }
        parts.push(name);
    }
    Some(Claim { name: parts[0].clone(), rows: None, parts })
}

/// Rows of an unindexed tensor, one block per graph index.
fn layer_rows(w: &Weight, r: &Release, count: usize) -> Option<Claim> {
    let index = w.index?;
    let (first, rest) = w.shape.as_ref()?.split_first()?;
    let segs = crate::conventions::layer_rows(&w.field)?;
    let pick = |i: usize| {
        let t = &r.tensors[i];
        t.name.split('.').any(|s| segs.contains(&s)) && r.words[i].layer.is_none() && t.shape.first() == Some(&(count * first)) && wide(&t.shape[1..]) == wide(rest)
    };
    let found: Vec<usize> = (0..r.tensors.len()).filter(|i| pick(*i)).collect();
    let [i] = found.as_slice() else {
        return None;
    };
    let i = *i;
    Some(Claim { name: r.tensors[i].name.clone(), rows: Some((index * first, *first)), parts: Vec::new() })
}

/// Rows of a fused tensor, in the registry's order.
fn split(w: &Weight, r: &Release, layer: Option<usize>, all: &[Split], by_path: &BTreeMap<&str, &Weight>) -> Option<Claim> {
    for (s, at, bias) in split_of(w, all) {
        if let Some(c) = split_one(w, r, layer, s, at, bias, by_path) {
            return Some(c);
        }
    }
    None
}

fn split_one(w: &Weight, r: &Release, layer: Option<usize>, s: &Split, at: usize, bias: bool, by_path: &BTreeMap<&str, &Weight>) -> Option<Claim> {
    let ending = if bias { "bias" } else { "weight" };
    let prefix = w.path.rsplit_once('.').map_or("", |(p, _)| p);
    let mut offset = 0;
    for alts in &s.fields[..at] {
        let sib = alts.split('|').find_map(|a| {
            let field = if bias { format!("{a}_bias") } else { a.to_string() };
            by_path.get(format!("{prefix}.{field}").as_str())
        })?;
        offset += sib.shape.as_ref()?.first()?;
    }
    let rows = *w.shape.as_ref()?.first()?;
    for (t, words) in r.tensors.iter().zip(&r.words) {
        if words.layer != layer || !t.name.ends_with(ending) {
            continue;
        }
        let segs: Vec<&str> = t.name.split('.').collect();
        let named = segs.iter().any(|seg| s.tensor.contains(seg));
        if named && t.shape.first().is_some_and(|n| offset + rows <= *n) {
            return Some(Claim { name: t.name.clone(), rows: Some((offset, rows)), parts: Vec::new() });
        }
    }
    None
}

/// Compares the matcher with today's claims over every repo with a `truth.json`.
pub fn compare(out: &Path) -> Result<(), Failure> {
    let mut report = Vec::new();
    let mut files = Vec::new();
    for e in std::fs::read_dir(corpus())? {
        let dir = e?.path();
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        if std::env::var("WEIGHTMAP_REPO").is_ok_and(|want| want != name) {
            continue;
        }
        let Ok(inner) = std::fs::read_dir(&dir) else {
            continue;
        };
        for f in inner {
            let f = f?.file_name().to_string_lossy().to_string();
            if f.starts_with("truth") && f.ends_with(".json") {
                files.push((dir.clone(), f));
            }
        }
    }
    for (dir, file) in files {
        let truth = std::fs::read(dir.join(&file))?;
        let graphs: Value = serde_json::from_slice(&truth)?;
        let Some(graph) = graphs.as_array().and_then(|g| g.first()) else {
            continue;
        };
        let pairs = graph["pairs"].as_array().ok_or("no pairs")?;
        if pairs.is_empty() {
            continue;
        }
        let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let mut tensors = Vec::new();
        for t in read(&dir)? {
            let tower = t.name.split('.').any(|s| TOWERS.contains(&s));
            if tower || COMPANIONS.iter().any(|c| t.name.ends_with(&format!(".{c}"))) {
                continue;
            }
            let mut shape: Vec<usize> = t.shape.iter().map(|n| *n as usize).collect();
            if t.dtype == "U8" && let Some(last) = shape.last_mut() {
                *last *= 2;
            }
            let name = match t.name.strip_suffix(".weight_packed") {
                Some(stem) => format!("{stem}.weight"),
                None => t.name,
            };
            tensors.push(Named { name, shape });
        }
        let names: Vec<String> = tensors.iter().map(|t| t.name.clone()).collect();
        let words = tensors.iter().map(|t| words(&t.name)).collect();
        let release = Release { tensors, words };
        let mut weights = Vec::new();
        let mut want = Vec::new();
        for p in pairs {
            let path = p[0].as_str().ok_or("no path")?;
            if path.starts_with("rope_tables") {
                continue;
            }
            let shape: Option<Vec<usize>> = serde_json::from_value(p[1].clone())?;
            weights.push(weight(path, shape));
            let rows: Option<(usize, usize)> = serde_json::from_value(p[3].clone())?;
            let parts: Vec<String> = serde_json::from_value(p[4].clone())?;
            want.push(p[2].as_str().map(|name| Claim { name: name.into(), rows, parts }));
        }
        let got = run(&weights, &release);
        let (mut wrong, mut only_rules, mut only_match, mut neither) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut claimed: BTreeMap<String, usize> = BTreeMap::new();
        for ((w, want), got) in weights.iter().zip(&want).zip(&got) {
            if let Ok(c) = got {
                let names = if c.parts.is_empty() { vec![c.name.clone()] } else { c.parts.clone() };
                for n in names {
                    *claimed.entry(n).or_default() += usize::from(c.rows.is_none());
                }
            }
            match (got, want) {
                (Ok(c), Some(want)) if c == want => {}
                (Ok(c), Some(want)) => wrong.push(json!([w.path, "wrong", c.name, c.rows, want.name, want.rows])),
                (Err(why), Some(want)) => only_rules.push(json!([w.path, why, want.name, want.rows])),
                (Ok(c), None) => only_match.push(json!([w.path, w.shape, c.name, c.rows, c.parts.len()])),
                (Err(why), None) => neither.push(json!([w.path, w.shape, why])),
            }
        }
        let shared: Vec<&String> = claimed.iter().filter(|(_, n)| **n > 1).map(|(k, _)| k).collect();
        let unclaimed: Vec<&String> = release.tensors.iter().map(|t| &t.name).filter(|n| !claimed.contains_key(*n)).collect();
        report.push(json!({
            "repo": dir.file_name().and_then(|n| n.to_str()), "file": file,
            "only_rules": only_rules, "only_match": only_match, "neither": neither,
            "shared": shared, "unclaimed": unclaimed,
            "weights": weights.len(), "wrong": wrong,
            "detected": crate::conventions::detected(&config, &names),
        }));
    }
    std::fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
