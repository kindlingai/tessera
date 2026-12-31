//! Linear algebra and interpretability primitives for activation probing.

use serde_json::{Value, json};

/// Which writer stream to inspect at each layer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stream {
    Combined,
    Attn,
    Ffn,
    Residual,
}

impl Stream {
    pub(crate) fn parse(raw: &str) -> Self {
        match raw {
            "attn" => Self::Attn,
            "ffn" => Self::Ffn,
            "residual" => Self::Residual,
            _ => Self::Combined,
        }
    }
}

/// Cached per-token, per-layer activations with separate attn and ffn writers.
pub(crate) struct CachedRun {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub pieces: Vec<String>,
    pub layers: usize,
    pub hidden: usize,
    /// Flattened [T, L, H] attention writer outputs.
    pub attn: Vec<f32>,
    /// Flattened [T, L, H] FFN/MoE writer outputs.
    pub ffn: Vec<f32>,
}

/// Cached fitted steering vector set.
pub(crate) struct CachedFit {
    pub id: u64,
    pub mode: String,
    pub scope: String,
    pub layers: Vec<u32>,
    pub alphas: Vec<f32>,
    pub dirs: Vec<Vec<f32>>,
}

impl CachedRun {
    /// Extracts the hidden vector for `(t, l)` under `stream`.
    pub(crate) fn vec(&self, t: usize, l: usize, stream: Stream) -> Vec<f32> {
        let h = self.hidden;
        let idx = (t * self.layers + l) * h;
        match stream {
            Stream::Attn => self.attn[idx..idx + h].to_vec(),
            Stream::Ffn => self.ffn[idx..idx + h].to_vec(),
            Stream::Combined => self.attn[idx..idx + h]
                .iter()
                .zip(&self.ffn[idx..idx + h])
                .map(|(&a, &b)| 0.5 * (a + b))
                .collect(),
            Stream::Residual => {
                let mut acc = vec![0.0f32; h];
                for j in 0..=l {
                    let o = (t * self.layers + j) * h;
                    for (i, dst) in acc.iter_mut().enumerate() {
                        *dst += self.attn[o + i] + self.ffn[o + i];
                    }
                }
                acc
            }
        }
    }
}

pub(crate) fn norm_f64(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt()
}

pub(crate) fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

pub(crate) fn l2_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

pub(crate) fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
    let (na, nb) = (norm_f64(a), norm_f64(b));
    if na > 0.0 && nb > 0.0 {
        (dot_f64(a, b) / (na * nb)).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Top-K diverging channels sorted by `|a - b|`.
pub(crate) fn top_dims(va: &[f32], vb: &[f32], top_k: usize) -> Vec<Value> {
    let mut dims: Vec<(usize, f32, f32, f32)> = va
        .iter()
        .zip(vb)
        .enumerate()
        .map(|(i, (&a, &b))| (i, a, b, a - b))
        .collect();
    dims.sort_by(|x, y| y.3.abs().total_cmp(&x.3.abs()));
    dims.iter()
        .take(top_k.min(64))
        .map(|&(d, a, b, diff)| json!({"dim": d, "a": a, "b": b, "diff": diff}))
        .collect()
}

/// Power-iteration principal component of centered `rows`.
pub(crate) fn power_pc(rows: &[Vec<f64>], h: usize, orth: &[Vec<f64>]) -> (Vec<f64>, f64) {
    let mut v: Vec<f64> = (0..h)
        .map(|i| ((i.wrapping_mul(2654435761)) % 997) as f64 / 997.0 - 0.5)
        .collect();
    for _ in 0..14 {
        for o in orth {
            let d: f64 = v.iter().zip(o).map(|(a, b)| a * b).sum();
            for (x, &ox) in v.iter_mut().zip(o) {
                *x -= d * ox;
            }
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n < 1e-12 {
            return (vec![0.0; h], 0.0);
        }
        for x in &mut v {
            *x /= n;
        }
        let mut next = vec![0.0f64; h];
        for r in rows {
            let dot: f64 = r.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (dst, &rv) in next.iter_mut().zip(r) {
                *dst += dot * rv;
            }
        }
        v = next;
    }
    for o in orth {
        let d: f64 = v.iter().zip(o).map(|(a, b)| a * b).sum();
        for (x, &ox) in v.iter_mut().zip(o) {
            *x -= d * ox;
        }
    }
    let eig = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if eig > 1e-12 {
        for x in &mut v {
            *x /= eig;
        }
    }
    (v, eig)
}

/// 2D PCA trajectory of `ra` and `rb` tokens at `layer`.
pub(crate) fn pca_2d(ra: &CachedRun, rb: &CachedRun, layer: usize, stream: Stream) -> Value {
    let (na, nb, h) = (ra.tokens.len(), rb.tokens.len(), ra.hidden);
    let mut vecs = Vec::with_capacity(na + nb);
    for t in 0..na {
        vecs.push(ra.vec(t, layer, stream));
    }
    for t in 0..nb {
        vecs.push(rb.vec(t, layer, stream));
    }
    let mut mean = vec![0.0f64; h];
    for v in &vecs {
        for (m, &x) in mean.iter_mut().zip(v) {
            *m += f64::from(x);
        }
    }
    let inv = 1.0 / (na + nb).max(1) as f64;
    for m in &mut mean {
        *m *= inv;
    }
    let rows: Vec<Vec<f64>> = vecs
        .iter()
        .map(|v| {
            v.iter()
                .zip(&mean)
                .map(|(&x, &m)| f64::from(x) - m)
                .collect()
        })
        .collect();
    let (pc1, _) = power_pc(&rows, h, &[]);
    let (pc2, _) = power_pc(&rows, h, std::slice::from_ref(&pc1));
    let proj = |r: &[f64]| -> [f64; 2] {
        [
            r.iter().zip(&pc1).map(|(a, b)| a * b).sum(),
            r.iter().zip(&pc2).map(|(a, b)| a * b).sum(),
        ]
    };
    let a: Vec<[f64; 2]> = rows[..na].iter().map(|r| proj(r)).collect();
    let b: Vec<[f64; 2]> = rows[na..].iter().map(|r| proj(r)).collect();
    json!({"a": a, "b": b})
}

/// Token-to-token cosine similarity matrix `[T_a][T_b]` at `layer`.
pub(crate) fn token_align(
    ra: &CachedRun,
    rb: &CachedRun,
    layer: usize,
    stream: Stream,
) -> Vec<Vec<f32>> {
    let va: Vec<Vec<f32>> = (0..ra.tokens.len())
        .map(|t| ra.vec(t, layer, stream))
        .collect();
    let vb: Vec<Vec<f32>> = (0..rb.tokens.len())
        .map(|t| rb.vec(t, layer, stream))
        .collect();
    va.iter()
        .map(|a| vb.iter().map(|b| cos_sim(a, b) as f32).collect())
        .collect()
}

/// Cross-layer cosine similarity `[L][L]` between `tok_a` and `tok_b`.
pub(crate) fn cross_layer(
    ra: &CachedRun,
    rb: &CachedRun,
    tok_a: usize,
    tok_b: usize,
    stream: Stream,
) -> Vec<Vec<f32>> {
    let l_cnt = ra.layers;
    let va: Vec<Vec<f32>> = (0..l_cnt).map(|l| ra.vec(tok_a, l, stream)).collect();
    let vb: Vec<Vec<f32>> = (0..l_cnt).map(|l| rb.vec(tok_b, l, stream)).collect();
    va.iter()
        .map(|a| vb.iter().map(|b| cos_sim(a, b) as f32).collect())
        .collect()
}

/// Vector algebra on two fitted sets: orthogonalize, blend, or cosine overlap.
pub(crate) fn algebra(
    op: &str,
    a: &CachedFit,
    b: &CachedFit,
    wa: f64,
    wb: f64,
    new_id: u64,
) -> (Option<CachedFit>, Value) {
    let mut layers = Vec::new();
    let mut alphas = Vec::new();
    let mut dirs = Vec::new();
    let mut overlaps = Vec::new();
    for (i, &l) in a.layers.iter().enumerate() {
        let da = &a.dirs[i];
        if let Ok(j) = b.layers.binary_search(&l) {
            let db = &b.dirs[j];
            let cos = cos_sim(da, db);
            overlaps.push(json!({"layer": l, "cosine": cos}));
            if op == "cosine" {
                continue;
            }
            let raw: Vec<f64> = if op == "orthogonalize" {
                da.iter()
                    .zip(db)
                    .map(|(&x, &y)| f64::from(x) - cos * f64::from(y))
                    .collect()
            } else {
                da.iter()
                    .zip(db)
                    .map(|(&x, &y)| wa * f64::from(x) + wb * f64::from(y))
                    .collect()
            };
            let n = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
            if n > 1e-12 {
                layers.push(l);
                alphas.push(a.alphas[i]);
                dirs.push(raw.iter().map(|&v| (v / n) as f32).collect());
            }
        } else if op != "cosine" {
            layers.push(l);
            alphas.push(a.alphas[i]);
            dirs.push(da.clone());
        }
    }
    if op == "cosine" {
        return (None, json!({"op": "cosine", "overlaps": overlaps}));
    }
    let count = layers.len();
    let fit = CachedFit {
        id: new_id,
        mode: a.mode.clone(),
        scope: a.scope.clone(),
        layers: layers.clone(),
        alphas,
        dirs,
    };
    (
        Some(fit),
        json!({"fit_id": new_id, "op": op, "layers": layers, "layers_count": count, "overlaps": overlaps}),
    )
}
