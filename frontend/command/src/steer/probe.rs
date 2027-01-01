//! Interactive activation probe server for steering vector development.

use super::inputs_at;
use super::math::{
    CachedFit, CachedRun, Stream, algebra, cos_sim, cross_layer, dot_f64, l2_diff, norm_f64,
    pca_2d, power_pc, token_align, top_dims,
};
use crate::source::Source;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Instant;
use tessera_chat::{ChatSettings, Message, Template};
use tessera_engine::comm::Transport;
use tessera_engine::kv::steering::Mode as SteerMode;
use tessera_engine::{PleStore, SteeringPlan, StepRunner, Steps, Tensor, Wants, Weight, steer};
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Sink, Task};
use tessera_tokenize::hf::Hf;

/// Serve live activation probes and steering diffs.
#[derive(Task)]
#[task(name = "steer-probe", kind = "generate")]
pub(crate) struct SteerProbe {
    /// Bind host address.
    #[arg(value = "<host>")]
    pub host: Option<String>,
    /// Bind TCP port.
    #[arg(value = "<port>")]
    pub port: Option<u32>,
    /// Maximum sequence length per probe.
    #[arg(value = "<tokens>")]
    pub max_len: Option<usize>,
    /// Weight overlay to apply. Repeats.
    #[arg(value = "<spec>")]
    pub overlay: Vec<String>,
    /// Extra model or multi-rank flags.
    #[arg(extra)]
    pub flags: Vec<String>,
}
crate::task::cli_entry!("steer-probe":SteerProbe,crate::task::OnSource,false);

struct SteerSlot {
    weight: u32,
    layer: usize,
    is_dir: bool,
}

struct State {
    runner: StepRunner,
    control: Option<Box<dyn Transport>>,
    ple: Option<PleStore>,
    entry: usize,
    hidden: usize,
    layers: usize,
    indices: Vec<usize>,
    steer_slots: Vec<SteerSlot>,
    has_logits: bool,
    max_len: usize,
    tok: Hf,
    eos_ids: Vec<u32>,
    chat: Option<Template>,
    chat_sha: Option<String>,
    weight_set: Option<String>,
    model_name: String,
    overlays: Vec<String>,
    next_id: u64,
    loaded_fit: Option<u64>,
    runs: VecDeque<CachedRun>,
    fits: VecDeque<CachedFit>,
}

const MAX_RUNS: usize = 32;
const MAX_FITS: usize = 16;
const CMD_RUN: u8 = 1;
const CMD_STEER: u8 = 2;

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        write!(s, "{b:02x}").expect("hex write");
    }
    s
}

fn send_run(
    control: &mut Option<Box<dyn Transport>>,
    ids: &[u32],
    pos0: u32,
    scale: f32,
    wants_all: bool,
) -> Result<(), Error> {
    let Some(ctrl) = control.as_mut() else {
        return Ok(());
    };
    let mut buf = Vec::with_capacity(14 + ids.len() * 4);
    buf.push(CMD_RUN);
    buf.push(u8::from(wants_all));
    buf.extend_from_slice(&pos0.to_le_bytes());
    buf.extend_from_slice(&scale.to_le_bytes());
    buf.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for &id in ids {
        buf.extend_from_slice(&id.to_le_bytes());
    }
    ctrl.exchange(&buf).map_err(|e| format!("control: {e}"))?;
    Ok(())
}

fn send_steer(
    control: &mut Option<Box<dyn Transport>>,
    mode_code: f32,
    layers: &[u32],
    alphas: &[f32],
    dirs: &[Vec<f32>],
) -> Result<(), Error> {
    let Some(ctrl) = control.as_mut() else {
        return Ok(());
    };
    let h = dirs.first().map_or(0, Vec::len);
    let mut buf = Vec::with_capacity(13 + layers.len() * (8 + h * 4));
    buf.push(CMD_STEER);
    buf.extend_from_slice(&mode_code.to_le_bytes());
    buf.extend_from_slice(&(layers.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(h as u32).to_le_bytes());
    for ((&l, &a), d) in layers.iter().zip(alphas).zip(dirs) {
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&a.to_le_bytes());
        for &v in d {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    ctrl.exchange(&buf).map_err(|e| format!("control: {e}"))?;
    Ok(())
}

fn apply_steer_weights(
    runner: &mut StepRunner,
    slots: &[SteerSlot],
    hidden: usize,
    mode_code: f32,
    layers: &[u32],
    alphas: &[f32],
    dirs: &[Vec<f32>],
) -> Result<(), Error> {
    let zeros = vec![0.0f32; hidden];
    for s in slots {
        let found = layers.binary_search(&(s.layer as u32)).ok();
        let tensor = if s.is_dir {
            let v = found.map_or_else(|| zeros.clone(), |i| dirs[i].clone());
            Tensor::f32(vec![1, hidden], v)
        } else {
            let (a, m) = found.map_or((0.0, 0.0), |i| (alphas[i], mode_code));
            Tensor::f32(vec![1, 2], vec![a, m])
        };
        runner.load_one(s.weight, &Weight::Floats(tensor))?;
    }
    Ok(())
}

fn worker_loop(
    mut runner: StepRunner,
    mut ctrl: Box<dyn Transport>,
    mut ple: Option<PleStore>,
    entry: usize,
    hidden: usize,
    slots: &[SteerSlot],
) -> Result<(), Error> {
    loop {
        let parts = ctrl.exchange(&[]).map_err(|e| format!("control: {e}"))?;
        let raw = parts.first().ok_or("missing rank 0 broadcast")?;
        if raw.is_empty() {
            return Ok(());
        }
        match raw[0] {
            CMD_RUN if raw.len() >= 14 => {
                let pos0 = u32::from_le_bytes(raw[2..6].try_into().unwrap());
                let scale = f32::from_le_bytes(raw[6..10].try_into().unwrap());
                let n = u32::from_le_bytes(raw[10..14].try_into().unwrap()) as usize;
                let mut ids = Vec::with_capacity(n);
                for &chunk in raw[14..].as_chunks::<4>().0.iter().take(n) {
                    ids.push(u32::from_le_bytes(chunk));
                }
                let feeds = inputs_at(runner.graph(), entry, &ids, pos0, scale, &mut ple)?;
                let end_pos = pos0 as usize + ids.len() - 1;
                let _ = runner.run_step(entry, &feeds, ids.len(), end_pos, 1, Wants::ALL)?;
            }
            CMD_STEER if raw.len() >= 13 => {
                let mode_code = f32::from_le_bytes(raw[1..5].try_into().unwrap());
                let count = u32::from_le_bytes(raw[5..9].try_into().unwrap()) as usize;
                let h = u32::from_le_bytes(raw[9..13].try_into().unwrap()) as usize;
                let mut layers = Vec::with_capacity(count);
                let mut alphas = Vec::with_capacity(count);
                let mut dirs = Vec::with_capacity(count);
                let mut off = 13;
                for _ in 0..count {
                    layers.push(u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
                    alphas.push(f32::from_le_bytes(
                        raw[off + 4..off + 8].try_into().unwrap(),
                    ));
                    off += 8;
                    let mut d = Vec::with_capacity(h);
                    for &c in raw[off..off + h * 4].as_chunks::<4>().0 {
                        d.push(f32::from_le_bytes(c));
                    }
                    off += h * 4;
                    dirs.push(d);
                }
                apply_steer_weights(
                    &mut runner,
                    slots,
                    hidden,
                    mode_code,
                    &layers,
                    &alphas,
                    &dirs,
                )?;
            }
            _ => return Ok(()),
        }
    }
}

impl State {
    fn ensure_fit_loaded(&mut self, fit_id: u64) -> Result<(), Error> {
        if self.loaded_fit == Some(fit_id) {
            return Ok(());
        }
        let fit = self.get_fit(fit_id)?;
        let mode_code = SteerMode::parse(&fit.mode)?.code();
        let layers = fit.layers.clone();
        let alphas = fit.alphas.clone();
        let dirs = fit.dirs.clone();
        send_steer(&mut self.control, mode_code, &layers, &alphas, &dirs)?;
        apply_steer_weights(
            &mut self.runner,
            &self.steer_slots,
            self.hidden,
            mode_code,
            &layers,
            &alphas,
            &dirs,
        )?;
        self.loaded_fit = Some(fit_id);
        Ok(())
    }

    fn run_tokens(&mut self, ids: &[u32], top_k: usize) -> Result<Value, Error> {
        if ids.is_empty() || ids.len() > self.max_len {
            return Err(format!("token count {} outside 1..={}", ids.len(), self.max_len).into());
        }
        send_run(&mut self.control, ids, 0, 0.0, true)?;
        let feeds = inputs_at(self.runner.graph(), self.entry, ids, 0, 0.0, &mut self.ple)?;
        let outputs =
            self.runner
                .run_step(self.entry, &feeds, ids.len(), ids.len() - 1, 1, Wants::ALL)?;
        let t_len = ids.len();
        let tap_off = usize::from(self.has_logits);

        let mut next_tokens = Vec::new();
        let mut entropy = 0.0f64;
        if self.has_logits
            && let Ok(logits) = outputs[0].floats()
        {
            let vocab = logits.len() / t_len.max(1);
            let last = &logits[(t_len - 1) * vocab..t_len * vocab];
            let max_l = last.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_e: f64 = last.iter().map(|&v| f64::from((v - max_l).exp())).sum();
            let inv_s = 1.0 / sum_e.max(1e-30);
            for &v in last {
                let p = f64::from((v - max_l).exp()) * inv_s;
                if p > 1e-12 {
                    entropy -= p * p.ln();
                }
            }
            let mut idx: Vec<(usize, f32)> = last.iter().copied().enumerate().collect();
            idx.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(id, logit) in idx.iter().take(top_k.min(32)) {
                let prob = f64::from((logit - max_l).exp()) * inv_s;
                let text = self.tok.token_text(id as u32).0;
                next_tokens.push(json!({"id": id, "text": text, "prob": prob, "logit": logit}));
            }
        }

        let mut attn = vec![0.0f32; t_len * self.layers * self.hidden];
        let mut ffn = vec![0.0f32; t_len * self.layers * self.hidden];
        for (k, &widx) in self.indices.iter().enumerate() {
            let layer = widx / 2;
            let dst_buf = if widx % 2 == 0 { &mut attn } else { &mut ffn };
            let data = outputs[tap_off + k].floats()?;
            for t in 0..t_len {
                let src = &data[t * self.hidden..(t + 1) * self.hidden];
                let dst = &mut dst_buf[(t * self.layers + layer) * self.hidden..][..self.hidden];
                dst.copy_from_slice(src);
            }
        }

        let pieces: Vec<String> = ids.iter().map(|&id| self.tok.token_text(id).0).collect();
        self.next_id += 1;
        let id = self.next_id;
        self.runs.push_back(CachedRun {
            id,
            tokens: ids.to_vec(),
            pieces: pieces.clone(),
            layers: self.layers,
            hidden: self.hidden,
            attn,
            ffn,
        });
        while self.runs.len() > MAX_RUNS {
            self.runs.pop_front();
        }
        Ok(json!({
            "run_id": id, "tokens": ids, "pieces": pieces, "next_tokens": next_tokens,
            "entropy": entropy, "layers": self.layers, "hidden_size": self.hidden,
        }))
    }

    fn decode_one(
        &mut self,
        prompt_ids: &[u32],
        scale: f32,
        max_tokens: usize,
    ) -> Result<String, Error> {
        if prompt_ids.is_empty() || prompt_ids.len() >= self.max_len {
            return Err("prompt exceeds max_len".into());
        }
        let budget = max_tokens.min(self.max_len - prompt_ids.len());
        send_run(&mut self.control, prompt_ids, 0, scale, false)?;
        let feeds = inputs_at(
            self.runner.graph(),
            self.entry,
            prompt_ids,
            0,
            scale,
            &mut self.ple,
        )?;
        let outs = self.runner.run_step(
            self.entry,
            &feeds,
            prompt_ids.len(),
            prompt_ids.len() - 1,
            1,
            Wants::ALL,
        )?;
        let mut next = argmax_last(outs[0].floats()?, prompt_ids.len());
        let mut out_ids = Vec::with_capacity(budget);
        for pos in (prompt_ids.len() as u32..).take(budget) {
            if self.eos_ids.contains(&next) {
                break;
            }
            out_ids.push(next);
            let step_ids = [next];
            send_run(&mut self.control, &step_ids, pos, scale, false)?;
            let f = inputs_at(
                self.runner.graph(),
                self.entry,
                &step_ids,
                pos,
                scale,
                &mut self.ple,
            )?;
            let o = self
                .runner
                .run_step(self.entry, &f, 1, pos as usize, 1, Wants::ALL)?;
            next = argmax_last(o[0].floats()?, 1);
        }
        Ok(self.tok.decode(&out_ids))
    }

    fn generate_test(&mut self, req: GenReq) -> Result<Value, Error> {
        if !self.has_logits {
            return Err("model has no logits output".into());
        }
        let t0 = Instant::now();
        let text = if let Some(chat) = &self.chat {
            let mut msgs = Vec::new();
            if let Some(sys) = &req.system
                && !sys.trim().is_empty()
            {
                msgs.push(Message {
                    role: "system".into(),
                    content: Some(sys.trim().into()),
                    ..Default::default()
                });
            }
            msgs.push(Message {
                role: "user".into(),
                content: Some(req.prompt.clone()),
                ..Default::default()
            });
            chat.render(&msgs, req.think)
                .map_err(|e| format!("template: {e}"))?
        } else {
            req.prompt.clone()
        };
        let prompt_ids = self.tok.encode_special(&text)?;
        let max_tok = req.max_tokens.unwrap_or(64).min(256);
        let scale = req.scale.unwrap_or(1.0);
        if let Some(fid) = req.fit_id {
            self.ensure_fit_loaded(fid)?;
        }
        let steered = self.decode_one(&prompt_ids, scale, max_tok)?;
        let baseline = if req.compare_baseline {
            Some(self.decode_one(&prompt_ids, 0.0, max_tok)?)
        } else {
            None
        };
        Ok(json!({
            "steered": steered,
            "baseline": baseline,
            "scale": scale,
            "ms": t0.elapsed().as_millis() as u64,
        }))
    }

    fn get_run(&self, id: u64) -> Result<&CachedRun, Error> {
        self.runs
            .iter()
            .find(|r| r.id == id)
            .ok_or_else(|| format!("unknown run_id {id}").into())
    }

    fn get_fit(&self, id: u64) -> Result<&CachedFit, Error> {
        self.fits
            .iter()
            .find(|f| f.id == id)
            .ok_or_else(|| format!("unknown fit_id {id}").into())
    }

    fn compute_diff(&self, req: DiffReq) -> Result<Value, Error> {
        let ra = self.get_run(req.run_a)?;
        let rb = self.get_run(req.run_b)?;
        let fit = req.fit_id.map(|id| self.get_fit(id)).transpose()?;
        let stream = Stream::parse(&req.stream);
        let (ta, tb) = (ra.tokens.len(), rb.tokens.len());
        let len = ta.min(tb);
        let off_a = if req.align == "start" { 0 } else { ta - len };
        let off_b = if req.align == "start" { 0 } else { tb - len };

        let mut layer_l2 = vec![0.0f64; self.layers];
        let mut layer_cos = vec![0.0f64; self.layers];
        let mut heatmap = Vec::with_capacity(len);
        for k in 0..len {
            let (ia, ib) = (off_a + k, off_b + k);
            let mut row = Vec::with_capacity(self.layers);
            for l in 0..self.layers {
                let va = ra.vec(ia, l, stream);
                let vb = rb.vec(ib, l, stream);
                let (na, nb) = (norm_f64(&va), norm_f64(&vb));
                let l2 = l2_diff(&va, &vb);
                let cos_d = (1.0 - cos_sim(&va, &vb)).max(0.0);
                layer_l2[l] += l2;
                layer_cos[l] += cos_d;

                let (mut pa, mut pb, mut ra_deg, mut rb_deg) = (0.0, 0.0, 0.0, 0.0);
                if let Some(f) = fit
                    && let Ok(pos) = f.layers.binary_search(&(l as u32))
                {
                    let dir = &f.dirs[pos];
                    let alpha = f64::from(f.alphas[pos]);
                    pa = dot_f64(&va, dir);
                    pb = dot_f64(&vb, dir);
                    if na > 0.0 {
                        ra_deg = (alpha * (pa / na)).to_degrees();
                    }
                    if nb > 0.0 {
                        rb_deg = (alpha * (pb / nb)).to_degrees();
                    }
                }
                row.push(json!([l2, cos_d, na, nb, pa, pb, ra_deg, rb_deg]));
            }
            heatmap.push(row);
        }
        let inv = if len > 0 { 1.0 / len as f64 } else { 0.0 };
        let summary: Vec<Value> = (0..self.layers)
            .map(|l| json!({"layer": l, "mean_l2": layer_l2[l] * inv, "mean_cos_dist": layer_cos[l] * inv}))
            .collect();
        Ok(json!({
            "len": len, "off_a": off_a, "off_b": off_b, "layers": self.layers,
            "heatmap": heatmap, "layer_summary": summary,
        }))
    }

    fn inspect(&self, req: InspectReq) -> Result<Value, Error> {
        let ra = self.get_run(req.run_a)?;
        let rb = self.get_run(req.run_b)?;
        if req.tok_a >= ra.tokens.len() || req.tok_b >= rb.tokens.len() || req.layer >= self.layers
        {
            return Err("index out of bounds".into());
        }
        let stream = Stream::parse(&req.stream);
        let va = ra.vec(req.tok_a, req.layer, stream);
        let vb = rb.vec(req.tok_b, req.layer, stream);
        let mut out = json!({
            "tok_a": req.tok_a, "tok_b": req.tok_b,
            "piece_a": ra.pieces[req.tok_a], "piece_b": rb.pieces[req.tok_b],
            "layer": req.layer,
            "top_dims": top_dims(&va, &vb, req.top_k),
            "pca": pca_2d(ra, rb, req.layer, stream),
        });
        if req.include_align {
            out["token_align"] = json!(token_align(ra, rb, req.layer, stream));
        }
        if req.include_layers {
            out["cross_layer"] = json!(cross_layer(ra, rb, req.tok_a, req.tok_b, stream));
        }
        Ok(out)
    }

    fn fit_set(&mut self, req: FitReq) -> Result<Value, Error> {
        let (h, l_cnt) = (self.hidden, self.layers);
        let stream = Stream::parse(req.stream.as_deref().unwrap_or("combined"));
        let svd_rank = req.svd_rank.unwrap_or(0);
        let mut sum_pos = vec![0.0f64; l_cnt * h];
        let mut sum_neg = vec![0.0f64; l_cnt * h];
        let mut diff_rows: Vec<Vec<Vec<f64>>> = if svd_rank > 0 {
            vec![Vec::new(); l_cnt]
        } else {
            Vec::new()
        };
        let (mut c_pos, mut c_neg) = (0usize, 0usize);
        for item in &req.items {
            let ra = self.get_run(item.run_a)?;
            let rb = self.get_run(item.run_b)?;
            let sa = item.span_a[0].min(ra.tokens.len());
            let ea = item.span_a[1].min(ra.tokens.len());
            let sb = item.span_b[0].min(rb.tokens.len());
            let eb = item.span_b[1].min(rb.tokens.len());
            for t in sa..ea {
                for l in 0..l_cnt {
                    let s = ra.vec(t, l, stream);
                    let d = &mut sum_pos[l * h..(l + 1) * h];
                    for (acc, &v) in d.iter_mut().zip(&s) {
                        *acc += f64::from(v);
                    }
                }
                c_pos += 1;
            }
            for t in sb..eb {
                for l in 0..l_cnt {
                    let s = rb.vec(t, l, stream);
                    let d = &mut sum_neg[l * h..(l + 1) * h];
                    for (acc, &v) in d.iter_mut().zip(&s) {
                        *acc += f64::from(v);
                    }
                }
                c_neg += 1;
            }
            if svd_rank > 0 {
                let n = (ea - sa).min(eb - sb);
                for k in 0..n {
                    for (l, slot) in diff_rows.iter_mut().enumerate() {
                        let pa = ra.vec(sa + k, l, stream);
                        let pb = rb.vec(sb + k, l, stream);
                        slot.push(
                            pb.iter()
                                .zip(&pa)
                                .map(|(&b, &a)| f64::from(b) - f64::from(a))
                                .collect(),
                        );
                    }
                }
            }
        }
        if c_pos == 0 || c_neg == 0 {
            return Err("need at least 1 positive and 1 negative token in spans".into());
        }
        let l_lo = req.layer_start.unwrap_or(0);
        let l_hi = req
            .layer_end
            .unwrap_or(l_cnt.saturating_sub(1))
            .min(l_cnt - 1);
        let mode = req.mode.as_deref().unwrap_or("rotate").to_string();
        let scope = req.scope.as_deref().unwrap_or("full").to_string();
        let anchor = req.anchor.unwrap_or(true);
        let strength = req.strength.unwrap_or(1.0);
        let top_k = req.top_k.unwrap_or(0);

        let mut stats = Vec::with_capacity(l_cnt);
        let mut cand: Vec<Option<(Vec<f32>, f32, f64)>> = vec![None; l_cnt];
        for l in 0..l_cnt {
            let mu_p: Vec<f64> = sum_pos[l * h..(l + 1) * h]
                .iter()
                .map(|&v| v / c_pos as f64)
                .collect();
            let mu_n: Vec<f64> = sum_neg[l * h..(l + 1) * h]
                .iter()
                .map(|&v| v / c_neg as f64)
                .collect();
            let np2: f64 = mu_p.iter().map(|v| v * v).sum();
            let nn2: f64 = mu_n.iter().map(|v| v * v).sum();
            let (np, nn) = (np2.sqrt(), nn2.sqrt());
            let cos_pn = if np > 0.0 && nn > 0.0 {
                mu_p.iter().zip(&mu_n).map(|(a, b)| a * b).sum::<f64>() / (np * nn)
            } else {
                0.0
            };
            let diff: Vec<f64> = mu_n.iter().zip(&mu_p).map(|(n, p)| n - p).collect();
            let diff_norm = diff.iter().map(|v| v * v).sum::<f64>().sqrt();
            let (raw_dir, alpha) = if svd_rank > 0 && !diff_rows[l].is_empty() {
                let mut orth = Vec::new();
                let mut vec_k = diff.clone();
                for _ in 0..svd_rank.min(8) {
                    let (pc, _) = power_pc(&diff_rows[l], h, &orth);
                    vec_k = pc.clone();
                    orth.push(pc);
                }
                let lo = if mode == "project" { 0.0 } else { -4.0 };
                (vec_k, strength.clamp(lo, 4.0))
            } else if mode == "add" {
                (
                    diff.iter().map(|v| -v).collect::<Vec<_>>(),
                    strength.clamp(-4.0, 4.0),
                )
            } else if anchor {
                let d = if np2 > 0.0 {
                    let proj = diff.iter().zip(&mu_p).map(|(x, p)| x * p).sum::<f64>() / np2;
                    diff.iter().zip(&mu_p).map(|(x, p)| x - proj * p).collect()
                } else {
                    diff.clone()
                };
                let lo = if mode == "rotate" { -4.0 } else { 0.0 };
                (d, strength.clamp(lo, 4.0))
            } else {
                let a = if diff_norm > 1e-12 {
                    let cp: f64 = mu_p.iter().zip(&diff).map(|(p, d)| p * d / diff_norm).sum();
                    let cn: f64 = mu_n.iter().zip(&diff).map(|(n, d)| n * d / diff_norm).sum();
                    if cn.abs() > 1e-12 {
                        (1.0 - cp / cn) * strength
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                (diff.clone(), a)
            };
            let rn = raw_dir.iter().map(|v| v * v).sum::<f64>().sqrt();
            let lo = if mode == "project" { 0.0 } else { -4.0 };
            let ok = l >= l_lo
                && l <= l_hi
                && rn > 1e-12
                && (lo..=4.0).contains(&alpha)
                && alpha.abs() > 1e-9;
            let sep = rn / np.max(nn).max(1e-12);
            if ok {
                let unit: Vec<f32> = raw_dir.iter().map(|&v| (v / rn) as f32).collect();
                cand[l] = Some((unit, alpha as f32, sep));
            }
            stats.push((l, sep, diff_norm, cos_pn, alpha, ok));
        }

        let mut chosen: Vec<usize> = stats.iter().filter(|s| s.5).map(|s| s.0).collect();
        if top_k > 0 && chosen.len() > top_k {
            chosen.sort_by(|&a, &b| stats[b].1.total_cmp(&stats[a].1));
            chosen.truncate(top_k);
            chosen.sort_unstable();
        }
        let mut layers = Vec::with_capacity(chosen.len());
        let mut alphas = Vec::with_capacity(chosen.len());
        let mut dirs = Vec::with_capacity(chosen.len());
        for &l in &chosen {
            let (u, a, _) = cand[l].take().unwrap();
            layers.push(l as u32);
            alphas.push(a);
            dirs.push(u);
        }
        self.next_id += 1;
        let fit_id = self.next_id;
        self.fits.push_back(CachedFit {
            id: fit_id,
            mode: mode.clone(),
            scope: scope.clone(),
            layers: layers.clone(),
            alphas: alphas.clone(),
            dirs,
        });
        while self.fits.len() > MAX_FITS {
            self.fits.pop_front();
        }
        let stat_json: Vec<Value> = stats
            .iter()
            .map(|&(l, sep, dn, cos, alpha, _)| {
                json!({
                    "layer": l, "sep_ratio": sep, "diff_norm": dn,
                    "cos_pos_neg": cos, "alpha": alpha,
                    "selected": chosen.binary_search(&l).is_ok(),
                })
            })
            .collect();
        Ok(json!({
            "fit_id": fit_id, "mode": mode, "scope": scope, "layers": layers,
            "pos_tokens": c_pos, "neg_tokens": c_neg, "stats": stat_json,
        }))
    }

    fn run_algebra(&mut self, req: AlgebraReq) -> Result<Value, Error> {
        let fa = self.get_fit(req.fit_a)?;
        let fb = self.get_fit(req.fit_b)?;
        let new_id = self.next_id + 1;
        let (maybe_fit, resp) = algebra(
            &req.op,
            fa,
            fb,
            req.wa.unwrap_or(0.5),
            req.wb.unwrap_or(0.5),
            new_id,
        );
        if let Some(f) = maybe_fit {
            self.next_id = new_id;
            self.fits.push_back(f);
            while self.fits.len() > MAX_FITS {
                self.fits.pop_front();
            }
        }
        Ok(resp)
    }

    fn build_safetensors(
        &self,
        fit_id: u64,
        profile_name: &str,
        base_manifest: Option<&str>,
    ) -> Result<(Vec<u8>, String, usize, String), Error> {
        let fit = self.get_fit(fit_id)?;
        if fit.layers.is_empty() {
            return Err("no selected layers to pack".into());
        }
        let mut payload = Vec::with_capacity(fit.layers.len() * self.hidden * 4);
        for vec in &fit.dirs {
            let n = norm_f64(vec);
            let inv = if n > 0.0 { 1.0 / n } else { 1.0 };
            for &x in vec {
                payload.extend_from_slice(&((f64::from(x) * inv) as f32).to_le_bytes());
            }
        }
        let payload_sha = sha256_hex(&payload);
        let model_id = if let Some(base) = base_manifest {
            read_base_model(PathBuf::from(base))?
        } else {
            let zero = "0".repeat(64);
            json!({
                "name": self.model_name, "revision": "local", "tokenizer_revision": "local",
                "weight_set": self.weight_set.clone().unwrap_or_else(|| zero.clone()),
                "chat_template_sha256": self.chat_sha.clone().unwrap_or(zero),
                "hidden_size": self.hidden, "layer_count": self.layers,
            })
        };
        let ds_sha = sha256_hex(profile_name.as_bytes());
        let manifest = json!({
            "schema_version": 1, "profile_name": profile_name, "model": model_id,
            "scope": fit.scope, "mode": fit.mode, "layers": fit.layers, "alphas": fit.alphas,
            "directions": {
                "file": "directions.f32", "dtype": "float32-le",
                "byte_count": payload.len(), "sha256": payload_sha,
            },
            "provenance": {
                "extraction_tool": "tesserax steer-probe", "extraction_commit": "local",
                "dataset_manifests": {"train": ds_sha, "validation": ds_sha, "final": ds_sha},
                "family": "per-layer", "direction_layer": null,
            }
        });
        let manifest_text = format!("{}\n", serde_json::to_string_pretty(&manifest)?);
        let manifest_sha = sha256_hex(manifest_text.as_bytes());
        let header = json!({
            "__metadata__": {
                "format": "tessera-steering-profile-v1",
                "manifest_sha256": manifest_sha,
                "tessera_manifest": manifest_text,
            },
            "directions": {
                "dtype": "F32", "shape": [fit.layers.len(), self.hidden],
                "data_offsets": [0, payload.len()],
            }
        });
        let mut hdr = serde_json::to_vec(&header)?;
        while !hdr.len().is_multiple_of(8) {
            hdr.push(b' ');
        }
        let mut bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
        bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&hdr);
        bytes.extend_from_slice(&payload);
        Ok((bytes, manifest_sha, fit.layers.len(), fit.mode.clone()))
    }

    fn pack(&self, req: PackReq) -> Result<Value, Error> {
        let (bytes, sha, count, mode) =
            self.build_safetensors(req.fit_id, &req.profile_name, req.base_manifest.as_deref())?;
        let out = PathBuf::from(&req.out_path);
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut f = File::create(&out)?;
        f.write_all(&bytes)?;
        f.flush()?;
        Ok(json!({
            "path": req.out_path, "bytes": bytes.len(),
            "manifest_sha256": sha, "layers_count": count, "mode": mode,
        }))
    }
}

fn argmax_last(logits: &[f32], rows: usize) -> u32 {
    let vocab = logits.len() / rows.max(1);
    let last = &logits[(rows - 1) * vocab..rows * vocab];
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in last.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn read_base_model(path: PathBuf) -> Result<Value, Error> {
    let data = std::fs::read(&path)?;
    if path.extension().and_then(|s| s.to_str()) == Some("safetensors") && data.len() > 8 {
        let hlen = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        let hdr: Value = serde_json::from_slice(&data[8..8 + hlen])?;
        let meta = &hdr["__metadata__"];
        let raw = meta["tessera_manifest"]
            .as_str()
            .or_else(|| meta["gr8_manifest"].as_str())
            .ok_or("missing manifest in safetensors")?;
        let m: Value = serde_json::from_str(raw)?;
        return Ok(m["model"].clone());
    }
    let m: Value = serde_json::from_slice(&data)?;
    Ok(m["model"].clone())
}

#[derive(Deserialize)]
struct TokReq {
    messages: Option<Vec<Message>>,
    text: Option<String>,
    #[serde(default)]
    think: bool,
}

#[derive(Deserialize)]
struct RunReq {
    tokens: Vec<u32>,
    #[serde(default = "default_top_k")]
    top_k_next: usize,
}
fn default_top_k() -> usize {
    12
}

#[derive(Deserialize)]
struct GenReq {
    prompt: String,
    system: Option<String>,
    fit_id: Option<u64>,
    scale: Option<f32>,
    max_tokens: Option<usize>,
    #[serde(default)]
    think: bool,
    #[serde(default)]
    compare_baseline: bool,
}

#[derive(Deserialize)]
struct DiffReq {
    run_a: u64,
    run_b: u64,
    #[serde(default = "default_align")]
    align: String,
    #[serde(default = "default_stream")]
    stream: String,
    fit_id: Option<u64>,
}
fn default_align() -> String {
    "end".into()
}
fn default_stream() -> String {
    "combined".into()
}

#[derive(Deserialize)]
struct InspectReq {
    run_a: u64,
    run_b: u64,
    tok_a: usize,
    tok_b: usize,
    layer: usize,
    #[serde(default = "default_dims")]
    top_k: usize,
    #[serde(default = "default_stream")]
    stream: String,
    #[serde(default)]
    include_align: bool,
    #[serde(default)]
    include_layers: bool,
}
fn default_dims() -> usize {
    24
}

#[derive(Deserialize)]
struct FitItem {
    run_a: u64,
    span_a: [usize; 2],
    run_b: u64,
    span_b: [usize; 2],
}

#[derive(Deserialize)]
struct FitReq {
    items: Vec<FitItem>,
    mode: Option<String>,
    scope: Option<String>,
    stream: Option<String>,
    anchor: Option<bool>,
    strength: Option<f64>,
    layer_start: Option<usize>,
    layer_end: Option<usize>,
    top_k: Option<usize>,
    svd_rank: Option<usize>,
}

#[derive(Deserialize)]
struct AlgebraReq {
    op: String,
    fit_a: u64,
    fit_b: u64,
    wa: Option<f64>,
    wb: Option<f64>,
}

#[derive(Deserialize)]
struct ExportReq {
    fit_id: u64,
    profile_name: String,
    base_manifest: Option<String>,
}

#[derive(Deserialize)]
struct PackReq {
    fit_id: u64,
    profile_name: String,
    out_path: String,
    base_manifest: Option<String>,
}

fn handle_http(state: &mut State, mut stream: TcpStream) {
    let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_len.min(16 << 20)];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }
    if matches!(
        (method, path),
        ("POST", "/export" | "/v1/steerprobe/export")
    ) {
        let out = serde_json::from_slice::<ExportReq>(&body)
            .map_err(Error::from)
            .and_then(|r| {
                let (bytes, _, _, _) = state.build_safetensors(
                    r.fit_id,
                    &r.profile_name,
                    r.base_manifest.as_deref(),
                )?;
                Ok((r.profile_name, bytes))
            });
        match out {
            Ok((name, bytes)) => {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Disposition: attachment; filename=\"{name}.safetensors\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    bytes.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&bytes);
            }
            Err(e) => {
                let msg = serde_json::to_vec(&json!({"error": e.to_string()})).unwrap_or_default();
                let hdr = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    msg.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&msg);
            }
        }
        return;
    }
    let result: Result<Value, Error> = match (method, path) {
        ("GET", "/health" | "/v1/steerprobe/health") => Ok(json!({
            "status": "ok", "model": state.model_name, "hidden_size": state.hidden,
            "layer_count": state.layers, "max_len": state.max_len, "overlays": state.overlays,
            "chat_template_sha256": state.chat_sha, "weight_set": state.weight_set,
        })),
        ("POST", "/tokenize" | "/v1/steerprobe/tokenize") => {
            serde_json::from_slice::<TokReq>(&body)
                .map_err(Error::from)
                .and_then(|r| {
                    let text = if let Some(msgs) = r.messages {
                        if let Some(chat) = &state.chat {
                            chat.render(&msgs, r.think)
                                .map_err(|e| format!("template: {e}"))?
                        } else {
                            msgs.iter()
                                .filter_map(|m| m.content.as_deref())
                                .collect::<Vec<_>>()
                                .join("\n")
                        }
                    } else {
                        r.text.unwrap_or_default()
                    };
                    let tokens = state.tok.encode_special(&text)?;
                    let pieces: Vec<String> = tokens
                        .iter()
                        .map(|&id| state.tok.token_text(id).0)
                        .collect();
                    Ok(json!({"tokens": tokens, "pieces": pieces, "rendered": text}))
                })
        }
        ("POST", "/run" | "/v1/steerprobe/run") => serde_json::from_slice::<RunReq>(&body)
            .map_err(Error::from)
            .and_then(|r| state.run_tokens(&r.tokens, r.top_k_next)),
        ("POST", "/generate" | "/v1/steerprobe/generate") => {
            serde_json::from_slice::<GenReq>(&body)
                .map_err(Error::from)
                .and_then(|r| state.generate_test(r))
        }
        ("POST", "/diff" | "/v1/steerprobe/diff") => serde_json::from_slice::<DiffReq>(&body)
            .map_err(Error::from)
            .and_then(|r| state.compute_diff(r)),
        ("POST", "/inspect" | "/v1/steerprobe/inspect") => {
            serde_json::from_slice::<InspectReq>(&body)
                .map_err(Error::from)
                .and_then(|r| state.inspect(r))
        }
        ("POST", "/fit" | "/v1/steerprobe/fit") => serde_json::from_slice::<FitReq>(&body)
            .map_err(Error::from)
            .and_then(|r| state.fit_set(r)),
        ("POST", "/algebra" | "/v1/steerprobe/algebra") => {
            serde_json::from_slice::<AlgebraReq>(&body)
                .map_err(Error::from)
                .and_then(|r| state.run_algebra(r))
        }
        ("POST", "/pack" | "/v1/steerprobe/pack") => serde_json::from_slice::<PackReq>(&body)
            .map_err(Error::from)
            .and_then(|r| state.pack(r)),
        _ => Err(format!("not found: {method} {path}").into()),
    };
    let (code, payload) = match result {
        Ok(v) => (200, serde_json::to_vec(&v).unwrap_or_default()),
        Err(e) => (
            400,
            serde_json::to_vec(&json!({"error": e.to_string()})).unwrap_or_default(),
        ),
    };
    let header = format!(
        "HTTP/1.1 {code} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&payload);
}

impl Run<Source> for SteerProbe {
    fn run(self, source: Source, _: &mut dyn Sink) -> Result<(), Error> {
        let max_len = self.max_len.unwrap_or(1024);
        let mut ranks = tessera_serve::ranks::Ranks::default();
        let rest = ranks.parse_flags(&self.flags)?;
        let mut o = source.options(&rest)?;
        let overlay_specs = self.overlay.clone();
        o.overlays.extend(self.overlay);
        let overlays = o.overlay_config()?.overlays;
        if tessera_bundle::overlays_touch_embed(&overlays) {
            o.config.device_embed();
        }
        let bundle = tessera_bundle::load_named(
            &o.model,
            [1, max_len as u64],
            &[],
            Steps::Plain,
            &o.config,
            o.manifest(),
        )?;
        let mut bundle = tessera_bundle::apply_overlays(bundle, &overlays)?;
        let (hidden, layers) = steer::dimensions(&bundle.graph)?;
        let first_steer = bundle.graph.weights.len() as u32;
        let steer_tables =
            steer::rewrite(&mut bundle.graph, &SteeringPlan::ephemeral(hidden, layers))?;
        let mut steer_slots = Vec::with_capacity(steer_tables.len());
        let mut cur_layer = 0usize;
        let mut seen_first = false;
        for (i, t) in steer_tables.iter().enumerate() {
            let is_dir = t.shape == [1, hidden];
            if is_dir {
                if seen_first {
                    cur_layer += 1;
                }
                seen_first = true;
            }
            steer_slots.push(SteerSlot {
                weight: first_steer + i as u32,
                layer: cur_layer,
                is_dir,
            });
        }
        let (entry, _, _, indices, has_logits) = steer::capture_with_logits(&mut bundle.graph)?;
        let mut recipe = o.lowering(bundle.pins);
        recipe.pins = recipe
            .pins
            .pin("steering.*", tessera_engine::form::F32_FORM);
        let settings = tessera_frontend_settings::read();
        let (mut runner, control) =
            ranks.open_step_control(bundle.graph, max_len, (&recipe, &settings))?;
        bundle.weights.each(|at, w| runner.load_one(at, w))?;
        for (i, t) in steer_tables.into_iter().enumerate() {
            runner.load_one(first_steer + i as u32, &Weight::Floats(t))?;
        }
        let ple = bundle.ple.map(PleStore::open).transpose()?;

        if ranks.rank() != 0 {
            let ctrl = control.ok_or("worker rank missing control transport")?;
            return worker_loop(runner, ctrl, ple, entry, hidden, &steer_slots);
        }

        let tok = Hf::open_dir(&o.model)?;
        let chat_cfg = bundle
            .chat
            .as_ref()
            .map(|c| ChatSettings::read(&c.dir, &c.text))
            .transpose()?;
        let mut eos_ids = Vec::new();
        if let Some(eos) = chat_cfg.as_ref().and_then(|s| s.eos_token.as_deref())
            && let Some(id) = tok.id(eos)
        {
            eos_ids.push(id);
        }
        if let Some(eos) = chat_cfg.as_ref().and_then(|s| s.templated_eos())
            && let Some(id) = tok.id(eos)
            && !eos_ids.contains(&id)
        {
            eos_ids.push(id);
        }
        let chat_sha = chat_cfg
            .and_then(|s| s.source)
            .map(|s| sha256_hex(s.as_bytes()));
        let chat = bundle
            .chat
            .as_ref()
            .map(|c| Template::from_config(&c.dir, &c.text))
            .transpose()?
            .flatten();
        let config = bundle
            .config
            .as_deref()
            .map(serde_json::from_str::<Value>)
            .transpose()?;
        let weight_set = config
            .as_ref()
            .and_then(|v| v.get("weight_set")?.as_str())
            .map(str::to_string);
        let model_name = o
            .model
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();

        let host = self.host.unwrap_or_else(|| "0.0.0.0".into());
        let port = self.port.unwrap_or(8089) as u16;
        let listener = TcpListener::bind((host.as_str(), port))?;
        eprintln!(
            "steer-probe listening on http://{host}:{port} (L={layers}, H={hidden}, max_len={max_len})"
        );

        let mut state = State {
            runner,
            control,
            ple,
            entry,
            hidden,
            layers,
            indices,
            steer_slots,
            has_logits,
            max_len,
            tok,
            eos_ids,
            chat,
            chat_sha,
            weight_set,
            model_name,
            overlays: overlay_specs,
            next_id: 0,
            loaded_fit: None,
            runs: VecDeque::new(),
            fits: VecDeque::new(),
        };
        for stream in listener.incoming().flatten() {
            handle_http(&mut state, stream);
        }
        Ok(())
    }
}
