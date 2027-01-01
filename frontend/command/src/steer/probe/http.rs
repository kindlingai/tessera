use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use serde::Deserialize;
use serde_json::{Value, json};

use tessera_chat::Message;
use tessera_tasks::Error;

use super::super::math::Stream;
use super::{State, apply_steer_weights, send_steer};

#[derive(Deserialize)]
pub(super) struct TokReq {
    pub(super) messages: Option<Vec<Message>>,
    pub(super) text: Option<String>,
    #[serde(default)]
    pub(super) think: bool,
}

#[derive(Deserialize)]
pub(super) struct RunReq {
    pub(super) tokens: Vec<u32>,
    #[serde(default = "default_top_k")]
    pub(super) top_k_next: usize,
}
fn default_top_k() -> usize {
    12
}

#[derive(Deserialize)]
pub(super) struct GenReq {
    pub(super) prompt: String,
    pub(super) system: Option<String>,
    pub(super) fit_id: Option<u64>,
    pub(super) scale: Option<f32>,
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) think: bool,
    #[serde(default)]
    pub(super) compare_baseline: bool,
}

#[derive(Deserialize)]
pub(super) struct DiffReq {
    pub(super) run_a: u64,
    pub(super) run_b: u64,
    #[serde(default = "default_align")]
    pub(super) align: String,
    #[serde(default = "default_stream")]
    pub(super) stream: String,
    pub(super) fit_id: Option<u64>,
}
fn default_align() -> String {
    "end".into()
}
fn default_stream() -> String {
    "combined".into()
}

#[derive(Deserialize)]
pub(super) struct InspectReq {
    pub(super) run_a: u64,
    pub(super) run_b: u64,
    pub(super) tok_a: usize,
    pub(super) tok_b: usize,
    pub(super) layer: usize,
    #[serde(default = "default_dims")]
    pub(super) top_k: usize,
    #[serde(default = "default_stream")]
    pub(super) stream: String,
    #[serde(default)]
    pub(super) include_align: bool,
    #[serde(default)]
    pub(super) include_layers: bool,
}
fn default_dims() -> usize {
    24
}

#[derive(Deserialize)]
pub(super) struct FitItem {
    pub(super) run_a: u64,
    pub(super) span_a: [usize; 2],
    pub(super) run_b: u64,
    pub(super) span_b: [usize; 2],
}

#[derive(Deserialize)]
pub(super) struct FitReq {
    pub(super) items: Vec<FitItem>,
    pub(super) mode: Option<String>,
    pub(super) scope: Option<String>,
    pub(super) stream: Option<String>,
    pub(super) anchor: Option<bool>,
    pub(super) strength: Option<f64>,
    pub(super) layer_start: Option<usize>,
    pub(super) layer_end: Option<usize>,
    pub(super) top_k: Option<usize>,
    pub(super) svd_rank: Option<usize>,
}

#[derive(Deserialize)]
pub(super) struct AlgebraReq {
    pub(super) op: String,
    pub(super) fit_a: u64,
    pub(super) fit_b: u64,
    pub(super) wa: Option<f64>,
    pub(super) wb: Option<f64>,
}

#[derive(Deserialize)]
pub(super) struct SpanMeanReq {
    pub(super) run_id: u64,
    pub(super) span: [usize; 2],
    #[serde(default = "default_stream")]
    pub(super) stream: String,
}

#[derive(Deserialize)]
pub(super) struct ExportReq {
    pub(super) fit_id: u64,
    pub(super) profile_name: String,
    pub(super) base_manifest: Option<String>,
}

#[derive(Deserialize)]
pub(super) struct PackReq {
    pub(super) fit_id: u64,
    pub(super) profile_name: String,
    pub(super) out_path: String,
    pub(super) base_manifest: Option<String>,
}

pub(super) fn handle_http(state: &mut State, mut stream: TcpStream) {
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
        ("POST", "/span_mean" | "/v1/steerprobe/span_mean")
    ) {
        let out = serde_json::from_slice::<SpanMeanReq>(&body)
            .map_err(Error::from)
            .and_then(|r| {
                let run = state
                    .runs
                    .iter()
                    .find(|x| x.id == r.run_id)
                    .ok_or_else(|| format!("run_id {} not found", r.run_id))?;
                let stream = Stream::parse(&r.stream);
                let lo = r.span[0].min(run.tokens.len());
                let hi = r.span[1].min(run.tokens.len()).max(lo);
                if lo == hi {
                    return Err("empty token span".into());
                }
                let n = (hi - lo) as f64;
                let h = run.hidden;
                let mut bytes = Vec::with_capacity(run.layers * h * 4);
                for l in 0..run.layers {
                    let mut sum = vec![0.0f64; h];
                    for t in lo..hi {
                        let v = run.vec(t, l, stream);
                        for (s_i, &v_i) in sum.iter_mut().zip(&v) {
                            *s_i += v_i as f64;
                        }
                    }
                    for s_i in sum {
                        bytes.extend_from_slice(&((s_i / n) as f32).to_le_bytes());
                    }
                }
                Ok((run.layers, h, hi - lo, bytes))
            });
        match out {
            Ok((layers, hidden, n_tok, bytes)) => {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nX-Layers: {layers}\r\nX-Hidden: {hidden}\r\nX-Tokens: {n_tok}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
    if matches!(
        (method, path),
        ("POST", "/load_vector" | "/v1/steerprobe/load_vector")
    ) {
        let out: Result<Value, Error> = (|| {
            if body.len() < 9 {
                return Err("load_vector body too short".into());
            }
            let mode_code = body[0] as f32;
            let count = u32::from_le_bytes(body[1..5].try_into().unwrap()) as usize;
            let h = u32::from_le_bytes(body[5..9].try_into().unwrap()) as usize;
            if h != state.hidden {
                return Err(format!("hidden mismatch: got {h}, want {}", state.hidden).into());
            }
            let stride = 8 + h * 4;
            if body.len() < 9 + count * stride {
                return Err("truncated load_vector payload".into());
            }
            let mut layers = Vec::with_capacity(count);
            let mut alphas = Vec::with_capacity(count);
            let mut dirs = Vec::with_capacity(count);
            let mut off = 9usize;
            for _ in 0..count {
                let layer = u32::from_le_bytes(body[off..off + 4].try_into().unwrap());
                let alpha = f32::from_le_bytes(body[off + 4..off + 8].try_into().unwrap());
                off += 8;
                let mut dir = Vec::with_capacity(h);
                for &chunk in body[off..off + h * 4].as_chunks::<4>().0 {
                    dir.push(f32::from_le_bytes(chunk));
                }
                off += h * 4;
                layers.push(layer);
                alphas.push(alpha);
                dirs.push(dir);
            }
            send_steer(&mut state.control, mode_code, &layers, &alphas, &dirs)?;
            apply_steer_weights(
                &mut state.runner,
                &state.steer_slots,
                h,
                mode_code,
                &layers,
                &alphas,
                &dirs,
            )?;
            state.loaded_fit = None;
            Ok(json!({ "ok": true, "layers": count }))
        })();
        let (code, body_out) = match out {
            Ok(v) => ("200 OK", serde_json::to_vec(&v).unwrap_or_default()),
            Err(e) => (
                "400 Bad Request",
                serde_json::to_vec(&json!({"error": e.to_string()})).unwrap_or_default(),
            ),
        };
        let hdr = format!(
            "HTTP/1.1 {code}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_out.len()
        );
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.write_all(&body_out);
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
