//! Pluggable KV page filters: built-in presets and QuickJS JS/TS scripts.

use serde_json::{Value, json};
use std::path::Path;
use std::sync::mpsc;
use std::thread;
use tessera_engine::kv::{FilterContext, KvFilter, PageAction, Preset, SpanKind, TokenSpan};
use tessera_script::{Limits, Script};

/// Resource limits for one JS/TS KV filter invocation.
const FILTER_LIMITS: Limits = Limits {
    memory: 32 << 20,
    fuel: 1 << 24,
};

/// JS/TS KV filter running on a dedicated QuickJS thread.
pub(crate) struct ScriptedKvFilter {
    name: String,
    req_tx: mpsc::Sender<Value>,
    rep_rx: mpsc::Receiver<Result<Value, String>>,
    warned: bool,
}

impl ScriptedKvFilter {
    /// Loads a `.js` or `.ts` KV filter plugin from `path`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let source = std::fs::read_to_string(path)
            .map_err(|e| format!("kv filter `{}`: {e}", path.display()))?;
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        Self::from_source(&name, &source)
    }

    /// Loads a JS/TS KV filter module from in-memory `source`.
    pub fn from_source(name: &str, source: &str) -> Result<Self, String> {
        let script_name = name.to_string();
        let src = source.to_string();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let (req_tx, req_rx) = mpsc::channel::<Value>();
        let (rep_tx, rep_rx) = mpsc::channel::<Result<Value, String>>();

        thread::Builder::new()
            .name(format!("kv-filter-{name}"))
            .spawn(move || {
                let mut script = match Script::load(&script_name, &src, FILTER_LIMITS) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = init_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                if !script.has("filter") {
                    let _ =
                        init_tx.send(Err(format!("{script_name}: exports no function `filter`")));
                    return;
                }
                if init_tx.send(Ok(())).is_err() {
                    return;
                }
                while let Ok(ctx) = req_rx.recv() {
                    let res = script
                        .call("filter", &ctx, &mut [])
                        .map_err(|e| e.to_string());
                    if rep_tx.send(res).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("kv filter `{name}`: spawn failed: {e}"))?;

        init_rx
            .recv()
            .map_err(|_| format!("kv filter `{name}`: init thread exited"))??;

        Ok(Self {
            name: name.to_string(),
            req_tx,
            rep_rx,
            warned: false,
        })
    }
}

impl KvFilter for ScriptedKvFilter {
    fn name(&self) -> &str {
        &self.name
    }

    fn filter(&mut self, ctx: &FilterContext) -> Vec<(usize, PageAction)> {
        let payload = context_json(ctx);
        if self.req_tx.send(payload).is_err() {
            return Vec::new();
        }
        let reply = match self.rep_rx.recv() {
            Ok(Ok(val)) => val,
            Ok(Err(e)) => {
                if !self.warned {
                    eprintln!(
                        "kv filter `{}` error (falling back to default): {e}",
                        self.name
                    );
                    self.warned = true;
                }
                return Vec::new();
            }
            Err(_) => return Vec::new(),
        };
        parse_actions(&reply)
    }
}

fn context_json(ctx: &FilterContext) -> Value {
    let pages: Vec<Value> = ctx
        .pages
        .iter()
        .map(|p| {
            json!({
                "idx": p.idx,
                "start_pos": p.start_pos,
                "end_pos": p.end_pos,
                "age_pages": p.age_pages,
                "tier": p.tier,
                "holders": p.holders,
                "shared": p.shared,
                "spans": p.spans.names(),
            })
        })
        .collect();
    json!({
        "slot": ctx.slot,
        "seq_len": ctx.seq_len,
        "page_rows": ctx.page_rows,
        "pressure": {
            "vram_pages": ctx.vram_pages,
            "vram_free": ctx.vram_free,
            "host_pages": ctx.host_pages,
            "host_free": ctx.host_free,
        },
        "pages": pages,
    })
}

fn parse_actions(value: &Value) -> Vec<(usize, PageAction)> {
    let list = value
        .get("actions")
        .and_then(Value::as_array)
        .or_else(|| value.as_array());
    let Some(items) = list else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(page) = item.get("page").and_then(Value::as_u64) else {
            continue;
        };
        let Some(op) = item.get("op").and_then(Value::as_str) else {
            continue;
        };
        let dtype = item.get("dtype").and_then(Value::as_str);
        if let Some(action) = PageAction::parse(op, dtype) {
            out.push((page as usize, action));
        }
    }
    out
}

/// Opens a built-in preset or JS/TS KV filter plugin.
pub fn open_kv_filter(spec: &str) -> Result<Box<dyn KvFilter>, String> {
    let trimmed = spec.trim();
    if let Some(preset) = Preset::parse(trimmed) {
        return Ok(Box::new(preset));
    }
    let path = Path::new(trimmed);
    if path.exists() {
        return Ok(Box::new(ScriptedKvFilter::open(path)?));
    }
    Err(format!(
        "unknown kv filter `{trimmed}` (expected thinking-cold, tool-cold, long-tail, or a .js/.ts file)"
    ))
}

/// Maps rendered chat prompt spans onto approximate token ranges.
pub fn token_spans(prompt: &str, token_count: usize) -> Vec<TokenSpan> {
    tessera_chat::prompt_token_spans(prompt, token_count)
        .into_iter()
        .filter_map(|s| {
            let kind = SpanKind::from_name(s.kind)?;
            Some(TokenSpan::new(s.start, s.end, kind))
        })
        .collect()
}
