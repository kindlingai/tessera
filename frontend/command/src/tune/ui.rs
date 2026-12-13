//! Executive terminal dashboard for `tesserax tune`.

use serde_json::Value;
use std::fmt::Write as _;
use std::io::{IsTerminal, Write};
use std::time::{Duration, Instant};

/// Braille spinner frames for live trial feedback.
const SPINNER: [&str; 8] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"];

/// ANSI styles that collapse to empty strings without color.
#[derive(Clone, Copy)]
struct Palette {
    r: &'static str,
    b: &'static str,
    d: &'static str,
    c: &'static str,
    g: &'static str,
    y: &'static str,
    e: &'static str,
    l: &'static str,
}

impl Palette {
    fn of(on: bool) -> Self {
        if on {
            Self {
                r: "\x1b[0m",
                b: "\x1b[1m",
                d: "\x1b[2m",
                c: "\x1b[36m",
                g: "\x1b[32m",
                y: "\x1b[33m",
                e: "\x1b[31m",
                l: "\x1b[34m",
            }
        } else {
            Self {
                r: "",
                b: "",
                d: "",
                c: "",
                g: "",
                y: "",
                e: "",
                l: "",
            }
        }
    }
}

/// One workload regime tracked on the dashboard.
#[derive(Clone, Debug)]
pub(crate) struct RegimeRow {
    pub title: String,
    pub target: String,
    pub streams: usize,
    pub baseline: f64,
    pub current: f64,
    pub spills: usize,
}

impl RegimeRow {
    fn gain_pct(&self) -> f64 {
        if self.baseline > 0.0 {
            ((self.current - self.baseline) / self.baseline) * 100.0
        } else {
            0.0
        }
    }
}

/// One accepted optimization shown in the wins feed.
#[derive(Clone, Debug)]
pub(crate) struct Win {
    pub regime: String,
    pub plain: String,
    pub detail: String,
    pub gain_pct: f64,
}

/// One precision candidate saved for an offline quality gate.
#[derive(Clone, Debug)]
pub(crate) struct PendingGate {
    pub plain: String,
    pub detail: String,
    pub gain_pct: f64,
}

/// One pipeline stage and its execution state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StageState {
    Pending,
    Active,
    Done,
}

#[derive(Clone, Debug)]
pub(crate) struct StageEntry {
    pub key: String,
    pub title: String,
    pub state: StageState,
}

/// Counts of candidates stopped by safety checks.
#[derive(Clone, Debug, Default)]
pub(crate) struct GuardStats {
    pub parity_enabled: Option<bool>,
    pub spill_blocks: usize,
    pub parity_blocks: usize,
    pub regression_blocks: usize,
}

impl GuardStats {
    fn total_blocks(&self) -> usize {
        self.spill_blocks + self.parity_blocks + self.regression_blocks
    }
}

/// Live executive dashboard state and terminal writer.
pub(crate) struct Dashboard {
    tty: bool,
    color: bool,
    width: usize,
    started: Instant,
    drawn_lines: usize,
    tick: usize,
    pub model: String,
    pub device: String,
    pub ranked: bool,
    pub drafted: bool,
    pub output_path: Option<String>,
    pub now_action: String,
    pub now_detail: String,
    pub regimes: Vec<RegimeRow>,
    pub stages: Vec<StageEntry>,
    pub active_regime: usize,
    pub evaluated: usize,
    pub skipped: usize,
    pub max_trials: Option<usize>,
    pub wins: Vec<Win>,
    pub pending: Vec<PendingGate>,
    pub guards: GuardStats,
    pub finished: bool,
    pub final_saved: Option<String>,
}

impl Dashboard {
    /// Connects to stderr, enabling live redraw only on a terminal.
    pub(crate) fn stdio() -> Self {
        let tty = std::io::stderr().is_terminal();
        Self::new(tty, tty, 88)
    }

    /// Creates a dashboard with explicit display settings.
    pub(crate) fn new(tty: bool, color: bool, width: usize) -> Self {
        Self {
            tty,
            color,
            width: width.clamp(72, 120),
            started: Instant::now(),
            drawn_lines: 0,
            tick: 0,
            model: String::new(),
            device: String::new(),
            ranked: false,
            drafted: false,
            output_path: None,
            now_action: "Initializing hardware profile".into(),
            now_detail: String::new(),
            regimes: Vec::new(),
            stages: Vec::new(),
            active_regime: 0,
            evaluated: 0,
            skipped: 0,
            max_trials: None,
            wins: Vec::new(),
            pending: Vec::new(),
            guards: GuardStats::default(),
            finished: false,
            final_saved: None,
        }
    }

    /// Processes one structured event emitted by `search.js`.
    pub(crate) fn handle(&mut self, ev: &Value) {
        let Some(kind) = ev.get("kind").and_then(Value::as_str) else {
            return;
        };
        let log_line = self.apply_event(kind, ev);
        if self.tty {
            if kind == "done" {
                self.flush_final_tty();
            } else {
                self.flush_live_tty();
            }
        } else if let Some(line) = log_line {
            let mut out = std::io::stderr().lock();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        }
    }

    /// Updates state and returns an optional non-TTY summary line.
    pub(crate) fn apply_event(&mut self, kind: &str, ev: &Value) -> Option<String> {
        self.tick = self.tick.wrapping_add(1);
        match kind {
            "init" => self.on_init(ev),
            "phase" => self.on_phase(ev),
            "baseline" => self.on_baseline(ev),
            "parity" => {
                self.guards.parity_enabled = ev.get("enabled").and_then(Value::as_bool);
                None
            }
            "stage_start" => self.on_stage_start(ev),
            "stage_done" => self.on_stage_done(ev),
            "regime" => self.on_regime(ev),
            "trying" => self.on_trying(ev),
            "trial" => self.on_trial(ev),
            "done" => self.on_done(ev),
            _ => None,
        }
    }

    fn on_init(&mut self, ev: &Value) -> Option<String> {
        self.model = str_field(ev, "model");
        self.device = str_field(ev, "device");
        self.ranked = ev.get("ranked").and_then(Value::as_bool).unwrap_or(false);
        self.output_path = ev.get("output").and_then(Value::as_str).map(String::from);
        self.max_trials = ev
            .get("max_trials")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        self.regimes = parse_regimes(ev.get("regimes"));
        self.stages = build_stages(ev.get("stages"));
        let target = self
            .output_path
            .as_deref()
            .unwrap_or("stdout (no --output)");
        Some(format!(
            "[autotune] {} on {} | {} workload(s) | target: {target}",
            self.model,
            self.device,
            self.regimes.len()
        ))
    }

    fn on_phase(&mut self, ev: &Value) -> Option<String> {
        let name = str_field(ev, "name");
        self.now_action = str_field(ev, "detail");
        self.now_detail.clear();
        if name == "baseline" || name == "final" {
            self.set_stage(&name, StageState::Active);
        }
        None
    }

    fn on_baseline(&mut self, ev: &Value) -> Option<String> {
        self.drafted = ev.get("drafted").and_then(Value::as_bool).unwrap_or(false);
        self.set_stage("baseline", StageState::Done);
        if let Some(arr) = ev.get("regimes").and_then(Value::as_array) {
            for (i, item) in arr.iter().enumerate() {
                if let Some(r) = self.regimes.get_mut(i) {
                    r.baseline = f64_field(item, "score");
                    r.current = r.baseline;
                    r.spills = u64_field(item, "spills") as usize;
                }
            }
        }
        let parts: Vec<String> = self
            .regimes
            .iter()
            .map(|r| format!("{} {:.1} tok/s", r.title, r.baseline))
            .collect();
        Some(format!("[baseline] {}", parts.join(" | ")))
    }

    fn on_stage_start(&mut self, ev: &Value) -> Option<String> {
        let stage = str_field(ev, "stage");
        self.active_regime = u64_field(ev, "regime_index") as usize;
        self.set_stage(&stage, StageState::Active);
        let title = friendly_stage(&stage);
        self.now_action = format!("Starting {title}");
        self.now_detail.clear();
        Some(format!("[stage] {title}"))
    }

    fn on_stage_done(&mut self, ev: &Value) -> Option<String> {
        let stage = str_field(ev, "stage");
        self.set_stage(&stage, StageState::Done);
        let title = friendly_stage(&stage);
        Some(format!(
            "[stage done] {title}: {} win(s) from {} tested ({} skipped)",
            u64_field(ev, "kept"),
            u64_field(ev, "evaluated"),
            u64_field(ev, "skipped")
        ))
    }

    fn on_regime(&mut self, ev: &Value) -> Option<String> {
        self.active_regime = u64_field(ev, "regime_index") as usize;
        if let Some(r) = self.regimes.get(self.active_regime) {
            self.now_action = format!("Tuning kernel shapes for {}", r.title);
        }
        None
    }

    fn on_trying(&mut self, ev: &Value) -> Option<String> {
        let knob = str_field(ev, "knob");
        let value = fmt_value(ev.get("value"));
        let idx = u64_field(ev, "regime_index") as usize;
        self.active_regime = idx;
        self.evaluated = u64_field(ev, "evaluated") as usize;
        self.skipped = u64_field(ev, "skipped") as usize;
        let (plain, detail) = friendly_change(&knob, &value);
        let reg = self
            .regimes
            .get(idx)
            .map(|r| r.title.as_str())
            .unwrap_or("workload");
        self.now_action = format!("{plain} for {reg}");
        self.now_detail = detail;
        None
    }

    fn on_trial(&mut self, ev: &Value) -> Option<String> {
        let status = str_field(ev, "status");
        let knob = str_field(ev, "knob");
        let value = fmt_value(ev.get("value"));
        let idx = u64_field(ev, "regime_index") as usize;
        let gain = f64_field(ev, "gain_pct");

        match status.as_str() {
            "noop" | "fallback" | "invalid" => {
                self.skipped += 1;
                return None;
            }
            "spill" => self.guards.spill_blocks += 1,
            "parity" => self.guards.parity_blocks += 1,
            "quality" => {
                self.guards.parity_blocks += 1;
                let (plain, detail) = friendly_change(&knob, &value);
                self.pending.push(PendingGate {
                    plain,
                    detail,
                    gain_pct: gain,
                });
            }
            "regression" => self.guards.regression_blocks += 1,
            _ => {}
        }

        if let Some(scores) = ev.get("scores").and_then(Value::as_array) {
            for (i, s) in scores.iter().enumerate() {
                if let (Some(v), Some(r)) = (s.as_f64(), self.regimes.get_mut(i))
                    && v > 0.0
                {
                    r.current = v;
                }
            }
        }

        if status == "accepted" {
            let tag = self
                .regimes
                .get(idx)
                .map(short_tag)
                .unwrap_or_else(|| "ALL".into());
            let (plain, detail) = friendly_change(&knob, &value);
            self.wins.push(Win {
                regime: tag.clone(),
                plain: plain.clone(),
                detail: detail.clone(),
                gain_pct: gain,
            });
            return Some(format!("[win +{gain:.2}%] {plain} ({detail}) [{tag}]"));
        }
        None
    }

    fn on_done(&mut self, ev: &Value) -> Option<String> {
        self.finished = true;
        self.set_stage("final", StageState::Done);
        self.evaluated = u64_field(ev, "evaluated") as usize;
        self.skipped = u64_field(ev, "skipped") as usize;
        self.final_saved = ev.get("saved").and_then(Value::as_str).map(String::from);
        if let Some(card) = ev.get("scorecard").and_then(Value::as_array) {
            for (i, row) in card.iter().enumerate() {
                if let Some(r) = self.regimes.get_mut(i) {
                    r.baseline = f64_field(row, "before");
                    r.current = f64_field(row, "after");
                    r.spills = u64_field(row, "spills_after") as usize;
                }
            }
        }
        Some(self.render_summary(self.width, false))
    }

    fn set_stage(&mut self, key: &str, state: StageState) {
        for s in &mut self.stages {
            if s.key == key {
                s.state = state.clone();
            } else if state == StageState::Active && s.state == StageState::Active {
                s.state = StageState::Done;
            }
        }
    }

    fn flush_live_tty(&mut self) {
        let frame = self.render_frame(self.width, self.color, self.started.elapsed());
        let mut out = std::io::stderr().lock();
        if self.drawn_lines > 0 {
            let _ = write!(out, "\x1b[{}A\r\x1b[J", self.drawn_lines);
        }
        let _ = write!(out, "{frame}");
        let _ = out.flush();
        self.drawn_lines = frame.lines().count();
    }

    fn flush_final_tty(&mut self) {
        let summary = self.render_summary(self.width, self.color);
        let mut out = std::io::stderr().lock();
        if self.drawn_lines > 0 {
            let _ = write!(out, "\x1b[{}A\r\x1b[J", self.drawn_lines);
            self.drawn_lines = 0;
        }
        let _ = writeln!(out, "{summary}");
        let _ = out.flush();
    }

    /// Renders one live executive dashboard frame.
    pub(crate) fn render_frame(&self, width: usize, color: bool, elapsed: Duration) -> String {
        let p = Palette::of(color);
        let inner = width.clamp(72, 112) - 2;
        let mut out = String::new();
        let status = if self.finished {
            format!("{}✓ COMPLETE{}", p.g, p.r)
        } else {
            format!("{}● TUNING{}", p.c, p.r)
        };
        let right = format!("{}{} elapsed{}", p.d, fmt_elapsed(elapsed), p.r);
        self.push_header(&mut out, inner, p.c, &status, &right, p);

        let _ = writeln!(out, "\n {}SPEEDUP SO FAR{}", p.b, p.r);
        if self.regimes.is_empty() {
            let _ = writeln!(out, " {}Measuring baseline workloads...{}", p.d, p.r);
        } else {
            for r in &self.regimes {
                push_regime(&mut out, r, p);
            }
        }

        let _ = writeln!(
            out,
            "\n {}SAFETY GUARDS{}  {}",
            p.b,
            p.r,
            format_guards(&self.guards, p)
        );
        let _ = writeln!(
            out,
            "\n {}PIPELINE{}  {}",
            p.b,
            p.r,
            format_pipeline(&self.stages, p)
        );

        let (frac, pct) = self.progress_fraction();
        let bar = render_bar(frac, 24, p.c, p);
        let pace = self.pace_summary(elapsed);
        let _ = writeln!(
            out,
            " {}PROGRESS{}  {bar}  {pct}  {}{pace}{}",
            p.b, p.r, p.d, p.r
        );

        let spin = SPINNER[self.tick % SPINNER.len()];
        let detail = if self.now_detail.is_empty() {
            String::new()
        } else {
            format!("  {}({}){}", p.d, self.now_detail, p.r)
        };
        let _ = writeln!(
            out,
            " {}NOW{}       {}{spin}{} {}{detail}",
            p.b,
            p.r,
            p.c,
            p.r,
            truncate(&self.now_action, inner.saturating_sub(20))
        );

        let _ = writeln!(out, "\n {}WINS LOCKED IN ({}){}", p.b, self.wins.len(), p.r);
        if self.wins.is_empty() {
            let _ = writeln!(
                out,
                " {}Searching for verified speedups above +0.5%...{}",
                p.d, p.r
            );
        } else {
            let start = self.wins.len().saturating_sub(5);
            push_wins(&mut out, &self.wins[start..], p);
        }
        out
    }

    /// Renders the final executive summary card when tuning finishes.
    pub(crate) fn render_summary(&self, width: usize, color: bool) -> String {
        let p = Palette::of(color);
        let inner = width.clamp(72, 112) - 2;
        let mut out = String::new();
        let status = format!("{}✓ COMPLETE{}", p.g, p.r);
        let right = format!(
            "{}{} · {} wins / {} tested{}",
            p.d,
            fmt_elapsed(self.started.elapsed()),
            self.wins.len(),
            self.evaluated,
            p.r
        );
        self.push_header(&mut out, inner, p.g, &status, &right, p);

        let _ = writeln!(out, "\n {}EXECUTIVE SCORECARD{}", p.b, p.r);
        for r in &self.regimes {
            push_regime(&mut out, r, p);
        }
        let _ = writeln!(
            out,
            "\n {}SAFETY GUARDS{}  {}",
            p.b,
            p.r,
            format_guards(&self.guards, p)
        );

        if self.wins.is_empty() {
            let _ = writeln!(
                out,
                "\n {}RESULT{}  Default recipe stayed optimal across {} tested ({} skipped).",
                p.b, p.r, self.evaluated, self.skipped
            );
        } else {
            let _ = writeln!(
                out,
                "\n {}CHANGES APPLIED ({}){}",
                p.b,
                self.wins.len(),
                p.r
            );
            let mut ranked = self.wins.clone();
            ranked.sort_by(|a, b| b.gain_pct.total_cmp(&a.gain_pct));
            push_wins(&mut out, &ranked[..ranked.len().min(10)], p);
            if ranked.len() > 10 {
                let _ = writeln!(
                    out,
                    " {}... and {} more smaller gains applied{}",
                    p.d,
                    ranked.len() - 10,
                    p.r
                );
            }
        }

        if !self.pending.is_empty() {
            let _ = writeln!(
                out,
                "\n {}NEEDS QUALITY GATE ({}){}",
                p.y,
                self.pending.len(),
                p.r
            );
            for item in &self.pending {
                let _ = writeln!(
                    out,
                    " {}+{:>5.1}%{}  {} {}({}): run KL/quality check before shipping{}",
                    p.y, item.gain_pct, p.r, item.plain, p.d, item.detail, p.r
                );
            }
        }

        let _ = write!(out, "\n {}RECIPE{}", p.b, p.r);
        if let Some(path) = &self.final_saved {
            let _ = writeln!(out, "  {}✓ Saved finished recipe to {path}{}", p.g, p.r);
        } else {
            let _ = writeln!(
                out,
                "  {}Preview run (pass --output recipe.toml to save to disk){}",
                p.d, p.r
            );
        }
        let _ = writeln!(
            out,
            " {}NEXT{}    Gate weight precision, KV capacity, and sampling separately. Pass {}--verbose{} for raw kernel tables.",
            p.d, p.r, p.c, p.r
        );
        out
    }

    fn push_header(
        &self,
        out: &mut String,
        inner: usize,
        accent: &str,
        status: &str,
        right: &str,
        p: Palette,
    ) {
        let left = format!("{}{accent}TESSERA AUTOTUNE{}   {status}", p.b, p.r);
        let meta = self.header_meta();
        let shown = truncate(&meta, inner.saturating_sub(2));
        let top_pad = inner.saturating_sub(visible_len(&left) + visible_len(right) + 2);
        let sub_pad = inner.saturating_sub(visible_len(&shown) + 2);
        let _ = writeln!(out, "{accent}╭{}╮{}", "─".repeat(inner), p.r);
        let _ = writeln!(
            out,
            "{accent}│{} {left}{}{right} {accent}│{}",
            p.r,
            " ".repeat(top_pad),
            p.r
        );
        let _ = writeln!(
            out,
            "{accent}│{} {}{shown}{}{} {accent}│{}",
            p.r,
            p.d,
            p.r,
            " ".repeat(sub_pad),
            p.r
        );
        let _ = writeln!(out, "{accent}╰{}╯{}", "─".repeat(inner), p.r);
    }

    fn header_meta(&self) -> String {
        let mut parts = Vec::new();
        if !self.model.is_empty() {
            parts.push(self.model.clone());
        }
        if !self.device.is_empty() {
            parts.push(self.device.clone());
        }
        if self.ranked {
            parts.push("Multi-GPU".into());
        }
        if self.drafted {
            parts.push("Speculative Drafter".into());
        }
        if let Some(path) = &self.output_path {
            parts.push(format!("-> {path}"));
        }
        parts.join(" · ")
    }

    fn progress_fraction(&self) -> (f64, String) {
        if self.finished {
            return (1.0, "100%".into());
        }
        if let Some(max) = self.max_trials
            && max > 0
        {
            let f = (self.evaluated as f64 / max as f64).clamp(0.0, 0.99);
            return (f, format!("{:>3.0}%", f * 100.0));
        }
        if self.stages.is_empty() {
            return (0.0, "  0%".into());
        }
        let done = self
            .stages
            .iter()
            .filter(|s| s.state == StageState::Done)
            .count() as f64;
        let active = self
            .stages
            .iter()
            .filter(|s| s.state == StageState::Active)
            .count() as f64;
        let f = ((done + active * 0.5) / self.stages.len() as f64).clamp(0.0, 0.99);
        (f, format!("{:>3.0}%", f * 100.0))
    }

    fn pace_summary(&self, elapsed: Duration) -> String {
        let mut bits = vec![
            format!("{} tested", self.evaluated),
            format!("{} skipped", self.skipped),
            format!("{} wins", self.wins.len()),
        ];
        if self.evaluated > 0 {
            let per = elapsed.as_secs_f64() / self.evaluated as f64;
            bits.push(format!("{per:.1}s/trial"));
            if let Some(max) = self.max_trials
                && max > self.evaluated
            {
                let rem = Duration::from_secs_f64(per * (max - self.evaluated) as f64);
                bits.push(format!("ETA ~{}", fmt_elapsed(rem)));
            }
        }
        bits.join(" · ")
    }
}

/// Converts a raw stage key into plain executive English.
pub(crate) fn friendly_stage(stage: &str) -> &'static str {
    match stage {
        "baseline" => "Baseline",
        "rules" => "Kernel Selection",
        "launch" => "GPU Scheduling",
        "shape" => "Kernel Shapes",
        "engine" => "Runtime Engine",
        "kept" => "KV Cache",
        "draft" => "Drafter",
        "final" => "Final Check",
        _ => "Tuning",
    }
}

/// Converts a workload regime into a plain-English label.
pub(crate) fn friendly_regime(target: &str, streams: usize, prompt_tokens: usize) -> String {
    if target == "prefill" {
        if prompt_tokens >= 1024 && prompt_tokens.is_multiple_of(1024) {
            format!("Prompt Speed ({}K)", prompt_tokens / 1024)
        } else {
            format!("Prompt Speed ({prompt_tokens} tok)")
        }
    } else if streams == 1 {
        "Single-User Reply (C1)".into()
    } else {
        format!("Multi-User Throughput (C{streams})")
    }
}

/// Converts an internal knob into plain English and compact tag.
pub(crate) fn friendly_change(knob: &str, value: &str) -> (String, String) {
    let base = knob.split(',').next().unwrap_or(knob);
    let compact = format!("{base}={value}");
    let plain = match base {
        "barred" => format!("Bypassed slower kernel {value}"),
        "favor" => format!("Prioritized faster kernel {value}"),
        "launch.pdl" => format!("{} GPU kernel launch overlap", toggle_verb(value)),
        "launch.graphs" => format!("{} CUDA graph capture", toggle_verb(value)),
        "compute" => format!("Tested {value} math precision mode"),
        "kv_dtype" => format!("Tested {value} KV cache precision"),
        _ => match base.split_once(':') {
            Some((k, "warps")) => format!("Tuned GPU warp count on {k}"),
            Some((k, "splits" | "fc1_split_k" | "split_k")) => {
                format!("Tuned parallel splits on {k}")
            }
            Some((k, "min_blocks" | "fp8_min_blocks")) => format!("Tuned GPU occupancy on {k}"),
            Some((k, "bm" | "bn" | "bk" | "tile_rows" | "rtile")) => {
                format!("Tuned tile geometry on {k}")
            }
            Some((k, "unroll")) => format!("Tuned inner loop unroll on {k}"),
            Some((k, "evict" | "load_hint")) => format!("Tuned GPU cache hint on {k}"),
            Some((k, param)) if k.starts_with("draft.") => {
                format!("Tuned drafter parameter {param}")
            }
            Some((k @ ("batch" | "kv" | "spec"), param)) => {
                format!("Tuned runtime {k} policy ({param})")
            }
            Some(("ranks" | "arx_sum" | "grid_sum" | "p2p_sum", param)) => {
                format!("Tuned multi-GPU sync ({param})")
            }
            Some((k, param)) => format!("Tuned {param} on {k}"),
            None => format!("Tuned {base}"),
        },
    };
    (plain, compact)
}

fn toggle_verb(value: &str) -> &'static str {
    if value == "false" {
        "Disabled"
    } else {
        "Enabled"
    }
}

fn short_tag(r: &RegimeRow) -> String {
    if r.target == "prefill" {
        "PREFILL".into()
    } else {
        format!("C{}", r.streams)
    }
}

fn parse_regimes(val: Option<&Value>) -> Vec<RegimeRow> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| {
            let target = str_field(item, "target");
            let streams = u64_field(item, "streams") as usize;
            let prompt_tokens = u64_field(item, "prompt_tokens") as usize;
            RegimeRow {
                title: friendly_regime(&target, streams, prompt_tokens),
                target,
                streams,
                baseline: 0.0,
                current: 0.0,
                spills: 0,
            }
        })
        .collect()
}

fn build_stages(val: Option<&Value>) -> Vec<StageEntry> {
    let mut out = vec![StageEntry {
        key: "baseline".into(),
        title: friendly_stage("baseline").into(),
        state: StageState::Pending,
    }];
    if let Some(arr) = val.and_then(Value::as_array) {
        for s in arr.iter().filter_map(Value::as_str) {
            out.push(StageEntry {
                key: s.into(),
                title: friendly_stage(s).into(),
                state: StageState::Pending,
            });
        }
    }
    out.push(StageEntry {
        key: "final".into(),
        title: friendly_stage("final").into(),
        state: StageState::Pending,
    });
    out
}

fn push_regime(out: &mut String, r: &RegimeRow, p: Palette) {
    let gain = r.gain_pct();
    let (tone, sign) = if gain >= 0.5 {
        (p.g, "+")
    } else if gain <= -0.5 {
        (p.e, "")
    } else {
        (p.d, "+")
    };
    let bar = render_bar((gain.max(0.0) / 15.0).clamp(0.0, 1.0), 12, tone, p);
    let spills = if r.spills == 0 {
        format!("{}0 spills{}", p.d, p.r)
    } else {
        format!("{}{} spills{}", p.y, r.spills, p.r)
    };
    let _ = writeln!(
        out,
        " {:<26} {:>7.1} -> {:>7.1} tok/s  {bar} {tone}{sign}{:>5.1}%{}  {spills}",
        truncate(&r.title, 26),
        r.baseline,
        r.current,
        gain,
        p.r
    );
}

fn push_wins(out: &mut String, wins: &[Win], p: Palette) {
    for win in wins {
        let _ = writeln!(
            out,
            " {}+{:>5.1}%{}  {} {}({}){} {}[{}]{}",
            p.g, win.gain_pct, p.r, win.plain, p.d, win.detail, p.r, p.l, win.regime, p.r
        );
    }
}

fn format_guards(g: &GuardStats, p: Palette) -> String {
    let parity = match g.parity_enabled {
        Some(true) => format!("{}✓ Exact Output Parity{}", p.g, p.r),
        Some(false) => format!("{}○ Parity Guard Off{}", p.y, p.r),
        None => format!("{}· Parity Pending{}", p.d, p.r),
    };
    let spills = format!("{}✓ Zero New Spills{}", p.g, p.r);
    let blocked = g.total_blocks();
    let stops = if blocked == 0 {
        format!("{}0 blocked{}", p.d, p.r)
    } else {
        format!(
            "{}{} blocked ({} spill, {} parity, {} guard){}",
            p.y, blocked, g.spill_blocks, g.parity_blocks, g.regression_blocks, p.r
        )
    };
    format!("{parity}   {spills}   {stops}")
}

fn format_pipeline(stages: &[StageEntry], p: Palette) -> String {
    stages
        .iter()
        .map(|s| match s.state {
            StageState::Done => format!("{}[✓] {}{}", p.g, s.title, p.r),
            StageState::Active => format!("{}{}[▶] {}{}", p.b, p.c, s.title, p.r),
            StageState::Pending => format!("{}[ ] {}{}", p.d, s.title, p.r),
        })
        .collect::<Vec<_>>()
        .join(" -> ")
}

fn render_bar(frac: f64, slots: usize, fill_color: &str, p: Palette) -> String {
    let filled = ((frac.clamp(0.0, 1.0) * slots as f64).round() as usize).min(slots);
    let empty = slots - filled;
    format!(
        "{fill_color}{}{}{}{}",
        "█".repeat(filled),
        p.d,
        "░".repeat(empty),
        p.r
    )
}

fn visible_len(s: &str) -> usize {
    let mut n = 0;
    let mut esc = false;
    for ch in s.chars() {
        if esc {
            esc = ch != 'm';
            continue;
        }
        if ch == '\x1b' {
            esc = true;
            continue;
        }
        n += 1;
    }
    n
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars || max_chars < 4 {
        return s.to_string();
    }
    let head: String = s.chars().take(max_chars - 3).collect();
    format!("{head}...")
}

fn fmt_elapsed(d: Duration) -> String {
    let total = d.as_secs();
    match (total / 3600, (total % 3600) / 60, total % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, s) => format!("{m}m{s:02}s"),
        (h, m, _) => format!("{h}h{m:02}m"),
    }
}

fn str_field(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .into()
}

fn f64_field(v: &Value, key: &str) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}

fn u64_field(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn fmt_value(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}
