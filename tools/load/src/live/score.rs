//! Turns server events into per-turn latencies.

use super::wer::words;
use serde::Serialize;
use serde_json::Value;

/// A user turn on the run clock, in ms.
#[derive(Debug, Clone, Copy)]
pub struct Anchor {
    /// Audio position of the first voiced sample.
    pub audio_start_ms: f64,
    /// Audio position just past the last voiced sample.
    pub audio_end_ms: f64,
    /// Send completion of the chunk with the first voiced sample.
    pub first_ms: f64,
    /// Send completion of the chunk with the last voiced sample.
    pub last_ms: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Delta(String),
    Completed(String),
    Stopped,
    /// Decoded bytes of one reply audio chunk.
    Audio(usize),
    Done,
    Error(String),
}

/// A server event and its receipt time.
#[derive(Debug, Clone)]
pub struct Seen {
    pub at_ms: f64,
    pub event: Event,
}

/// Reads timed events. Others return `None`.
pub(super) fn parse_event(v: &Value) -> Option<Event> {
    let text = |key: &str| {
        v.get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    match v.get("type")?.as_str()? {
        "conversation.item.input_audio_transcription.delta" => Some(Event::Delta(text("delta"))),
        "conversation.item.input_audio_transcription.completed" => {
            Some(Event::Completed(text("transcript")))
        }
        "input_audio_buffer.speech_stopped" => Some(Event::Stopped),
        "response.output_audio.delta" | "response.audio.delta" => {
            let b64 = text("delta");
            let pad = b64.bytes().rev().take_while(|&b| b == b'=').count();
            Some(Event::Audio((b64.len() / 4 * 3).saturating_sub(pad)))
        }
        "response.done" => Some(Event::Done),
        "error" => Some(Event::Error(
            v.pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("error event")
                .to_string(),
        )),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnReport {
    pub turn: usize,
    pub audio_start_ms: f64,
    pub audio_end_ms: f64,
    /// Run-clock send completion of the first voiced sample.
    pub first_sent_ms: f64,
    /// Run-clock send completion of the last voiced sample.
    pub last_sent_ms: f64,
    /// First voiced sample sent to first transcript delta.
    pub first_partial_ms: Option<f64>,
    /// Last voiced sample sent to the delta completing the text.
    pub text_complete_ms: Option<f64>,
    /// Last voiced sample sent to the last `speech_stopped`.
    pub speech_stopped_ms: Option<f64>,
    /// Last voiced sample sent to the last `transcription.completed`.
    pub final_ms: Option<f64>,
    /// Last voiced sample sent to first reply audio.
    pub first_audio_ms: Option<f64>,
    /// Last voiced sample sent to the last `response.done`.
    pub response_done_ms: Option<f64>,
    pub audio_bytes: usize,
    pub transcript: String,
    /// All transcript deltas joined.
    pub partial: String,
    /// `no_final` or `no_first_audio`.
    pub error: Option<&'static str>,
    /// More events could still complete this turn.
    #[serde(skip)]
    pub pending: bool,
}

/// The latest turn that had started sending.
fn turn_of(anchors: &[Anchor], at_ms: f64) -> usize {
    anchors
        .iter()
        .rposition(|a| a.first_ms <= at_ms)
        .unwrap_or(0)
}

fn completes(deltas: &[(f64, &str)], transcript: &str) -> Option<f64> {
    let want = words(transcript);
    if want.is_empty() {
        return None;
    }
    let mut have = String::new();
    for (at, text) in deltas {
        have.push_str(text);
        if words(&have) == want {
            return Some(*at);
        }
    }
    None
}

fn turn_report(turn: usize, a: &Anchor, seen: &[&Seen], conversation: bool) -> TurnReport {
    let mut r = TurnReport {
        turn,
        audio_start_ms: a.audio_start_ms,
        audio_end_ms: a.audio_end_ms,
        first_sent_ms: a.first_ms,
        last_sent_ms: a.last_ms,
        first_partial_ms: None,
        text_complete_ms: None,
        speech_stopped_ms: None,
        final_ms: None,
        first_audio_ms: None,
        response_done_ms: None,
        audio_bytes: 0,
        transcript: String::new(),
        partial: String::new(),
        error: None,
        pending: false,
    };
    let mut deltas = Vec::new();
    let mut finals = Vec::new();
    for s in seen {
        let after_last = Some(s.at_ms - a.last_ms);
        match &s.event {
            Event::Delta(t) if !t.trim().is_empty() => {
                r.first_partial_ms.get_or_insert(s.at_ms - a.first_ms);
                r.partial.push_str(t);
                deltas.push((s.at_ms, t.as_str()));
            }
            Event::Completed(t) => {
                r.final_ms = after_last;
                finals.push(t.as_str());
            }
            Event::Stopped => r.speech_stopped_ms = after_last,
            Event::Audio(n) if *n > 0 => {
                r.first_audio_ms.get_or_insert(s.at_ms - a.last_ms);
                r.audio_bytes += n;
            }
            Event::Done => r.response_done_ms = after_last,
            _ => {}
        }
    }
    r.transcript = finals.join(" ");
    r.text_complete_ms = completes(&deltas, &r.transcript).map(|at| at - a.last_ms);
    let no_audio = conversation && r.first_audio_ms.is_none();
    r.pending = r.final_ms.is_none() || (no_audio && r.response_done_ms.is_none());
    r.error = match (r.final_ms, no_audio) {
        (None, _) => Some("no_final"),
        (_, true) => Some("no_first_audio"),
        _ => None,
    };
    r
}

/// One report per turn.
pub fn score(anchors: &[Anchor], seen: &[Seen], conversation: bool) -> Vec<TurnReport> {
    let mut parts: Vec<Vec<&Seen>> = vec![Vec::new(); anchors.len()];
    for s in seen {
        parts[turn_of(anchors, s.at_ms)].push(s);
    }
    let mut out = Vec::with_capacity(anchors.len());
    for (turn, (a, part)) in anchors.iter().zip(&parts).enumerate() {
        out.push(turn_report(turn, a, part, conversation));
    }
    out
}
