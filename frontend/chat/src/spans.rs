//! Semantic span extraction for rendered chat prompts.

/// One half-open range `[start, end)` carrying a semantic span tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptSpan {
    pub start: usize,
    pub end: usize,
    pub kind: &'static str,
}

/// Tag pairs for inline thinking and tool blocks.
const INLINE_PAIRS: [(&str, &str, &str); 7] = [
    ("<think>", "</think>", "thinking"),
    ("<thought>", "</thought>", "thinking"),
    ("<|thought|>", "<|/thought|>", "thinking"),
    ("<tool_call>", "</tool_call>", "tool_call"),
    ("<|tool_call_start|>", "<|tool_call_end|>", "tool_call"),
    ("<tool_response>", "</tool_response>", "tool_result"),
    (
        "<|tool_response_start|>",
        "<|tool_response_end|>",
        "tool_result",
    ),
];

/// Maps a role header word to its canonical span kind.
fn role_kind(role: &str) -> Option<&'static str> {
    match role.trim() {
        "system" | "developer" => Some("system"),
        "user" => Some("user"),
        "assistant" | "model" => Some("assistant"),
        "tool" | "observation" | "ipython" => Some("tool_result"),
        _ => None,
    }
}

/// Finds delimited role spans in `prompt`.
fn role_spans(prompt: &str) -> Vec<PromptSpan> {
    let mut markers: Vec<(usize, usize, Option<&'static str>)> = Vec::new();
    // ChatML: <|im_start|>role\n ... <|im_end|>
    let mut pos = 0;
    while let Some(rel) = prompt[pos..].find("<|im_start|>") {
        let start = pos + rel;
        let after = start + "<|im_start|>".len();
        let line_end = prompt[after..]
            .find('\n')
            .map_or(prompt.len(), |n| after + n);
        if let Some(kind) = role_kind(&prompt[after..line_end]) {
            markers.push((start, after, Some(kind)));
        }
        pos = after;
    }
    pos = 0;
    while let Some(rel) = prompt[pos..].find("<|im_end|>") {
        let start = pos + rel;
        markers.push((start, start + "<|im_end|>".len(), None));
        pos = start + "<|im_end|>".len();
    }
    // GLM markers: <|system|>, <|user|>, <|assistant|>, <|observation|>
    for (tok, kind) in [
        ("<|system|>", Some("system")),
        ("<|user|>", Some("user")),
        ("<|assistant|>", Some("assistant")),
        ("<|observation|>", Some("tool_result")),
    ] {
        let mut p = 0;
        while let Some(rel) = prompt[p..].find(tok) {
            let s = p + rel;
            markers.push((s, s + tok.len(), kind));
            p = s + tok.len();
        }
    }
    // Llama 3: <|start_header_id|>role<|end_header_id|> ... <|eot_id|>
    pos = 0;
    while let Some(rel) = prompt[pos..].find("<|start_header_id|>") {
        let start = pos + rel;
        let after = start + "<|start_header_id|>".len();
        if let Some(end_rel) = prompt[after..].find("<|end_header_id|>") {
            if let Some(kind) = role_kind(&prompt[after..after + end_rel]) {
                markers.push((
                    start,
                    after + end_rel + "<|end_header_id|>".len(),
                    Some(kind),
                ));
            }
            pos = after + end_rel + "<|end_header_id|>".len();
        } else {
            break;
        }
    }
    pos = 0;
    while let Some(rel) = prompt[pos..].find("<|eot_id|>") {
        let start = pos + rel;
        markers.push((start, start + "<|eot_id|>".len(), None));
        pos = start + "<|eot_id|>".len();
    }
    markers.sort_by_key(|m| m.0);

    let mut out = Vec::new();
    let mut cur: Option<(usize, &'static str)> = None;
    for (start, end, kind) in markers {
        if let Some((c_start, c_kind)) = cur.take() {
            let stop = if kind.is_none() { end } else { start };
            if c_start < stop {
                out.push(PromptSpan {
                    start: c_start,
                    end: stop,
                    kind: c_kind,
                });
            }
        }
        if let Some(k) = kind {
            cur = Some((start, k));
        }
    }
    if let Some((c_start, c_kind)) = cur
        && c_start < prompt.len()
    {
        out.push(PromptSpan {
            start: c_start,
            end: prompt.len(),
            kind: c_kind,
        });
    }
    out
}

/// Finds inline thinking, tool-call, and tool-response byte ranges in `prompt`.
fn inline_spans(prompt: &str) -> Vec<PromptSpan> {
    let mut out = Vec::new();
    for (open, close, kind) in INLINE_PAIRS {
        let mut pos = 0;
        while let Some(rel) = prompt[pos..].find(open) {
            let start = pos + rel;
            let body = start + open.len();
            let end = match prompt[body..].find(close) {
                Some(c) => body + c + close.len(),
                None => prompt.len(),
            };
            if start < end {
                out.push(PromptSpan { start, end, kind });
            }
            pos = end;
        }
    }
    out
}

/// Extracts semantic byte spans from a rendered chat prompt.
pub(crate) fn prompt_byte_spans(prompt: &str) -> Vec<PromptSpan> {
    let mut out = role_spans(prompt);
    out.extend(inline_spans(prompt));
    out.sort_by_key(|s| (s.start, s.end));
    out
}

/// Projects semantic spans from `prompt` onto `[0, token_count)` token indices.
pub fn prompt_token_spans(prompt: &str, token_count: usize) -> Vec<PromptSpan> {
    let total_bytes = prompt.len();
    if total_bytes == 0 || token_count == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for s in prompt_byte_spans(prompt) {
        let start = (s.start.saturating_mul(token_count)) / total_bytes;
        let end = ((s.end.saturating_mul(token_count)).div_ceil(total_bytes)).min(token_count);
        if start < end {
            out.push(PromptSpan {
                start,
                end,
                kind: s.kind,
            });
        }
    }
    out
}
