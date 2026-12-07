use crate::prompt_token_spans;
use crate::spans::prompt_byte_spans;

#[test]
fn chatml_inline_spans() {
    let prompt = "<|im_start|>system\nBe helpful.<|im_end|>\n\
<|im_start|>user\nRun ls<|im_end|>\n\
<|im_start|>assistant\n<think>check dir</think><tool_call>{\"name\":\"ls\"}</tool_call><|im_end|>\n\
<|im_start|>tool\n<tool_response>a.rs b.rs</tool_response><|im_end|>\n";
    let spans = prompt_byte_spans(prompt);
    assert!(
        spans
            .iter()
            .any(|s| s.kind == "system" && prompt[s.start..s.end].contains("Be helpful"))
    );
    assert!(
        spans
            .iter()
            .any(|s| s.kind == "user" && prompt[s.start..s.end].contains("Run ls"))
    );
    assert!(
        spans
            .iter()
            .any(|s| s.kind == "thinking" && &prompt[s.start..s.end] == "<think>check dir</think>")
    );
    assert!(
        spans
            .iter()
            .any(|s| s.kind == "tool_call" && prompt[s.start..s.end].contains("\"ls\""))
    );
    assert!(
        spans
            .iter()
            .any(|s| s.kind == "tool_result" && prompt[s.start..s.end].contains("a.rs"))
    );

    let tok_spans = prompt_token_spans(prompt, 100);
    assert!(!tok_spans.is_empty());
    assert!(tok_spans.iter().all(|s| s.start < s.end && s.end <= 100));
}

#[test]
fn glm_llama_spans() {
    let glm = "<|system|>sys<|user|>hi<|assistant|><think>plan</think>ok<|observation|>out";
    let gs = prompt_byte_spans(glm);
    let kinds: Vec<_> = gs.iter().map(|s| s.kind).collect();
    assert!(
        kinds.contains(&"system")
            && kinds.contains(&"user")
            && kinds.contains(&"thinking")
            && kinds.contains(&"tool_result")
    );

    let llama = "<|start_header_id|>system<|end_header_id|>sys<|eot_id|><|start_header_id|>user<|end_header_id|>q<|eot_id|>";
    let ls = prompt_byte_spans(llama);
    assert_eq!(ls.len(), 2);
    assert_eq!((ls[0].kind, ls[1].kind), ("system", "user"));
}
