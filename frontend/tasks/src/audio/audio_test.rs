use super::*;

pub(super) fn make_wav(sr: u32, n: usize) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44 + n * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + (n * 2) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&((n * 2) as u32).to_le_bytes());
    for i in 0..n {
        let s = (0.25 * (2.0 * PI * 300.0 * i as f64 / sr as f64).sin() * 32767.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

#[test]
fn decode_resample_split() {
    let wav = make_wav(8_000, 8_000);
    let clip = decode_audio(&wav, Some("wav"), None).unwrap();
    assert_eq!(clip.sample_rate, 8_000);
    let pcm = resample(&clip.samples, clip.sample_rate, SAMPLE_RATE);
    assert_eq!(pcm.len(), 16_000);
    assert_eq!(
        split_chunks(&vec![0.0f32; 16_000 * 65], 16_000 * 30).len(),
        3
    );
}

pub(super) fn multipart(fields: &[(&str, Option<&str>, &[u8])]) -> (String, Vec<u8>) {
    let mut body = Vec::new();
    for &(name, fname, data) in fields {
        body.extend_from_slice(b"--B\r\nContent-Disposition: form-data; ");
        if let Some(f) = fname {
            body.extend_from_slice(format!("filename=\"{f}\"; name=\"{name}\"").as_bytes());
        } else {
            body.extend_from_slice(format!("name=\"{name}\"").as_bytes());
        }
        body.extend_from_slice(b"\r\n\r\n");
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--B--\r\n");
    ("multipart/form-data; boundary=B".into(), body)
}

struct StubTokens;
impl crate::api::Tokens for StubTokens {
    fn encode(&self, _: &str) -> Result<Vec<u32>, Error> {
        Ok(Vec::new())
    }
    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}

pub(super) struct StubDiarizer(pub Option<&'static str>);
impl crate::api::Diarize for StubDiarizer {
    fn diarize(&self, req: &crate::api::DiarizeRequest) -> Result<crate::api::Diarization, Error> {
        match self.0 {
            Some("refuse") => Err(Box::new(crate::api::Refused("bad lang".into(), "language"))),
            Some("fail") => Err("boom".into()),
            _ => Ok(crate::api::Diarization {
                text: None,
                language: req.language.clone(),
                duration: req.duration,
                speakers: vec!["SPEAKER_00".into()],
                segments: vec![crate::api::SpeakerSegment {
                    speaker: "SPEAKER_00".into(),
                    start: 0.0,
                    end: req.duration,
                    text: Some("hi".into()),
                    words: None,
                }],
            }),
        }
    }

    fn diarizer_model(&self) -> Option<&'static str> {
        Some("stub")
    }
}

pub(super) fn stub_model(
    diarize: Option<std::sync::Arc<dyn crate::api::Diarize>>,
) -> crate::api::Model {
    crate::api::Model {
        info: crate::api::Info {
            name: "m".into(),
            context: 16,
        },
        tokens: std::sync::Arc::new(StubTokens),
        chat: None,
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: Default::default(),
        generator: None,
        embed: None,
        image: None,
        score: None,
        diarize,
        speech: None,
        stream_asr: None,
        strict: false,
        asks: None,
        tune: None,
    }
}

#[test]
fn transcribe_dispatch() {
    let wav = make_wav(8_000, 8_000);
    let (ct, body) = multipart(&[("file", Some("a.wav"), &wav), ("language", None, b"en")]);
    let none = stub_model(None);
    let ok = stub_model(Some(std::sync::Arc::new(StubDiarizer(None))));
    assert_eq!(
        handle_transcribe(&none, None, &body).unwrap_err().status,
        400
    );
    assert_eq!(
        handle_transcribe(&none, Some(&ct), &body)
            .unwrap_err()
            .status,
        400
    );
    let (dj_ct, dj_body) = multipart(&[
        ("file", Some("a.wav"), &wav),
        ("response_format", None, b"diarized_json"),
        ("chunking_strategy", None, br#"{"type":"server_vad"}"#),
    ]);
    assert_eq!(
        handle_transcribe(&none, Some(&dj_ct), &dj_body)
            .unwrap_err()
            .status,
        404
    );
    let oai: serde_json::Value = serde_json::from_slice(
        &handle_transcribe(&ok, Some(&dj_ct), &dj_body)
            .unwrap()
            .bytes,
    )
    .unwrap();
    assert_eq!(
        (&oai["task"], &oai["text"], &oai["segments"][0]["type"]),
        (
            &serde_json::json!("transcribe"),
            &serde_json::json!("hi"),
            &serde_json::json!("transcript.text.segment")
        )
    );
    let (d_ct, d_body) = multipart(&[("file", Some("a.wav"), &wav), ("diarize", None, b"true")]);
    let dt: serde_json::Value =
        serde_json::from_slice(&handle_transcribe(&ok, Some(&d_ct), &d_body).unwrap().bytes)
            .unwrap();
    assert_eq!(dt["segments"][0]["id"], "seg_001");
}
