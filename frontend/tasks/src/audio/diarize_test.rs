use super::audio_test::{StubDiarizer, make_wav, multipart, stub_model};
use super::diarize::parse_form;
use super::*;
use crate::api::{Diarization, SpeakerSegment, WordTimestamp};

#[test]
fn diarize_forms() {
    let wav = make_wav(8_000, 8_000);
    let (ct, body) = multipart(&[
        ("file", Some("dir/call 1.WAV"), &wav),
        ("language", None, b"en"),
        ("prompt", None, b"meeting"),
        ("min_speakers", None, b"1"),
        ("max_speakers", None, b"4"),
        ("response_format", None, b"diarized_json"),
        ("temperature", None, b"0.25"),
        ("chunking_strategy", None, b"auto"),
        ("timestamp_granularities[]", None, b"word"),
    ]);
    let form = parse_form(&ct, &body).unwrap();
    assert_eq!(
        (form.ext.as_deref(), form.response_format.as_deref()),
        (Some("wav"), Some("diarized_json"))
    );
    assert_eq!((form.min_speakers, form.max_speakers), (Some(1), Some(4)));
    assert_eq!((form.temperature, form.timestamps), (0.25, true));

    for (k, v, want) in [
        ("min_speakers", &b"0"[..], "min_speakers"),
        ("max_speakers", b"0", "max_speakers"),
        ("min_speakers", b"5", "min_speakers"),
        ("temperature", b"-1", "temperature"),
        ("timestamps", b"maybe", "timestamps"),
        ("diarize", b"maybe", "diarize"),
        ("known_speaker_names[]", b"Alice", "known_speaker_names"),
        (
            "known_speaker_references[]",
            b"data:audio/wav;base64,AA==",
            "known_speaker_references",
        ),
    ] {
        let mut fields: Vec<(&str, Option<&str>, &[u8])> =
            vec![("file", Some("a.wav"), &wav), (k, None, v)];
        if k == "min_speakers" && v == b"5" {
            fields.push(("max_speakers", None, b"2"));
        }
        let (ct, body) = multipart(&fields);
        let err = parse_form(&ct, &body).err().unwrap();
        assert_eq!((err.status, err.field), (400, Some(want)));
    }

    let out = Diarization {
        text: Some("hello".into()),
        language: Some("en".into()),
        duration: 2.5,
        speakers: vec!["SPEAKER_00".into(), "SPEAKER_01".into()],
        segments: vec![
            SpeakerSegment {
                speaker: "SPEAKER_00".into(),
                start: 0.0,
                end: 1.25,
                text: Some("hello".into()),
                words: Some(vec![WordTimestamp {
                    word: "hello".into(),
                    start: 0.1,
                    end: 0.5,
                    speaker: Some("SPEAKER_00".into()),
                }]),
            },
            SpeakerSegment {
                speaker: "Speaker 1".into(),
                start: 1.25,
                end: 2.5,
                text: None,
                words: None,
            },
        ],
    };
    let parse = |fmt: &str| -> serde_json::Value {
        serde_json::from_slice(&format_diarize(&out, fmt, "m", None).unwrap().bytes).unwrap()
    };
    let j = parse("json");
    assert!(j["segments"][1].get("text").is_none() && j["segments"][1].get("words").is_none());
    assert_eq!(j["segments"][0]["words"][0]["word"], "hello");
    let v = parse("verbose_json");
    assert!(v["task"] == "diarize" && v["model"] == "m");
    let oai = parse("diarized_json");
    assert!(oai["task"] == "transcribe" && oai["text"] == "hello" && oai["duration"] == 2.5);
    let (first, second) = (&oai["segments"][0], &oai["segments"][1]);
    assert!(first["type"] == "transcript.text.segment" && first["id"] == "seg_001");
    assert!(first["speaker"] == "SPEAKER_00" && first["text"] == "hello");
    assert!(first["words"][0]["word"] == "hello" && oai["words"][0]["speaker"] == "SPEAKER_00");
    assert!(second["id"] == "seg_002" && second["text"] == "");
    let plain_tr = Transcription {
        text: "hello world".into(),
        language: Some("en".into()),
        duration: 1.0,
        words: Some(vec![WordTimestamp {
            word: "hello".into(),
            start: 0.0,
            end: 0.4,
            speaker: None,
        }]),
    };
    let pv: serde_json::Value =
        serde_json::from_slice(&format_plain(&plain_tr, "verbose_json").unwrap().bytes).unwrap();
    assert_eq!(pv["words"][0]["word"], "hello");
    let txt = String::from_utf8(format_diarize(&out, "text", "m", None).unwrap().bytes).unwrap();
    assert_eq!(
        txt,
        "[0.00 - 1.25] SPEAKER_00: hello\n[1.25 - 2.50] Speaker 1"
    );
    let rttm = String::from_utf8(
        format_diarize(&out, "rttm", "m", Some("dir/call 1.WAV"))
            .unwrap()
            .bytes,
    )
    .unwrap();
    let want = "SPEAKER call_1 1 0.000 1.250 <NA> <NA> SPEAKER_00 <NA> <NA>\n\
                SPEAKER call_1 1 1.250 1.250 <NA> <NA> Speaker_1 <NA> <NA>";
    assert_eq!(rttm, want);
    assert_eq!(
        format_diarize(&out, "srt", "m", None).unwrap_err().field,
        Some("response_format")
    );
}

#[test]
fn diarize_dispatch() {
    let wav = make_wav(8_000, 8_000);
    let (ct, body) = multipart(&[("file", Some("a.wav"), &wav), ("language", None, b"en")]);
    let none = stub_model(None);
    assert_eq!(
        handle_diarize(&none, Some(&ct), &body).unwrap_err().status,
        404
    );
    let ok = stub_model(Some(std::sync::Arc::new(StubDiarizer(None))));
    assert_eq!(handle_diarize(&ok, None, &body).unwrap_err().status, 400);
    assert_eq!(
        handle_diarize(&ok, Some("application/json"), b"{}")
            .unwrap_err()
            .status,
        400
    );
    let (nf_ct, nf_body) = multipart(&[("language", None, b"en")]);
    assert_eq!(
        handle_diarize(&ok, Some(&nf_ct), &nf_body)
            .unwrap_err()
            .field,
        Some("file")
    );
    let (bad_ct, bad_body) = multipart(&[("file", Some("a.wav"), b"not-wav")]);
    let bad = handle_diarize(&ok, Some(&bad_ct), &bad_body).unwrap_err();
    assert_eq!((bad.status, bad.field), (400, Some("file")));
    let got = handle_diarize(&ok, Some(&ct), &body).unwrap();
    let val: serde_json::Value = serde_json::from_slice(&got.bytes).unwrap();
    assert_eq!(
        (got.content_type, val["duration"].as_f64()),
        ("application/json", Some(1.0))
    );
    let refused = stub_model(Some(std::sync::Arc::new(StubDiarizer(Some("refuse")))));
    let r = handle_diarize(&refused, Some(&ct), &body).unwrap_err();
    assert_eq!((r.status, r.field), (400, Some("language")));
    let failed = stub_model(Some(std::sync::Arc::new(StubDiarizer(Some("fail")))));
    assert_eq!(
        handle_diarize(&failed, Some(&ct), &body)
            .unwrap_err()
            .status,
        500
    );
}
