use super::{refuse, unshared};
use crate::start::Options;
use crate::task::{Pick, hooks, pick};

fn live(args: &str) -> Options {
    let mut o = Options::default();
    assert!(o.flag("--task", "live".into()).is_some());
    let mut it = args.split_whitespace().peekable();
    while let Some(f) = it.next() {
        let ok = match it.peek().filter(|v| !v.starts_with("--")) {
            Some(_) => o.flag(f, it.next().unwrap().into()).is_some(),
            None => o.switch(f),
        };
        assert!(ok, "{f}");
    }
    o
}

#[test]
fn live_flags() {
    let mut o = live("--asr a --tts t --tts-slots 2");
    assert!(o.live() && refuse(&o).is_ok() && pick(&o).unwrap().task == "live");
    assert!(
        o.flag("--tts-slots", "0".into()).is_none() && o.flag("--asr-batch", "0".into()).is_none()
    );
    for (args, want) in [
        ("", "--asr"),
        ("--asr a --tune", "--tune"),
        ("--asr a --guided", "--guided"),
        ("--asr a --codec-path c", "needs --tts"),
        ("--asr a --live-tts-ahead-ms 300", "needs --tts"),
        ("--asr a --spec-len 4", "needs --draft or --mtp"),
        ("--asr a --draft-quant int4", "needs --draft or --mtp"),
        (
            "--asr a --draft d --reuse-prefix --prefix-marks 64",
            "--prefix-marks",
        ),
        ("--asr a --peers 127.0.0.1:1,127.0.0.2:1", "ranks"),
    ] {
        assert!(refuse(&live(args)).unwrap_err().contains(want), "{args}");
    }
    for (args, want) in [
        (
            "--asr a --draft d --spec-len 4 --draft-quant int4",
            &["--draft"][..],
        ),
        (
            "--asr a --mtp auto --spec-adaptive --prefix-marks 64",
            &["--mtp"],
        ),
        ("--asr a --draft auto --mtp 3", &["--draft", "--mtp"]),
    ] {
        let opt = live(&format!("{args} --draft-head-dtype int4_g32"));
        let e = pick(&opt).unwrap();
        assert!(refuse(&opt).is_ok() && e.task == "live" && hooks(&opt, e).is_ok());
        assert!(matches!(e.pick, Pick::Given(f) if f == want));
    }
    let plain = live("--asr a --draft-head-dtype int4_g32");
    assert!(hooks(&plain, pick(&plain).unwrap()).is_err());
    o.also.push(Options::default());
    assert!(unshared(&o).unwrap_err().contains("--also") && unshared(&Options::default()).is_ok());
}
