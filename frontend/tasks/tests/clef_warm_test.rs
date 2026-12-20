//! Eager plan warming for Clef-2 sizing and load-time budget enforcement.

use serde_json::{Map, Value, json};
use std::path::Path;
use tessera_bundle::{Overrides, family::clef_head::open as open_head, names::repo};
use tessera_engine::clef_head::{Config as HeadCfg, program as head_program};
use tessera_engine::keys::{Keys, Offered};
use tessera_engine::qwen4_exp::{Config as BbCfg, DenseMlp, hidden_stepper};
use tessera_engine::{
    Graph, Memory, Model, PathSeg, Pick, Pins, Recipe, Settings, progress::Progress, sizer,
};
use tessera_tasks::clef::{ClefLoad, ClefWorker};

const BB_CFG: &str = r#"{"architectures":["Qwen4ForCausalLM"],"model_type":"qwen4_exp","vocab_size":32,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"hc_count":2,"hc_lowrank":8,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"layer_types":["full_attention"],"partial_rotary_factor":0.5,"rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.5},"rms_norm_eps":1e-6,"eos_token_id":15,"tie_word_embeddings":false}"#;
const HEAD_CFG: &str =
    r#"{"hidden_size":32,"width":16,"heads":2,"feedforward":32,"layers":1,"routing_layers":1}"#;
const TOK: &str = r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;
const BB_MAP: &str = "final_hc.=hyper_connection_mixer. embed=embed_tokens attn_hc.=attn_hyper_connection. mlp_hc.=mlp_hyper_connection. .attn.=.self_attn. .norm=.hc_norm .inject=.block_inject_weight .mlp.down=.mlp.MD .mlp.up=.mlp.MU .down=.input_mix_weight_down .up=.input_mix_weight_up .q_norm=.QN .k_norm=.KN .q=.q_proj .k=.k_proj .v=.v_proj .o=.o_proj .gate=.gate_proj .QN=.q_norm .KN=.k_norm .MD=.down_proj .MU=.up_proj";

fn write_st(path: &Path, g: &Graph, extra: &[(&str, Vec<usize>)], map: impl Fn(&str) -> String) {
    let (mut hdr, mut off) = (Map::new(), 0usize);
    let mut add = |name: String, shape: Vec<usize>| {
        let len = shape.iter().product::<usize>() * 4;
        let v = json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + len]});
        hdr.insert(name, v);
        off += len;
    };
    for (n, s) in extra {
        add((*n).into(), s.clone());
    }
    for w in &g.weights {
        let d = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
        add(
            map(&PathSeg::dotted(&w.path)),
            w.ty.shape.0.iter().map(d).collect(),
        );
    }
    let meta = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut out = [meta.len().to_le_bytes().as_slice(), &meta].concat();
    out.resize(out.len() + off, 0);
    std::fs::write(path, out).unwrap();
}

fn write_clef(dir: &Path, bounds: [u64; 3]) {
    let bo = [Offered::parse("config.json", BB_CFG).unwrap()];
    let bg = hidden_stepper::<DenseMlp>(&BbCfg::read(&mut Keys::new(&bo), 1, bounds[0]));
    let bb_map = |p: &str| {
        let mut s = p.to_owned();
        for pair in BB_MAP.split_whitespace() {
            let (a, b) = pair.split_once('=').unwrap();
            s = s.replace(a, b);
        }
        format!("model.{s}.weight")
    };
    let lm = [("lm_head.weight", vec![32, 32])];
    write_st(&dir.join("model.safetensors"), &bg, &lm, bb_map);
    std::fs::write(dir.join("config.json"), BB_CFG).unwrap();
    std::fs::write(dir.join("tokenizer.json"), TOK).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
    std::fs::write(dir.join("joint_head_config.json"), HEAD_CFG).unwrap();
    let ho = [Offered::parse("head.json", HEAD_CFG).unwrap()];
    let hg = head_program(&HeadCfg::read(&mut Keys::new(&ho), bounds));
    let hr = repo("clef_head").unwrap();
    let h_map = |p: &str| {
        let pat = p.replace(".0.", ".*.");
        let (_, raw) = hr.iter().find(|(k, _)| *k == pat).unwrap();
        raw.replace(".*.", ".0.")
    };
    write_st(&dir.join("joint_head.safetensors"), &hg, &[], h_map);
}

fn rec(pins: Pins) -> Recipe {
    Recipe {
        pins,
        ..Default::default()
    }
}

#[test]
fn clef_warm_budget() {
    let dir = tessera_testkit::Scratch::new("clef-warm-budget");
    let bounds = [64u64, 8, 16];
    write_clef(&dir, bounds);
    let set = |memory| Settings {
        backend: Pick::Cpu,
        memory,
        ..Default::default()
    };
    let head = open_head(&dir, bounds, &Overrides::default()).unwrap();
    let hrec = rec(head.pins);
    let (hi, hw) = {
        let g = sizer::sizing();
        let mut m = Model::open(head.graph.clone(), &hrec, &set(Memory::Device)).unwrap();
        let hi = g.sized();
        m.warm_bounds().unwrap();
        (hi, g.sized())
    };
    let hmid = Memory::Bytes(hi.weights + hi.scratch + (hw.scratch - hi.scratch) / 2);
    let mut m = Model::open(head.graph, &hrec, &set(hmid)).unwrap();
    assert!(hw.scratch > hi.scratch && m.warm_bounds().is_err());
    let pipe = |r, s, c, b| json!({"rows": r, "fields": 8, "options": 16, "slots": s, "chunk_rows": c, "batch_rows": b});
    let open = |p: Value, mem| {
        let cfg = Overrides::new(Map::from_iter([("pipeline".into(), p)]));
        let load = ClefLoad {
            manifest: None,
            weight_dtype: None,
            slots: None,
            batch_rows: None,
            recipe: Box::new(rec),
        };
        ClefWorker::open(dir.to_path_buf(), set(mem), cfg, load, Progress::default())
    };
    let sized = |p: Value| {
        let g = sizer::sizing();
        let _w = open(p, Memory::Device).unwrap();
        g.sized()
    };
    let (warmed, tiny) = (sized(pipe(64, 2, 32, 64)), sized(pipe(64, 2, 1, 1)));
    assert!(warmed.scratch > tiny.scratch && warmed.scratch > hw.scratch);
    let bb_tot = (warmed.weights - hw.weights) + warmed.kept + (warmed.scratch - hw.scratch);
    let hd_tot = hw.weights + hw.scratch;
    let (peak, combined) = (bb_tot.max(hd_tot), bb_tot + hd_tot);
    let mid = Memory::Bytes(peak + (combined - peak) / 2);
    let err = open(pipe(64, 2, 32, 64), mid).err().unwrap().to_string();
    assert!(peak < combined && err.contains("TESSERA_MEMORY"), "{err}");
    let (s_hi, s_eq) = (sized(pipe(64, 2, 16, 64)), sized(pipe(64, 2, 16, 32)));
    assert!(s_hi == s_eq && s_hi.scratch < warmed.scratch);
    let ok = open(pipe(50, 1, 32, 50), Memory::Device).is_ok();
    assert!(ok && open(pipe(64, 2, 32, 64), Memory::Bytes(combined)).is_ok());
}
