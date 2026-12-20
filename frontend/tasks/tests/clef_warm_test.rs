//! Eager plan warming for Clef-2 sizing and load-time budget enforcement.

use serde_json::{Map, Value, json};
use std::path::Path;
use tessera_bundle::{Overrides, family::clef_head::open as open_head, names::repo};
use tessera_engine::clef_head::{Config as HeadCfg, program as head_program};
use tessera_engine::keys::{Keys, Offered};
use tessera_engine::qwen4_exp::{Config as BbCfg, DenseMlp, hidden_stepper};
use tessera_engine::{Memory, Model, PathSeg, Pick, Recipe, Settings, progress::Progress, sizer};
use tessera_tasks::clef::{ClefLoad, ClefWorker};

const BB_CFG: &str = r#"{"architectures":["Qwen4ForCausalLM"],"model_type":"qwen4_exp","vocab_size":32,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"hc_count":2,"hc_lowrank":8,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"layer_types":["full_attention"],"partial_rotary_factor":0.5,"rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.5},"rms_norm_eps":1e-6,"eos_token_id":15,"tie_word_embeddings":false}"#;
const HEAD_CFG: &str =
    r#"{"hidden_size":32,"width":16,"heads":2,"feedforward":32,"layers":1,"routing_layers":1}"#;
const TOK: &str = r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;
const BB_MAP: &str = "final_hc.=hyper_connection_mixer. embed=embed_tokens attn_hc.=attn_hyper_connection. mlp_hc.=mlp_hyper_connection. .attn.=.self_attn. .norm=.hc_norm .inject=.block_inject_weight .mlp.down=.mlp.MD .mlp.up=.mlp.MU .down=.input_mix_weight_down .up=.input_mix_weight_up .q_norm=.QN .k_norm=.KN .q=.q_proj .k=.k_proj .v=.v_proj .o=.o_proj .gate=.gate_proj .QN=.q_norm .KN=.k_norm .MD=.down_proj .MU=.up_proj";

fn write_st(path: &Path, entries: &[(String, Vec<usize>)]) {
    let (mut hdr, mut off) = (Map::new(), 0usize);
    for (name, shape) in entries {
        let len = shape.iter().product::<usize>() * 4;
        let v = json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + len]});
        hdr.insert(name.clone(), v);
        off += len;
    }
    let meta = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut out = Vec::from((meta.len() as u64).to_le_bytes());
    out.extend_from_slice(&meta);
    out.resize(out.len() + off, 0);
    std::fs::write(path, out).unwrap();
}

fn write_clef(dir: &Path, bounds: [u64; 3]) {
    let shape = |g: &tessera_engine::Graph, s: &tessera_engine::Shape| -> Vec<usize> {
        s.0.iter()
            .map(|e| e.value(&g.dims, &|_| None).unwrap() as usize)
            .collect()
    };
    let bo = [Offered::parse("config.json", BB_CFG).unwrap()];
    let bg = hidden_stepper::<DenseMlp>(&BbCfg::read(&mut Keys::new(&bo), 1, bounds[0]));
    let mut bb_st = vec![("lm_head.weight".into(), vec![32, 32])];
    for w in &bg.weights {
        let mut s = PathSeg::dotted(&w.path);
        for pair in BB_MAP.split_whitespace() {
            let (a, b) = pair.split_once('=').unwrap();
            s = s.replace(a, b);
        }
        bb_st.push((format!("model.{s}.weight"), shape(&bg, &w.ty.shape)));
    }
    write_st(&dir.join("model.safetensors"), &bb_st);
    for (f, body) in [
        ("config.json", BB_CFG),
        ("tokenizer.json", TOK),
        ("tokenizer_config.json", "{}"),
        ("joint_head_config.json", HEAD_CFG),
    ] {
        std::fs::write(dir.join(f), body).unwrap();
    }
    let ho = [Offered::parse("head.json", HEAD_CFG).unwrap()];
    let hg = head_program(&HeadCfg::read(&mut Keys::new(&ho), bounds));
    let hr = repo("clef_head").unwrap();
    let mut h_st = Vec::with_capacity(hg.weights.len());
    for w in &hg.weights {
        let p = PathSeg::dotted(&w.path).replace(".0.", ".*.");
        let (_, raw) = hr.iter().find(|(k, _)| *k == p).unwrap();
        h_st.push((raw.replace(".*.", ".0."), shape(&hg, &w.ty.shape)));
    }
    write_st(&dir.join("joint_head.safetensors"), &h_st);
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
    let hrec = Recipe {
        pins: head.pins,
        ..Default::default()
    };
    let g = sizer::sizing();
    let mut m = Model::open(head.graph.clone(), &hrec, &set(Memory::Device)).unwrap();
    let hi = g.sized();
    m.warm_bounds().unwrap();
    let hw = g.sized();
    drop((m, g));
    assert!(hw.scratch > hi.scratch, "hw={hw:?} hi={hi:?}");
    let hmid = Memory::Bytes(hi.weights + hi.scratch + (hw.scratch - hi.scratch) / 2);
    let mut m = Model::open(head.graph, &hrec, &set(hmid)).unwrap();
    assert!(m.warm_bounds().is_err());

    let pipe = json!({"rows": 64, "fields": 8, "options": 16, "slots": 2, "chunk_rows": 32, "batch_rows": 64});
    let cfg = Overrides::new(Map::from_iter([("pipeline".into(), pipe)]));
    let open = |memory, slots| {
        let recipe = Box::new(|pins| Recipe {
            pins,
            ..Default::default()
        });
        let load = ClefLoad {
            manifest: None,
            weight_dtype: None,
            slots,
            batch_rows: None,
            recipe,
        };
        ClefWorker::open(
            dir.to_path_buf(),
            set(memory),
            cfg.clone(),
            load,
            Progress::default(),
        )
    };
    let g = sizer::sizing();
    let _w = open(Memory::Device, None).unwrap();
    let warmed = g.sized();
    drop((_w, g));
    assert!(warmed.scratch > hw.scratch, "warmed={warmed:?} hw={hw:?}");
    let (bb_w, bb_s) = (warmed.weights - hw.weights, warmed.scratch - hw.scratch);
    let peak = (hw.weights + hw.scratch).max(bb_w + warmed.kept + bb_s);
    let tight = Memory::Bytes(peak - hw.scratch.max(bb_s) / 2);
    let err = open(tight, None).err().expect("over").to_string();
    assert!(err.contains("TESSERA_MEMORY"), "{err}");
    assert!(open(Memory::Device, Some(1)).is_ok() && open(Memory::Device, Some(2)).is_ok());
}
