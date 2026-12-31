//! Security, RoPE, and conformance tests for MongrelKV hooks.

use mongrelkv::{
    BOLT_GLOBAL_HEAD_DIM, BOLT_KV_HEADS, BaseFingerprint, CascadeStatePage, KvQuantKind,
    MemoryPageManifest, MkkvLayer, MkkvPage, MongrelKvScope, PageFormat, PageSecurityPolicy,
    PartialRopeDeltaTable, Qwen4StatePage, RopeStyle, compute_combined_page_checksum, crc32_ieee,
    decode_mkkv, dequantize_mkkv_layer_to_f32, encode_mkkv_v1, encode_mkkv_v2, parse_manifest_json,
    quantize_mkkv_tensor, sha256_hex, try_compute_prefix_cache_isolation_salt,
    verify_page_security,
};
use std::fs;
use std::path::{Path, PathBuf};
use tessera_engine_hooks::{
    MongrelConfig, MongrelError, MongrelRequest, escape_salt, load_page, read_key_file,
    verify_bytes,
};

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-hk-mk-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn rope_rebase_check() {
    let (hd, rdim, base) = (64usize, 32usize, 1_000_000.0f64);
    let q0: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.13).sin()).collect();
    let k0: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.29).cos()).collect();
    for style in [
        RopeStyle::Gemma4Proportional,
        RopeStyle::NeoX,
        RopeStyle::Norm,
    ] {
        let mut kd = k0.clone();
        PartialRopeDeltaTable::new_with_options(22, hd, rdim, base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut kd)
            .unwrap();
        let mut kr = k0.clone();
        for d in [5i128, 17] {
            PartialRopeDeltaTable::new_with_options(d, hd, rdim, base, style, 1.0, None)
                .unwrap()
                .apply_in_place(&mut kr)
                .unwrap();
        }
        let mut qs = q0.clone();
        PartialRopeDeltaTable::new_with_options(40, hd, rdim, base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut qs)
            .unwrap();
        let dot_d: f32 = qs.iter().zip(&kd).map(|(a, b)| a * b).sum();
        let dot_r: f32 = qs.iter().zip(&kr).map(|(a, b)| a * b).sum();
        assert!((dot_d - dot_r).abs() < 1e-4, "{style:?}");
    }
}

#[test]
fn security_and_conformance() {
    let dir = scratch("sec");
    let elems = usize::from(BOLT_KV_HEADS) * usize::from(BOLT_GLOBAL_HEAD_DIM);
    let (kd, ks) = quantize_mkkv_tensor(&vec![0.25f32; elems], KvQuantKind::Int8Group32).unwrap();
    let (vd, vs) = quantize_mkkv_tensor(&vec![-0.25f32; elems], KvQuantKind::Int8Group32).unwrap();
    let page = MkkvPage {
        scope: MongrelKvScope::Donor23Only,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 1,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2: false,
        layers: vec![MkkvLayer {
            layer_id: 23,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: kd,
            v_data: vd,
            k_scales_f16: ks,
            v_scales_f16: vs,
        }],
    };
    let blob = encode_mkkv_v1(&page).unwrap();
    let p_path = dir.join("ok.mkkv");
    fs::write(&p_path, &blob).unwrap();

    // Disabled by default fails closed.
    let disabled_req = MongrelRequest {
        page_path: p_path.clone(),
        ..MongrelRequest::default()
    };
    assert!(matches!(
        load_page(&disabled_req, &MongrelConfig::default()),
        Err(MongrelError::Disabled)
    ));

    let cfg = MongrelConfig {
        allowed_dirs: vec![dir.clone()],
        ..MongrelConfig::default()
    };
    // Traversal, NUL tenant, symlink, and FIFO are rejected.
    let trav = MongrelRequest {
        page_path: PathBuf::from("../ok.mkkv"),
        ..MongrelRequest::default()
    };
    assert!(load_page(&trav, &cfg).is_err());
    let nul = MongrelRequest {
        page_path: PathBuf::from("ok.mkkv"),
        tenant_id: Some("bad\0id".into()),
        ..MongrelRequest::default()
    };
    assert!(
        verify_bytes(
            &blob,
            None,
            None,
            &nul,
            &cfg,
            &PageSecurityPolicy::default()
        )
        .is_err()
    );
    // Explicit base_fingerprint or system_prompt_sha256 pins reject manifest-less pages.
    let fp_pin = MongrelRequest {
        page_path: p_path.clone(),
        base_fp: Some("a".repeat(64)),
        ..MongrelRequest::default()
    };
    assert!(load_page(&fp_pin, &cfg).is_err());
    let sys_pin = MongrelRequest {
        page_path: p_path.clone(),
        system_sha256: Some(sha256_hex(b"sys")),
        pin_system: true,
        ..MongrelRequest::default()
    };
    assert!(load_page(&sys_pin, &cfg).is_err());
    // Non-zero captured_origin still keeps normative section-5 salt transcript.
    let orig = verify_bytes(
        &blob,
        None,
        None,
        &MongrelRequest {
            page_path: p_path.clone(),
            captured_origin: Some(4),
            ..MongrelRequest::default()
        },
        &cfg,
        &PageSecurityPolicy::default(),
    )
    .unwrap();
    let expected_salt =
        try_compute_prefix_cache_isolation_salt("", &[sha256_hex(&blob).as_str()], None, None, 0)
            .unwrap();
    assert_eq!(orig.isolation_salt, expected_salt);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let link = dir.join("sym.mkkv");
        std::os::unix::fs::symlink(&p_path, &link).unwrap();
        assert!(
            load_page(
                &MongrelRequest {
                    page_path: link,
                    ..MongrelRequest::default()
                },
                &cfg
            )
            .is_err()
        );
        let fifo = dir.join("trap.mkkv");
        if std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|s| s.success())
        {
            assert!(
                load_page(
                    &MongrelRequest {
                        page_path: PathBuf::from("trap.mkkv"),
                        ..MongrelRequest::default()
                    },
                    &cfg
                )
                .is_err()
            );
        }
        let kf = dir.join("k.hex");
        fs::write(&kf, "0011223344556677").unwrap();
        fs::set_permissions(&kf, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(read_key_file(&kf, "key").is_err());
        fs::set_permissions(&kf, fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(read_key_file(&kf, "key").unwrap().len(), 8);
        let klink = dir.join("k_link.hex");
        std::os::unix::fs::symlink(&kf, &klink).unwrap();
        assert!(read_key_file(&klink, "key").is_err());
    }

    assert_eq!(escape_salt("mongrelkv:spoof"), "standard:mongrelkv:spoof");
    assert_eq!(escape_salt("normal"), "normal");

    // Provenance, HMAC, and combined checksum verification.
    let raw = b"raw-doc-bytes";
    let key = b"test-hmac-secret";
    let mut man = MemoryPageManifest {
        memory_id: 1,
        content_hash: sha256_hex(raw),
        checksum: compute_combined_page_checksum(raw, Some(&blob)),
        system_prompt_sha256: Some(sha256_hex(b"sys")),
        base_fingerprint: Some(BaseFingerprint {
            schema: Some("mindfall.base_vo_fingerprint.v1".into()),
            vo_basis_sha256: Some("b".repeat(64)),
            is_oscar_rv_folded: Some(true),
            ..BaseFingerprint::default()
        }),
        ..MemoryPageManifest::default()
    };
    man.sign_hmac(key).unwrap();
    fs::write(dir.join("ok.raw"), raw).unwrap();
    fs::write(
        dir.join("ok.manifest.json"),
        serde_json::to_vec(&man).unwrap(),
    )
    .unwrap();
    let mut strict = cfg.clone();
    strict.policy.require_manifest = true;
    strict.policy.require_checksum = true;
    strict.policy.require_system_prompt_sha256 = true;
    strict.policy.expected_base_fingerprint = Some("b".repeat(64));
    strict.policy.expected_is_oscar_rv_folded = Some(true);
    strict.policy.manifest_hmac_key = Some(key.to_vec());
    let ok = load_page(
        &MongrelRequest {
            page_path: PathBuf::from("ok.mkkv"),
            expected_crc32: Some(crc32_ieee(&blob)),
            expected_sha256: Some(sha256_hex(&blob)),
            system_sha256: Some(sha256_hex(b"sys")),
            ..MongrelRequest::default()
        },
        &strict,
    )
    .unwrap();
    assert!(ok.isolation_salt.starts_with("mongrelkv:"));
    // Manifest with system_prompt_sha256 fails when request omits binding.
    let no_sys = MongrelRequest {
        page_path: PathBuf::from("ok.mkkv"),
        ..MongrelRequest::default()
    };
    assert!(load_page(&no_sys, &cfg).is_err());

    if let Some(conf) = find_conformance() {
        run_conformance(&conf);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[allow(clippy::disallowed_methods, reason = "optional test corpus override")]
fn find_conformance() -> Option<PathBuf> {
    if let Ok(env) = std::env::var("MONGRELKV_CONFORMANCE_DIR") {
        let p = PathBuf::from(env);
        if p.join("vectors.json").is_file() {
            return Some(p);
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for anc in manifest.ancestors() {
        let cand = anc.join("mongrelkv").join("conformance");
        if cand.join("vectors.json").is_file() {
            return Some(cand);
        }
    }
    None
}

fn read_f32s(path: &Path) -> Vec<f32> {
    fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn run_conformance(dir: &Path) {
    let raw = fs::read_to_string(dir.join("vectors.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    for item in v["positive"].as_array().unwrap() {
        let bytes = fs::read(dir.join(item["path"].as_str().unwrap())).unwrap();
        match PageFormat::detect(&bytes).unwrap() {
            PageFormat::Mkkv => {
                let p = decode_mkkv(&bytes).unwrap();
                let re = if p.is_mixed_v2 {
                    encode_mkkv_v2(&p).unwrap()
                } else {
                    encode_mkkv_v1(&p).unwrap()
                };
                assert_eq!(re, bytes);
                for l in &p.layers {
                    let (k, v) =
                        dequantize_mkkv_layer_to_f32(l, p.quant, p.n_tokens, p.n_kv_heads).unwrap();
                    assert!(k.iter().chain(&v).all(|x| x.is_finite()));
                }
            }
            PageFormat::Mhsp => assert!(Qwen4StatePage::decode(&bytes).unwrap().envelope.n_pos > 0),
            PageFormat::Chsp => {
                assert!(CascadeStatePage::decode(&bytes).unwrap().envelope.n_pos > 0)
            }
        }
    }
    for item in v["negative"].as_array().unwrap() {
        let bytes = fs::read(dir.join(item["path"].as_str().unwrap())).unwrap();
        let ok = match PageFormat::detect(&bytes) {
            Ok(PageFormat::Mkkv) => decode_mkkv(&bytes).is_ok(),
            Ok(PageFormat::Mhsp) => Qwen4StatePage::decode(&bytes).is_ok(),
            Ok(PageFormat::Chsp) => CascadeStatePage::decode(&bytes).is_ok(),
            Err(_) => false,
        };
        assert!(!ok, "negative fixture must fail: {}", item["id"]);
    }
    for item in v["rope"].as_array().unwrap() {
        let mut inp = read_f32s(&dir.join(item["input_f32_path"].as_str().unwrap()));
        let want = read_f32s(&dir.join(item["expected_f32_path"].as_str().unwrap()));
        let hd = item["head_dim"].as_u64().unwrap() as usize;
        let style = match item["style"].as_str().unwrap() {
            "gemma4_proportional" => RopeStyle::Gemma4Proportional,
            "neox" => RopeStyle::NeoX,
            _ => RopeStyle::Norm,
        };
        let tbl = PartialRopeDeltaTable::new_with_options(
            item["delta_pos"].as_i64().unwrap() as i128,
            hd,
            item["rope_dim"].as_u64().unwrap() as usize,
            item["rope_base"].as_f64().unwrap(),
            style,
            item["freq_scale"].as_f64().unwrap(),
            None,
        )
        .unwrap();
        for vec in inp.chunks_exact_mut(hd) {
            tbl.apply_in_place(vec).unwrap();
        }
        let max_d = inp
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(f64::from(max_d) <= item["max_abs_tol"].as_f64().unwrap());
    }
    let sg = &v["security"]["cache_salt_golden"];
    let shas: Vec<&str> = sg["page_sha256s"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    let salt = try_compute_prefix_cache_isolation_salt(
        sg["tenant_id"].as_str().unwrap(),
        &shas,
        sg["system_prompt_sha256"].as_str(),
        sg["base_fingerprint"].as_str(),
        sg["pos_offset"].as_u64().unwrap() as u32,
    )
    .unwrap();
    assert_eq!(salt, sg["expected_salt"].as_str().unwrap());
    let hg = &v["security"]["hmac_golden"];
    let hkey = hg["hmac_key_utf8"].as_str().unwrap().as_bytes();
    for field in ["manifest_path", "pretty_manifest_path"] {
        let mb = fs::read(dir.join(hg[field].as_str().unwrap())).unwrap();
        parse_manifest_json(&mb).unwrap().verify_hmac(hkey).unwrap();
    }
    for item in v["negative_security"].as_array().unwrap() {
        let id = item["id"].as_str().unwrap();
        if id == "unknown_field_manifest" || id == "duplicate_key_manifest" {
            let mb = fs::read(dir.join(item["manifest_path"].as_str().unwrap())).unwrap();
            assert!(parse_manifest_json(&mb).is_err(), "{id}");
        } else if id == "unbound_hmac_manifest" {
            let mb = fs::read(dir.join(item["manifest_path"].as_str().unwrap())).unwrap();
            let man = parse_manifest_json(&mb).unwrap();
            let pb = fs::read(dir.join(item["page_path"].as_str().unwrap())).unwrap();
            let rb = fs::read(dir.join(item["raw_path"].as_str().unwrap())).unwrap();
            let pol = PageSecurityPolicy {
                manifest_hmac_key: Some(
                    item["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec(),
                ),
                ..PageSecurityPolicy::default()
            };
            assert!(
                verify_page_security(&pb, &pol, Some(&man), Some(&rb), None, None, None, None)
                    .is_err()
            );
        } else if id == "corrupt_crc32" {
            let pb = fs::read(dir.join(item["page_path"].as_str().unwrap())).unwrap();
            let pol = PageSecurityPolicy {
                expected_crc32: Some(item["expected_crc32"].as_u64().unwrap() as u32),
                ..PageSecurityPolicy::default()
            };
            assert!(verify_page_security(&pb, &pol, None, None, None, None, None, None).is_err());
        }
    }
}

#[test]
fn gemma4_30l_60l_e2b_scope8_generic_global_hooks() {
    fn build_scope8_bf16(
        ver: u16,
        nkv: u16,
        ntok: u32,
        lids: &[u16],
        hd: u16,
        v1_is_glob: u8,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MKKV");
        out.extend_from_slice(&ver.to_le_bytes());
        out.push(8u8);
        out.push(if ver == 1 { 0u8 } else { 0xFFu8 });
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&nkv.to_le_bytes());
        out.extend_from_slice(&ntok.to_le_bytes());
        out.extend_from_slice(&(lids.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let dlen = ntok * u32::from(nkv) * u32::from(hd) * 2;
        for &lid in lids {
            out.extend_from_slice(&lid.to_le_bytes());
            out.extend_from_slice(&hd.to_le_bytes());
            if ver == 1 {
                out.push(v1_is_glob);
                out.push(0u8);
            } else {
                out.push(1u8);
                out.push(0u8);
                out.push(0u8);
                out.push(0u8);
            }
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for _ in 0..dlen {
                out.extend_from_slice(&0x3F80u16.to_le_bytes());
            }
        }
        out
    }

    let cfg = MongrelConfig::default();
    let pol = PageSecurityPolicy::default();

    for (ver, nkv, lids) in [
        (2u16, 2u16, vec![5u16, 11, 17, 23, 29]),
        (1u16, 4u16, vec![5u16, 11, 17, 23, 29, 35, 41, 47, 53, 59]),
        (2u16, 1u16, vec![4u16, 9, 14]),
    ] {
        let wire = build_scope8_bf16(ver, nkv, 4, &lids, 64, 1);
        let page = verify_bytes(
            &wire,
            None,
            None,
            &MongrelRequest {
                pos_offset: 8,
                ..MongrelRequest::default()
            },
            &cfg,
            &pol,
        )
        .expect("scope_id=8 must verify in tessera hooks");
        let tessera_engine_hooks::MongrelPayload::Mkkv(mkkv) = page.payload else {
            panic!("expected MKKV");
        };
        let got: Vec<u16> = mkkv.layers.iter().map(|l| l.layer_id).collect();
        assert_eq!(got, lids);
        assert!(mkkv.layers.iter().all(|l| l.is_global));

        let mut bad_man = MemoryPageManifest::default();
        bad_man.layer_set = vec![5, 11];
        assert!(verify_bytes(&wire, Some(bad_man), None, &MongrelRequest::default(), &cfg, &pol).is_err());
    }

    for bad in [
        build_scope8_bf16(2, 2, 1, &[11, 5], 64, 1),
        build_scope8_bf16(2, 2, 1, &[5, 5], 64, 1),
        build_scope8_bf16(1, 2, 1, &[5, 11], 64, 0),
        build_scope8_bf16(2, 2, 1, &[], 64, 1),
        build_scope8_bf16(2, 1, 1, &(0u16..65).collect::<Vec<_>>(), 32, 1),
    ] {
        assert!(verify_bytes(&bad, None, None, &MongrelRequest::default(), &cfg, &pol).is_err());
    }
}
