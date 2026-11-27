#[allow(dead_code)]
mod common;
use assert_cmd::Command;
use common::*;
use dicom_integrity::{
    consistency::{self, ConsistencyConfig},
    digest_series_with_pixels,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
fn cli() -> Command {
    Command::new(assert_cmd::cargo::cargo_bin!("medtamper-verify"))
}
fn config() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/consistency.toml")
}
fn check(path: &Path) -> Value {
    serde_json::from_slice(
        &cli()
            .args(["check", "--consistency"])
            .arg(config())
            .arg(path)
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap()
}
#[test]
fn standalone_ct_nifti_and_input_error() {
    let dir = tempfile::tempdir().unwrap();
    series(dir.path(), EXPLICIT, false);
    let value = check(dir.path());
    assert_eq!(value["schema"], "medtamper.consistency/1");
    assert_eq!(value["report"]["findings"], json!([]));
    assert_eq!(value["content"]["n_instances"], 4);
    assert_eq!(value["report"]["applicable"], true);
    assert!(value["interpretation"]
        .as_str()
        .unwrap()
        .contains("never proof"));
    let mut bytes = vec![0_u8; 354];
    bytes[0..4].copy_from_slice(&348_i32.to_le_bytes());
    for (i, n) in [3_i16, 1, 1, 1, 1, 1, 1, 1].iter().enumerate() {
        bytes[40 + i * 2..42 + i * 2].copy_from_slice(&n.to_le_bytes());
    }
    bytes[70..72].copy_from_slice(&4_i16.to_le_bytes());
    bytes[72..74].copy_from_slice(&16_i16.to_le_bytes());
    bytes[108..112].copy_from_slice(&352_f32.to_le_bytes());
    bytes[344..348].copy_from_slice(b"n+1\0");
    let nii = dir.path().join("case.nii");
    std::fs::write(&nii, bytes).unwrap();
    let value = check(&nii);
    assert_eq!(value["report"]["applicable"], false);
    assert_eq!(value["report"]["hard"], false);
    assert_eq!(value["content"]["study_uid"], Value::Null);
    cli()
        .args(["verify", "--consistency"])
        .arg(config())
        .args(["--trust-store", "missing"])
        .arg(dir.path())
        .assert()
        .code(2);
    cli()
        .args(["check", "--consistency"])
        .arg(config())
        .arg(dir.path().join("absent"))
        .assert()
        .code(3);
    cli()
        .args(["check", "--consistency"])
        .arg(dir.path().join("absent.toml"))
        .arg(&nii)
        .assert()
        .code(3);
}
fn artifact(dir: &Path, hard: bool) -> Value {
    if hard {
        text(
            &dir.join("1.dcm"),
            dicom_dictionary_std::tags::PATIENT_ID,
            dicom_core::VR::LO,
            "other",
        );
    }
    let (d, p) = digest_series_with_pixels(dir).unwrap();
    let (cfg, hash) = ConsistencyConfig::load(&config()).unwrap();
    let report = consistency::check(&p.geometry, &cfg);
    json!({
        "schema":"medtamper.analysis/2","interpretation":"Statistical evidence, never proof.",
        "model":{"onnx_sha256":"a".repeat(64),"calibration_sha256":"b".repeat(64),"source_run_id":"synthetic"},
        "content":{"study_uid":d.study_uid,"series_uid":d.series_uid,"series_structure_sha256":d.series_structure_sha256,"n_slices":4,"sop_instance_uids":d.instances.iter().map(|i|i.object_ref.clone()).collect::<Vec<_>>()},
        "slice_logits":[0,0,0,0],"slice_probabilities":[0.5,0.5,0.5,0.5],"volume_score":0.125,
        "model_state":{"NoSuspicion":{"score":0.125}},
        "consistency":{"config_sha256":hash,"report":report},
        "forensic_state":if hard {json!({"Suspicious":{"score":0.125,"region_count":0}})} else {json!({"NoSuspicion":{"score":0.125}})},
        "pixel_threshold":0.5,"region_count":0,"regions":[],
        "timings_ms":{"read_digest":0,"preprocess":0,"inference":0,"postprocess":0,"total":0}
    })
}
#[test]
fn bound_recomputation_combines_and_refuses_edits() {
    for hard in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        series(dir.path(), EXPLICIT, false);
        let a = artifact(dir.path(), hard);
        let path = dir.path().join("analysis.json");
        let store = dir.path().join("store.json");
        cli()
            .args(["trust-store", "init", "--out"])
            .arg(&store)
            .assert()
            .success();
        std::fs::write(&path, serde_json::to_vec(&a).unwrap()).unwrap();
        let audit = dir.path().join("audit.jsonl");
        let output = cli()
            .args(["verify", "--consistency"])
            .arg(config())
            .arg("--trust-store")
            .arg(&store)
            .arg("--audit-log")
            .arg(&audit)
            .arg("--analysis")
            .arg(&path)
            .arg(dir.path())
            .assert()
            .code(10)
            .get_output()
            .stdout
            .clone();
        let value: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(value["forensic"], a["forensic_state"]);
        assert_eq!(value["consistency"], a["consistency"]);
        let logged: Value =
            serde_json::from_str(&std::fs::read_to_string(&audit).unwrap()).unwrap();
        assert_eq!(logged["consistency"], a["consistency"]);
        assert!(logged["interpretation"]
            .as_str()
            .unwrap()
            .contains("never proof"));
        assert_eq!(
            value["label"],
            if hard {
                "unverified_forensic_suspicion"
            } else {
                "unverified_no_forensic_suspicion"
            }
        );
        let mut edits = Vec::new();
        let mut old = a.clone();
        old["schema"] = json!("medtamper.analysis/1");
        edits.push(old);
        let mut changed = a.clone();
        changed["consistency"]["report"]["hard"] = json!(!hard);
        edits.push(changed);
        let mut changed = a.clone();
        changed["consistency"]["report"]["findings"] = json!([]);
        if hard {
            edits.push(changed);
        }
        let mut changed = a.clone();
        changed["consistency"]["config_sha256"] = json!("0".repeat(64));
        edits.push(changed);
        let mut changed = a.clone();
        changed["forensic_state"] = json!({"Inconclusive":{"score":0.125}});
        edits.push(changed);
        let mut changed = a.clone();
        changed["model_state"] = json!({"NoSuspicion":{"score":0.5}});
        edits.push(changed);
        let mut changed = a.clone();
        changed["content"]["series_structure_sha256"] = json!("0".repeat(64));
        edits.push(changed);
        for changed in edits {
            std::fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
            let out = cli()
                .args(["verify", "--consistency"])
                .arg(config())
                .arg("--trust-store")
                .arg(&store)
                .arg("--analysis")
                .arg(&path)
                .arg(dir.path())
                .output()
                .unwrap();
            assert!(!out.status.success());
            assert!(out.stdout.is_empty());
        }
        std::fs::write(&path, serde_json::to_vec(&a).unwrap()).unwrap();
        let alternate = dir.path().join("other.toml");
        std::fs::write(
            &alternate,
            std::fs::read_to_string(config())
                .unwrap()
                .replace("gap_ratio = 1.5", "gap_ratio = 1.6"),
        )
        .unwrap();
        let out = cli()
            .args(["verify", "--consistency"])
            .arg(&alternate)
            .arg("--trust-store")
            .arg(&store)
            .arg("--analysis")
            .arg(&path)
            .arg(dir.path())
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
    }
}
