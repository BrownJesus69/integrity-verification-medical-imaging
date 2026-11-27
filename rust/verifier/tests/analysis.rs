#[allow(dead_code)]
mod common;
use assert_cmd::Command;
use common::*;
use serde_json::{json, Value};
fn cli() -> Command {
    Command::new(assert_cmd::cargo::cargo_bin!("medtamper-verify"))
}
#[test]
fn parses_new_flags_and_rejects_conflicting_sources() {
    cli().args(["analyze", "--help"]).assert().success();
    cli().args(["verify", "--help"]).assert().success();
    cli()
        .args([
            "analyze",
            "--model",
            "m",
            "--calibration",
            "c",
            "--ort-dylib",
            "o",
            "--consistency",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../configs/consistency.toml"
            ),
            "--threads",
            "1",
            "--batch",
            "8",
            "--pixel-threshold",
            "0.5",
            "missing",
        ])
        .assert()
        .code(3);
    cli().args(["analyze", "missing"]).assert().failure();
    cli()
        .args([
            "verify",
            "--trust-store",
            "s",
            "--analysis",
            "a",
            "--model",
            "m",
            "--calibration",
            "c",
            "--ort-dylib",
            "o",
            "missing",
        ])
        .assert()
        .code(2);
}
#[test]
fn mismatched_analysis_fails_without_decision() {
    let dir = tempfile::tempdir().unwrap();
    series(dir.path(), EXPLICIT, false);
    let d = dicom_integrity::digest_series(dir.path()).unwrap();
    let analysis = json!({
        "schema":"medtamper.analysis/1", "interpretation":"The analysis is statistical suspicion, never proof.",
        "model":{"onnx_sha256":"a".repeat(64),"calibration_sha256":"b".repeat(64),"source_run_id":"synthetic"},
        "content":{"study_uid":d.study_uid,"series_uid":d.series_uid,"series_structure_sha256":"0".repeat(64),"n_slices":4,"sop_instance_uids":d.instances.iter().map(|i|i.object_ref.clone()).collect::<Vec<_>>()},
        "slice_logits":[0,0,0,0],"slice_probabilities":[0.5,0.5,0.5,0.5],"volume_score":0.5,
        "forensic_state":{"Inconclusive":{"score":0.5}},"pixel_threshold":0.5,"region_count":0,"regions":[],
        "timings_ms":{"read_digest":0,"preprocess":0,"inference":0,"postprocess":0,"total":0}
    });
    let artifact = dir.path().join("analysis.json");
    std::fs::write(&artifact, serde_json::to_vec(&analysis).unwrap()).unwrap();
    let result = cli()
        .args([
            "verify",
            "--consistency",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../configs/consistency.toml"
            ),
            "--trust-store",
            "missing",
            "--analysis",
        ])
        .arg(&artifact)
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("missing field"));
}
#[test]
#[ignore = "requires runtime DLL, exported CT model and matching calibration"]
fn real_model_synthetic_ct() {
    let (Ok(dylib), Ok(model_dir), Ok(calibration)) = (
        std::env::var("MEDTAMPER_ORT_DYLIB"),
        std::env::var("MEDTAMPER_E2E_MODEL_DIR"),
        std::env::var("MEDTAMPER_E2E_CALIBRATION"),
    ) else {
        eprintln!("runtime/model/calibration environment absent; skipped");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    series(dir.path(), EXPLICIT, false);
    for i in 0..4 {
        edit(&dir.path().join(format!("{i}.dcm")), |o| {
            use dicom_core::{DataElement, PrimitiveValue, VR};
            use dicom_dictionary_std::tags;
            for tag in [tags::ROWS, tags::COLUMNS] {
                o.put(DataElement::new(tag, VR::US, PrimitiveValue::from(16_u16)));
            }
            o.put(DataElement::new(
                tags::PIXEL_DATA,
                VR::OW,
                PrimitiveValue::U16(vec![0_u16; 256].into()),
            ));
            o.put(DataElement::new(
                tags::RESCALE_SLOPE,
                VR::DS,
                PrimitiveValue::from("1"),
            ));
            o.put(DataElement::new(
                tags::RESCALE_INTERCEPT,
                VR::DS,
                PrimitiveValue::from("-1024"),
            ));
        });
    }
    let result = cli()
        .args([
            "analyze",
            "--consistency",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../configs/consistency.toml"
            ),
            "--model",
        ])
        .arg(std::path::Path::new(&model_dir).join("model.onnx"))
        .arg("--calibration")
        .arg(&calibration)
        .arg("--ort-dylib")
        .arg(&dylib)
        .arg(dir.path())
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let value: Value = serde_json::from_slice(&result).unwrap();
    assert_eq!(value["schema"], "medtamper.analysis/2");
    assert_eq!(value["content"]["n_slices"], 4);
    let artifact = dir.path().join("analysis.json");
    std::fs::write(&artifact, &result).unwrap();
    let store = dir.path().join("store.json");
    cli()
        .args(["trust-store", "init", "--out"])
        .arg(&store)
        .assert()
        .success();
    let config = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../configs/consistency.toml"
    );
    let bound = cli()
        .args(["verify", "--consistency", config, "--trust-store"])
        .arg(&store)
        .arg("--analysis")
        .arg(&artifact)
        .arg(dir.path())
        .assert()
        .code(10)
        .get_output()
        .stdout
        .clone();
    let inline = cli()
        .args(["verify", "--consistency", config, "--trust-store"])
        .arg(&store)
        .arg("--model")
        .arg(std::path::Path::new(&model_dir).join("model.onnx"))
        .arg("--calibration")
        .arg(&calibration)
        .arg("--ort-dylib")
        .arg(&dylib)
        .arg(dir.path())
        .assert()
        .code(10)
        .get_output()
        .stdout
        .clone();
    assert_eq!(
        serde_json::from_slice::<Value>(&bound).unwrap(),
        serde_json::from_slice::<Value>(&inline).unwrap()
    );
}
