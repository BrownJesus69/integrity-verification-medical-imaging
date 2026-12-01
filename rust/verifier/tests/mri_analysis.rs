//! MRI export rejection, saved-analysis binding and optional real-model execution.
use assert_cmd::Command;
use dicom_integrity::consistency::{self, ConsistencyConfig};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

fn cli() -> Command {
    Command::new(assert_cmd::cargo::cargo_bin!("medtamper-verify"))
}
fn config() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/consistency.toml")
}
fn image() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../inference/tests/fixtures/mri/synthetic.nii.gz")
}
fn calibration() -> Value {
    json!({"schema":"medtamper.calibration/1", "version":"v1",
        "config_sha256":"a".repeat(64), "source_run_id":"synthetic",
        "predictions_sha256":"b".repeat(64), "cache_manifest_sha256":"c".repeat(64),
        "logit_source":"column", "model":{"pipeline":"branch","modality":"mri","slab":3},
        "slice_calibration":{"method":"none"}, "volume":{"aggregator":"topk_mean","k":3},
        "band":{"t_low":0.375,"t_high":0.875,"fpr_max":0.05,"fnr_max":0.05,"collapsed":false}})
}
fn write(path: &Path, value: &Value) {
    std::fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

#[test]
fn export_and_calibration_mismatch_fail_before_runtime_loading() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.onnx");
    let cal = dir.path().join("calibration.json");
    // Deliberately invalid ONNX bytes: contract checks must fail before runtime loading.
    std::fs::write(&model, b"invalid-model").unwrap();
    let export = json!({"onnx_sha256":hex::encode(Sha256::digest(b"invalid-model")),
        "run_id":"synthetic", "pipeline":"branch","modality":"mri","slab":3,"in_channels":12});
    let cases = [
        ("pipeline", json!("naive"), "unsupported"),
        ("modality", json!("ct"), "unsupported"),
        ("in_channels", json!(3), "export model contract"),
        ("slab", json!(2), "export model contract"),
        ("run_id", json!(""), "export model contract"),
        ("ct_input", json!("hu1000"), "unsupported"),
        ("onnx_sha256", json!("0".repeat(64)), "ONNX SHA256 mismatch"),
        (
            "run_id",
            json!("different-run"),
            "calibration model/run identity mismatch",
        ),
    ];
    for (key, value, expected) in cases {
        let mut changed = export.clone();
        changed[key] = value;
        write(&dir.path().join("export.json"), &changed);
        write(&cal, &calibration());
        let output = cli()
            .args(["analyze", "--consistency"])
            .arg(config())
            .arg("--model")
            .arg(&model)
            .arg("--calibration")
            .arg(&cal)
            .args(["--ort-dylib", "missing-runtime"])
            .arg(image())
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "{key}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    write(&dir.path().join("export.json"), &export);
    for key in ["modality", "pipeline", "slab"] {
        let mut changed = calibration();
        changed["model"][key] = json!("mismatch");
        write(&cal, &changed);
        let output = cli()
            .args(["analyze", "--consistency"])
            .arg(config())
            .arg("--model")
            .arg(&model)
            .arg("--calibration")
            .arg(&cal)
            .args(["--ort-dylib", "missing-runtime"])
            .arg(image())
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr)
            .contains("calibration model/run identity mismatch"));
    }
}

#[test]
fn saved_mri_analysis_preserves_missing_provenance_and_binds_depth_case_and_digest() {
    let dir = tempfile::tempdir().unwrap();
    let image = image();
    let d = dicom_integrity::digest_nifti_set(&image).unwrap();
    let (cfg, hash) = ConsistencyConfig::load(&config()).unwrap();
    let bound = json!({"config_sha256":hash,"report":consistency::check(&Default::default(),&cfg)});
    let state = json!({"NoSuspicion":{"score":0.125}});
    let analysis = json!({"schema":"medtamper.analysis/2","interpretation":"Statistical suspicion, never proof.",
        "model":{"onnx_sha256":"a".repeat(64),"calibration_sha256":"b".repeat(64),"source_run_id":"synthetic"},
        "content":{"study_uid":"","series_uid":"","case_id":d.case_id,"series_structure_sha256":d.series_structure_sha256,
        "n_slices":3,"sop_instance_uids":d.instances.iter().map(|i| &i.object_ref).collect::<Vec<_>>()},
        "slice_logits":[-1.9459101,-1.9459101,-1.9459101],"slice_probabilities":[0.125,0.125,0.125],
        "volume_score":0.125,"model_state":state,"forensic_state":state,"consistency":bound,
        "pixel_threshold":0.5,"region_count":0,"regions":[],
        "timings_ms":{"read_digest":0,"preprocess":0,"inference":0,"postprocess":0,"total":0}});
    let artifact = dir.path().join("analysis.json");
    let store = dir.path().join("store.json");
    cli()
        .args(["trust-store", "init", "--out"])
        .arg(&store)
        .assert()
        .success();
    write(&artifact, &analysis);
    let result = cli()
        .args(["verify", "--consistency"])
        .arg(config())
        .arg("--trust-store")
        .arg(&store)
        .arg("--analysis")
        .arg(&artifact)
        .arg(&image)
        .assert()
        .code(10)
        .get_output()
        .stdout
        .clone();
    let value: Value = serde_json::from_slice(&result).unwrap();
    assert_eq!(value["forensic"], state);
    assert_eq!(value["provenance"], json!("Missing"));
    for (key, value) in [
        ("n_slices", json!(1)),
        ("case_id", json!("another-case")),
        ("series_structure_sha256", json!("0".repeat(64))),
        ("sop_instance_uids", json!([])),
    ] {
        let mut changed = analysis.clone();
        changed["content"][key] = value;
        write(&artifact, &changed);
        let result = cli()
            .args(["verify", "--consistency"])
            .arg(config())
            .arg("--trust-store")
            .arg(&store)
            .arg("--analysis")
            .arg(&artifact)
            .arg(&image)
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr)
            .contains("analysis does not match verified content"));
    }
}

#[test]
#[ignore = "requires MEDTAMPER_ORT_DYLIB, MEDTAMPER_MRI_MODEL_DIR and MEDTAMPER_MRI_CALIBRATION"]
fn real_model_synthetic_mri_analyze_and_verify() {
    let dylib = std::env::var_os("MEDTAMPER_ORT_DYLIB").expect("MEDTAMPER_ORT_DYLIB");
    let model = PathBuf::from(
        std::env::var_os("MEDTAMPER_MRI_MODEL_DIR").expect("MEDTAMPER_MRI_MODEL_DIR"),
    )
    .join("model.onnx");
    let cal = std::env::var_os("MEDTAMPER_MRI_CALIBRATION").expect("MEDTAMPER_MRI_CALIBRATION");
    let dir = tempfile::tempdir().unwrap();
    let artifact = dir.path().join("analysis.json");
    let output = cli()
        .args(["analyze", "--consistency"])
        .arg(config())
        .arg("--model")
        .arg(&model)
        .arg("--calibration")
        .arg(&cal)
        .arg("--ort-dylib")
        .arg(&dylib)
        .args(["--batch", "2", "--out"])
        .arg(&artifact)
        .arg(image())
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let analysis: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(analysis["schema"], "medtamper.analysis/2");
    assert_eq!(analysis["content"]["n_slices"], 3);
    assert_eq!(analysis["slice_logits"].as_array().unwrap().len(), 3);
    let store = dir.path().join("store.json");
    cli()
        .args(["trust-store", "init", "--out"])
        .arg(&store)
        .assert()
        .success();
    let saved = cli()
        .args(["verify", "--consistency"])
        .arg(config())
        .arg("--trust-store")
        .arg(&store)
        .arg("--analysis")
        .arg(&artifact)
        .arg(image())
        .assert()
        .code(10)
        .get_output()
        .stdout
        .clone();
    let inline = cli()
        .args(["verify", "--consistency"])
        .arg(config())
        .arg("--trust-store")
        .arg(&store)
        .arg("--model")
        .arg(&model)
        .arg("--calibration")
        .arg(&cal)
        .arg("--ort-dylib")
        .arg(&dylib)
        .args(["--batch", "2"])
        .arg(image())
        .assert()
        .code(10)
        .get_output()
        .stdout
        .clone();
    let saved: Value = serde_json::from_slice(&saved).unwrap();
    let inline: Value = serde_json::from_slice(&inline).unwrap();
    assert_eq!(saved["provenance"], json!("Missing"));
    assert_eq!(saved["forensic"], analysis["forensic_state"]);
    assert_eq!(saved, inline);
}
