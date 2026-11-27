//! End-to-end content, signature and policy verification through the executable.
#[allow(dead_code)]
mod common;
use common::*;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};
fn run(args: &[&str], code: i32) -> Value {
    let output = assert_cmd::Command::cargo_bin("medtamper-verify")
        .unwrap()
        .args(args)
        .assert()
        .code(code)
        .get_output()
        .stdout
        .clone();
    if output.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&output).unwrap_or(Value::Null)
    }
}
fn p(path: &Path) -> &str {
    path.to_str().unwrap()
}
struct Fixture {
    root: tempfile::TempDir,
    dir: PathBuf,
    store: PathBuf,
    key: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("series");
        series(&dir, EXPLICIT, false);
        let store = root.path().join("trust.json");
        let key = root.path().join("acq.key.json");
        run(&["keygen", "--out-dir", p(root.path()), "--name", "acq"], 0);
        run(&["trust-store", "init", "--out", p(&store)], 0);
        run(
            &[
                "trust-store",
                "add-key",
                "--store",
                p(&store),
                "--pub",
                p(&root.path().join("acq.pub.json")),
                "--roles",
                "acquisition,archive",
                "--modalities",
                "CT",
                "--not-before",
                "2020-01-01T00:00:00Z",
            ],
            0,
        );
        Self {
            root,
            dir,
            store,
            key,
        }
    }
    fn sign(&self) {
        run(
            &[
                "sign",
                "--key",
                p(&self.key),
                "--role",
                "acquisition",
                "--source-ref",
                "synthetic",
                p(&self.dir),
            ],
            0,
        );
    }
    fn verify(&self, code: i32, label: &str) -> Value {
        let v = run(
            &["verify", "--trust-store", p(&self.store), p(&self.dir)],
            code,
        );
        assert_eq!(v["label"], label);
        v
    }
    fn manifest(&self) -> PathBuf {
        self.dir.join("medtamper.manifest.json")
    }
    fn edit_store(&self, change: impl FnOnce(&mut Value)) {
        edit_json(&self.store, change);
    }
}
fn edit_json(path: &Path, change: impl FnOnce(&mut Value)) {
    let mut v: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    change(&mut v);
    fs::write(path, serde_json::to_vec(&v).unwrap()).unwrap();
}
#[test]
fn keygen_sign_verify_and_missing() {
    let f = Fixture::new();
    f.verify(10, "unverified_not_analyzed");
    f.sign();
    f.verify(0, "verified");
    let hash = run(&["hash", p(&f.dir)], 0);
    assert_eq!(hash["instances"].as_array().unwrap().len(), 4);
    let old = fs::read(&f.key).unwrap();
    run(
        &["keygen", "--out-dir", p(f.root.path()), "--name", "acq"],
        1,
    );
    assert_eq!(old, fs::read(&f.key).unwrap());
}
#[test]
fn pixel_edit_is_exactly_one_pixel_mismatch() {
    let f = Fixture::new();
    f.sign();
    pixel(&f.dir.join("1.dcm"));
    let v = f.verify(30, "integrity_violation");
    assert_eq!(
        v["provenance"]["ContentMismatch"]["mismatches"],
        json!([{"object_ref":"2.25.10002","component":"Pixel"}])
    );
}
#[test]
fn deleted_and_duplicate_slices_are_structure_mismatches() {
    for duplicate in [false, true] {
        let f = Fixture::new();
        f.sign();
        if duplicate {
            fs::copy(f.dir.join("3.dcm"), f.dir.join("extra.DCM")).unwrap();
        } else {
            fs::remove_file(f.dir.join("3.dcm")).unwrap();
        }
        let v = f.verify(30, "integrity_violation");
        assert_eq!(
            v["provenance"]["ContentMismatch"]["mismatches"],
            json!([{"object_ref":"2.25.10004","component":"SeriesStructure"}])
        );
    }
}
#[test]
fn signature_tampered_is_verification_failed() {
    let f = Fixture::new();
    f.sign();
    edit_json(&f.manifest(), |v| {
        let s = v["signature_hex"].as_str().unwrap();
        v["signature_hex"] =
            format!("{}{}", if &s[..2] == "00" { "01" } else { "00" }, &s[2..]).into();
    });
    assert_eq!(
        f.verify(20, "verification_failed")["provenance"],
        "SignatureInvalid"
    );
}
#[test]
fn absent_and_revoked_signers_are_untrusted() {
    for revoked in [false, true] {
        let f = Fixture::new();
        f.sign();
        f.edit_store(|v| {
            if revoked {
                v["keys"][0]["revoked"] = true.into()
            } else {
                v["keys"] = json!([])
            }
        });
        f.verify(20, "untrusted_signer");
    }
}
#[test]
fn replay_on_another_series() {
    let f = Fixture::new();
    f.sign();
    for i in 0..4 {
        common::text(
            &f.dir.join(format!("{i}.dcm")),
            dicom_dictionary_std::tags::SERIES_INSTANCE_UID,
            dicom_core::VR::UI,
            "2.25.999",
        );
    }
    let v = f.verify(20, "verification_failed");
    assert!(v["provenance"]["Replayed"].is_object());
}
#[test]
fn authorized_transcode_and_disallowed_transform() {
    let f = Fixture::new();
    f.sign();
    let parent = f.root.path().join("parent.json");
    fs::copy(f.manifest(), &parent).unwrap();
    run(
        &["keygen", "--out-dir", p(f.root.path()), "--name", "derive"],
        0,
    );
    run(
        &[
            "trust-store",
            "add-key",
            "--store",
            p(&f.store),
            "--pub",
            p(&f.root.path().join("derive.pub.json")),
            "--roles",
            "derivation",
            "--modalities",
            "CT",
            "--not-before",
            "2020-01-01T00:00:00Z",
        ],
        0,
    );
    series(&f.dir, IMPLICIT, false);
    for (transform, label) in [
        ("lossless-transcode", "verified_authorized_derivation"),
        ("unapproved", "policy_violation"),
    ] {
        run(
            &[
                "sign",
                "--key",
                p(&f.root.path().join("derive.key.json")),
                "--role",
                "derivation",
                "--source-ref",
                "synthetic",
                "--parent",
                p(&parent),
                "--derivation",
                transform,
                p(&f.dir),
            ],
            0,
        );
        let v = run(
            &[
                "verify",
                "--trust-store",
                p(&f.store),
                "--parent",
                p(&parent),
                p(&f.dir),
            ],
            if transform == "lossless-transcode" {
                0
            } else {
                20
            },
        );
        assert_eq!(v["label"], label);
    }
}
#[test]
fn original_derivation_role_and_required_manifest_policy() {
    let f = Fixture::new();
    f.edit_store(|v| v["require_manifest"] = true.into());
    f.verify(20, "missing_provenance_policy_violation");
    run(
        &[
            "sign",
            "--key",
            p(&f.key),
            "--role",
            "derivation",
            "--source-ref",
            "synthetic",
            p(&f.dir),
        ],
        0,
    );
    let v = f.verify(20, "policy_violation");
    assert_eq!(
        v["policy"]["Violation"]["rule"],
        "signer_role_not_authorized"
    );
}
#[test]
fn audit_exactly_one_line_per_verify_and_no_paths() {
    let f = Fixture::new();
    let audit = f.root.path().join("audit.jsonl");
    for signed in [false, true] {
        if signed {
            f.sign();
        }
        run(
            &[
                "verify",
                "--trust-store",
                p(&f.store),
                "--audit-log",
                p(&audit),
                p(&f.dir),
            ],
            if signed { 0 } else { 10 },
        );
    }
    let text = fs::read_to_string(audit).unwrap();
    assert_eq!(text.lines().count(), 2);
    for (i, line) in text.lines().enumerate() {
        let v: Value = serde_json::from_str(line).unwrap();
        assert_eq!(v.as_object().unwrap().len(), 12); // includes case_id and forensic
        assert_eq!(v["forensic"], "NotRun");
        assert_eq!(v["manifest_id"].is_null(), i == 0);
        assert!(!line.contains(p(f.root.path())));
        assert!(v.get("pixel_data").is_none());
    }
}
#[test]
fn digest_failure_exits_three_without_decision() {
    let f = Fixture::new();
    fs::write(f.dir.join("0.dcm"), b"invalid DICOM").unwrap();
    let output = assert_cmd::Command::cargo_bin("medtamper-verify")
        .unwrap()
        .args(["verify", "--trust-store", p(&f.store), p(&f.dir)])
        .assert()
        .code(3)
        .get_output()
        .clone();
    assert!(output.stdout.is_empty());
    assert!(!output.stderr.is_empty());
}
#[test]
#[ignore]
fn real_lidc_series_roundtrip() {
    let Some(dir) = std::env::var_os("MEDTAMPER_LIDC_SERIES") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let f = Fixture::new();
    let out = f.root.path().join("real.manifest.json");
    run(&["hash", p(&dir)], 0);
    run(
        &[
            "sign",
            "--key",
            p(&f.key),
            "--role",
            "acquisition",
            "--source-ref",
            "local-validation",
            "--out",
            p(&out),
            p(&dir),
        ],
        0,
    );
    let v = run(
        &[
            "verify",
            "--trust-store",
            p(&f.store),
            "--manifest",
            p(&out),
            p(&dir),
        ],
        0,
    );
    assert_eq!(v["label"], "verified");
}
