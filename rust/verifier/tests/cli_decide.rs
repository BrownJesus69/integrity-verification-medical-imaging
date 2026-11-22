//! Exercise the trust decision interface through the real executable.
#[test]
fn missing_provenance_with_suspicion_requires_review() {
    let output = assert_cmd::Command::cargo_bin("medtamper-verify")
        .unwrap()
        .args([
            "decide",
            "--provenance",
            "missing",
            "--policy",
            "compliant",
            "--forensic",
            "suspicious",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let decision: serde_json::Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(decision["action"], "ReviewRequired");
    assert_eq!(decision["basis"], "Forensic");
}
