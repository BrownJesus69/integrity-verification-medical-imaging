//! Cross-language calibration parity against Python reference volumes.
use inference::calibration::Calibration;
use serde::Deserialize;
use std::path::PathBuf;
use trust_policy::ForensicState;

#[derive(Deserialize)]
struct Reference {
    schema: String,
    calibration_sha256: String,
    volumes: Vec<Volume>,
}

#[derive(Deserialize)]
struct Volume {
    sample_id: String,
    logits: Vec<f32>,
    score: f64,
    state: String,
}

fn state_name(state: &ForensicState) -> &'static str {
    match state {
        ForensicState::NotRun => "NotRun",
        ForensicState::NoSuspicion { .. } => "NoSuspicion",
        ForensicState::Suspicious { .. } => "Suspicious",
        ForensicState::Inconclusive { .. } => "Inconclusive",
    }
}

#[test]
#[ignore = "needs MEDTAMPER_CALIBRATION_DIR (calibration.json + crosscheck.json)"]
fn python_reference_volumes() {
    use sha2::Digest;
    let directory = PathBuf::from(
        std::env::var_os("MEDTAMPER_CALIBRATION_DIR").expect("MEDTAMPER_CALIBRATION_DIR"),
    );
    let bytes = std::fs::read(directory.join("calibration.json")).unwrap();
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(directory.join("crosscheck.json")).unwrap()).unwrap();
    assert_eq!(reference.schema, "medtamper.calibration-crosscheck/1");
    assert_eq!(
        hex::encode(sha2::Sha256::digest(&bytes)),
        reference.calibration_sha256
    );
    let calibration = Calibration::from_json(std::str::from_utf8(&bytes).unwrap()).unwrap();
    assert!(!reference.volumes.is_empty());
    let mut worst = 0.0_f64;
    for volume in &reference.volumes {
        let score = calibration.volume_score(&volume.logits).unwrap();
        let diff = (f64::from(score) - volume.score).abs();
        worst = worst.max(diff);
        assert!(diff <= 1e-6, "{}: score diff {diff:e}", volume.sample_id);
        let state = state_name(&calibration.forensic_state(score, 1));
        assert_eq!(state, volume.state, "{}: state", volume.sample_id);
    }
    println!(
        "volumes {} max score diff {worst:e}",
        reference.volumes.len()
    );
}
