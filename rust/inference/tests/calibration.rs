//! Calibration contract regression checks.
use inference::calibration::{Calibration, CalibrationError};
use serde_json::{json, Value};
use trust_policy::ForensicState;
fn artifact() -> Value {
    json!({"schema":"medtamper.calibration/1", "version":"v1",
        "config_sha256":"a".repeat(64), "source_run_id":"synthetic",
        "predictions_sha256":"b".repeat(64), "cache_manifest_sha256":"c".repeat(64),
        "logit_source":"column", "model":{"pipeline":"branch","modality":"ct","slab":3},
        "slice_calibration":{"method":"none"}, "volume":{"aggregator":"topk_mean","k":3},
        "band":{"t_low":0.375,"t_high":0.875,"fpr_max":0.05,"fnr_max":0.05,"collapsed":false}})
}
fn parse(v: &Value) -> Result<Calibration, CalibrationError> {
    Calibration::from_json(&v.to_string())
}
#[test]
fn invariant_errors() {
    let cases = [
        ("/schema", json!("other"), "schema"),
        ("/version", json!(""), "version"),
        ("/version", json!("../v1"), "version"),
        ("/config_sha256", json!("bad"), "sha256"),
        ("/predictions_sha256", json!("z".repeat(64)), "sha256"),
        ("/cache_manifest_sha256", json!("bad"), "sha256"),
        ("/source_run_id", json!(""), "source_run_id"),
        ("/logit_source", json!("other"), "logit_source"),
        ("/model/pipeline", json!("other"), "pipeline"),
        ("/model/modality", json!("other"), "modality"),
        ("/model/slab", json!(2), "slab"),
        ("/volume/aggregator", json!("max"), "aggregator"),
        ("/volume/k", json!(0), "k"),
        ("/band/t_low", json!(-0.1), "band thresholds"),
        ("/band/t_low", json!(0.9), "band thresholds"),
        ("/band/t_high", json!(1.1), "band thresholds"),
        ("/band/fpr_max", json!(0.0), "fpr_max"),
        ("/band/fpr_max", json!(1.0), "fpr_max"),
        ("/band/fnr_max", json!(0.0), "fnr_max"),
        ("/band/fnr_max", json!(1.0), "fnr_max"),
        (
            "/slice_calibration",
            json!({"method":"temperature","temperature":0}),
            "temperature",
        ),
        (
            "/slice_calibration",
            json!({"method":"temperature","temperature":-2}),
            "temperature",
        ),
        (
            "/slice_calibration",
            json!({"method":"platt","a":0,"b":0}),
            "platt",
        ),
        (
            "/slice_calibration",
            json!({"method":"platt","a":-1,"b":0}),
            "platt",
        ),
        (
            "/slice_calibration",
            json!({"method":"isotonic","x":[],"y":[]}),
            "isotonic lengths",
        ),
        (
            "/slice_calibration",
            json!({"method":"isotonic","x":[0,1],"y":[0]}),
            "isotonic lengths",
        ),
        (
            "/slice_calibration",
            json!({"method":"isotonic","x":[1,0],"y":[0,1]}),
            "isotonic x",
        ),
        (
            "/slice_calibration",
            json!({"method":"isotonic","x":[0,0],"y":[0,1]}),
            "isotonic x",
        ),
        (
            "/slice_calibration",
            json!({"method":"isotonic","x":[0,1],"y":[1,0]}),
            "isotonic y",
        ),
        (
            "/slice_calibration",
            json!({"method":"isotonic","x":[0],"y":[-0.1]}),
            "isotonic y",
        ),
        (
            "/slice_calibration",
            json!({"method":"isotonic","x":[0],"y":[1.1]}),
            "isotonic y",
        ),
    ];
    for (pointer, value, expected) in cases {
        let mut v = artifact();
        *v.pointer_mut(pointer).unwrap() = value;
        assert!(
            matches!(parse(&v), Err(CalibrationError::Invalid(e)) if e == expected),
            "{pointer}: {v}"
        );
    }
}
#[test]
fn closed_schema_and_nonfinite_json() {
    for pointer in ["", "/model", "/volume", "/band", "/slice_calibration"] {
        let mut v = artifact();
        v.pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unknown".into(), json!(1));
        assert!(
            matches!(parse(&v), Err(CalibrationError::Json(_))),
            "{pointer}"
        );
    }
    for slice in [
        json!({"method":"none","temperature":1}),
        json!({"method":"temperature","temperature":1,"x":[]}),
        json!({"method":"isotonic","x":[0],"y":[0],"temperature":1}),
        json!({"method":"other"}),
    ] {
        let mut v = artifact();
        v["slice_calibration"] = slice;
        assert!(matches!(parse(&v), Err(CalibrationError::Json(_))));
    }
    for pointer in [
        "/band/t_low",
        "/band/t_high",
        "/band/fpr_max",
        "/band/fnr_max",
    ] {
        let mut v = artifact();
        *v.pointer_mut(pointer).unwrap() = json!("nonfinite-token");
        for token in ["NaN", "Infinity", "1e999"] {
            assert!(matches!(
                Calibration::from_json(&v.to_string().replace("\"nonfinite-token\"", token)),
                Err(CalibrationError::Json(_))
            ));
        }
    }
    for slice in [
        json!({"method":"temperature","temperature":"nonfinite-token"}),
        json!({"method":"isotonic","x":["nonfinite-token"],"y":[0]}),
        json!({"method":"isotonic","x":[0],"y":["nonfinite-token"]}),
    ] {
        let mut v = artifact();
        v["slice_calibration"] = slice;
        assert!(
            Calibration::from_json(&v.to_string().replace("\"nonfinite-token\"", "1e999")).is_err()
        );
    }
}
#[test]
fn numerical_calibration_and_boundaries() {
    let mut v = artifact();
    let c = parse(&v).unwrap();
    assert_eq!(c.calibrate_slice(0.0), 0.5);
    assert!((c.volume_score(&[-2.0, 2.0]).unwrap() - 0.5).abs() < 1e-6);
    assert!(matches!(c.volume_score(&[]), Err(CalibrationError::Empty)));
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            c.volume_score(&[x]),
            Err(CalibrationError::NonFinite)
        ));
    }
    // Thresholds are exact in binary, so these f32 scores lie exactly on the boundaries.
    for score in [0.375, 0.875, 0.6] {
        assert_eq!(
            c.forensic_state(score, 2),
            ForensicState::Inconclusive { score }
        );
    }
    assert_eq!(
        c.forensic_state(0.1, 2),
        ForensicState::NoSuspicion { score: 0.1 }
    );
    // Comparison is in f64: an f32 just below t_low is not rounded up onto the boundary.
    let below = 0.375_f32 - f32::EPSILON;
    assert_eq!(
        c.forensic_state(below, 2),
        ForensicState::NoSuspicion { score: below }
    );
    assert_eq!(
        c.forensic_state(0.9, 2),
        ForensicState::Suspicious {
            score: 0.9,
            region_count: 2
        }
    );
    v["volume"]["k"] = json!(1);
    assert!((parse(&v).unwrap().volume_score(&[-2.0, 0.0, 2.0]).unwrap() - 0.8807971).abs() < 1e-6);
    v["slice_calibration"] = json!({"method":"temperature","temperature":2.0});
    assert!((parse(&v).unwrap().calibrate_slice(2.0) - 0.7310586).abs() < 1e-6);
    v["slice_calibration"] = json!({"method":"isotonic","x":[0.25,0.75],"y":[0.1,0.9]});
    let c = parse(&v).unwrap();
    assert_eq!(c.calibrate_slice(-100.0), 0.1);
    assert_eq!(c.calibrate_slice(100.0), 0.9);
    assert!((c.calibrate_slice(0.0) - 0.5).abs() < 1e-6);
    v["slice_calibration"] = json!({"method":"isotonic","x":[0.5],"y":[0.3]});
    let c = parse(&v).unwrap();
    for x in [-100.0, 0.0, 100.0] {
        assert_eq!(c.calibrate_slice(x), 0.3);
    }
    v["band"]["t_low"] = json!(0.5);
    v["band"]["t_high"] = json!(0.5);
    v["band"]["collapsed"] = json!(true);
    assert!(matches!(
        parse(&v).unwrap().forensic_state(0.5, 0),
        ForensicState::Inconclusive { .. }
    ));
}

#[test]
fn load_and_exact_breakpoints() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("calibration.json");
    assert!(matches!(
        Calibration::load(&path),
        Err(CalibrationError::Io(_))
    ));
    let mut v = artifact();
    v["slice_calibration"] = json!({"method":"isotonic","x":[0.25,0.5,0.75],"y":[0.1,0.6,0.6]});
    std::fs::write(&path, v.to_string()).unwrap();
    let c = Calibration::load(&path).unwrap();
    assert_eq!(c.calibrate_slice(0.0), 0.6);
    assert!((c.calibrate_slice(3.0_f32.ln()) - 0.6).abs() < 1e-6);
    assert!((c.calibrate_slice(-3.0_f32.ln()) - 0.1).abs() < 1e-6);
    for (pipeline, modality, slab, source) in [
        ("naive", "both", 1, "derived_from_probability"),
        ("branch", "mri", 5, "column"),
    ] {
        v["model"] = json!({"pipeline":pipeline,"modality":modality,"slab":slab});
        v["logit_source"] = json!(source);
        assert!(parse(&v).is_ok());
    }
}
#[test]
fn platt_values_and_versions() {
    let mut value = artifact();
    value["version"] = json!("v2");
    value["slice_calibration"] = json!({"method":"platt","a":0.5,"b":-1.0});
    let calibration = parse(&value).unwrap();
    // sigmoid(0.5 * 2 - 1) = 0.5; sigmoid(0.5 * 0 - 1) = 0.26894142.
    assert!((calibration.calibrate_slice(2.0) - 0.5).abs() < 1e-7);
    assert!((calibration.calibrate_slice(0.0) - 0.268_941_42).abs() < 1e-7);
    value["slice_calibration"] = json!({"method":"platt","a":1.0,"b":0.0,"extra":1});
    assert!(matches!(parse(&value), Err(CalibrationError::Json(_))));
}
