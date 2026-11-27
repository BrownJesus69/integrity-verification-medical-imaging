//! Fixture integrity failures must be detected before inference.
use inference::{fixture::Fixture, InferenceError};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
fn write(directory: &Path) -> Value {
    let input = vec![0_u8; 16 * 16 * 4];
    let pixels = input.clone();
    let slices = vec![0_u8; 4];
    let mut hashes = serde_json::Map::new();
    for (name, bytes) in [
        ("input.f32", input),
        ("pixel_logits.f32", pixels),
        ("slice_logit.f32", slices),
    ] {
        std::fs::write(directory.join(name), &bytes).unwrap();
        hashes.insert(name.into(), json!(hex::encode(Sha256::digest(&bytes))));
    }
    json!({"schema":"medtamper.onnx-fixture/1", "input_shape":[1,1,16,16], "pixel_shape":[1,1,16,16], "slice_shape":[1], "atol":0.0001,"sha256":hashes})
}
fn meta(directory: &Path, value: &Value) {
    std::fs::write(directory.join("meta.json"), value.to_string()).unwrap();
}
#[test]
fn validates_fixture_hashes_and_lengths() {
    let temp = tempfile::tempdir().unwrap();
    let directory = temp.path();
    let original = write(directory);
    meta(directory, &original);
    assert_eq!(Fixture::load(directory).unwrap().input.len(), 256);
    std::fs::write(directory.join("input.f32"), [0_u8; 4]).unwrap();
    assert!(matches!(
        Fixture::load(directory),
        Err(InferenceError::Fixture(_))
    ));
    let mut v = original.clone();
    v["sha256"]["input.f32"] = json!(hex::encode(Sha256::digest([0_u8; 4])));
    meta(directory, &v);
    assert!(matches!(
        Fixture::load(directory),
        Err(InferenceError::ShapeMismatch { .. })
    ));
    let mut v = write(directory);
    std::fs::write(directory.join("slice_logit.f32"), [0_u8; 3]).unwrap();
    v["sha256"]["slice_logit.f32"] = json!(hex::encode(Sha256::digest([0_u8; 3])));
    meta(directory, &v);
    assert!(Fixture::load(directory).is_err());
    let mut v = write(directory);
    let nan = f32::NAN.to_le_bytes();
    std::fs::write(directory.join("slice_logit.f32"), nan).unwrap();
    v["sha256"]["slice_logit.f32"] = json!(hex::encode(Sha256::digest(nan)));
    meta(directory, &v);
    assert!(Fixture::load(directory).is_err());
    write(directory);
    for (pointer, value) in [
        ("/schema", json!("bad")),
        ("/atol", json!(0)),
        ("/pixel_shape", json!([1, 2, 16, 16])),
        ("/slice_shape", json!([2])),
        ("/input_shape", json!([0, 1, 16, 16])),
    ] {
        let mut v = original.clone();
        *v.pointer_mut(pointer).unwrap() = value;
        meta(directory, &v);
        assert!(Fixture::load(directory).is_err(), "{pointer}");
    }
}
