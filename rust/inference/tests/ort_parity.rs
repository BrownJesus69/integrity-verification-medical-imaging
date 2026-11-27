//! Cross-language ONNX Runtime parity using external fixtures.
use inference::{fixture::Fixture, ort_backend::OrtLocalizer, InferenceError, LocalizationModel};
use std::path::PathBuf;
#[test]
#[ignore = "needs MEDTAMPER_ORT_DYLIB and MEDTAMPER_ONNX_FIXTURE"]
fn runtime_fixture_parity() {
    let dylib =
        PathBuf::from(std::env::var_os("MEDTAMPER_ORT_DYLIB").expect("MEDTAMPER_ORT_DYLIB"));
    let directory =
        PathBuf::from(std::env::var_os("MEDTAMPER_ONNX_FIXTURE").expect("MEDTAMPER_ONNX_FIXTURE"));
    let fixture = Fixture::load(&directory).unwrap();
    let model_path = directory.parent().unwrap().join("model.onnx");
    let channels = fixture.input_shape[1];
    let mut model = OrtLocalizer::load(&dylib, &model_path, channels, 1).unwrap();
    assert_eq!(model.input_channels(), channels);
    assert!(matches!(
        OrtLocalizer::load(&dylib, &model_path, channels + 1, 1),
        Err(InferenceError::ModelContract(_))
    ));
    assert!(matches!(
        OrtLocalizer::load(&model_path, &model_path, channels, 1),
        Err(InferenceError::DylibConflict)
    ));
    let output = model.infer(&fixture.input, fixture.input_shape).unwrap();
    assert!(!output.calibrated);
    assert_eq!(output.pixel_shape, fixture.pixel_shape);
    for (name, actual, expected) in [
        ("pixel", output.pixel_logits, fixture.pixel_logits),
        ("slice", output.slice_logits, fixture.slice_logits),
    ] {
        assert_eq!(actual.len(), expected.len());
        let diff = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("{name} max abs diff: {diff:e}");
        assert!(diff <= fixture.atol);
    }
    let mut wrong_shape = fixture.input_shape;
    wrong_shape[1] += 1;
    assert!(model.infer(&fixture.input, wrong_shape).is_err());
}
