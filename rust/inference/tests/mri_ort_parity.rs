//! Optional CPU parity against the Python exporter's MRI reference logits.
use inference::{fixture::Fixture, ort_backend::OrtLocalizer, LocalizationModel};
use std::path::PathBuf;

#[test]
#[ignore = "requires MEDTAMPER_ORT_DYLIB and MEDTAMPER_MRI_ONNX_FIXTURE"]
fn mri_runtime_fixture_parity() {
    let dylib =
        PathBuf::from(std::env::var_os("MEDTAMPER_ORT_DYLIB").expect("MEDTAMPER_ORT_DYLIB"));
    let directory = PathBuf::from(
        std::env::var_os("MEDTAMPER_MRI_ONNX_FIXTURE").expect("MEDTAMPER_MRI_ONNX_FIXTURE"),
    );
    let export: serde_json::Value = serde_json::from_slice(
        &std::fs::read(directory.parent().unwrap().join("export.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(export["pipeline"], "branch");
    assert_eq!(export["modality"], "mri");
    let fixture = Fixture::load(&directory).unwrap();
    let slab = export["slab"].as_u64().unwrap() as usize;
    assert!([1, 3, 5].contains(&slab));
    assert_eq!(fixture.input_shape[1], 4 * slab);
    let model_path = directory.parent().unwrap().join("model.onnx");
    let mut model = OrtLocalizer::load(&dylib, &model_path, 4 * slab, 1).unwrap();
    let output = model.infer(&fixture.input, fixture.input_shape).unwrap();
    assert!(!output.calibrated);
    assert_eq!(output.pixel_shape, fixture.pixel_shape);
    for (actual, expected) in [
        (output.pixel_logits, fixture.pixel_logits),
        (output.slice_logits, fixture.slice_logits),
    ] {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(&expected) {
            assert!(a.is_finite() && (a - b).abs() <= fixture.atol);
        }
    }
}
