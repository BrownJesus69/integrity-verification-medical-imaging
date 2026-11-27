//! Hash-verified little-endian float32 parity fixtures.
use crate::{validate_input, validate_shape, InferenceError};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Meta {
    schema: String,
    input_shape: [usize; 4],
    pixel_shape: [usize; 4],
    slice_shape: [usize; 1],
    atol: f32,
    sha256: BTreeMap<String, String>,
}
/// Integrity-checked input and reference logits, in C order.
pub struct Fixture {
    /// Flattened NCHW input.
    pub input: Vec<f32>,
    /// Input dimensions.
    pub input_shape: [usize; 4],
    /// Reference pixel logits.
    pub pixel_logits: Vec<f32>,
    /// Reference pixel dimensions.
    pub pixel_shape: [usize; 4],
    /// Reference slice logits.
    pub slice_logits: Vec<f32>,
    /// Maximum permitted absolute difference.
    pub atol: f32,
}
fn failure(error: impl std::fmt::Display) -> InferenceError {
    InferenceError::Fixture(error.to_string())
}
impl Fixture {
    /// Verify metadata, file hashes, dimensions, byte lengths, and finite values.
    pub fn load(directory: &Path) -> Result<Self, InferenceError> {
        let meta: Meta = serde_json::from_str(
            &std::fs::read_to_string(directory.join("meta.json")).map_err(failure)?,
        )
        .map_err(failure)?;
        let names = ["input.f32", "pixel_logits.f32", "slice_logit.f32"];
        if meta.schema != "medtamper.onnx-fixture/1"
            || !meta.atol.is_finite()
            || meta.atol <= 0.0
            || meta.atol > 1e-3
            || meta.sha256.len() != 3
            || names.iter().any(|n| !meta.sha256.contains_key(*n))
        {
            return Err(failure("invalid fixture metadata"));
        }
        let read = |name: &str, shape: &[usize]| -> Result<Vec<f32>, InferenceError> {
            let bytes = std::fs::read(directory.join(name)).map_err(failure)?;
            if hex::encode(Sha256::digest(&bytes)) != meta.sha256[name]
                || !bytes.len().is_multiple_of(4)
            {
                return Err(failure(format!("hash or byte length mismatch: {name}")));
            }
            let values: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            validate_input(shape, &values)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(failure("nonfinite fixture"));
            }
            Ok(values)
        };
        let input = read(names[0], &meta.input_shape)?;
        validate_shape(&input, meta.input_shape, meta.input_shape[1])?;
        if meta.pixel_shape
            != [
                meta.input_shape[0],
                1,
                meta.input_shape[2],
                meta.input_shape[3],
            ]
            || meta.slice_shape != [meta.input_shape[0]]
        {
            return Err(failure("output shape mismatch"));
        }
        Ok(Self {
            input,
            input_shape: meta.input_shape,
            pixel_logits: read(names[1], &meta.pixel_shape)?,
            pixel_shape: meta.pixel_shape,
            slice_logits: read(names[2], &meta.slice_shape)?,
            atol: meta.atol,
        })
    }
}
