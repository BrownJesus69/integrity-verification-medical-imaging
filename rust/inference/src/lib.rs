//! Statistical localization independent of cryptographic provenance.
#![deny(missing_docs)]
pub mod calibration;
pub mod ct;
pub mod fixture;
pub mod mri;
pub mod ort_backend;
use std::path::PathBuf;
/// Localization validation and execution failures.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum InferenceError {
    /// Input length differs from shape product.
    #[error("expected {expected} elements, got {actual}")]
    ShapeMismatch {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Dimension product overflow.
    #[error("shape overflow")]
    ShapeOverflow,
    /// Invalid model interface or dimensions.
    #[error("model contract: {0}")]
    ModelContract(String),
    /// Runtime initialization or execution failure.
    #[error("runtime: {0}")]
    Runtime(String),
    /// Explicit runtime path does not exist.
    #[error("runtime library not found: {0}")]
    DylibNotFound(PathBuf),
    /// A different library was already initialized.
    #[error("a different runtime library is already initialized")]
    DylibConflict,
    /// Fixture integrity or I/O failure.
    #[error("fixture: {0}")]
    Fixture(String),
}
/// Validate input length against the checked shape product.
pub fn validate_input(shape: &[usize], input: &[f32]) -> Result<(), InferenceError> {
    let expected = shape
        .iter()
        .try_fold(1_usize, |n, d| n.checked_mul(*d))
        .ok_or(InferenceError::ShapeOverflow)?;
    if input.len() != expected {
        return Err(InferenceError::ShapeMismatch {
            expected,
            actual: input.len(),
        });
    }
    Ok(())
}
/// Validate positive NCHW dimensions, channels, spatial multiples, and length.
pub fn validate_shape(
    input: &[f32],
    shape: [usize; 4],
    channels: usize,
) -> Result<(), InferenceError> {
    validate_input(&shape, input)?;
    if shape.contains(&0)
        || channels == 0
        || shape[1] != channels
        || !shape[2].is_multiple_of(16)
        || !shape[3].is_multiple_of(16)
    {
        return Err(InferenceError::ModelContract(
            "require positive NCHW, matching channels, H/W multiples of 16".into(),
        ));
    }
    Ok(())
}
/// Stable logistic function, including large magnitude logits.
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
/// Backend producing logits; runtime sessions require exclusive access.
pub trait LocalizationModel {
    /// Number of input channels.
    fn input_channels(&self) -> usize;
    /// Infer from positive NCHW dimensions with H/W multiples of sixteen.
    fn infer(
        &mut self,
        input: &[f32],
        shape: [usize; 4],
    ) -> Result<LocalizationOutput, InferenceError>;
}
/// Spatial and slice logits with explicit calibration status.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationOutput {
    /// Pixel logits in C order.
    pub pixel_logits: Vec<f32>,
    /// Pixel dimensions, N1HW.
    pub pixel_shape: [usize; 4],
    /// One logit per slice.
    pub slice_logits: Vec<f32>,
    /// False for raw backend output.
    pub calibrated: bool,
}
#[cfg(test)]
mod tests {
    use super::*;
    struct Dummy;
    impl LocalizationModel for Dummy {
        fn input_channels(&self) -> usize {
            1
        }
        fn infer(
            &mut self,
            input: &[f32],
            shape: [usize; 4],
        ) -> Result<LocalizationOutput, InferenceError> {
            validate_shape(input, shape, self.input_channels())?;
            Ok(LocalizationOutput {
                pixel_logits: input.to_vec(),
                pixel_shape: shape,
                slice_logits: vec![0.0; shape[0]],
                calibrated: false,
            })
        }
    }
    #[test]
    fn validation_and_sigmoid() {
        assert!(Dummy.infer(&[0.0; 256], [1, 1, 16, 16]).is_ok());
        assert!(matches!(
            Dummy.infer(&[], [1, 1, 16, 16]),
            Err(InferenceError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            validate_input(&[usize::MAX, 2], &[]),
            Err(InferenceError::ShapeOverflow)
        ));
        for shape in [[1, 2, 16, 16], [1, 1, 15, 16], [0, 1, 16, 16]] {
            assert!(validate_shape(&vec![0.0; shape.iter().product()], shape, 1).is_err());
        }
        assert_eq!(sigmoid(100.0), 1.0);
        assert!(sigmoid(-100.0) >= 0.0 && sigmoid(-100.0) < 1e-40);
    }
}
