//! Model-independent localization interface; model scores are not provenance proof.
#![deny(missing_docs)]
/// Failures validating model input.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum InferenceError {
    /// Input length differs from the product of the model dimensions.
    #[error("input shape mismatch: expected {expected} elements, got {actual}")]
    ShapeMismatch {
        /// Required element count.
        expected: usize,
        /// Supplied element count.
        actual: usize,
    },
    /// The shape product exceeds the platform's addressable range.
    #[error("input shape element count overflows usize")]
    ShapeOverflow,
}
/// Validate input length against a checked product of the model dimensions.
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
/// A localization backend that validates inputs before inference.
pub trait LocalizationModel {
    /// Return the dimensions expected by the model.
    fn input_shape(&self) -> &[usize];
    /// Infer a probability map; implementations must call [`validate_input`].
    fn infer(&self, input: &[f32]) -> Result<LocalizationOutput, InferenceError>;
}
/// Spatial model output and its calibration status.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationOutput {
    /// Flattened probabilities in model output order.
    pub probability_map: Vec<f32>,
    /// Dimensions of the probability map.
    pub shape: Vec<usize>,
    /// Whether this output uses a calibrated model.
    pub calibrated: bool,
}
#[cfg(test)]
mod tests {
    use super::*;
    struct Dummy;
    impl LocalizationModel for Dummy {
        fn input_shape(&self) -> &[usize] {
            &[2, 2]
        }
        fn infer(&self, input: &[f32]) -> Result<LocalizationOutput, InferenceError> {
            validate_input(self.input_shape(), input)?;
            Ok(LocalizationOutput {
                probability_map: input.to_vec(),
                shape: self.input_shape().to_vec(),
                calibrated: false,
            })
        }
    }
    #[test]
    fn validates_shape() {
        assert_eq!(
            Dummy.infer(&[0.0; 3]),
            Err(InferenceError::ShapeMismatch {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(Dummy.infer(&[0.0; 4]).unwrap().shape, vec![2, 2]);
        assert_eq!(
            validate_input(&[usize::MAX, 2], &[]),
            Err(InferenceError::ShapeOverflow)
        );
    }
}
