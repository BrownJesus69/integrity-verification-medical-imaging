//! Explicitly loaded ONNX Runtime CPU localization.
use crate::{validate_shape, InferenceError, LocalizationModel, LocalizationOutput};
use ort::{environment::Environment, session::Session, value::Tensor};
use std::{
    path::{Path, PathBuf},
    sync::OnceLock,
};
static RUNTIME: OnceLock<(PathBuf, Result<Environment, String>)> = OnceLock::new();
fn runtime_error(error: impl std::fmt::Display) -> InferenceError {
    InferenceError::Runtime(error.to_string())
}
/// CPU ONNX session returning raw pixel and slice logits.
pub struct OrtLocalizer {
    session: Session,
    channels: usize,
}
impl OrtLocalizer {
    /// Load an explicitly selected runtime library and matching model interface.
    pub fn load(
        dylib: &Path,
        model: &Path,
        input_channels: usize,
        intra_threads: usize,
    ) -> Result<Self, InferenceError> {
        if !dylib.is_file() {
            return Err(InferenceError::DylibNotFound(dylib.to_owned()));
        }
        if input_channels == 0 || intra_threads == 0 || intra_threads > i32::MAX as usize {
            return Err(InferenceError::ModelContract(
                "channels and thread count must be positive, threads <= i32::MAX".into(),
            ));
        }
        let path = dylib.canonicalize().map_err(runtime_error)?;
        let (loaded, environment) = RUNTIME.get_or_init(|| {
            let result = ort::init_from(&path)
                .map_err(|e| e.to_string())
                .and_then(|builder| builder.build().map_err(|e| e.to_string()));
            (path.clone(), result)
        });
        if loaded != &path {
            return Err(InferenceError::DylibConflict);
        }
        let environment = environment.as_ref().map_err(runtime_error)?;
        let session = Session::builder(environment)
            .map_err(runtime_error)?
            .with_intra_threads(intra_threads)
            .map_err(runtime_error)?
            .commit_from_file(model)
            .map_err(runtime_error)?;
        if session
            .inputs()
            .iter()
            .map(|v| v.name())
            .collect::<Vec<_>>()
            != ["image"]
            || session
                .outputs()
                .iter()
                .map(|v| v.name())
                .collect::<Vec<_>>()
                != ["pixel_logits", "slice_logit"]
        {
            return Err(InferenceError::ModelContract(
                "require image -> pixel_logits, slice_logit".into(),
            ));
        }
        match session.inputs()[0].dtype() {
            ort::value::ValueType::Tensor { ty, shape, .. }
                if *ty == ort::value::TensorElementType::Float32
                    && shape.len() == 4
                    && shape[1] == input_channels as i64 => {}
            _ => {
                return Err(InferenceError::ModelContract(
                    "expected float32 NCHW with declared channels".into(),
                ))
            }
        }
        Ok(Self {
            session,
            channels: input_channels,
        })
    }
}
impl LocalizationModel for OrtLocalizer {
    fn input_channels(&self) -> usize {
        self.channels
    }
    fn infer(
        &mut self,
        input: &[f32],
        shape: [usize; 4],
    ) -> Result<LocalizationOutput, InferenceError> {
        validate_shape(input, shape, self.channels)?;
        if input.iter().any(|v| !v.is_finite()) {
            return Err(InferenceError::ModelContract("nonfinite input".into()));
        }
        let tensor = Tensor::from_array((shape, input.to_vec())).map_err(runtime_error)?;
        let outputs = self
            .session
            .run(ort::inputs!["image" => tensor])
            .map_err(runtime_error)?;
        let (pixel_shape, pixels) = outputs
            .get("pixel_logits")
            .ok_or_else(|| InferenceError::ModelContract("missing pixel_logits".into()))?
            .try_extract_tensor::<f32>()
            .map_err(runtime_error)?;
        let (slice_shape, slices) = outputs
            .get("slice_logit")
            .ok_or_else(|| InferenceError::ModelContract("missing slice_logit".into()))?
            .try_extract_tensor::<f32>()
            .map_err(runtime_error)?;
        let expected = [shape[0], 1, shape[2], shape[3]];
        if pixel_shape.as_ref() != expected.map(|d| d as i64)
            || slice_shape.as_ref() != [shape[0] as i64]
            || pixels.iter().chain(slices).any(|v| !v.is_finite())
        {
            return Err(InferenceError::ModelContract(
                "invalid output dimensions or nonfinite logits".into(),
            ));
        }
        Ok(LocalizationOutput {
            pixel_logits: pixels.to_vec(),
            pixel_shape: expected,
            slice_logits: slices.to_vec(),
            calibrated: false,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_dylib() {
        let path = Path::new("nonexistent-runtime-library.dll");
        assert!(
            matches!(OrtLocalizer::load(path, Path::new("model.onnx"), 1, 1), Err(InferenceError::DylibNotFound(p)) if p == path)
        );
    }
}
