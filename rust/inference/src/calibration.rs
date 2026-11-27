//! Strict validation and application of statistical calibration artifacts.
use serde::Deserialize;
use std::path::Path;
use trust_policy::ForensicState;
/// Numerically stable logistic function in f64.
fn sigmoid64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
/// Calibration parsing, validation, or evaluation failure.
#[derive(Debug, thiserror::Error)]
pub enum CalibrationError {
    /// File read failed.
    #[error("calibration I/O: {0}")]
    Io(#[from] std::io::Error),
    /// JSON violates the closed schema.
    #[error("calibration JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Named invariant failed.
    #[error("invalid calibration: {0}")]
    Invalid(&'static str),
    /// No slices supplied.
    #[error("empty slice logits")]
    Empty,
    /// NaN or infinity supplied.
    #[error("nonfinite slice logit")]
    NonFinite,
}
#[derive(Debug, Deserialize)]
#[serde(tag = "method", rename_all = "lowercase", deny_unknown_fields)]
enum SliceCalibration {
    None {},
    Temperature { temperature: f64 },
    Platt { a: f64, b: f64 },
    Isotonic { x: Vec<f64>, y: Vec<f64> },
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    pipeline: String,
    modality: String,
    slab: u32,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Volume {
    aggregator: String,
    k: usize,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Band {
    t_low: f64,
    t_high: f64,
    fpr_max: f64,
    fnr_max: f64,
    collapsed: bool,
}
/// Immutable, validated calibration artifact.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationDocument {
    schema: String,
    version: String,
    config_sha256: String,
    source_run_id: String,
    predictions_sha256: String,
    cache_manifest_sha256: String,
    logit_source: String,
    model: Model,
    slice_calibration: SliceCalibration,
    volume: Volume,
    band: Band,
}
/// Validated calibration with no unchecked deserialization path.
#[derive(Debug)]
pub struct Calibration {
    document: CalibrationDocument,
}
impl Calibration {
    /// Parse JSON and validate all invariants.
    pub fn from_json(text: &str) -> Result<Self, CalibrationError> {
        let value = Self {
            document: serde_json::from_str(text)?,
        };
        value.validate()?;
        Ok(value)
    }
    /// Load a UTF-8 JSON artifact.
    pub fn load(path: &Path) -> Result<Self, CalibrationError> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }
    fn validate(&self) -> Result<(), CalibrationError> {
        use CalibrationError::Invalid;
        if self.document.schema != "medtamper.calibration/1" {
            return Err(Invalid("schema"));
        }
        // `schema` fixes the format; `version` names the fitting configuration.
        let version = &self.document.version;
        if version.is_empty()
            || !version
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(Invalid("version"));
        }
        for digest in [
            &self.document.config_sha256,
            &self.document.predictions_sha256,
            &self.document.cache_manifest_sha256,
        ] {
            if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(Invalid("sha256"));
            }
        }
        if self.document.source_run_id.is_empty() {
            return Err(Invalid("source_run_id"));
        }
        if !["column", "derived_from_probability"].contains(&self.document.logit_source.as_str()) {
            return Err(Invalid("logit_source"));
        }
        if !["branch", "naive"].contains(&self.document.model.pipeline.as_str()) {
            return Err(Invalid("pipeline"));
        }
        if !["ct", "mri", "both"].contains(&self.document.model.modality.as_str()) {
            return Err(Invalid("modality"));
        }
        if ![1, 3, 5].contains(&self.document.model.slab) {
            return Err(Invalid("slab"));
        }
        match &self.document.slice_calibration {
            SliceCalibration::Temperature { temperature }
                if !temperature.is_finite() || *temperature <= 0.0 =>
            {
                return Err(Invalid("temperature"))
            }
            SliceCalibration::Platt { a, b } if !a.is_finite() || *a <= 0.0 || !b.is_finite() => {
                return Err(Invalid("platt"))
            }
            SliceCalibration::Isotonic { x, y } => {
                if x.is_empty() || x.len() != y.len() {
                    return Err(Invalid("isotonic lengths"));
                }
                if x.iter().any(|v| !v.is_finite()) || x.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(Invalid("isotonic x"));
                }
                if y.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                    || y.windows(2).any(|w| w[0] > w[1])
                {
                    return Err(Invalid("isotonic y"));
                }
            }
            _ => {}
        }
        if self.document.volume.aggregator != "topk_mean" {
            return Err(Invalid("aggregator"));
        }
        if self.document.volume.k == 0 {
            return Err(Invalid("k"));
        }
        let b = &self.document.band;
        if !b.t_low.is_finite()
            || !b.t_high.is_finite()
            || b.t_low < 0.0
            || b.t_low > b.t_high
            || b.t_high > 1.0
        {
            return Err(Invalid("band thresholds"));
        }
        if !b.fpr_max.is_finite() || b.fpr_max <= 0.0 || b.fpr_max >= 1.0 {
            return Err(Invalid("fpr_max"));
        }
        if !b.fnr_max.is_finite() || b.fnr_max <= 0.0 || b.fnr_max >= 1.0 {
            return Err(Invalid("fnr_max"));
        }
        // Collapsed is fitter metadata; threshold comparisons remain normative.
        let _ = b.collapsed;
        Ok(())
    }
    /// Calibrate one logit; volume evaluation first rejects nonfinite inputs.
    ///
    /// Every map is evaluated in f64, matching the Python fitter, and rounded once.
    pub fn calibrate_slice(&self, logit: f32) -> f32 {
        self.calibrate64(logit) as f32
    }
    fn calibrate64(&self, logit: f32) -> f64 {
        let logit = f64::from(logit);
        match &self.document.slice_calibration {
            SliceCalibration::None {} => sigmoid64(logit),
            SliceCalibration::Temperature { temperature } => sigmoid64(logit / temperature),
            SliceCalibration::Platt { a, b } => sigmoid64(a * logit + b),
            SliceCalibration::Isotonic { x, y } => {
                let z = sigmoid64(logit);
                if z.is_nan() {
                    return f64::NAN;
                }
                let i = x.partition_point(|v| *v <= z);
                if i == 0 {
                    y[0]
                } else if i == x.len() {
                    y[i - 1]
                } else {
                    y[i - 1] + (z - x[i - 1]) / (x[i] - x[i - 1]) * (y[i] - y[i - 1])
                }
            }
        }
    }
    /// Mean of the largest min(k, n) calibrated slice probabilities.
    pub fn volume_score(&self, logits: &[f32]) -> Result<f32, CalibrationError> {
        if logits.is_empty() {
            return Err(CalibrationError::Empty);
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(CalibrationError::NonFinite);
        }
        // Descending order and left-to-right f64 addition, as in the Python fitter.
        let mut scores: Vec<f64> = logits.iter().map(|v| self.calibrate64(*v)).collect();
        scores.sort_unstable_by(|a, b| b.total_cmp(a));
        let k = self.document.volume.k.min(scores.len());
        let total = scores[..k].iter().fold(0.0_f64, |sum, v| sum + v);
        Ok((total / k as f64) as f32)
    }
    /// Strict outer comparisons; both threshold boundaries are inconclusive.
    pub fn forensic_state(&self, score: f32, region_count: u32) -> ForensicState {
        // Compare in f64 so the thresholds are never rounded to f32.
        let value = f64::from(score);
        if value > self.document.band.t_high {
            ForensicState::Suspicious {
                score,
                region_count,
            }
        } else if value < self.document.band.t_low {
            ForensicState::NoSuspicion { score }
        } else {
            ForensicState::Inconclusive { score }
        }
    }
}
