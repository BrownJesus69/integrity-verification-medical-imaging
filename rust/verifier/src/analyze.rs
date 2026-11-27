//! Digest-bound statistical CT analysis. MRI end-to-end analysis is unsupported.
use clap::Args;
use dicom_integrity::{consistency::BoundReport, ContentDigest, SeriesPixels};
use inference::{
    calibration::Calibration, ct, ort_backend::OrtLocalizer, sigmoid, LocalizationModel,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use trust_policy::ForensicState;

pub(crate) const INTERPRETATION: &str = "Series consistency is statistical/heuristic evidence, never proof. Image content is never modified. The analysis is statistical suspicion, never proof. Pixel probabilities are uncalibrated. MRI end-to-end analysis is unsupported.";
#[derive(Debug, thiserror::Error)]
pub(crate) enum AnalysisError {
    #[error("unsupported for DICOM analysis: require branch CT single-frame input; MRI end to end is out of scope")]
    Unsupported,
    #[error("analysis contract: {0}")]
    Contract(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Ct(#[from] ct::CtError),
    #[error(transparent)]
    Inference(#[from] inference::InferenceError),
    #[error(transparent)]
    Calibration(#[from] inference::calibration::CalibrationError),
}
#[derive(Args, Clone)]
pub(crate) struct ModelArgs {
    #[arg(long, requires_all = ["calibration", "ort_dylib", "consistency"])]
    pub model: Option<PathBuf>,
    #[arg(long, requires = "model")]
    pub calibration: Option<PathBuf>,
    #[arg(long, requires = "model")]
    pub ort_dylib: Option<PathBuf>,
    #[arg(long, default_value_t = 1)]
    pub threads: usize,
    #[arg(long, default_value_t = 8)]
    pub batch: usize,
    #[arg(long, default_value_t = 0.5)]
    pub pixel_threshold: f32,
}
#[derive(Args)]
#[command(group(clap::ArgGroup::new("analysis_model").args(["model"]).required(true)))]
pub(crate) struct AnalyzeArgs {
    #[command(flatten)]
    pub settings: ModelArgs,
    #[arg(long)]
    pub consistency: PathBuf,
    #[arg(long)]
    pub out: Option<PathBuf>,
    pub series_dir: PathBuf,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Analysis {
    pub schema: String,
    pub interpretation: String,
    pub model: ModelIdentity,
    pub content: Content,
    pub slice_logits: Vec<f32>,
    pub slice_probabilities: Vec<f32>,
    pub volume_score: f32,
    pub model_state: ForensicState,
    pub consistency: BoundReport,
    pub forensic_state: ForensicState,
    pub pixel_threshold: f32,
    pub region_count: u32,
    pub regions: Vec<Region>,
    pub timings_ms: Timings,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModelIdentity {
    onnx_sha256: String,
    calibration_sha256: String,
    source_run_id: String,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Content {
    study_uid: String,
    series_uid: String,
    series_structure_sha256: String,
    n_slices: usize,
    sop_instance_uids: Vec<String>,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Timings {
    read_digest: f64,
    preprocess: f64,
    inference: f64,
    postprocess: f64,
    total: f64,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Region {
    voxel_count: usize,
    z_range: [usize; 2],
    y_range: [usize; 2],
    x_range: [usize; 2],
}
#[derive(Deserialize)]
struct Export {
    onnx_sha256: String,
    run_id: String,
    pipeline: String,
    modality: String,
    slab: usize,
    in_channels: usize,
    /// CT input representation; absent in exports that predate variants (HU / 1000).
    #[serde(default)]
    ct_input: Option<String>,
}
fn contract(message: &str) -> AnalysisError {
    AnalysisError::Contract(message.into())
}
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Inclusive voxel bounding boxes; connectivity is over the entire volume.
fn regions(mask: &mut [u8], shape: [usize; 3]) -> Result<(u32, Vec<Region>), AnalysisError> {
    let expected = shape
        .iter()
        .try_fold(1_usize, |a, b| a.checked_mul(*b))
        .ok_or_else(|| contract("pixel shape overflow"))?;
    if expected != mask.len() {
        return Err(contract("pixel shape mismatch"));
    }
    let [depth, rows, cols] = shape;
    if shape.contains(&0) {
        return Err(contract("empty pixel volume"));
    }
    let plane = rows * cols;
    let mut found = Vec::new();
    let mut count = 0_u32;
    for seed in 0..mask.len() {
        if mask[seed] == 0 {
            continue;
        }
        count = count
            .checked_add(1)
            .ok_or_else(|| contract("region count overflow"))?;
        mask[seed] = 0;
        let mut pending = vec![seed];
        let mut region = Region {
            voxel_count: 0,
            z_range: [depth, 0],
            y_range: [rows, 0],
            x_range: [cols, 0],
        };
        while let Some(index) = pending.pop() {
            let (z, y, x) = (index / plane, index % plane / cols, index % cols);
            region.voxel_count += 1;
            for (range, value) in [
                (&mut region.z_range, z),
                (&mut region.y_range, y),
                (&mut region.x_range, x),
            ] {
                range[0] = range[0].min(value);
                range[1] = range[1].max(value);
            }
            for nz in z.saturating_sub(1)..=(z + 1).min(depth - 1) {
                for ny in y.saturating_sub(1)..=(y + 1).min(rows - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(cols - 1) {
                        let neighbor = nz * plane + ny * cols + nx;
                        if mask[neighbor] != 0 {
                            mask[neighbor] = 0;
                            pending.push(neighbor);
                        }
                    }
                }
            }
        }
        found.push(region);
        found.sort_by_key(|r| std::cmp::Reverse(r.voxel_count));
        found.truncate(20);
    }
    Ok((count, found))
}
pub(crate) fn analyze(
    d: &ContentDigest,
    pixels: Option<&SeriesPixels>,
    args: &ModelArgs,
    read_ms: f64,
    consistency: BoundReport,
) -> Result<Analysis, AnalysisError> {
    let start = Instant::now();
    let (ContentDigest::DicomSeries(d), Some(pixels)) = (d, pixels) else {
        return Err(AnalysisError::Unsupported);
    };
    if pixels.modality != "CT" {
        return Err(AnalysisError::Unsupported);
    }
    if args.batch == 0
        || args.threads == 0
        || !args.pixel_threshold.is_finite()
        || !(0.0..=1.0).contains(&args.pixel_threshold)
    {
        return Err(contract("invalid batch, threads or pixel threshold"));
    }
    let model_path = args
        .model
        .as_deref()
        .ok_or_else(|| contract("--model is required"))?;
    let cal_path = args
        .calibration
        .as_deref()
        .ok_or_else(|| contract("--calibration is required"))?;
    let dylib = args
        .ort_dylib
        .as_deref()
        .ok_or_else(|| contract("--ort-dylib is required"))?;
    let export: Export =
        serde_json::from_slice(&fs::read(model_path.with_file_name("export.json"))?)?;
    if export.pipeline != "branch" || export.modality != "ct" {
        return Err(AnalysisError::Unsupported);
    }
    // Only the HU / 1000 transform is implemented in Rust (`inference::ct`).
    if export.ct_input.as_deref().is_some_and(|v| v != "hu1000") {
        return Err(AnalysisError::Unsupported);
    }
    if ![1, 3, 5].contains(&export.slab)
        || export.in_channels != export.slab
        || export.run_id.is_empty()
    {
        return Err(contract("export model contract"));
    }
    let model_hash = sha(&fs::read(model_path)?);
    if model_hash != export.onnx_sha256 {
        return Err(contract("ONNX SHA256 mismatch"));
    }
    let cal_bytes = fs::read(cal_path)?;
    let cal_doc: serde_json::Value = serde_json::from_slice(&cal_bytes)?;
    if cal_doc["source_run_id"] != export.run_id
        || cal_doc["model"]
            != serde_json::json!({"pipeline":export.pipeline,"modality":export.modality,"slab":export.slab})
    {
        return Err(contract("calibration model/run identity mismatch"));
    }
    let calibration = Calibration::from_json(
        std::str::from_utf8(&cal_bytes).map_err(|_| contract("calibration is not UTF-8"))?,
    )?;
    let shape = [pixels.slices.len(), pixels.rows, pixels.cols];
    if pixels
        .geometry
        .instances
        .iter()
        .any(|g| g.rows != Some(pixels.rows as u32) || g.columns != Some(pixels.cols as u32))
    {
        return Err(contract("model requires uniform pixel dimensions"));
    }
    let mut volume = Vec::new();
    for slice in &pixels.slices {
        volume.extend(ct::normalize(
            &slice.stored,
            slice.rescale_slope,
            slice.rescale_intercept,
        )?);
    }
    // Validate before loading the runtime.
    ct::slabs(&volume, shape, export.slab, 0, 1)?;
    let mut preprocess = ms(start);
    let infer_start = Instant::now();
    let mut model = OrtLocalizer::load(dylib, model_path, export.in_channels, args.threads)?;
    if sha(&fs::read(model_path)?) != model_hash {
        return Err(contract("ONNX changed during loading"));
    }
    let mut inference = ms(infer_start);
    let mut postprocess = 0.0;
    let mut logits = Vec::new();
    let mut mask = Vec::with_capacity(volume.len());
    for z in (0..shape[0]).step_by(args.batch) {
        let n = args.batch.min(shape[0] - z);
        let prep = Instant::now();
        let input = ct::slabs(&volume, shape, export.slab, z, n)?;
        preprocess += ms(prep);
        let begin = Instant::now();
        let output = model.infer(&input, [n, export.slab, shape[1], shape[2]])?;
        inference += ms(begin);
        let post_batch = Instant::now();
        if output.pixel_shape != [n, 1, shape[1], shape[2]]
            || output.slice_logits.len() != n
            || output.pixel_logits.len() != n * shape[1] * shape[2]
            || output
                .pixel_logits
                .iter()
                .chain(&output.slice_logits)
                .any(|v| !v.is_finite())
        {
            return Err(contract("invalid inference output"));
        }
        logits.extend(output.slice_logits);
        mask.extend(
            output
                .pixel_logits
                .into_iter()
                .map(|v| u8::from(sigmoid(v) >= args.pixel_threshold)),
        );
        postprocess += ms(post_batch);
    }
    let post = Instant::now();
    let (region_count, regions) = regions(&mut mask, shape)?;
    let score = calibration.volume_score(&logits)?;
    let probabilities = logits
        .iter()
        .map(|v| calibration.calibrate_slice(*v))
        .collect();
    Ok(Analysis {
        schema: "medtamper.analysis/2".into(),
        interpretation: INTERPRETATION.into(),
        model: ModelIdentity {
            onnx_sha256: model_hash,
            calibration_sha256: sha(&cal_bytes),
            source_run_id: export.run_id,
        },
        content: Content {
            study_uid: d.study_uid.clone(),
            series_uid: d.series_uid.clone(),
            series_structure_sha256: d.series_structure_sha256.clone(),
            n_slices: shape[0],
            sop_instance_uids: d.instances.iter().map(|i| i.object_ref.clone()).collect(),
        },
        slice_logits: logits,
        slice_probabilities: probabilities,
        volume_score: score,
        forensic_state: combine(
            &calibration.forensic_state(score, region_count),
            &consistency,
            score,
            region_count,
        ),
        model_state: calibration.forensic_state(score, region_count),
        consistency,
        pixel_threshold: args.pixel_threshold,
        region_count,
        regions,
        timings_ms: Timings {
            read_digest: read_ms,
            preprocess,
            inference,
            postprocess: postprocess + ms(post),
            total: read_ms + ms(start),
        },
    })
}
pub(crate) fn combine(
    model: &ForensicState,
    consistency: &BoundReport,
    score: f32,
    region_count: u32,
) -> ForensicState {
    if consistency.report.hard {
        ForensicState::Suspicious {
            score,
            region_count,
        }
    } else {
        model.clone()
    }
}
pub(crate) fn load_bound(
    path: &Path,
    d: &ContentDigest,
    consistency: &BoundReport,
) -> Result<ForensicState, AnalysisError> {
    let a: Analysis = serde_json::from_slice(&fs::read(path)?)?;
    let ContentDigest::DicomSeries(d) = d else {
        return Err(AnalysisError::Unsupported);
    };
    if d.modality != "CT" {
        return Err(AnalysisError::Unsupported);
    }
    if a.schema != "medtamper.analysis/2"
        || a.interpretation.is_empty()
        || a.content.series_structure_sha256 != d.series_structure_sha256
        || a.content.study_uid != d.study_uid
        || a.content.series_uid != d.series_uid
        || a.content.n_slices != d.instances.len()
        || a.content.sop_instance_uids
            != d.instances
                .iter()
                .map(|i| i.object_ref.clone())
                .collect::<Vec<_>>()
    {
        return Err(contract("analysis does not match verified content"));
    }
    if !a.volume_score.is_finite()
        || !(0.0..=1.0).contains(&a.volume_score)
        || a.slice_logits.len() != d.instances.len()
        || a.slice_probabilities.len() != d.instances.len()
    {
        return Err(contract("invalid analysis scores"));
    }
    if &a.consistency != consistency
        || a.forensic_state != combine(&a.model_state, consistency, a.volume_score, a.region_count)
    {
        return Err(contract(
            "analysis consistency or derived forensic state mismatch",
        ));
    }
    let score = match &a.model_state {
        ForensicState::NoSuspicion { score } | ForensicState::Inconclusive { score } => *score,
        ForensicState::Suspicious {
            score,
            region_count,
        } if *region_count == a.region_count => *score,
        _ => return Err(contract("invalid analysis forensic state")),
    };
    if score != a.volume_score
        || a.slice_logits.iter().any(|v| !v.is_finite())
        || a.slice_probabilities
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        || !a.pixel_threshold.is_finite()
        || !(0.0..=1.0).contains(&a.pixel_threshold)
    {
        return Err(contract("invalid analysis scores"));
    }
    Ok(a.forensic_state)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hard_consistency_raises_only_state_and_preserves_model_score() {
        let report = dicom_integrity::consistency::ConsistencyReport {
            applicable: true,
            findings: vec![],
            hard: true,
            interpretation: INTERPRETATION.into(),
        };
        let mut bound = BoundReport {
            config_sha256: "a".repeat(64),
            report,
        };
        let model = ForensicState::NoSuspicion { score: 0.125 };
        assert_eq!(
            combine(&model, &bound, 0.125, 7),
            ForensicState::Suspicious {
                score: 0.125,
                region_count: 7
            }
        );
        bound.report.hard = false;
        assert_eq!(combine(&model, &bound, 0.125, 7), model);
    }
    #[test]
    fn connectivity_is_26_and_boxes_are_inclusive() {
        let mut mask = vec![0; 4 * 4 * 4];
        mask[0] = 1;
        mask[21] = 1;
        mask[63] = 1;
        let (count, r) = regions(&mut mask, [4, 4, 4]).unwrap();
        assert_eq!(count, 2);
        assert_eq!(r[0].voxel_count, 2);
        assert_eq!(r[0].z_range, [0, 1]);
        let mut mask = vec![0; 125];
        for z in [0, 2, 4] {
            for y in [0, 2, 4] {
                for x in [0, 2, 4] {
                    mask[z * 25 + y * 5 + x] = 1;
                }
            }
        }
        let (count, largest) = regions(&mut mask, [5, 5, 5]).unwrap();
        assert_eq!(count, 27);
        assert_eq!(largest.len(), 20);
        assert!(regions(&mut [], [0, 0, 0]).is_err());
    }
}
