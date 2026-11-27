//! Heuristic series consistency; findings are statistical evidence, never proof.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

/// Interpretation shared by consistency outputs.
pub const INTERPRETATION: &str = "Series consistency is statistical/heuristic evidence, never proof. Image content is never modified. Tolerances are provisional and must be fixed on train/val only.";
/// Per-instance attributes retained from the digest read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstanceGeometry {
    /// ImagePositionPatient.
    pub ipp: Option<[f64; 3]>,
    /// ImageOrientationPatient.
    pub iop: Option<[f64; 6]>,
    /// InstanceNumber.
    pub instance_number: Option<i32>,
    /// SliceThickness in millimeters.
    pub slice_thickness: Option<f64>,
    /// PixelSpacing in millimeters.
    pub pixel_spacing: Option<[f64; 2]>,
    /// FrameOfReferenceUID.
    pub frame_of_reference_uid: Option<String>,
    /// PatientID.
    pub patient_id: Option<String>,
    /// Rows.
    pub rows: Option<u32>,
    /// Columns.
    pub columns: Option<u32>,
}
/// Geometry in canonical digest position order; empty for NIfTI.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeriesGeometry {
    /// Ordered instances.
    pub instances: Vec<InstanceGeometry>,
}
/// Strict, versioned tolerance configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsistencyConfig {
    /// Configuration schema version (1).
    pub version: u32,
    /// Componentwise orientation tolerance.
    pub iop_tol: f64,
    /// Duplicate projection tolerance in millimeters.
    pub duplicate_tol_mm: f64,
    /// Gap threshold relative to median spacing, greater than one.
    pub gap_ratio: f64,
    /// Spacing tolerance in millimeters.
    pub spacing_tol_mm: f64,
    /// Thickness tolerance in millimeters.
    pub thickness_tol_mm: f64,
}
/// Configuration loading failures.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Unreadable configuration.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Invalid TOML or unknown fields.
    #[error(transparent)]
    Toml(#[from] toml::de::Error),
    /// Unsupported version or invalid tolerances.
    #[error("consistency config requires version 1, finite positive tolerances and gap_ratio > 1")]
    Invalid,
}
impl ConsistencyConfig {
    /// Parse and validate strict TOML.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let c: Self = toml::from_str(text)?;
        if c.version != 1
            || [
                c.iop_tol,
                c.duplicate_tol_mm,
                c.gap_ratio,
                c.spacing_tol_mm,
                c.thickness_tol_mm,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
            || c.gap_ratio <= 1.0
        {
            return Err(ConfigError::Invalid);
        }
        Ok(c)
    }
    /// Load and return SHA-256 of the exact configuration bytes.
    pub fn load(path: &Path) -> Result<(Self, String), ConfigError> {
        let bytes = fs::read(path)?;
        let text = std::str::from_utf8(&bytes).map_err(|_| ConfigError::Invalid)?;
        Ok((Self::from_toml(text)?, hex::encode(Sha256::digest(&bytes))))
    }
}
/// Finding severity; only hard findings raise forensic suspicion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Severity {
    /// Structural inconsistency.
    Hard,
    /// Advisory evidence.
    Soft,
}
/// A triggering check with zero-based canonical positions and its reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Finding {
    /// Stable check name.
    pub check: String,
    /// Evidence severity.
    pub severity: Severity,
    /// Involved zero-based digest positions.
    pub positions: Vec<u32>,
    /// Human-readable triggering reason.
    pub detail: String,
}
/// Deterministic consistency findings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsistencyReport {
    /// Whether this is a DICOM series.
    pub applicable: bool,
    /// Findings ordered by check name then first position.
    pub findings: Vec<Finding>,
    /// Logical OR of hard severities.
    pub hard: bool,
    /// Evidence limitations.
    pub interpretation: String,
}
/// Report bound to exact tolerance configuration bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundReport {
    /// SHA-256 of the loaded TOML.
    pub config_sha256: String,
    /// Recomputable report.
    pub report: ConsistencyReport,
}
/// Evaluate retained geometry without reopening image files.
pub fn check(g: &SeriesGeometry, c: &ConsistencyConfig) -> ConsistencyReport {
    let a = &g.instances;
    let mut r = ConsistencyReport {
        applicable: !a.is_empty(),
        findings: Vec::new(),
        hard: false,
        interpretation: INTERPRETATION.into(),
    };
    let mut add = |name: &str, severity: Severity, positions: Vec<u32>, detail: String| {
        r.hard |= severity == Severity::Hard;
        r.findings.push(Finding {
            check: name.into(),
            severity,
            positions,
            detail,
        });
    };
    let Some(first) = a.first() else {
        return r;
    };
    for (i, v) in a.iter().enumerate().skip(1) {
        let positions = vec![0, i as u32];
        for (name, mismatch) in [
            (
                "frame_of_reference_mismatch",
                v.frame_of_reference_uid != first.frame_of_reference_uid,
            ),
            ("patient_id_mismatch", v.patient_id != first.patient_id),
            (
                "dimension_mismatch",
                (v.rows, v.columns) != (first.rows, first.columns),
            ),
        ] {
            if mismatch {
                add(
                    name,
                    Severity::Hard,
                    positions.clone(),
                    "Attribute differs from first instance (including presence).".into(),
                );
            }
        }
        let spacing_diff = match (v.pixel_spacing, first.pixel_spacing) {
            (Some(x), Some(y)) => x
                .iter()
                .zip(y)
                .any(|(x, y)| (*x - y).abs() > c.spacing_tol_mm),
            (x, y) => x != y,
        };
        if spacing_diff {
            add(
                "pixel_spacing_mismatch",
                Severity::Hard,
                positions,
                "PixelSpacing differs from first instance beyond tolerance.".into(),
            );
        }
    }
    if a.len() > 1 {
        let none = a.iter().all(|v| v.ipp.is_none() && v.iop.is_none());
        let complete = a.iter().all(|v| v.ipp.is_some() && v.iop.is_some());
        if none {
            add(
                "no_geometry",
                Severity::Soft,
                (0..a.len() as u32).collect(),
                "All instances lack IPP and IOP; geometric checks cannot run.".into(),
            );
        } else if !complete {
            add(
                "partial_geometry",
                Severity::Hard,
                (0..a.len() as u32).collect(),
                "IPP/IOP are incomplete across the series; spacing checks cannot run.".into(),
            );
        }
        if let Some(base) = first.iop {
            for (i, v) in a.iter().enumerate().skip(1) {
                if v.iop
                    .is_some_and(|v| v.iter().zip(base).any(|(x, y)| (*x - y).abs() > c.iop_tol))
                {
                    add(
                        "orientation_inconsistent",
                        Severity::Hard,
                        vec![0, i as u32],
                        "IOP component differs from first instance beyond tolerance.".into(),
                    );
                }
            }
        }
        if complete {
            if let Some(v) = first.iop {
                let normal = [
                    v[1] * v[5] - v[2] * v[4],
                    v[2] * v[3] - v[0] * v[5],
                    v[0] * v[4] - v[1] * v[3],
                ];
                let mut projected: Vec<_> = a
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| {
                        v.ipp.map(|p| {
                            (
                                i as u32,
                                p.iter().zip(normal).map(|(x, y)| x * y).sum::<f64>(),
                            )
                        })
                    })
                    .collect();
                projected.sort_by(|a, b| a.1.total_cmp(&b.1));
                let deltas: Vec<_> = projected.windows(2).map(|w| w[1].1 - w[0].1).collect();
                let mut sorted = deltas.clone();
                sorted.sort_by(f64::total_cmp);
                let m = if sorted.len() % 2 == 0 {
                    sorted[sorted.len() / 2 - 1] / 2.0 + sorted[sorted.len() / 2] / 2.0
                } else {
                    sorted[sorted.len() / 2]
                };
                for (i, d) in deltas.iter().enumerate() {
                    let positions = vec![projected[i].0, projected[i + 1].0];
                    if d.abs() <= c.duplicate_tol_mm {
                        add(
                            "duplicate_position",
                            Severity::Hard,
                            positions.clone(),
                            format!(
                                "Projected spacing {d} mm <= duplicate tolerance {} mm.",
                                c.duplicate_tol_mm
                            ),
                        );
                    }
                    if *d > c.gap_ratio * m {
                        add(
                            "slice_gap",
                            Severity::Hard,
                            positions,
                            format!("Spacing {d} mm > {} times median {m} mm.", c.gap_ratio),
                        );
                    } else if (*d - m).abs() > c.spacing_tol_mm {
                        add(
                            "nonuniform_spacing",
                            Severity::Soft,
                            positions,
                            format!("Spacing {d} mm differs from median {m} mm."),
                        );
                    }
                }
                for (i, v) in a.iter().enumerate() {
                    if let Some(t) = v.slice_thickness {
                        if (t - m).abs() > c.thickness_tol_mm {
                            add(
                                "thickness_spacing_mismatch",
                                Severity::Soft,
                                vec![i as u32],
                                format!("Thickness {t} mm differs from median spacing {m} mm."),
                            );
                        }
                    }
                }
                let numbers: Option<Vec<_>> = projected
                    .iter()
                    .map(|(i, _)| a[*i as usize].instance_number)
                    .collect();
                if let Some(numbers) = numbers {
                    if !numbers.windows(2).all(|w| w[0] < w[1])
                        && !numbers.windows(2).all(|w| w[0] > w[1])
                    {
                        add("instance_number_order",Severity::Hard,projected.iter().map(|(i,_)|*i).collect(),"InstanceNumbers are not strictly monotone in either direction along position order.".into());
                    }
                }
            }
        }
    }
    r.findings.sort_by(|a, b| {
        a.check
            .cmp(&b.check)
            .then(a.positions.first().cmp(&b.positions.first()))
    });
    r
}
