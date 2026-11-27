//! Versioned canonical hashing for native little-endian DICOM series.
#![deny(missing_docs)]
use dicom_core::Tag;
use dicom_dictionary_std::tags;
use dicom_object::{open_file, DefaultDicomObject};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Pixel canonicalization version.
pub const PIXEL_CANON: &str = "medtamper.pixel/0.1";
/// Metadata canonicalization version.
pub const META_CANON: &str = "medtamper.meta/0.1";
/// Series canonicalization version.
pub const SERIES_CANON: &str = "medtamper.series/0.1";
/// Combined canonicalization identifier.
pub const CANON: &str = "medtamper.pixel/0.1+medtamper.meta/0.1+medtamper.series/0.1";
/// Metadata allow-list in ascending tag order; file meta and private tags are excluded.
pub const METADATA_ALLOWLIST: &[(u16, u16, &str)] = &[
    (0x0008, 0x0016, "SOPClassUID"),
    (0x0008, 0x0018, "SOPInstanceUID"),
    (0x0008, 0x0060, "Modality"),
    (0x0010, 0x0020, "PatientID"),
    (0x0018, 0x0050, "SliceThickness"),
    (0x0018, 0x0088, "SpacingBetweenSlices"),
    (0x0020, 0x000D, "StudyInstanceUID"),
    (0x0020, 0x000E, "SeriesInstanceUID"),
    (0x0020, 0x0013, "InstanceNumber"),
    (0x0020, 0x0032, "ImagePositionPatient"),
    (0x0020, 0x0037, "ImageOrientationPatient"),
    (0x0020, 0x1041, "SliceLocation"),
    (0x0028, 0x0030, "PixelSpacing"),
    (0x0028, 0x1050, "WindowCenter"),
    (0x0028, 0x1051, "WindowWidth"),
    (0x0028, 0x1052, "RescaleIntercept"),
    (0x0028, 0x1053, "RescaleSlope"),
];
/// Failures reading or canonicalizing integrity inputs.
#[derive(Debug, thiserror::Error)]
pub enum IntegrityError {
    /// No regular DICOM files were found.
    #[error("empty series: {0}")]
    EmptySeries(PathBuf),
    /// An instance belongs to another series.
    #[error("mixed series at {0}")]
    MixedSeries(PathBuf),
    /// Compressed and non-little-endian encodings are not supported.
    #[error("unsupported transfer syntax: {0}")]
    UnsupportedTransferSyntax(String),
    /// Pixel format is not supported.
    #[error("unsupported pixel format: {0}")]
    UnsupportedPixelFormat(String),
    /// Analysis accepts only single-frame instances.
    #[error("multi-frame instance unsupported for analysis: {0}")]
    MultiFrame(PathBuf),
    /// Stored pixel length is inconsistent with dimensions.
    #[error("malformed pixel data at {0}")]
    MalformedPixelData(PathBuf),
    /// A file or element could not be read.
    #[error("invalid input at {path}: {reason}")]
    InvalidInput {
        /// Input path.
        path: PathBuf,
        /// Underlying failure.
        reason: String,
    },
    /// A directory mixes DICOM and NIfTI files.
    #[error("directory mixes DICOM and NIfTI files: {0}")]
    MixedContent(PathBuf),
    /// Two files map to the same object reference.
    #[error("duplicate object reference: {0}")]
    DuplicateObject(String),
    /// A recognised but unsupported file format or datatype.
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),
    /// Voxel data is shorter than the header declares.
    #[error("malformed voxel data at {0}")]
    MalformedVoxelData(PathBuf),
}
pub mod consistency;
pub use consistency::{InstanceGeometry, SeriesGeometry};
pub mod nifti;
pub use nifti::{digest_nifti_set, NiftiSetDigest, NIFTI_CANON};

/// Content digest of either supported format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum ContentDigest {
    /// A DICOM series.
    DicomSeries(SeriesDigest),
    /// A NIfTI file or a directory of NIfTI files.
    NiftiSet(NiftiSetDigest),
}
impl ContentDigest {
    /// Canonicalization identifier.
    pub fn canon(&self) -> &str {
        match self {
            Self::DicomSeries(d) => &d.canon,
            Self::NiftiSet(d) => &d.canon,
        }
    }
    /// Instance digests in position order.
    pub fn instances(&self) -> &[InstanceDigest] {
        match self {
            Self::DicomSeries(d) => &d.instances,
            Self::NiftiSet(d) => &d.instances,
        }
    }
    /// Structure digest.
    pub fn series_structure_sha256(&self) -> &str {
        match self {
            Self::DicomSeries(d) => &d.series_structure_sha256,
            Self::NiftiSet(d) => &d.series_structure_sha256,
        }
    }
}

/// Digest a path: a `.nii`/`.nii.gz` file, or a directory holding only DICOM (`.dcm`)
/// or only NIfTI files (non-recursive). Mixed directories fail with `MixedContent`.
pub fn digest_path(path: &Path) -> Result<ContentDigest, IntegrityError> {
    digest_path_impl(path, false).map(|(d, _)| d)
}
/// Digest content while retaining the exact canonical DICOM pixels; NIfTI returns None.
pub fn digest_path_with_pixels(
    path: &Path,
) -> Result<(ContentDigest, Option<SeriesPixels>), IntegrityError> {
    digest_path_impl(path, true)
}
fn digest_path_impl(
    path: &Path,
    retain: bool,
) -> Result<(ContentDigest, Option<SeriesPixels>), IntegrityError> {
    let meta = fs::metadata(path).map_err(|e| invalid(path, e))?;
    if meta.is_file() {
        return digest_nifti_set(path).map(|d| (ContentDigest::NiftiSet(d), None));
    }
    let (mut dcm, mut nii) = (false, false);
    for e in fs::read_dir(path).map_err(|e| invalid(path, e))? {
        let e = e.map_err(|e| invalid(path, e))?;
        if !e
            .file_type()
            .map_err(|err| invalid(&e.path(), err))?
            .is_file()
        {
            continue;
        }
        let name = e.file_name();
        let name = name.to_string_lossy();
        dcm |= name.to_ascii_lowercase().ends_with(".dcm");
        nii |= nifti::is_nifti_name(&name);
    }
    match (dcm, nii) {
        (true, true) => Err(IntegrityError::MixedContent(path.into())),
        (false, true) => digest_nifti_set(path).map(|d| (ContentDigest::NiftiSet(d), None)),
        _ => digest_series_impl(path, retain).map(|(d, p)| (ContentDigest::DicomSeries(d), p)),
    }
}
/// Supported content hash algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HashAlgorithm {
    /// SHA-256.
    Sha256,
    /// BLAKE3.
    Blake3,
}
impl HashAlgorithm {
    /// Stable lowercase algorithm name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::Blake3 => "blake3",
        }
    }
}
/// Canonical content hashes and series rank of one instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstanceDigest {
    /// SOPInstanceUID; duplicates are retained.
    pub object_ref: String,
    /// Input file name, excluded from canonical hashes.
    pub file_name: String,
    /// Zero-based rank in the series (zero for a standalone instance).
    pub position_index: u32,
    /// Canonical decoded pixel digest.
    pub pixel_sha256: String,
    /// Allow-listed metadata digest.
    pub metadata_sha256: String,
}
/// Canonical ordered series digests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeriesDigest {
    /// Combined canonicalization identifier.
    pub canon: String,
    /// DICOM modality.
    pub modality: String,
    /// StudyInstanceUID.
    pub study_uid: String,
    /// SeriesInstanceUID.
    pub series_uid: String,
    /// All instances in position order.
    pub instances: Vec<InstanceDigest>,
    /// Digest covering ordered membership and instance hashes.
    pub series_structure_sha256: String,
}
/// Decoded stored values and rescale metadata for a single frame.
#[derive(Debug, Clone)]
pub struct SlicePixels {
    /// Canonically masked and sign-extended values, row-major.
    pub stored: Vec<i32>,
    /// Optional DICOM rescale slope.
    pub rescale_slope: Option<f64>,
    /// Optional DICOM rescale intercept.
    pub rescale_intercept: Option<f64>,
}
/// Pixels from the same read and position order as the canonical digest.
#[derive(Debug, Clone)]
pub struct SeriesPixels {
    /// Geometry retained from the same read, in digest position order.
    pub geometry: SeriesGeometry,
    /// Rows per slice.
    pub rows: usize,
    /// Columns per slice.
    pub cols: usize,
    /// Frames in canonical position order.
    pub slices: Vec<SlicePixels>,
    /// DICOM modality.
    pub modality: String,
    /// Study identity.
    pub study_uid: String,
    /// Series identity.
    pub series_uid: String,
}
/// Opaque geometric and fallback ordering information.
#[derive(Debug, Clone)]
pub struct OrderKey {
    geometry: Option<InstanceGeometry>,
    ipp: Option<Vec<f64>>,
    iop: Option<Vec<f64>>,
    number: Option<i32>,
    study: String,
    series: String,
    modality: String,
    pixels: Option<SlicePixels>,
    shape: (usize, usize),
}
fn invalid(path: &Path, e: impl std::fmt::Display) -> IntegrityError {
    IntegrityError::InvalidInput {
        path: path.into(),
        reason: e.to_string(),
    }
}
fn trim(s: &str) -> &str {
    s.trim_matches([' ', '\0'])
}
fn string(o: &DefaultDicomObject, t: Tag, p: &Path) -> Result<String, IntegrityError> {
    Ok(trim(
        &o.element(t)
            .map_err(|e| invalid(p, e))?
            .to_str()
            .map_err(|e| invalid(p, e))?,
    )
    .into())
}
fn int(o: &DefaultDicomObject, t: Tag, p: &Path) -> Result<u32, IntegrityError> {
    o.element(t)
        .map_err(|e| invalid(p, e))?
        .to_int::<u32>()
        .map_err(|e| invalid(p, e))
}
fn optional_int(o: &DefaultDicomObject, t: Tag, p: &Path) -> Result<Option<u32>, IntegrityError> {
    o.element_opt(t)
        .map_err(|e| invalid(p, e))?
        .map(|v| v.to_int::<u32>().map_err(|e| invalid(p, e)))
        .transpose()
}
fn geometry(
    o: &DefaultDicomObject,
    t: Tag,
    n: usize,
    p: &Path,
) -> Result<Option<Vec<f64>>, IntegrityError> {
    let Some(e) = o.element_opt(t).map_err(|e| invalid(p, e))? else {
        return Ok(None);
    };
    let v = e.to_multi_float64().map_err(|e| invalid(p, e))?;
    if v.len() != n || !v.iter().all(|x| x.is_finite()) {
        return Err(invalid(p, "invalid geometry"));
    }
    Ok(Some(v))
}
fn syntax(uid: &str) -> Result<(), IntegrityError> {
    match trim(uid) {
        "1.2.840.10008.1.2" | "1.2.840.10008.1.2.1" => Ok(()),
        x => Err(IntegrityError::UnsupportedTransferSyntax(x.into())),
    }
}
/// Hash native stored pixels after masking low BitsStored bits and sign extension.
/// Input is PIXEL_CANON, NUL, six u32-LE dimensions/format values (rows, columns,
/// frames, samples, bits stored, representation), trimmed photometric text, NUL,
/// then i32-LE decoded values. Container width and one trailing pad byte are excluded.
fn decoded_pixels(o: &DefaultDicomObject, p: &Path) -> Result<(String, Vec<i32>), IntegrityError> {
    syntax(o.meta().transfer_syntax())?;
    let rows = int(o, tags::ROWS, p)?;
    let cols = int(o, tags::COLUMNS, p)?;
    let frames = optional_int(o, tags::NUMBER_OF_FRAMES, p)?.unwrap_or(1);
    let samples = int(o, tags::SAMPLES_PER_PIXEL, p)?;
    let allocated = int(o, tags::BITS_ALLOCATED, p)?;
    let stored = int(o, tags::BITS_STORED, p)?;
    let rep = int(o, tags::PIXEL_REPRESENTATION, p)?;
    let high = optional_int(o, tags::HIGH_BIT, p)?;
    if samples != 1
        || frames == 0
        || ![8, 16, 32].contains(&allocated)
        || stored == 0
        || stored > allocated
        || rep > 1
        || high.is_some_and(|h| h != stored - 1)
    {
        return Err(IntegrityError::UnsupportedPixelFormat(format!(
            "{}: invalid samples, frames, bit fields or representation",
            p.display()
        )));
    }
    let width = (allocated / 8) as usize;
    let expected = [rows, cols, frames]
        .iter()
        .try_fold(width, |a, &b| a.checked_mul(b as usize))
        .ok_or_else(|| IntegrityError::MalformedPixelData(p.into()))?;
    let bytes = o
        .element(tags::PIXEL_DATA)
        .map_err(|e| invalid(p, e))?
        .to_bytes()
        .map_err(|e| invalid(p, e))?;
    if bytes.len() != expected && expected.checked_add(1) != Some(bytes.len()) {
        return Err(IntegrityError::MalformedPixelData(p.into()));
    }
    let mut h = Sha256::new();
    h.update(PIXEL_CANON);
    h.update([0]);
    for v in [rows, cols, frames, samples, stored, rep] {
        h.update(v.to_le_bytes());
    }
    h.update(string(o, tags::PHOTOMETRIC_INTERPRETATION, p)?);
    h.update([0]);
    let mut values = Vec::with_capacity(expected / width);
    for chunk in bytes[..expected].chunks_exact(width) {
        let mut b = [0; 4];
        b[..width].copy_from_slice(chunk);
        let raw = u32::from_le_bytes(b);
        let shift = 32 - stored;
        let value = if rep == 1 {
            ((raw << shift) as i32) >> shift
        } else {
            (raw & (u32::MAX >> shift)) as i32
        };
        h.update(value.to_le_bytes());
        values.push(value);
    }
    Ok((hex::encode(h.finalize()), values))
}
/// Read a file, hash pixels and allow-listed metadata, and retain ordering data.
///
/// Only implicit/explicit VR little endian is supported (UID padding is trimmed).
/// SamplesPerPixel must be one; frames default to one and must be positive.
/// BitsAllocated must be 8, 16 or 32, BitsStored must be in 1..=BitsAllocated,
/// HighBit when present must be BitsStored - 1, and representation must be 0 or 1.
/// PixelData must have exactly rows * columns * frames * bytes-per-container
/// bytes, optionally followed by one ignored pad byte. Stored values are decoded
/// little endian, masked to BitsStored and sign extended for signed data.
/// Pixel input is PIXEL_CANON + NUL, u32-LE rows/columns/frames/samples/
/// BitsStored/representation, trimmed photometric text + NUL, and i32-LE values.
///
/// Metadata input is META_CANON + NUL then each u32-BE tag and an absence byte,
/// or 1 + trimmed multi-string values joined with backslash + NUL for present tags.
pub fn digest_instance_file(path: &Path) -> Result<(InstanceDigest, OrderKey), IntegrityError> {
    digest_instance_impl(path, false)
}
#[cfg(test)]
fn pixels(o: &DefaultDicomObject, p: &Path) -> Result<String, IntegrityError> {
    decoded_pixels(o, p).map(|(d, _)| d)
}
fn rescale(o: &DefaultDicomObject, t: Tag, p: &Path) -> Result<Option<f64>, IntegrityError> {
    o.element_opt(t)
        .map_err(|e| invalid(p, e))?
        .map(|v| v.to_float64().map_err(|e| invalid(p, e)))
        .transpose()
}
fn digest_instance_impl(
    path: &Path,
    retain: bool,
) -> Result<(InstanceDigest, OrderKey), IntegrityError> {
    let o = open_file(path).map_err(|e| invalid(path, e))?;
    if retain && optional_int(&o, tags::NUMBER_OF_FRAMES, path)?.unwrap_or(1) != 1 {
        return Err(IntegrityError::MultiFrame(path.into()));
    }
    let (pixel_sha256, stored) = decoded_pixels(&o, path)?;
    let mut h = Sha256::new();
    h.update(META_CANON);
    h.update([0]);
    for &(g, e, _) in METADATA_ALLOWLIST {
        h.update(((u32::from(g) << 16) | u32::from(e)).to_be_bytes());
        match o.element_opt(Tag(g, e)).map_err(|e| invalid(path, e))? {
            None => h.update([0]),
            Some(v) => {
                h.update([1]);
                let values = v.to_multi_str().map_err(|e| invalid(path, e))?;
                h.update(
                    values
                        .iter()
                        .map(|v| trim(v))
                        .collect::<Vec<_>>()
                        .join("\\"),
                );
                h.update([0]);
            }
        }
    }
    let number = o
        .element_opt(tags::INSTANCE_NUMBER)
        .map_err(|e| invalid(path, e))?
        .map(|v| v.to_int::<i32>().map_err(|e| invalid(path, e)))
        .transpose()?;
    let retained = if retain {
        Some(SlicePixels {
            stored,
            rescale_slope: rescale(&o, tags::RESCALE_SLOPE, path)?,
            rescale_intercept: rescale(&o, tags::RESCALE_INTERCEPT, path)?,
        })
    } else {
        None
    };
    let retained_geometry = if retain {
        Some(InstanceGeometry {
            ipp: geometry(&o, tags::IMAGE_POSITION_PATIENT, 3, path)?.map(|v| [v[0], v[1], v[2]]),
            iop: geometry(&o, tags::IMAGE_ORIENTATION_PATIENT, 6, path)?
                .map(|v| [v[0], v[1], v[2], v[3], v[4], v[5]]),
            instance_number: number,
            slice_thickness: geometry(&o, tags::SLICE_THICKNESS, 1, path)?.map(|v| v[0]),
            pixel_spacing: geometry(&o, tags::PIXEL_SPACING, 2, path)?.map(|v| [v[0], v[1]]),
            frame_of_reference_uid: o
                .element_opt(tags::FRAME_OF_REFERENCE_UID)
                .map_err(|e| invalid(path, e))?
                .map(|_| string(&o, tags::FRAME_OF_REFERENCE_UID, path))
                .transpose()?,
            patient_id: o
                .element_opt(tags::PATIENT_ID)
                .map_err(|e| invalid(path, e))?
                .map(|_| string(&o, tags::PATIENT_ID, path))
                .transpose()?,
            rows: optional_int(&o, tags::ROWS, path)?,
            columns: optional_int(&o, tags::COLUMNS, path)?,
        })
    } else {
        None
    };
    let key = OrderKey {
        geometry: retained_geometry,
        pixels: retained,
        shape: (
            int(&o, tags::ROWS, path)? as usize,
            int(&o, tags::COLUMNS, path)? as usize,
        ),
        ipp: geometry(&o, tags::IMAGE_POSITION_PATIENT, 3, path)?,
        iop: geometry(&o, tags::IMAGE_ORIENTATION_PATIENT, 6, path)?,
        number,
        study: string(&o, tags::STUDY_INSTANCE_UID, path)?,
        series: string(&o, tags::SERIES_INSTANCE_UID, path)?,
        modality: string(&o, tags::MODALITY, path)?,
    };
    let name = path
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or_else(|| invalid(path, "file name is not UTF-8"))?;
    Ok((
        InstanceDigest {
            object_ref: string(&o, tags::SOP_INSTANCE_UID, path)?,
            file_name: name.into(),
            position_index: 0,
            pixel_sha256,
            metadata_sha256: hex::encode(h.finalize()),
        },
        key,
    ))
}
/// Hash non-recursive regular files with case-insensitive dcm extensions; retain duplicates.
/// If all instances have IPP/IOP, sort by dot(IPP, cross(first row, first column)).
/// Ties and geometry fallback sort by InstanceNumber (absent last), SOP UID, file name.
/// The first instance for the normal is selected by that same fallback order.
/// Structure input is SERIES_CANON + NUL + study + NUL + series + NUL, then
/// ordered SOP UID + NUL + pixel hex + metadata hex + newline for every instance.
pub fn digest_series(dir: &Path) -> Result<SeriesDigest, IntegrityError> {
    digest_series_impl(dir, false).map(|(d, _)| d)
}
/// Hash and retain single-frame pixels from one discovery, decoding and ordering pass.
pub fn digest_series_with_pixels(
    dir: &Path,
) -> Result<(SeriesDigest, SeriesPixels), IntegrityError> {
    let (digest, pixels) = digest_series_impl(dir, true)?;
    let pixels = pixels.ok_or_else(|| invalid(dir, "missing retained pixels"))?;
    Ok((digest, pixels))
}
fn digest_series_impl(
    dir: &Path,
    retain: bool,
) -> Result<(SeriesDigest, Option<SeriesPixels>), IntegrityError> {
    let mut paths = Vec::new();
    for e in fs::read_dir(dir).map_err(|e| invalid(dir, e))? {
        let e = e.map_err(|e| invalid(dir, e))?;
        if e.file_type()
            .map_err(|error| invalid(&e.path(), error))?
            .is_file()
            && e.path()
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("dcm"))
        {
            paths.push(e.path());
        }
    }
    paths.sort();
    let mut entries = paths
        .iter()
        .map(|p| digest_instance_impl(p, retain))
        .collect::<Result<Vec<_>, _>>()?;
    if entries.is_empty() {
        return Err(IntegrityError::EmptySeries(dir.into()));
    }
    entries.sort_by(|(a, ka), (b, kb)| {
        ka.number
            .is_none()
            .cmp(&kb.number.is_none())
            .then(ka.number.cmp(&kb.number))
            .then(a.object_ref.cmp(&b.object_ref))
            .then(a.file_name.cmp(&b.file_name))
    });
    let first = entries[0].1.clone();
    for (a, k) in &entries {
        if k.series != first.series
            || (retain && (k.study != first.study || k.modality != first.modality))
        {
            return Err(IntegrityError::MixedSeries(dir.join(&a.file_name)));
        }
    }
    if entries
        .iter()
        .all(|(_, k)| k.ipp.is_some() && k.iop.is_some())
    {
        if let Some(v) = &first.iop {
            let normal = [
                v[1] * v[5] - v[2] * v[4],
                v[2] * v[3] - v[0] * v[5],
                v[0] * v[4] - v[1] * v[3],
            ];
            let projection = |k: &OrderKey| {
                k.ipp
                    .as_ref()
                    .map(|p| p.iter().zip(normal).map(|(a, b)| a * b).sum::<f64>())
                    .unwrap_or(0.0)
            };
            entries.sort_by(|(_, a), (_, b)| {
                let a = projection(a);
                let b = projection(b);
                if a == b {
                    std::cmp::Ordering::Equal
                } else {
                    a.total_cmp(&b)
                }
            });
        }
    }
    let mut h = Sha256::new();
    h.update(SERIES_CANON);
    h.update([0]);
    h.update(&first.study);
    h.update([0]);
    h.update(&first.series);
    h.update([0]);
    let mut instances = Vec::new();
    let mut slices = Vec::new();
    let mut geometry = SeriesGeometry::default();
    for (i, (mut a, k)) in entries.into_iter().enumerate() {
        if let Some(g) = k.geometry {
            geometry.instances.push(g);
        }
        if let Some(p) = k.pixels {
            slices.push(p);
        }
        a.position_index = u32::try_from(i).map_err(|e| invalid(dir, e))?;
        h.update(&a.object_ref);
        h.update([0]);
        h.update(&a.pixel_sha256);
        h.update(&a.metadata_sha256);
        h.update(b"\n");
        instances.push(a);
    }
    let pixels = retain.then(|| SeriesPixels {
        geometry,
        rows: first.shape.0,
        cols: first.shape.1,
        slices,
        modality: first.modality.clone(),
        study_uid: first.study.clone(),
        series_uid: first.series.clone(),
    });
    Ok((
        SeriesDigest {
            canon: CANON.into(),
            modality: first.modality,
            study_uid: first.study,
            series_uid: first.series,
            instances,
            series_structure_sha256: hex::encode(h.finalize()),
        },
        pixels,
    ))
}
#[cfg(test)]
mod tests;
