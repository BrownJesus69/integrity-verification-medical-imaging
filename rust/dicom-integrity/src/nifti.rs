//! Versioned canonical hashing for NIfTI-1 single-file volumes (`.nii`, `.nii.gz`).
//!
//! A *NIfTI set* is either one file or the NIfTI files directly inside one directory
//! (for example the sequences and segmentation of one case). Each file is one object:
//!
//! * `object_ref` is the file name without a trailing `.nii.gz` / `.nii`, so a pure
//!   compression change keeps object identity; objects are ordered by `object_ref`.
//! * The **voxel hash** covers the datatype, the used dimensions and every element as a
//!   little-endian value of its own type (big-endian files are byte-swapped). No scaling
//!   is applied and NaN payloads are kept bit-exact.
//! * The **header hash** covers the geometry and interpretation fields listed in
//!   [`header_hash_fields`]. Storage and free-text fields (`vox_offset`, `descrip`,
//!   `aux_file`, `cal_*`, `gl*`, extensions, compression) are excluded by design, so
//!   re-encoding without changing values or geometry keeps both hashes.
//! * The set **structure hash** binds the case identifier and the ordered per-object
//!   hashes.
//!
//! Only NIfTI-1 single-file images (`n+1`) with scalar integer or real datatypes are
//! supported; everything else fails closed. Hashing streams volumes; MRI decoding loads voxels.
use crate::{InstanceDigest, IntegrityError};
use flate2::read::MultiGzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

/// Voxel canonicalization version.
pub const NIFTI_VOXEL_CANON: &str = "medtamper.nifti-voxel/0.1";
/// Header canonicalization version.
pub const NIFTI_HEADER_CANON: &str = "medtamper.nifti-header/0.1";
/// Set structure canonicalization version.
pub const NIFTI_SET_CANON: &str = "medtamper.niftiset/0.1";
/// Combined NIfTI canonicalization identifier.
pub const NIFTI_CANON: &str =
    "medtamper.nifti-voxel/0.1+medtamper.nifti-header/0.1+medtamper.niftiset/0.1";
const HEADER_LEN: usize = 348;
const BUFFER: usize = 4 << 20;

/// Canonical digests of a NIfTI set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NiftiSetDigest {
    /// Combined canonicalization identifier.
    pub canon: String,
    /// Case identifier: the object_ref of a single file, or the directory name.
    pub case_id: String,
    /// Objects ordered by object_ref.
    pub instances: Vec<InstanceDigest>,
    /// Digest binding the case identifier and ordered object hashes.
    pub series_structure_sha256: String,
}

/// Header fields used by the canonical hashes, already converted to host values.
struct Header {
    big_endian: bool,
    dim: [i16; 8],
    intent_code: i16,
    datatype: i16,
    bitpix: i16,
    pixdim: [f32; 8],
    vox_offset: f32,
    scl_slope: f32,
    scl_inter: f32,
    xyzt_units: u8,
    qform_code: i16,
    sform_code: i16,
    quatern: [f32; 6],
    srow: [f32; 12],
}

fn invalid(path: &Path, reason: impl std::fmt::Display) -> IntegrityError {
    IntegrityError::InvalidInput {
        path: path.into(),
        reason: reason.to_string(),
    }
}

/// True for file names ending in `.nii` or `.nii.gz` (case-insensitive).
pub fn is_nifti_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".nii") || lower.ends_with(".nii.gz")
}

/// File name with a trailing `.nii.gz` or `.nii` removed (case-insensitive).
pub fn object_ref_for(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    let cut = if lower.ends_with(".nii.gz") {
        7
    } else if lower.ends_with(".nii") {
        4
    } else {
        0
    };
    name[..name.len() - cut].to_string()
}

fn open_stream(path: &Path) -> Result<Box<dyn Read>, IntegrityError> {
    let mut file = BufReader::new(File::open(path).map_err(|e| invalid(path, e))?);
    let mut magic = [0u8; 2];
    let n = read_full(&mut file, &mut magic).map_err(|e| invalid(path, e))?;
    let prefix = std::io::Cursor::new(magic[..n].to_vec());
    let chained = prefix.chain(file);
    Ok(if n == 2 && magic == [0x1f, 0x8b] {
        Box::new(MultiGzDecoder::new(chained))
    } else {
        Box::new(chained)
    })
}

/// Read until `buf` is full or EOF; returns the number of bytes read.
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

fn parse_header(raw: &[u8; HEADER_LEN], path: &Path) -> Result<Header, IntegrityError> {
    let le = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let be = i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let big_endian = match (le, be) {
        (348, _) => false,
        (_, 348) => true,
        (540, _) | (_, 540) => {
            return Err(IntegrityError::UnsupportedFormat(format!(
                "{}: NIfTI-2 is not supported",
                path.display()
            )))
        }
        _ => return Err(invalid(path, "not a NIfTI-1 header (sizeof_hdr)")),
    };
    match &raw[344..348] {
        b"n+1\0" => {}
        b"ni1\0" => {
            return Err(IntegrityError::UnsupportedFormat(format!(
                "{}: header/image pair (ni1) is not supported",
                path.display()
            )))
        }
        _ => return Err(invalid(path, "bad NIfTI magic")),
    }
    let i16_at = |o: usize| {
        let b = [raw[o], raw[o + 1]];
        if big_endian {
            i16::from_be_bytes(b)
        } else {
            i16::from_le_bytes(b)
        }
    };
    let f32_at = |o: usize| {
        let b = [raw[o], raw[o + 1], raw[o + 2], raw[o + 3]];
        if big_endian {
            f32::from_be_bytes(b)
        } else {
            f32::from_le_bytes(b)
        }
    };
    let mut dim = [0i16; 8];
    let mut pixdim = [0f32; 8];
    for i in 0..8 {
        dim[i] = i16_at(40 + 2 * i);
        pixdim[i] = f32_at(76 + 4 * i);
    }
    let mut quatern = [0f32; 6];
    for (i, q) in quatern.iter_mut().enumerate() {
        *q = f32_at(256 + 4 * i);
    }
    let mut srow = [0f32; 12];
    for (i, s) in srow.iter_mut().enumerate() {
        *s = f32_at(280 + 4 * i);
    }
    Ok(Header {
        big_endian,
        dim,
        intent_code: i16_at(68),
        datatype: i16_at(70),
        bitpix: i16_at(72),
        pixdim,
        vox_offset: f32_at(108),
        scl_slope: f32_at(112),
        scl_inter: f32_at(116),
        xyzt_units: raw[123],
        qform_code: i16_at(252),
        sform_code: i16_at(254),
        quatern,
        srow,
    })
}

/// Element size in bytes for supported scalar datatypes.
fn element_size(datatype: i16) -> Option<usize> {
    match datatype {
        2 | 256 => Some(1),          // uint8, int8
        4 | 512 => Some(2),          // int16, uint16
        8 | 16 | 768 => Some(4),     // int32, float32, uint32
        64 | 1024 | 1280 => Some(8), // float64, int64, uint64
        _ => None,
    }
}

/// Names of the header fields covered by the header hash, in hashing order.
pub fn header_hash_fields() -> &'static [&'static str] {
    &[
        "dim[0..8]",
        "intent_code",
        "datatype",
        "bitpix",
        "pixdim[0..8]",
        "scl_slope",
        "scl_inter",
        "xyzt_units",
        "qform_code",
        "sform_code",
        "quatern_b,c,d,qoffset_x,y,z",
        "srow_x,srow_y,srow_z",
    ]
}

fn header_hash(h: &Header) -> String {
    let mut s = Sha256::new();
    s.update(NIFTI_HEADER_CANON);
    s.update([0]);
    for d in h.dim {
        s.update(d.to_le_bytes());
    }
    s.update(h.intent_code.to_le_bytes());
    s.update(h.datatype.to_le_bytes());
    s.update(h.bitpix.to_le_bytes());
    for p in h.pixdim {
        s.update(p.to_bits().to_le_bytes());
    }
    s.update(h.scl_slope.to_bits().to_le_bytes());
    s.update(h.scl_inter.to_bits().to_le_bytes());
    s.update([h.xyzt_units]);
    s.update(h.qform_code.to_le_bytes());
    s.update(h.sform_code.to_le_bytes());
    for q in h.quatern {
        s.update(q.to_bits().to_le_bytes());
    }
    for r in h.srow {
        s.update(r.to_bits().to_le_bytes());
    }
    hex::encode(s.finalize())
}

/// Hash one NIfTI-1 file; returns `(voxel_sha256, header_sha256)`.
pub fn digest_nifti_file(path: &Path) -> Result<(String, String), IntegrityError> {
    let mut stream = open_stream(path)?;
    let mut raw = [0u8; HEADER_LEN];
    if read_full(&mut stream, &mut raw).map_err(|e| invalid(path, e))? != HEADER_LEN {
        return Err(invalid(path, "truncated NIfTI header"));
    }
    let h = parse_header(&raw, path)?;
    let ndim = h.dim[0];
    if !(1..=7).contains(&ndim) {
        return Err(invalid(path, "dim[0] must be in 1..=7"));
    }
    let used = &h.dim[1..=ndim as usize];
    if used.iter().any(|&d| d < 1) {
        return Err(invalid(path, "used dimensions must be positive"));
    }
    let size = element_size(h.datatype).ok_or_else(|| {
        IntegrityError::UnsupportedFormat(format!(
            "{}: datatype {} is not a supported scalar type",
            path.display(),
            h.datatype
        ))
    })?;
    if h.bitpix as usize != size * 8 {
        return Err(invalid(path, "bitpix does not match datatype"));
    }
    let count = used
        .iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d as u64))
        .ok_or_else(|| invalid(path, "voxel count overflows"))?;
    let total = count
        .checked_mul(size as u64)
        .ok_or_else(|| invalid(path, "data size overflows"))?;
    let off = h.vox_offset;
    if !off.is_finite() || off.fract() != 0.0 || off < 352.0 {
        return Err(invalid(path, "vox_offset must be an integer >= 352"));
    }
    // Skip extensions/padding between the header and the data.
    let mut skip = (off as u64) - HEADER_LEN as u64;
    let mut scratch = vec![0u8; BUFFER];
    while skip > 0 {
        let want = skip.min(scratch.len() as u64) as usize;
        let got = read_full(&mut stream, &mut scratch[..want]).map_err(|e| invalid(path, e))?;
        if got != want {
            return Err(IntegrityError::MalformedVoxelData(path.into()));
        }
        skip -= got as u64;
    }
    let mut s = Sha256::new();
    s.update(NIFTI_VOXEL_CANON);
    s.update([0]);
    s.update(h.datatype.to_le_bytes());
    s.update((ndim as u16).to_le_bytes());
    for &d in used {
        s.update((d as u64).to_le_bytes());
    }
    // Read whole elements only, so byte swapping never splits an element.
    let chunk = BUFFER - BUFFER % size;
    let mut remaining = total;
    while remaining > 0 {
        let want = remaining.min(chunk as u64) as usize;
        let buf = &mut scratch[..want];
        if read_full(&mut stream, buf).map_err(|e| invalid(path, e))? != want {
            return Err(IntegrityError::MalformedVoxelData(path.into()));
        }
        if h.big_endian && size > 1 {
            for e in buf.chunks_exact_mut(size) {
                e.reverse();
            }
        }
        s.update(&*buf);
        remaining -= want as u64;
    }
    Ok((hex::encode(s.finalize()), header_hash(&h)))
}

/// Digest one NIfTI file or the NIfTI files directly inside a directory.
pub fn digest_nifti_set(path: &Path) -> Result<NiftiSetDigest, IntegrityError> {
    let meta = fs::metadata(path).map_err(|e| invalid(path, e))?;
    let (files, case_id): (Vec<PathBuf>, String) = if meta.is_file() {
        let name = file_name(path)?;
        if !is_nifti_name(name) {
            return Err(invalid(path, "not a .nii or .nii.gz file"));
        }
        (vec![path.to_path_buf()], object_ref_for(name))
    } else {
        let mut files = Vec::new();
        for e in fs::read_dir(path).map_err(|e| invalid(path, e))? {
            let e = e.map_err(|e| invalid(path, e))?;
            let p = e.path();
            if e.file_type().map_err(|err| invalid(&p, err))?.is_file()
                && is_nifti_name(file_name(&p)?)
            {
                files.push(p);
            }
        }
        if files.is_empty() {
            return Err(IntegrityError::EmptySeries(path.into()));
        }
        let case = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| invalid(path, "directory name is not UTF-8"))?;
        (files, case.to_string())
    };
    let mut instances = Vec::with_capacity(files.len());
    for f in &files {
        let name = file_name(f)?;
        let (pixel_sha256, metadata_sha256) = digest_nifti_file(f)?;
        instances.push(InstanceDigest {
            object_ref: object_ref_for(name),
            file_name: name.into(),
            position_index: 0,
            pixel_sha256,
            metadata_sha256,
        });
    }
    instances.sort_by(|a, b| a.object_ref.cmp(&b.object_ref));
    for w in instances.windows(2) {
        if w[0].object_ref == w[1].object_ref {
            return Err(IntegrityError::DuplicateObject(w[0].object_ref.clone()));
        }
    }
    let mut s = Sha256::new();
    s.update(NIFTI_SET_CANON);
    s.update([0]);
    s.update(&case_id);
    s.update([0]);
    for (i, o) in instances.iter_mut().enumerate() {
        o.position_index = u32::try_from(i).map_err(|e| invalid(path, e))?;
        s.update(&o.object_ref);
        s.update([0]);
        s.update(&o.pixel_sha256);
        s.update(&o.metadata_sha256);
        s.update(b"\n");
    }
    Ok(NiftiSetDigest {
        canon: NIFTI_CANON.into(),
        case_id,
        instances,
        series_structure_sha256: hex::encode(s.finalize()),
    })
}

fn file_name(p: &Path) -> Result<&str, IntegrityError> {
    p.file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid(p, "file name is not UTF-8"))
}

/// Failures decoding an MSD-style four-sequence MRI volume.
#[derive(Debug, thiserror::Error)]
pub enum MriDecodeError {
    /// Invalid NIfTI header, stream, or encoding.
    #[error(transparent)]
    Integrity(#[from] IntegrityError),
    /// Only four-dimensional images with four sequences are supported.
    #[error("MRI requires positive (x,y,z,4) NIfTI dimensions")]
    Dimensions,
    /// Unsupported scalar representation or inconsistent bit width.
    #[error("unsupported MRI datatype/bitpix: {0}/{1}")]
    Datatype(i16, i16),
    /// Intensity scaling would differ from the unscaled training input.
    #[error("MRI requires unscaled NIfTI voxels")]
    Scaling,
    /// A decoded voxel is not representable as finite float32.
    #[error("MRI contains nonfinite or out-of-range voxels")]
    NonFinite,
    /// Dimensions exceed addressable/available memory or the 128 Mi-element limit.
    #[error("MRI volume allocation overflow or failure")]
    Allocation,
}

/// Decoded MRI in the cache's z,c,y,x order, without affine reorientation or flips.
#[derive(Debug)]
pub struct MriVolume {
    /// Dimensions z,c,y,x; c is always four.
    pub shape: [usize; 4],
    /// Contiguous finite float32 intensities; input files are never modified.
    pub voxels: Vec<f32>,
}

/// Decode unscaled scalar integer/float NIfTI-1 (plain or gzip), exactly four sequences.
///
/// Like the Python cache, this transposes x,y,z,c to z,c,y,x without using the affine
/// to flip axes. Integer inputs are converted to float32 before preprocessing.
/// At most 128 Mi elements (512 MiB decoded) are accepted, bounding allocations from
/// malformed headers while accommodating MSD Task01's 240x240x155x4 volumes.
pub fn decode_mri(path: &Path) -> Result<MriVolume, MriDecodeError> {
    let mut stream = BufReader::new(open_stream(path)?);
    let mut raw = [0; HEADER_LEN];
    if read_full(&mut stream, &mut raw).map_err(|e| invalid(path, e))? != HEADER_LEN {
        return Err(invalid(path, "truncated NIfTI header").into());
    }
    let h = parse_header(&raw, path)?;
    if h.dim[0] != 4 || h.dim[4] != 4 || h.dim[1..4].iter().any(|d| *d <= 0) {
        return Err(MriDecodeError::Dimensions);
    }
    let size = element_size(h.datatype)
        .filter(|s| h.bitpix as usize == s * 8)
        .ok_or(MriDecodeError::Datatype(h.datatype, h.bitpix))?;
    if !(h.scl_slope.is_nan() || [0.0, 1.0].contains(&h.scl_slope))
        || !(h.scl_inter.is_nan() || h.scl_inter == 0.0)
    {
        return Err(MriDecodeError::Scaling);
    }
    if !h.vox_offset.is_finite() || h.vox_offset.fract() != 0.0 || h.vox_offset < 352.0 {
        return Err(invalid(path, "vox_offset must be an integer >= 352").into());
    }
    let skip = h.vox_offset as u64 - HEADER_LEN as u64;
    let copied = std::io::copy(&mut stream.by_ref().take(skip), &mut std::io::sink())
        .map_err(|e| invalid(path, e))?;
    if copied != skip {
        return Err(IntegrityError::MalformedVoxelData(path.into()).into());
    }
    let (x, y, z) = (h.dim[1] as usize, h.dim[2] as usize, h.dim[3] as usize);
    let count = x
        .checked_mul(y)
        .and_then(|v| v.checked_mul(z))
        .and_then(|v| v.checked_mul(4))
        .ok_or(MriDecodeError::Allocation)?;
    if count > 128 * 1024 * 1024 {
        return Err(MriDecodeError::Allocation);
    }
    let mut voxels = Vec::new();
    voxels
        .try_reserve_exact(count)
        .map_err(|_| MriDecodeError::Allocation)?;
    voxels.resize(count, 0.0);
    // NIfTI stores x fastest, followed by y,z,c. Transpose while reading.
    for c in 0..4 {
        for iz in 0..z {
            for iy in 0..y {
                for ix in 0..x {
                    let mut b = [0; 8];
                    if read_full(&mut stream, &mut b[..size]).map_err(|e| invalid(path, e))? != size
                    {
                        return Err(IntegrityError::MalformedVoxelData(path.into()).into());
                    }
                    if h.big_endian {
                        b[..size].reverse();
                    }
                    let b2 = [b[0], b[1]];
                    let b4 = [b[0], b[1], b[2], b[3]];
                    let value = match h.datatype {
                        2 => b[0] as f32,
                        256 => (b[0] as i8) as f32,
                        4 => i16::from_le_bytes(b2) as f32,
                        512 => u16::from_le_bytes(b2) as f32,
                        8 => i32::from_le_bytes(b4) as f32,
                        768 => u32::from_le_bytes(b4) as f32,
                        16 => f32::from_le_bytes(b4),
                        64 => f64::from_le_bytes(b) as f32,
                        1024 => i64::from_le_bytes(b) as f32,
                        1280 => u64::from_le_bytes(b) as f32,
                        _ => return Err(MriDecodeError::Datatype(h.datatype, h.bitpix)),
                    };
                    if !value.is_finite() {
                        return Err(MriDecodeError::NonFinite);
                    }
                    voxels[((iz * 4 + c) * y + iy) * x + ix] = value;
                }
            }
        }
    }
    // Finish the gzip stream too, so a missing/corrupt checksum cannot be ignored.
    let mut tail = [0; 1];
    if stream.read(&mut tail).map_err(|e| invalid(path, e))? != 0 {
        return Err(invalid(path, "unexpected trailing MRI voxel data").into());
    }
    Ok(MriVolume {
        shape: [z, 4, y, x],
        voxels,
    })
}

#[cfg(test)]
mod tests;
