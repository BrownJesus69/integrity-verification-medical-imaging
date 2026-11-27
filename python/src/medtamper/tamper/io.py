"""Strict source readers and deterministic shared clean/tampered writers."""

import copy
import gzip
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian

from medtamper.tamper.types import Array, TamperError, Volume


def ct_affine(datasets: list[pydicom.dataset.Dataset]) -> tuple[Array, tuple[float, float, float]]:
    """Build the mask affine using the convention documented in ``types``."""
    first = datasets[0]
    orientation = np.asarray(first.ImageOrientationPatient, dtype=float)
    normal = np.cross(orientation[:3], orientation[3:])
    positions = np.array([np.dot(d.ImagePositionPatient, normal) for d in datasets])
    gaps = np.diff(positions)
    dz = float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else float(first.SliceThickness)
    spacing = (float(first.PixelSpacing[1]), float(first.PixelSpacing[0]), dz)
    affine = np.eye(4)
    affine[:3, 0] = orientation[:3] * spacing[0]
    affine[:3, 1] = orientation[3:] * spacing[1]
    affine[:3, 2] = normal * dz
    affine[:3, 3] = first.ImagePositionPatient
    return affine, spacing


def read_ct(path: Path) -> Volume:
    """Read supported Part-10 slices, refusing any lossy stored-value round trip."""
    datasets = [pydicom.dcmread(p) for p in sorted(Path(path).glob("*.dcm"))]
    if not datasets:
        raise TamperError(f"No DICOM slices in {path}")
    normal = np.cross(
        np.asarray(datasets[0].ImageOrientationPatient[:3], dtype=float),
        np.asarray(datasets[0].ImageOrientationPatient[3:], dtype=float),
    )
    datasets.sort(key=lambda d: float(np.dot(d.ImagePositionPatient, normal)))
    arrays = []
    for ds in datasets:
        if (
            ds.file_meta.TransferSyntaxUID not in (ImplicitVRLittleEndian, ExplicitVRLittleEndian)
            or ds.SamplesPerPixel != 1
            or ds.BitsAllocated != 16
            or ds.PixelRepresentation not in (0, 1)
            or not 1 <= ds.BitsStored <= 16
            or ds.HighBit != ds.BitsStored - 1
        ):
            raise TamperError("Only uncompressed LE, monochrome 16-bit allocation is supported")
        slope = float(ds.RescaleSlope)
        intercept = float(ds.RescaleIntercept)
        if not np.isfinite([slope, intercept]).all() or slope == 0:
            raise TamperError("Invalid CT rescale transform")
        arr = ds.pixel_array.astype("<i2" if ds.PixelRepresentation else "<u2")
        if arr.tobytes() != ds.PixelData:
            raise TamperError("PixelData cannot round-trip exactly (unused bits or padding)")
        arrays.append(arr)
    if len({(a.shape, a.dtype.str) for a in arrays}) != 1:
        raise TamperError("Inconsistent CT slice shape or representation")
    affine, spacing = ct_affine(datasets)
    return Volume(np.stack(arrays).transpose(2, 1, 0), affine, spacing, datasets=datasets)


def read_mri(path: Path) -> Volume:
    """Read unscaled float32 NIfTI-1 with explicit channel axis."""
    img = nib.load(path)
    if type(img) is not nib.Nifti1Image:
        raise TamperError("MRI must be unscaled NIfTI-1")
    with nib.openers.ImageOpener(path) as stream:
        original_header = nib.Nifti1Header.from_fileobj(stream)
    original_slope = float(original_header["scl_slope"])
    original_intercept = float(original_header["scl_inter"])
    slope = getattr(img.dataobj, "slope", 1)
    inter = getattr(img.dataobj, "inter", 0)
    if (
        not (np.isnan(original_slope) or original_slope in (0, 1))
        or not (np.isnan(original_intercept) or original_intercept == 0)
        or not (np.isnan(slope) or slope in (0, 1))
        or not (np.isnan(inter) or inter == 0)
    ):
        raise TamperError("MRI must be unscaled NIfTI-1")
    data = np.asanyarray(img.dataobj)
    if data.dtype != np.float32 or data.ndim != 4:
        raise TamperError("MRI must have float32 (x,y,z,channel) voxels")
    return Volume(data, img.affine.copy(), tuple(map(float, img.header.get_zooms()[:3])), image=img)


def encode_region(
    src_stored: Array,
    new_hu: Array,
    region_weight: Array,
    slope: float,
    intercept: float,
    bits_stored: int,
    pixel_representation: int,
) -> tuple[Array, int]:
    """Round/clamp only positive-weight voxels, copying all other stored bytes."""
    if (
        not np.isfinite([slope, intercept]).all()
        or slope == 0
        or not 1 <= bits_stored <= 16
        or pixel_representation not in (0, 1)
    ):
        raise TamperError("Invalid encoding parameters")
    active = region_weight > 0
    values = np.rint((new_hu[active] - intercept) / slope)
    if not np.isfinite(values).all():
        raise TamperError("Nonfinite HU cannot be encoded")
    lo = -(2 ** (bits_stored - 1)) if pixel_representation else 0
    hi = 2 ** (bits_stored - pixel_representation) - 1
    clipped = int(np.count_nonzero((values < lo) | (values > hi)))
    out = src_stored.copy()
    out[active] = np.clip(values, lo, hi).astype(src_stored.dtype)
    return out, clipped


def write_nifti(image: nib.Nifti1Image, path: Path, level: int) -> None:
    """Write deterministic gzip with zero timestamp."""
    path.write_bytes(gzip.compress(image.to_bytes(), compresslevel=level, mtime=0))


def write_volume(vol: Volume, path: Path, level: int) -> None:
    """Use the same serialization path for all families, including clean."""
    path.mkdir(parents=True, exist_ok=True)
    if vol.ct:
        image_dir = path / "image"
        image_dir.mkdir()
        for i, source in enumerate(vol.datasets):
            ds = copy.deepcopy(source)
            ds.PixelData = (
                vol.data[:, :, i].T.astype("<i2" if ds.PixelRepresentation else "<u2").tobytes()
            )
            ds.save_as(image_dir / f"{i:04d}.dcm", enforce_file_format=True)
    else:
        if vol.image is None:
            raise TamperError("MRI header missing")
        img = nib.Nifti1Image(vol.data, vol.affine, header=vol.image.header.copy())
        write_nifti(img, path / "image.nii.gz", level)


def write_mask(mask: Array, affine: Array, path: Path, level: int) -> None:
    """Serialize a uint8 (x,y,z) mask with a fresh header."""
    header = nib.Nifti1Header()
    header.set_data_dtype(np.uint8)
    write_nifti(nib.Nifti1Image(mask.astype(np.uint8), affine, header=header), path, level)
