"""Lossless representation changes with explicit post-write byte checks."""

import gzip
from pathlib import Path

import pydicom
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian

from medtamper.trust_sim import TrustSimError


def transcode(source: Path, destination: Path) -> Path:
    """Flip native little-endian DICOM VR or decompress a single NIfTI file."""
    destination.mkdir(parents=True)
    if source.is_file():
        target = destination / source.name.removesuffix(".gz")
        raw = gzip.decompress(source.read_bytes())
        target.write_bytes(raw)
        if target.read_bytes() != gzip.decompress(source.read_bytes()):
            raise TrustSimError(f"NIfTI decompression changed bytes: {source}")
        return target
    files = sorted(source.glob("*.dcm"))
    if not files:
        raise TrustSimError(f"No DICOM files to transcode: {source}")
    for path in files:
        ds = pydicom.dcmread(path)
        old = ds.file_meta.TransferSyntaxUID
        if old not in (ImplicitVRLittleEndian, ExplicitVRLittleEndian):
            raise TrustSimError(f"Unsupported transfer syntax {old}: {path}")
        pixels = ds.PixelData
        implicit = old == ExplicitVRLittleEndian
        ds.file_meta.TransferSyntaxUID = (
            ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian
        )
        target = destination / path.name
        ds.save_as(target, implicit_vr=implicit, little_endian=True, enforce_file_format=True)
        actual = pydicom.dcmread(target)
        if actual.file_meta.TransferSyntaxUID == old or actual.PixelData != pixels:
            raise TrustSimError(f"Lossless transcode assertion failed: {path}")
    return destination
