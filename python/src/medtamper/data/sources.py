"""Lossless volume sources and selected-sample delta identity verification."""

import math
import struct
from pathlib import Path
from typing import Any, Protocol
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
from numpy.lib import format as npy_format

from medtamper.data.cache import LocalizerError, _eligible, safe_path, sha256
from medtamper.delta.format import DeltaError
from medtamper.delta.reader import DeltaCache, DeltaSample, check_files, read_json
from medtamper.tamper.types import Array

ROW_KEYS = (
    "sample_id",
    "dataset",
    "subject_id",
    "split",
    "family",
    "shape",
    "spacing",
    "bbox",
    "slice_labels",
    "recipe_sha256",
)


class VolumeArray(Protocol):
    """Axis-zero integer-indexed array interface."""

    shape: tuple[int, ...]
    dtype: np.dtype

    def __len__(self) -> int: ...
    def __getitem__(self, index: Any) -> Array: ...


class VolumeSource(Protocol):
    """Image and target arrays with spatially bounded reads."""

    image: VolumeArray
    mask: VolumeArray

    def window(
        self, indices: Array, y0: int, y1: int, x0: int, x1: int, *, mask: bool = False
    ) -> Array: ...


class LegacySource:
    """Read-only memory maps in the legacy sample layout."""

    def __init__(self, folder: Path) -> None:
        self.image = np.load(safe_path(folder, "image.npy"), mmap_mode="r", allow_pickle=False)
        self.mask = np.load(
            safe_path(folder, "mask_changed.npy"), mmap_mode="r", allow_pickle=False
        )

    def window(
        self, indices: Array, y0: int, y1: int, x0: int, x1: int, *, mask: bool = False
    ) -> Array:
        """Index the mmap with both spatial and slice bounds in one operation."""
        array = self.mask if mask else self.image
        return np.asarray(array[indices, ..., y0:y1, x0:x1])


def _delta_arrays(file: Path) -> dict[str, Array]:
    """Map stored sparse payloads in place; retain compatibility with compressed archives."""
    arrays = {}
    with (
        np.load(file, allow_pickle=False) as data,
        ZipFile(file) as archive,
        file.open("rb") as stream,
    ):
        for name in data.files:
            if name not in ("override_values", "mask_bits"):
                arrays[name] = data[name]
                continue
            info = archive.getinfo(name + ".npy")
            if info.compress_type != ZIP_STORED:
                arrays[name] = data[name]
                continue
            stream.seek(info.header_offset)
            signature, name_size, extra_size = struct.unpack("<4s22xHH", stream.read(30))
            if signature != bytes((80, 75, 3, 4)):
                raise LocalizerError("Invalid local archive header")
            stream.seek(name_size + extra_size, 1)
            payload_start = stream.tell()
            version = npy_format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = npy_format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = npy_format.read_array_header_2_0(stream)
            else:
                arrays[name] = data[name]
                continue
            if dtype.hasobject:
                raise LocalizerError("Object arrays are forbidden")
            offset = stream.tell()
            if offset + math.prod(shape) * dtype.itemsize != payload_start + info.file_size:
                raise LocalizerError("Invalid archive array payload size")
            if not all(shape):
                arrays[name] = np.empty(shape, dtype=dtype)
            else:
                arrays[name] = np.memmap(
                    file,
                    dtype=dtype,
                    mode="r",
                    offset=offset,
                    shape=shape,
                    order="F" if fortran else "C",
                )
    return arrays


class DeltaSource:
    """Wrap a sparse sample already verified at the dataset identity boundary."""

    def __init__(self, sample: DeltaSample) -> None:
        self.sample = sample
        self.image, self.mask = sample.image, sample.mask

    @classmethod
    def open(cls, root: Path, sample_id: str) -> "DeltaSource":
        """Open files after load_delta_cache has verified the immutable cache."""
        folder = safe_path(root, f"samples/{sample_id}")
        meta = read_json(safe_path(folder, "meta.json"))
        clean = np.load(
            safe_path(root, f"subjects/{meta['dataset']}/{meta['subject_id']}/clean.npy"),
            mmap_mode="r",
            allow_pickle=False,
        )
        delta = _delta_arrays(safe_path(folder, "delta.npz"))
        return cls(DeltaSample(clean, delta, meta))

    def window(
        self, indices: Array, y0: int, y1: int, x0: int, x1: int, *, mask: bool = False
    ) -> Array:
        """Reconstruct only the requested image or mask window."""
        return self.sample.window(indices, y0, y1, x0, x1, mask=mask)


def load_delta_cache(root: Path) -> tuple[list[dict[str, Any]], str]:
    """Verify selected delta files with consistent localizer integrity errors."""
    try:
        return _load_delta_cache(root)
    except (DeltaError, OSError, ValueError, KeyError, TypeError, BadZipFile, struct.error) as exc:
        raise LocalizerError(f"Cannot load delta cache: {exc}") from exc


def _load_delta_cache(root: Path) -> tuple[list[dict[str, Any]], str]:
    """Verify eligible files without reconstructing images or reading excluded files."""
    cache = DeltaCache(root)
    rows = []
    verified_subjects = set()
    for row in sorted(cache.samples.values(), key=lambda row: row["sample_id"]):
        if row["split"] == "test" or row["family"] in ("metadata", "inpaint", "lesion_removal"):
            continue
        _eligible(row)
        subject = cache.subjects[f"{row['dataset']}/{row['subject_id']}"]
        if subject["source"]["split"] != row["split"]:
            raise LocalizerError("Subject/sample split mismatch")
        key = subject["subject_key"]
        if key not in verified_subjects:
            check_files(
                safe_path(root, f"subjects/{key}"),
                {"clean.npy": subject["clean_sha256"]},
                {"clean.npy"},
            )
            verified_subjects.add(key)
        folder = safe_path(root, f"samples/{row['sample_id']}")
        check_files(folder, row["hashes"], {"delta.npz", "recipe.json", "meta.json"})
        meta = read_json(safe_path(folder, "meta.json"))
        if meta != {k: v for k, v in row.items() if k != "hashes"}:
            raise LocalizerError("Sample metadata differs from manifest")
        files = {k: row["hashes"][k] for k in ("delta.npz", "recipe.json")}
        if meta["files"] != files or meta["recipe_sha256"] != files["recipe.json"]:
            raise LocalizerError("Recipe or metadata file hashes differ")
        recipe = read_json(safe_path(folder, "recipe.json"))
        if any(
            recipe[k] != meta[k]
            for k in ("sample_id", "dataset", "subject_id", "family", "split", "held_out")
        ):
            raise LocalizerError("Recipe identity differs from metadata")
        source = DeltaSource.open(root, row["sample_id"])
        if list(source.sample._clean.shape) != subject["shape"]:
            raise LocalizerError("Clean shape differs from manifest")
        rows.append({key: meta[key] for key in ROW_KEYS})
    if not rows:
        raise LocalizerError("No eligible delta samples")
    return rows, sha256(safe_path(root, "manifest.json"))
