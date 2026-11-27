"""On-demand integrity verification and slice-local reconstruction."""

import json
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from medtamper.data.cache import sha256
from medtamper.delta.format import (
    MANIFEST,
    PARTIAL,
    SCHEMA,
    DeltaError,
    image_digest,
    path,
    read_slices,
    validate,
)
from medtamper.tamper.types import Array


def read_json(file: Path) -> dict[str, Any]:
    """Read an object with consistent typed integrity errors."""
    try:
        value = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise DeltaError(f"Expected JSON object: {file}")
        return value
    except (OSError, ValueError) as exc:
        raise DeltaError(f"Cannot read {file}: {exc}") from exc


def check_files(folder: Path, hashes: dict[str, str], names: set[str]) -> None:
    """Verify the complete required file set before loading any arrays."""
    if not isinstance(hashes, dict) or set(hashes) != names:
        raise DeltaError("Missing or unexpected file hashes")
    for name, expected in hashes.items():
        try:
            if sha256(path(folder, name)) != expected:
                raise DeltaError(f"File hash mismatch: {folder}/{name}")
        except OSError as exc:
            raise DeltaError(f"Cannot verify {folder}/{name}: {exc}") from exc


class LazyArray:
    """Array-like volume that allocates only the requested output slices."""

    def __init__(self, sample: "DeltaSample", *, mask: bool) -> None:
        self._clean, self._delta = sample._clean, sample._delta
        self._mask = mask
        self.shape = (sample.shape[0], *sample.shape[-2:]) if mask else sample.shape
        self.dtype = np.dtype(np.uint8) if mask else sample._clean.dtype

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, index: Any) -> Array:
        scalar = isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_))
        if isinstance(index, slice):
            indices = np.arange(len(self))[index]
        elif scalar:
            indices = np.asarray([index])
        else:
            indices = np.asarray(index)
            if indices.ndim != 1 or indices.dtype.kind not in "iu":
                raise IndexError("Expected an integer or one-dimensional integer index array")
        if np.any(indices >= len(self)) or (
            indices.dtype.kind != "u" and np.any(indices < -len(self))
        ):
            raise IndexError("Slice index out of range")
        indices = indices.astype(np.intp)
        indices = np.where(indices < 0, indices + len(self), indices)
        out = read_slices(self._clean, self._delta, indices, mask=self._mask)
        return out[0] if scalar else out

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Array:
        if copy is False:
            raise ValueError("Delta reconstruction requires a new array")
        out = self[:]
        return out.astype(dtype, copy=False) if dtype is not None else out


class DeltaSample:
    """One verified recipe and sparse delta backed by a read-only clean mmap."""

    def __init__(self, clean: Array, delta: dict[str, Array], meta: dict[str, Any]) -> None:
        validate(clean, delta)
        self._clean, self._delta = clean, delta
        self.meta = meta
        self.shape = (len(delta["index_map"]), *clean.shape[1:])
        if list(self.shape) != meta["shape"]:
            raise DeltaError("Sample shape differs from metadata")
        self.split: str = meta["split"]
        self.image = LazyArray(self, mask=False)
        self.mask = LazyArray(self, mask=True)

    def window(
        self, indices: Array, y0: int, y1: int, x0: int, x1: int, *, mask: bool = False
    ) -> Array:
        """Read only a spatial window, applying intersecting sparse overrides."""
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise IndexError("Expected one-dimensional integer indices")
        if np.any(indices >= self.shape[0]) or (
            indices.dtype.kind != "u" and np.any(indices < -self.shape[0])
        ):
            raise IndexError("Slice index out of range")
        indices = indices.astype(np.intp) % self.shape[0]
        if not (0 <= y0 <= y1 <= self.shape[-2] and 0 <= x0 <= x1 <= self.shape[-1]):
            raise IndexError("Window outside image")
        if mask:
            out = np.zeros((len(indices), y1 - y0, x1 - x0), dtype=np.uint8)
            box = self._delta["mask_box"]
        else:
            spatial = (slice(y0, y1), slice(x0, x1))
            if len(self.shape) == 4:
                spatial = (slice(None), *spatial)
            out = np.asarray(self._clean[(self._delta["index_map"][indices], *spatial)])
            box = self._delta["override_box"]
        z0, z1, by0, by1, bx0, bx1 = map(int, box)
        ay, by, ax, bx = max(y0, by0), min(y1, by1), max(x0, bx0), min(x1, bx1)
        if ay >= by or ax >= bx:
            return out
        for target in np.flatnonzero((indices >= z0) & (indices < z1)):
            offset = int(indices[target]) - z0
            if mask:
                for y in range(ay, by):
                    start = (offset * (by1 - by0) + y - by0) * (bx1 - bx0) + ax - bx0
                    count = bx - ax
                    bits = self._delta["mask_bits"][start // 8 : (start + count + 7) // 8]
                    out[target, y - y0, ax - x0 : bx - x0] = np.unpackbits(bits)[
                        start % 8 : start % 8 + count
                    ]
            else:
                values = self._delta["override_values"][offset]
                out[target, ..., ay - y0 : by - y0, ax - x0 : bx - x0] = values[
                    ..., ay - by0 : by - by0, ax - bx0 : bx - bx0
                ]
        return out

    def reconstruct(self) -> tuple[Array, Array]:
        """Return full image and uint8 mask after verifying reconstructed byte hashes."""
        image, mask = np.asarray(self.image), np.asarray(self.mask)
        if (
            image_digest(image) != self.meta["image_sha256"]
            or image_digest(mask) != self.meta["mask_sha256"]
        ):
            raise DeltaError("Reconstructed image or mask hash mismatch")
        return image, mask


class DeltaCache:
    """Complete delta manifest, with no implicit filtering of subject splits."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if path(self.root, PARTIAL).exists():
            raise DeltaError("Delta build is incomplete (manifest.partial.json present)")
        self.manifest = read_json(path(self.root, MANIFEST))
        try:
            if self.manifest["schema"] != SCHEMA:
                raise DeltaError("Unsupported delta manifest schema")
            self.samples = {s["sample_id"]: s for s in self.manifest["samples"]}
            self.subjects = {s["subject_key"]: s for s in self.manifest["subjects"]}
            if len(self.samples) != len(self.manifest["samples"]) or len(self.subjects) != len(
                self.manifest["subjects"]
            ):
                raise DeltaError("Duplicate manifest identities")
            for sample_id, row in self.samples.items():
                key = f"{row['dataset']}/{row['subject_id']}"
                if sample_id != f"{key}/{row['family']}" or key not in self.subjects:
                    raise DeltaError("Inconsistent sample identity")
                if row["split"] not in ("train", "val", "test"):
                    raise DeltaError("Invalid sample split")
                path(self.root, f"samples/{sample_id}")
        except (KeyError, TypeError, ValueError) as exc:
            raise DeltaError("Malformed delta manifest") from exc

    def sample(self, sample_id: str) -> DeltaSample:
        """Verify sample and clean file hashes on demand, then expose lazy arrays."""
        if path(self.root, PARTIAL).exists():
            raise DeltaError("Delta build is incomplete")
        try:
            row = self.samples[sample_id]
            subject = self.subjects[f"{row['dataset']}/{row['subject_id']}"]
            folder = path(self.root, f"samples/{sample_id}")
            check_files(folder, row["hashes"], {"delta.npz", "recipe.json", "meta.json"})
            meta = read_json(path(folder, "meta.json"))
            if meta != {k: v for k, v in row.items() if k != "hashes"}:
                raise DeltaError("Sample metadata differs from manifest")
            if meta["files"] != {k: row["hashes"][k] for k in ("delta.npz", "recipe.json")}:
                raise DeltaError("Metadata file hashes differ from manifest")
            if meta["recipe_sha256"] != meta["files"]["recipe.json"]:
                raise DeltaError("Recipe digest differs from metadata")
            recipe = read_json(path(folder, "recipe.json"))
            if any(
                recipe[k] != meta[k]
                for k in ("sample_id", "dataset", "subject_id", "family", "split", "held_out")
            ):
                raise DeltaError("Recipe identity differs from metadata")
            clean_folder = path(self.root, f"subjects/{subject['subject_key']}")
            check_files(clean_folder, {"clean.npy": subject["clean_sha256"]}, {"clean.npy"})
            clean = np.load(path(clean_folder, "clean.npy"), mmap_mode="r", allow_pickle=False)
            if list(clean.shape) != subject["shape"]:
                raise DeltaError("Clean shape differs from manifest")
            with np.load(path(folder, "delta.npz"), allow_pickle=False) as archive:
                delta = {name: archive[name] for name in archive.files}
            return DeltaSample(clean, delta, meta)
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
            raise DeltaError(f"Cannot load sample {sample_id}: {exc}") from exc
