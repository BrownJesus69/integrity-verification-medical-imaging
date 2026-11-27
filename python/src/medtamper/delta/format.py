"""Lossless training layouts, index maps, sparse boxes and slice reconstruction."""

from pathlib import Path
from typing import Any

import numpy as np

from medtamper.data.cache import LocalizerError, safe_path
from medtamper.tamper.recipes import digest
from medtamper.tamper.types import Array, Volume

SCHEMA = "medtamper.delta/1"
MANIFEST = "manifest.json"
PARTIAL = "manifest.partial.json"
FIELDS = {"index_map", "override_box", "override_values", "mask_box", "mask_bits", "mask_shape"}


class DeltaError(RuntimeError):
    """Invalid delta input, incomplete build, or failed integrity verification."""


def path(root: Path, relative: str) -> Path:
    """Resolve a portable path without allowing traversal or symlink escapes."""
    try:
        return safe_path(root, relative)
    except (LocalizerError, OSError, ValueError) as exc:
        raise DeltaError(str(exc)) from exc


def training_image(vol: Volume) -> Array:
    """Use exactly the lossless representation required by the training cache."""
    if vol.ct:
        if any(
            float(ds.RescaleSlope) != 1 or not float(ds.RescaleIntercept).is_integer()
            for ds in vol.datasets
        ):
            raise DeltaError("Lossless CT cache requires slope 1 and integer intercept")
        hu = vol.values()
        if not np.isfinite(hu).all() or hu.min() < -32768 or hu.max() > 32767:
            raise DeltaError("CT HU exceeds int16 range or is nonfinite")
        return hu.transpose(2, 1, 0).astype(np.int16)
    if vol.data.ndim != 4 or vol.data.shape[3] != 4 or not np.isfinite(vol.data).all():
        raise DeltaError("MRI requires four finite float32 channels")
    if vol.data.dtype != np.float32:
        raise DeltaError("MRI requires float32 values")
    return vol.data.transpose(2, 3, 1, 0).astype(np.float32)


def image_digest(array: Array) -> str:
    """Hash C-order bytes of the training dtype, with no array header."""
    return digest(array.tobytes(order="C"))


def index_map(depth: int, recipe: dict[str, Any]) -> Array:
    """Derive output-to-clean positions from recorded slice operations."""
    indices = list(range(depth))
    try:
        for op in recipe["effects"]["slice_ops"]:
            positions = op["source_positions"]
            if any(type(i) is not int or not 0 <= i < depth for i in positions):
                raise DeltaError("Invalid source slice position")
            kind = op["op"]
            if kind == "delete":
                indices = [i for i in indices if i not in positions]
            elif kind == "duplicate":
                (i,) = positions
                if op["output_position"] != i + 1:
                    raise DeltaError("Invalid duplicate output position")
                indices.insert(i + 1, indices[i])
            elif kind in ("reorder", "substitute"):
                i, j = positions
                if kind == "reorder":
                    indices[i], indices[j] = indices[j], indices[i]
                else:
                    indices[i] = indices[j]
            else:
                raise DeltaError(f"Unknown slice operation: {kind}")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise DeltaError("Malformed slice operations") from exc
    if not indices:
        raise DeltaError("Empty output volume")
    return np.asarray(indices, dtype=np.int32)


def bounding_box(mask: Array) -> Array:
    """Return a half-open z,y,x box, or six zeros for an empty boolean mask."""
    bounds = []
    for axis in range(3):
        occupied = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
        if not len(occupied):
            return np.zeros(6, dtype=np.int64)
        bounds.extend((int(occupied[0]), int(occupied[-1]) + 1))
    return np.asarray(bounds, dtype=np.int64)


def box_slices(box: Array, channels: bool = False) -> tuple[slice, ...]:
    """Convert a spatial box to slices in either training layout."""
    z0, z1, y0, y1, x0, x1 = map(int, box)
    spatial = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    return (spatial[0], slice(None), *spatial[1:]) if channels else spatial


def encode(clean: Array, image: Array, mask: Array, recipe: dict[str, Any]) -> dict[str, Array]:
    """Construct the sparse representation and verify both reconstructions."""
    mapping = index_map(len(clean), recipe)
    shape = (len(mapping), *clean.shape[1:])
    spatial = (len(mapping), *clean.shape[-2:])
    if image.shape != shape or image.dtype != clean.dtype or mask.shape != spatial:
        raise DeltaError("Output geometry or dtype differs from clean/index map")
    if mask.dtype != np.uint8 or not np.isin(mask, [0, 1]).all():
        raise DeltaError("Changed mask must be binary uint8")
    # Comparing raw words also preserves signed float zero in the reconstructed bytes.
    words = np.dtype(f"u{image.dtype.itemsize}")
    changed = image.view(words) != clean[mapping].view(words)
    if image.ndim == 4:
        changed = changed.any(axis=1)
    override_box = bounding_box(changed)
    mask_box = bounding_box(mask.astype(bool))
    cropped_mask = mask[box_slices(mask_box)]
    delta = {
        "index_map": mapping,
        "override_box": override_box,
        "override_values": image[box_slices(override_box, image.ndim == 4)].copy(),
        "mask_box": mask_box,
        "mask_shape": np.asarray(cropped_mask.shape, dtype=np.int64),
        "mask_bits": np.packbits(cropped_mask.reshape(-1).astype(bool)),
    }
    verify(clean, delta, image, mask)
    return delta


def validate(clean: Array, delta: dict[str, Array]) -> None:
    """Reject malformed arrays before any index or sparse allocation is used."""
    if set(delta) != FIELDS or clean.dtype not in (np.dtype("int16"), np.dtype("float32")):
        raise DeltaError("Invalid delta fields or clean dtype")
    if clean.ndim not in (3, 4) or (clean.ndim == 4 and clean.shape[1] != 4):
        raise DeltaError("Invalid clean shape")
    mapping = delta["index_map"]
    if (
        mapping.dtype != np.int32
        or mapping.ndim != 1
        or not len(mapping)
        or np.any(mapping < 0)
        or np.any(mapping >= len(clean))
    ):
        raise DeltaError("Invalid index map")
    spatial = (len(mapping), *clean.shape[-2:])
    for name in ("override_box", "mask_box"):
        box = delta[name]
        if box.dtype != np.int64 or box.shape != (6,):
            raise DeltaError(f"Invalid {name}")
        if not np.all(box == 0) and any(
            not 0 <= a < b <= n for (a, b), n in zip(box.reshape(3, 2), spatial, strict=True)
        ):
            raise DeltaError(f"Out-of-range {name}")
    box = delta["override_box"]
    dims = tuple(int(box[i + 1] - box[i]) for i in (0, 2, 4))
    expected = (dims[0], clean.shape[1], *dims[1:]) if clean.ndim == 4 else dims
    if delta["override_values"].shape != expected or delta["override_values"].dtype != clean.dtype:
        raise DeltaError("Invalid override values")
    box = delta["mask_box"]
    dims = tuple(int(box[i + 1] - box[i]) for i in (0, 2, 4))
    shape, bits = delta["mask_shape"], delta["mask_bits"]
    if (
        shape.dtype != np.int64
        or shape.shape != (3,)
        or tuple(shape) != dims
        or bits.dtype != np.uint8
        or bits.shape != ((int(np.prod(dims)) + 7) // 8,)
    ):
        raise DeltaError("Invalid packed mask")


def read_slices(clean: Array, delta: dict[str, Array], indices: Array, *, mask: bool) -> Array:
    """Reconstruct requested slices only; repeated indices retain their order."""
    if mask:
        out = np.zeros((len(indices), *clean.shape[-2:]), dtype=np.uint8)
        box = delta["mask_box"]
    else:
        out = np.array(clean[delta["index_map"][indices]], copy=True)
        box = delta["override_box"]
    z0, z1, y0, y1, x0, x1 = map(int, box)
    plane = (y1 - y0) * (x1 - x0)
    for target in np.flatnonzero((indices >= z0) & (indices < z1)):
        offset = int(indices[target]) - z0
        if mask:
            start = offset * plane
            bits = delta["mask_bits"][start // 8 : (start + plane + 7) // 8]
            values = np.unpackbits(bits)[start % 8 : start % 8 + plane]
            out[target, y0:y1, x0:x1] = values.reshape(y1 - y0, x1 - x0)
        elif clean.ndim == 4:
            out[target, :, y0:y1, x0:x1] = delta["override_values"][offset]
        else:
            out[target, y0:y1, x0:x1] = delta["override_values"][offset]
    return out


def verify(clean: Array, delta: dict[str, Array], image: Array, mask: Array) -> None:
    """Fail explicitly on any numeric or byte mismatch in either full output."""
    validate(clean, delta)
    indices = np.arange(len(delta["index_map"]))
    for expected, is_mask in ((image, False), (mask, True)):
        actual = read_slices(clean, delta, indices, mask=is_mask)
        if not np.array_equal(actual, expected) or image_digest(actual) != image_digest(expected):
            raise DeltaError("Delta reconstruction differs from in-memory result")
