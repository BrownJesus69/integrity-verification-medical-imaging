"""Summarize MSD training volumes and compare pooled FLAIR fingerprints."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

CASE_COLUMNS = [
    "case_id",
    "image_rel",
    "label_rel",
    "shape",
    "spacing",
    "n_channels",
    "voxels_label_1",
    "voxels_label_2",
    "voxels_label_3",
    "whole_tumour_voxels",
    "tumour_bbox",
    "flair_fingerprint",
]


def _fingerprint(flair: np.ndarray) -> list[np.float32]:
    """Area-average each axis to 24x24x16, then population z-score in float64."""
    pooled = np.asarray(flair, dtype=np.float64)
    if not np.isfinite(pooled).all():
        raise ValueError("FLAIR contains non-finite values")
    if pooled.ndim != 3 or min(pooled.shape) < 1:
        raise ValueError("FLAIR must be a nonempty three-dimensional volume")
    if pooled.min() == pooled.max():
        return list(np.zeros(24 * 24 * 16, dtype=np.float32))
    for axis, target in enumerate((24, 24, 16)):
        size = pooled.shape[axis]
        edges = np.linspace(0, size, target + 1)
        cells = np.arange(size)
        overlap = np.maximum(
            0, np.minimum(edges[1:, None], cells + 1) - np.maximum(edges[:-1, None], cells)
        )
        weights = overlap / (size / target)
        pooled = np.moveaxis(np.tensordot(weights, pooled, axes=(1, axis)), 0, axis)
    flat = pooled.ravel()
    flat -= flat.mean()
    scale = flat.std()
    if scale > 0:
        flat /= scale
    else:
        flat.fill(0)
    return list(flat.astype(np.float32))


def _case_row(args: tuple[Path, Path, Path]) -> dict[str, Any]:
    image_path, label_path, data_root = args
    image = nib.load(image_path, mmap=False)
    label = nib.load(label_path, mmap=False)
    if len(image.shape) != 4 or image.shape[3] != 4:
        raise ValueError(f"Expected four MRI channels: {image_path}")
    if label.shape != image.shape[:3] or not np.allclose(label.affine, image.affine):
        raise ValueError(f"Image/label geometry mismatch: {image_path}")
    labels = np.asanyarray(label.dataobj)
    if not np.isin(labels, [0, 1, 2, 3]).all():
        raise ValueError(f"Unexpected label values: {label_path}")
    occupied = np.argwhere(labels > 0)
    bbox = ""
    if len(occupied):
        low, high = occupied.min(axis=0), occupied.max(axis=0) + 1
        bbox = json.dumps([int(v) for v in (*low[::-1], *high[::-1])])
    counts = {f"voxels_label_{i}": int(np.count_nonzero(labels == i)) for i in (1, 2, 3)}
    return {
        "case_id": image_path.name.removesuffix(".nii.gz").removesuffix(".nii"),
        "image_rel": image_path.relative_to(data_root).as_posix(),
        "label_rel": label_path.relative_to(data_root).as_posix(),
        "shape": json.dumps(list(image.shape)),
        "spacing": json.dumps([float(v) for v in image.header.get_zooms()]),
        "n_channels": image.shape[3],
        **counts,
        "whole_tumour_voxels": sum(counts.values()),
        "tumour_bbox": bbox,
        "flair_fingerprint": _fingerprint(np.asanyarray(image.dataobj[..., 0])),
    }


def _training_path(root: Path, value: str, folder: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError(f"Unsafe training path: {value}")
    path = (root / relative).resolve()
    if not path.is_relative_to((root / folder).resolve()):
        raise ValueError(f"Training path outside {folder}: {value}")
    return path


def case_table(cfg: dict[str, Any], workers: int) -> pd.DataFrame:
    """Read only dataset.json training entries, with one case per worker task."""
    if workers < 1:
        raise ValueError("workers must be positive")
    root = Path(cfg["msd"]["root"])
    dataset = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    args = [
        (
            _training_path(root, row["image"], "imagesTr"),
            _training_path(root, row["label"], "labelsTr"),
            Path(cfg["data_root"]),
        )
        for row in dataset["training"]
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_case_row, args))
    result = pd.DataFrame(rows, columns=CASE_COLUMNS).sort_values("case_id").reset_index(drop=True)
    if result.case_id.duplicated().any():
        raise ValueError("Repeated MSD training case ID")
    return result


def near_duplicates(cases: pd.DataFrame, r_threshold: float) -> pd.DataFrame:
    """Return Pearson-correlated pairs; constant fingerprints have no defined r."""
    if not np.isfinite(r_threshold) or not -1 <= r_threshold <= 1:
        raise ValueError("r_threshold must be between -1 and 1")
    ordered = cases.sort_values("case_id")
    if ordered.case_id.duplicated().any():
        raise ValueError("Repeated case ID")
    if len(ordered) < 2:
        return pd.DataFrame(columns=["case_a", "case_b", "r"])
    vectors = np.asarray(ordered.flair_fingerprint.tolist(), dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError("Fingerprints must be finite, nonempty vectors of equal length")
    vectors -= vectors.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(vectors, axis=1)
    normalized = np.divide(
        vectors, norms[:, None], out=np.zeros_like(vectors), where=norms[:, None] != 0
    )
    correlations = np.clip(normalized @ normalized.T, -1, 1)
    correlations[np.isclose(correlations, 1, atol=1e-14, rtol=0)] = 1
    valid = (norms[:, None] > 0) & (norms[None, :] > 0)
    i, j = np.where(np.triu((correlations >= r_threshold) & valid, k=1))
    ids = ordered.case_id.to_numpy()
    return pd.DataFrame({"case_a": ids[i], "case_b": ids[j], "r": correlations[i, j]})
