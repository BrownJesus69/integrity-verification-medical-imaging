"""Volumetric region and surface metrics with explicit empty-mask states."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

from medtamper.evaluation.stats import EvaluationError, _numeric


def _mask(values: ArrayLike) -> NDArray[np.bool_]:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("Require a binary 3D mask") from exc
    if array.ndim != 3 or not all(array.shape) or not np.isin(array, [0, 1]).all():
        raise EvaluationError("Require a nonzero-shaped binary 3D mask")
    return array.astype(bool)


def _masks(pred: ArrayLike, gt: ArrayLike) -> tuple[NDArray, NDArray]:
    p, g = _mask(pred), _mask(gt)
    if p.shape != g.shape:
        raise EvaluationError("Mask shapes differ")
    return p, g


def components(mask_3d: ArrayLike, connectivity: int = 26) -> tuple[NDArray, int]:
    """Label components; 26-connectivity joins face, edge and corner neighbours."""
    if connectivity not in {6, 18, 26}:
        raise EvaluationError("Connectivity must be 6, 18 or 26")
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    labels, count = ndimage.label(_mask(mask_3d), structure=structure)
    return labels, int(count)


def region_detection(
    prob_3d: ArrayLike, gt_mask_3d: ArrayLike, thresholds: ArrayLike, min_voxels: int
) -> pd.DataFrame:
    """Per-scan TP GT regions, total GT regions and FP predicted regions.

    Prediction uses p>=threshold and 26-connectivity. Only predicted components
    smaller than min_voxels are removed; all GT regions remain in the denominator.
    A prediction can detect multiple GT regions, each counted once. Any overlap
    prevents an FP, even if most of the predicted component lies outside GT.
    """
    p, gt = _numeric(prob_3d), _mask(gt_mask_3d)
    levels = _numeric(thresholds)
    if (
        p.shape != gt.shape
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or levels.ndim != 1
        or not levels.size
        or not np.isfinite(levels).all()
        or ((levels < 0) | (levels > 1)).any()
        or type(min_voxels) is not int
        or min_voxels < 1
    ):
        raise EvaluationError("Invalid probability volume, thresholds or minimum region size")
    truth, n_gt = components(gt)
    rows = []
    for threshold in np.unique(levels):
        predicted, count = components(p >= threshold)
        sizes = np.bincount(predicted.ravel(), minlength=count + 1)
        retained = np.flatnonzero(sizes >= min_voxels)
        retained = retained[retained != 0]
        overlap = (predicted > 0) & (truth > 0) & np.isin(predicted, retained)
        tp = len(np.unique(truth[overlap]))
        hits = np.unique(predicted[overlap])
        rows.append(
            {"threshold": float(threshold), "tp": tp, "n_gt": n_gt, "fp": len(retained) - len(hits)}
        )
    return pd.DataFrame(rows, columns=["threshold", "tp", "n_gt", "fp"])


def aggregate_regions(scans: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Pool counts over scans on the same threshold grid, including empty GT scans.

    Sensitivity is lesion-weighted; FP/scan divides by every submitted scan.
    """
    if not scans:
        raise EvaluationError("Require at least one scan")
    grid: NDArray | None = None
    for scan in scans:
        if (
            set(scan.columns) != {"threshold", "tp", "n_gt", "fp"}
            or scan.empty
            or not all(pd.api.types.is_numeric_dtype(scan[c]) for c in scan.columns)
        ):
            raise EvaluationError("Invalid region table")
        values = _numeric(scan[["threshold", "tp", "n_gt", "fp"]].to_numpy())
        if not np.isfinite(values).all() or (values < 0).any():
            raise EvaluationError("Region counts must be finite and nonnegative")
        counts = values[:, 1:]
        levels = scan.threshold.to_numpy()
        if (
            (counts != np.floor(counts)).any()
            or (scan.tp > scan.n_gt).any()
            or (levels > 1).any()
            or scan.threshold.duplicated().any()
            or scan.n_gt.nunique() != 1
        ):
            raise EvaluationError("Invalid counts or threshold grid")
        if grid is None:
            grid = np.sort(levels)
        elif not np.array_equal(grid, np.sort(levels)):
            raise EvaluationError("Scans have different threshold grids")
    total = (
        pd.concat(scans).groupby("threshold", as_index=False, sort=True)[["tp", "n_gt", "fp"]].sum()
    )
    total["n_scans"] = len(scans)
    total["fp_per_scan"] = total.fp / len(scans)
    total["sensitivity"] = [a / b if b else None for a, b in zip(total.tp, total.n_gt, strict=True)]
    total["reason"] = [None if b else "no GT regions" for b in total.n_gt]
    return total


def sensitivity_at_fp(points: pd.DataFrame, fp_per_scan: float) -> dict[str, Any]:
    """Linear interpolation of the monotone upper FROC envelope.

    At duplicate FP rates keep maximum sensitivity, then take cumulative maxima.
    Clamp outside the measured range to its endpoint (no extrapolation or invented
    origin). Report whether the target was inside the measured FP range.
    """
    if not np.isfinite(fp_per_scan) or fp_per_scan < 0:
        raise EvaluationError("FP/scan must be finite and nonnegative")
    if not {"fp_per_scan", "sensitivity"}.issubset(points.columns) or points.empty:
        raise EvaluationError("Require nonempty FROC points")
    x = _numeric(points.fp_per_scan.to_numpy())
    y = _numeric(points.sensitivity.to_numpy())
    if not np.isfinite(x).all() or (x < 0).any():
        raise EvaluationError("Invalid FROC FP rates")
    if np.isnan(y).all():
        return {"value": None, "reason": "no GT regions", "in_range": None}
    if not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise EvaluationError("Invalid FROC sensitivities")
    envelope = pd.DataFrame({"x": x, "y": y}).groupby("x", sort=True).y.max()
    x, y = envelope.index.to_numpy(), np.maximum.accumulate(envelope.to_numpy())
    return {
        "value": float(np.interp(fp_per_scan, x, y)),
        "reason": None,
        "in_range": bool(x[0] <= fp_per_scan <= x[-1]),
    }


def hd95(pred_mask: ArrayLike, gt_mask: ArrayLike, spacing: ArrayLike) -> dict[str, Any]:
    """95th percentile of pooled bidirectional surface distances in mm.

    Surfaces use face-connected binary erosion with outside-of-array background.
    Spacing follows array axis order, is positive and has three entries.
    """
    p, g = _masks(pred_mask, gt_mask)
    spacing = _numeric(spacing)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise EvaluationError("Require three finite positive spacings")
    if not p.any() or not g.any():
        return {"value": None, "reason": _empty_reason(p, g)}
    structure = ndimage.generate_binary_structure(3, 1)
    ps = p & ~ndimage.binary_erosion(p, structure=structure, border_value=0)
    gs = g & ~ndimage.binary_erosion(g, structure=structure, border_value=0)
    distances = np.concatenate(
        [
            ndimage.distance_transform_edt(~gs, sampling=spacing)[ps],
            ndimage.distance_transform_edt(~ps, sampling=spacing)[gs],
        ]
    )
    return {"value": float(np.percentile(distances, 95)), "reason": None}


def _empty_reason(p: NDArray, g: NDArray) -> str:
    if not p.any() and not g.any():
        return "both masks empty"
    return "prediction empty" if not p.any() else "ground truth empty"


def dice_iou(pred: ArrayLike, gt: ArrayLike) -> dict[str, Any]:
    """Dice and IoU; both empty is undefined, one empty scores zero with a reason."""
    p, g = _masks(pred, gt)
    intersection = int(np.count_nonzero(p & g))
    denominator = int(p.sum()) + int(g.sum())
    reason = _empty_reason(p, g) if not p.any() or not g.any() else None
    return {
        "dice": 2 * intersection / denominator if denominator else None,
        "iou": intersection / (denominator - intersection) if denominator else None,
        "reason": reason,
    }
