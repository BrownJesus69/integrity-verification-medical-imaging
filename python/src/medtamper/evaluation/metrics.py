"""Pilot metrics with explicit undefined states and tie-correct rank AUROC."""

from typing import Any

import numpy as np
import pandas as pd

from medtamper.data.cache import LocalizerError
from medtamper.tamper.types import Array


def auroc(labels: Array, scores: Array) -> dict[str, Any]:
    """Mann-Whitney AUROC with average ranks for ties, in O(n log n)."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if (
        labels.ndim != 1
        or scores.shape != labels.shape
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(scores).all()
    ):
        raise LocalizerError("AUROC requires binary labels and finite scores")
    positive = int(labels.sum())
    negative = len(labels) - positive
    if not positive or not negative:
        return {
            "value": None,
            "reason": "positive class empty" if not positive else "negative class empty",
        }
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ends = np.r_[starts[1:], len(labels)]
    ranks = np.empty(len(labels), dtype=float)
    ranks[order] = np.repeat((starts + 1 + ends) / 2, ends - starts)
    value = (ranks[labels == 1].sum() - positive * (positive + 1) / 2) / (positive * negative)
    return {"value": float(value), "reason": None}


def dice(target: Array, prediction: Array) -> float:
    """Binary Dice; both empty is one, disjoint nonempty masks score zero."""
    target, prediction = np.asarray(target, dtype=bool), np.asarray(prediction, dtype=bool)
    if target.shape != prediction.shape:
        raise LocalizerError("Dice shapes differ")
    denominator = int(target.sum()) + int(prediction.sum())
    return float(2 * np.count_nonzero(target & prediction) / denominator) if denominator else 1.0


def validation_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    """Overall and per-family versus clean validation metrics, using max volume scores."""

    def measure(frame: pd.DataFrame) -> dict[str, Any]:
        volume = frame.groupby(["sample_id", "family"], as_index=False).score.max()
        pixel = frame.loc[frame.changed_pixels > 0, "pixel_dice"]
        return {
            "slice_auroc": auroc(frame.label.to_numpy(), frame.score.to_numpy()),
            "volume_auroc": auroc((volume.family != "clean").to_numpy(), volume.score.to_numpy()),
            "pixel_dice": {
                "value": float(pixel.mean()) if len(pixel) else None,
                "reason": None if len(pixel) else "no slices with changed pixels",
            },
        }

    return {
        "overall": measure(predictions),
        "per_family": {
            family: measure(predictions[predictions.family.isin(["clean", family])])
            for family in sorted(predictions.family.unique())
        },
    }
