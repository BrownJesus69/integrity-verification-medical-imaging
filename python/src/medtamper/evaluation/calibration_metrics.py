"""Calibration and selective metrics for statistical suspicion, never proof."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from medtamper.calibration import CalibrationError
from medtamper.calibration.fit import vector
from medtamper.evaluation.metrics import auroc


def probability_metrics(
    labels: ArrayLike, probabilities: ArrayLike, bins: int = 15
) -> dict[str, Any]:
    """Equal-mass ECE, Brier, clipped NLL, stable confidence AURC, and AUROC."""
    y, p = vector(labels), vector(probabilities, probability=True)
    if y.shape != p.shape or not np.isin(y, [0, 1]).all() or type(bins) is not int or bins < 2:
        raise CalibrationError("Invalid probability metric inputs")
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    ece = sum(len(g) / len(y) * abs(y[g].mean() - p[g].mean()) for g in groups if len(g))
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    order = np.argsort(-np.maximum(p, 1 - p), kind="stable")
    errors = ((p >= 0.5) != y)[order]
    return {
        "n": len(y),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "ece": float(ece),
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
        "aurc": float(np.mean(np.cumsum(errors) / np.arange(1, len(y) + 1))),
        "auroc": auroc(y, p),
    }


def band_metrics(labels: ArrayLike, outcomes: ArrayLike) -> dict[str, Any]:
    """Rates use all class volumes as denominators; abstentions are not errors."""
    y, outcomes = vector(labels), np.asarray(outcomes)
    if (
        outcomes.shape != y.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isin(outcomes, ["Suspicious", "NoSuspicion", "Inconclusive"]).all()
    ):
        raise CalibrationError("Invalid band metric inputs")
    clean, tampered = y == 0, y == 1
    return {
        "n_clean": int(clean.sum()),
        "n_tampered": int(tampered.sum()),
        "coverage": float(np.mean(outcomes != "Inconclusive")),
        "fpr": float(np.mean(outcomes[clean] == "Suspicious")) if clean.any() else None,
        "fnr": float(np.mean(outcomes[tampered] == "NoSuspicion")) if tampered.any() else None,
        "undefined_reason": None if clean.any() and tampered.any() else "class empty",
    }
