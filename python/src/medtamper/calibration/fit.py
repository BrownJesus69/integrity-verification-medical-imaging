"""Deterministic slice maps, volume suspicion scores, and validation abstention."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import isotonic_regression, minimize, minimize_scalar
from scipy.special import expit

from medtamper.calibration import CalibrationError


def vector(values: ArrayLike, *, probability: bool = False) -> NDArray[np.float64]:
    """Require a nonempty finite vector, optionally constrained to probabilities."""
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise CalibrationError("Require a nonempty finite vector")
    if probability and ((result < 0).any() or (result > 1).any()):
        raise CalibrationError("Probabilities must be in [0, 1]")
    return result


def fit_map(logits: ArrayLike, labels: ArrayLike, method: str, bounds: Any) -> dict[str, Any]:
    """Fit a slice calibration map; a learned map requires both label classes."""
    logits, labels = vector(logits), vector(labels)
    if labels.shape != logits.shape or not np.isin(labels, [0, 1]).all():
        raise CalibrationError("Require aligned binary labels")
    if method == "none":
        return {"method": "none"}
    if len(np.unique(labels)) != 2:
        raise CalibrationError("Calibration training fold lacks a label class")
    if method == "temperature":
        if len(bounds) != 2 or not 0 < bounds[0] < bounds[1] < np.inf:
            raise CalibrationError("Invalid temperature bounds")

        def objective(log_temperature: float) -> float:
            scaled = logits / np.exp(log_temperature)
            return float(np.mean(np.logaddexp(0, scaled) - labels * scaled))

        result = minimize_scalar(objective, bounds=np.log(bounds), method="bounded")
        if not result.success or not np.isfinite(result.fun):
            raise CalibrationError(f"Temperature optimization failed: {result.message}")
        return {"method": method, "temperature": float(np.exp(result.x))}
    if method == "platt":
        return _fit_platt(logits, labels, bounds)
    if method == "isotonic":
        raw = expit(logits)
        x, inverse, counts = np.unique(raw, return_inverse=True, return_counts=True)
        means = np.bincount(inverse, weights=labels) / counts
        fitted = isotonic_regression(means, weights=counts).x
        return {"method": method, "x": x.tolist(), "y": fitted.tolist()}
    raise CalibrationError(f"Unknown calibration method: {method}")


def _fit_platt(
    logits: NDArray[np.float64], labels: NDArray[np.float64], bounds: Any
) -> dict[str, Any]:
    """Fit p = sigmoid(a * logit + b) with a > 0 by bounded maximum likelihood.

    Unlike temperature scaling, the intercept corrects the prior shift between balanced
    training sampling and the validation slice prevalence.
    """
    if (
        not isinstance(bounds, dict)
        or set(bounds) != {"slope", "intercept"}
        or len(bounds["slope"]) != 2
        or len(bounds["intercept"]) != 2
        or not 0 < bounds["slope"][0] < bounds["slope"][1] < np.inf
        or not -np.inf < bounds["intercept"][0] < bounds["intercept"][1] < np.inf
    ):
        raise CalibrationError("Invalid Platt bounds")

    def objective(params: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        slope = np.exp(params[0])
        z = slope * logits + params[1]
        residual = expit(z) - labels
        value = float(np.mean(np.logaddexp(0, z) - labels * z))
        gradient = np.array([np.mean(residual * logits) * slope, np.mean(residual)])
        return value, gradient

    start = np.array([np.clip(0.0, *np.log(bounds["slope"])), np.clip(0.0, *bounds["intercept"])])
    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[tuple(np.log(bounds["slope"])), tuple(bounds["intercept"])],
    )
    if not result.success or not np.isfinite(result.fun):
        raise CalibrationError(f"Platt optimization failed: {result.message}")
    return {"method": "platt", "a": float(np.exp(result.x[0])), "b": float(result.x[1])}


def apply_map(logits: ArrayLike, mapping: dict[str, Any]) -> NDArray[np.float64]:
    """Apply a fitted map to statistical suspicion logits."""
    logits = vector(logits)
    method = mapping.get("method")
    if method == "none" and set(mapping) == {"method"}:
        return expit(logits)
    if method == "temperature" and set(mapping) == {"method", "temperature"}:
        temperature = mapping["temperature"]
        if type(temperature) not in (float, int) or not 0 < temperature < np.inf:
            raise CalibrationError("Invalid temperature map")
        return expit(logits / temperature)
    if method == "platt" and set(mapping) == {"method", "a", "b"}:
        a, b = mapping["a"], mapping["b"]
        if any(type(v) not in (float, int) or not np.isfinite(v) for v in (a, b)) or a <= 0:
            raise CalibrationError("Invalid Platt map")
        return expit(a * logits + b)
    if method == "isotonic" and set(mapping) == {"method", "x", "y"}:
        x, y = vector(mapping["x"], probability=True), vector(mapping["y"], probability=True)
        if x.shape != y.shape or (np.diff(x) <= 0).any() or (np.diff(y) < 0).any():
            raise CalibrationError("Invalid isotonic map")
        return np.interp(expit(logits), x, y)
    raise CalibrationError("Invalid calibration map keys or method")


def topk_mean(probabilities: ArrayLike, k: int) -> float:
    """Mean the largest min(k, n) slice probabilities in a volume."""
    probabilities = vector(probabilities, probability=True)
    if type(k) is not int or k < 1:
        raise CalibrationError("k must be a positive integer")
    k = min(k, len(probabilities))
    # Descending order and left-to-right f64 addition: the Rust implementation does the same.
    total = 0.0
    for value in np.sort(probabilities)[::-1][:k]:
        total += float(value)
    return total / k


def states(scores: ArrayLike, band: dict[str, Any]) -> NDArray[np.str_]:
    """Map suspicion scores to states; both threshold boundaries abstain."""
    scores = vector(scores, probability=True)
    if not 0 <= band["t_low"] <= band["t_high"] <= 1:
        raise CalibrationError("Invalid abstention band")
    return np.where(
        scores > band["t_high"],
        "Suspicious",
        np.where(scores < band["t_low"], "NoSuspicion", "Inconclusive"),
    )


def fit_band(
    scores: ArrayLike, labels: ArrayLike, fpr_max: float, fnr_max: float
) -> tuple[dict[str, Any], list[str]]:
    """Choose the normative band on validation volumes, with resolution warnings."""
    scores, labels = vector(scores, probability=True), vector(labels)
    if scores.shape != labels.shape or not np.isin(labels, [0, 1]).all():
        raise CalibrationError("Require aligned binary volume labels")
    if not 0 < fpr_max < 1 or not 0 < fnr_max < 1:
        raise CalibrationError("Invalid band rate limits")
    clean, tampered = scores[labels == 0], scores[labels == 1]
    if not len(clean) or not len(tampered):
        raise CalibrationError("Band training requires clean and tampered volumes")
    candidates = np.unique(np.r_[scores, 0.0, 1.0])
    # Sorted class scores avoid a quadratic candidate-by-volume comparison matrix.
    clean, tampered = np.sort(clean), np.sort(tampered)
    fpr = (len(clean) - np.searchsorted(clean, candidates, side="right")) / len(clean)
    fnr = np.searchsorted(tampered, candidates, side="left") / len(tampered)
    high_index = int(np.flatnonzero(fpr <= fpr_max)[0])
    low_index = int(np.flatnonzero(fnr <= fnr_max)[-1])
    # FPR is constant on [c_i, c_{i+1}) and FNR on (c_{j-1}, c_j], so moving each threshold
    # to the middle of its gap keeps both validation rates while leaving no validation
    # volume on a boundary, where last-bit differences between implementations would flip it.
    high = (
        float(candidates[high_index] + candidates[high_index + 1]) / 2
        if high_index + 1 < len(candidates)
        else float(candidates[high_index])
    )
    low = (
        float(candidates[low_index - 1] + candidates[low_index]) / 2
        if low_index > 0
        else float(candidates[low_index])
    )
    collapsed = low_index > high_index
    if collapsed:
        # The rate targets do not conflict; the upper midpoint lies below c_low and meets both.
        low = high
    warnings = []
    for name, count, limit in (
        ("clean", len(clean), fpr_max),
        ("tampered", len(tampered), fnr_max),
    ):
        if count < 1 / limit:
            warnings.append(f"n_{name}={count}: requested rate {limit} cannot be resolved")
    return {
        "t_low": low,
        "t_high": high,
        "fpr_max": fpr_max,
        "fnr_max": fnr_max,
        "collapsed": collapsed,
    }, warnings
