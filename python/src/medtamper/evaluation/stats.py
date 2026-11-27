"""Patient cluster bootstrap with explicit undefined replicates."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


class EvaluationError(RuntimeError):
    """Invalid evaluation inputs or an unsuccessful results operation."""


def _numeric(values: ArrayLike) -> NDArray[np.float64]:
    """Convert numeric inputs, reporting malformed arrays as evaluation errors."""
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvaluationError("Require numeric array values") from exc


type Metric = Callable[[pd.DataFrame], float | dict[str, Any] | None]


def _value(result: float | dict[str, Any] | None) -> float | None:
    value = result.get("value") if isinstance(result, dict) else result
    if value is None:
        return None
    scalar = _numeric(value)
    if scalar.ndim != 0 or not np.isfinite(scalar):
        raise EvaluationError("Metric must return a finite scalar or None")
    return float(scalar)


def _groups(frame: pd.DataFrame, group: str) -> list[pd.DataFrame]:
    if group not in frame or frame.empty or frame[group].isna().any():
        raise EvaluationError("Require nonempty data and nonmissing patient identifiers")
    return [part for _, part in frame.groupby(group, sort=False, observed=True)]


def bootstrap_ci(
    frame: pd.DataFrame,
    metric: Metric,
    group: str = "subject_id",
    n: int = 2000,
    *,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Percentile CI from n patient-cluster resamples, retaining all rows per draw.

    Each draw contains as many patients as the original frame, with replacement.
    Repeated patients receive distinct group identifiers (0..G-1), so metrics that
    group by patient retain multiplicity. The metric controls within-patient
    aggregation/weighting; use a mean of patient means for equal patient weighting.
    Undefined replicates are excluded from quantiles and counted, never imputed.
    Input row order fixes tie order; identical inputs and seed reproduce exactly.
    """
    if type(n) is not int or n < 1 or not 0 < confidence < 1:
        raise EvaluationError("Require positive n and confidence in (0, 1)")
    if type(seed) is not int or seed < 0:
        raise EvaluationError("Seed must be a nonnegative integer")
    parts = _groups(frame, group)
    indices = list(frame.groupby(group, sort=False, observed=True).indices.values())
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        chosen = [indices[index] for index in rng.integers(len(parts), size=len(parts))]
        sampled = frame.iloc[np.concatenate(chosen)].copy()
        sampled[group] = np.repeat(np.arange(len(parts)), [len(index) for index in chosen])
        value = _value(metric(sampled))
        if value is not None:
            values.append(value)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha]) if values else (None, None)
    return {
        "value": _value(metric(frame)),
        "low": float(low) if low is not None else None,
        "high": float(high) if high is not None else None,
        "confidence": confidence,
        "n_resamples": n,
        "n_valid": len(values),
        "n_undefined": n - len(values),
        "n_patients": len(parts),
        "reason": None if values else "all resamples undefined",
    }


def paired_bootstrap_ci(
    left: pd.DataFrame,
    right: pd.DataFrame,
    value: str,
    group: str = "subject_id",
    n: int = 2000,
    *,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap mean(left - right) after averaging rows within each patient.

    Patient sets must match exactly; row counts may differ. Values must be finite.
    The two-sided sign-tail bootstrap p is 2*min(P(delta<=0), P(delta>=0)),
    capped at one, without a Monte Carlo pseudocount. It is not a permutation test.
    """
    _groups(left, group)
    _groups(right, group)
    for frame in (left, right):
        if (
            value not in frame
            or not pd.api.types.is_numeric_dtype(frame[value])
            or not np.isfinite(_numeric(frame[value].to_numpy())).all()
        ):
            raise EvaluationError("Require finite paired metric values")
    a = left.groupby(group, sort=False, observed=True)[value].mean()
    b = right.groupby(group, sort=False, observed=True)[value].mean()
    if set(a.index) != set(b.index):
        raise EvaluationError("Paired patient identifiers differ")
    differences = pd.DataFrame({group: a.index, "difference": (a - b.reindex(a.index)).values})
    # Reuse cluster resampling, including the exact patient alignment and CI convention.
    replicates: list[float] = []

    def mean(frame: pd.DataFrame) -> float:
        result = float(frame.difference.mean())
        replicates.append(result)
        return result

    result = bootstrap_ci(differences, mean, group, n, seed=seed, confidence=confidence)
    draws = np.asarray(replicates[:n])
    result["p_value"] = float(min(1, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))
    return result
