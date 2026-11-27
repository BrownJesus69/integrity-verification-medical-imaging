"""Ranking metrics and the explicitly non-cryptographic binary baseline."""

from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from medtamper.evaluation.stats import EvaluationError, _numeric


def _binary_scores(labels: ArrayLike, scores: ArrayLike) -> tuple[NDArray, NDArray]:
    y, s = _numeric(labels), _numeric(scores)
    if y.ndim != 1 or y.shape != s.shape or not np.isin(y, [0, 1]).all():
        raise EvaluationError("Require aligned vectors of binary labels and scores")
    if not np.isfinite(s).all():
        raise EvaluationError("Scores must be finite")
    return y, s


def auprc(labels: ArrayLike, scores: ArrayLike) -> dict[str, Any]:
    """Non-interpolated average precision: sum(delta recall * precision).

    Equal scores enter together; this is step-wise area, not trapezoidal PR area.
    With positives but no negatives AP is one; no positives is undefined.
    """
    y, s = _binary_scores(labels, scores)
    if not y.sum():
        return {"value": None, "reason": "positive class empty"}
    order = np.argsort(-s, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(s[order])) + 1, len(s)]
    tp = np.cumsum(y[order])[ends - 1]
    value = np.sum(np.diff(np.r_[0, tp]) / y.sum() * tp / ends)
    return {"value": float(value), "reason": None}


def risk_at_coverage(
    labels: ArrayLike, probabilities: ArrayLike, coverage: float
) -> dict[str, Any]:
    """Error among ceil(coverage*n) most confident cases, with stable input-order ties.

    Confidence is max(p, 1-p); class prediction is p>=0.5, matching probability_metrics.
    Report actual discrete coverage alongside requested coverage.
    """
    y, p = _binary_scores(labels, probabilities)
    if not len(y) or not 0 < coverage <= 1 or ((p < 0) | (p > 1)).any():
        raise EvaluationError("Require probabilities, nonempty input and coverage in (0, 1]")
    k = int(np.ceil(coverage * len(y)))
    order = np.argsort(-np.maximum(p, 1 - p), kind="stable")[:k]
    return {
        "value": float(np.mean((p[order] >= 0.5) != y[order])),
        "coverage": k / len(y),
        "requested_coverage": coverage,
        "n_selected": k,
        "reason": None,
    }


class BinaryDetector:
    """Validation-fitted suspicion baseline; authentic decisions are not proof.

    Fits Youden J (ties choose the higher threshold) or maximum sensitivity under
    an FPR cap (ties choose the lower threshold). Threshold candidates are observed
    scores plus the next representable value below the minimum, covering all-positive
    and all-negative decisions. This binary baseline has no abstention band.
    """

    def __init__(self, threshold: float) -> None:
        """Construct from a frozen finite validation threshold."""
        if not np.isfinite(threshold):
            raise EvaluationError("Threshold must be finite")
        self.threshold = float(threshold)

    @classmethod
    def fit(
        cls, labels: ArrayLike, scores: ArrayLike, method: str = "youden", fpr_max: float = 0.05
    ) -> Self:
        """Fit on validation volumes only, requiring both classes."""
        y, s = _binary_scores(labels, scores)
        if not (y == 0).any() or not (y == 1).any():
            raise EvaluationError("Detector fitting requires both classes")
        if method not in {"youden", "fpr"} or not 0 <= fpr_max <= 1:
            raise EvaluationError("Unknown method or invalid FPR cap")
        candidates = np.r_[np.nextafter(s.min(), -np.inf), np.unique(s)]
        if not np.isfinite(candidates).all():
            raise EvaluationError("Score range leaves no finite all-positive threshold")
        clean, positive = np.sort(s[y == 0]), np.sort(s[y == 1])
        fpr = (len(clean) - np.searchsorted(clean, candidates, side="right")) / len(clean)
        tpr = (len(positive) - np.searchsorted(positive, candidates, side="right")) / len(positive)
        if method == "youden":
            objective = tpr - fpr
            # Floating arithmetic must not break mathematically equal J values.
            best = np.flatnonzero(np.isclose(objective, objective.max(), rtol=0, atol=1e-14))[-1]
        else:
            best = np.flatnonzero(fpr <= fpr_max)[0]
        return cls(float(candidates[best]))

    def predict(self, scores: ArrayLike) -> NDArray[np.bool_]:
        """True means tampered suspicion; strict > leaves boundary scores authentic."""
        s = _numeric(scores)
        if s.ndim != 1 or not np.isfinite(s).all():
            raise EvaluationError("Require a finite score vector")
        return s > self.threshold

    def decisions(self, scores: ArrayLike) -> NDArray[np.str_]:
        """Return baseline tampered/authentic labels, without changing provenance."""
        return np.where(self.predict(scores), "tampered", "authentic")


def false_authenticity(
    provenance: ArrayLike, family_tampered: ArrayLike, decisions: ArrayLike
) -> dict[str, Any]:
    """Fraction of tampered Missing rows labelled Accept or baseline authentic.

    All other decision strings count as no authenticity claim. Provenance remains
    an independent input; Missing never becomes a binary provenance verdict.
    """
    p, t, d = np.asarray(provenance), np.asarray(family_tampered), np.asarray(decisions)
    if p.ndim != 1 or p.shape != t.shape or p.shape != d.shape or not np.isin(t, [0, 1]).all():
        raise EvaluationError("Require aligned provenance, binary tamper flags and decisions")
    eligible = (p == "Missing") & (t == 1)
    count = int(eligible.sum())
    accepted = int(np.count_nonzero(eligible & np.isin(d, ["Accept", "authentic"])))
    return {
        "value": accepted / count if count else None,
        "n_eligible": count,
        "n_false_authentic": accepted,
        "reason": None if count else "no tampered Missing objects",
    }
