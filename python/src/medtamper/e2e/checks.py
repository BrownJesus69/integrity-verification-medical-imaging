"""Pure decision invariants and numerical parity checks."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from medtamper import trust
from medtamper.calibration.fit import apply_map, states, topk_mean
from medtamper.e2e.config import E2EError


def kind(value: str | dict[str, Any]) -> str:
    """Read Rust's externally tagged enum representation."""
    if isinstance(value, str):
        return value
    if not isinstance(value, dict) or len(value) != 1:
        raise E2EError("Invalid serialized state")
    return next(iter(value))


def decision_checks(row: dict[str, Any], expected_provenance: str) -> dict[str, bool]:
    """Check provenance and ordered decision semantics, including exit status."""
    p, pol, f = (kind(row[key]) for key in ("provenance", "policy", "forensic"))
    decision = trust.decide(
        trust.ProvenanceState(trust.ProvenanceKind(p)),
        trust.PolicyState(trust.PolicyKind(pol)),
        trust.ForensicState(trust.ForensicKind(f)),
    )
    action = row["action"]
    expected_exit = {
        "Accept": 0,
        "AcceptWithAdvisory": 0,
        "ReviewRequired": 10,
        "Quarantine": 20,
        "Reject": 30,
    }[decision.action.value]
    return {
        "provenance": p == expected_provenance,
        "missing": p != "Missing" or action not in ("Accept", "Reject"),
        "mismatch": p != "ContentMismatch"
        or (action == "Reject" and row["basis"] == "Cryptographic"),
        "advisory": p not in ("Valid", "ValidDerivation")
        or pol != "Compliant"
        or f != "Suspicious"
        or action == "AcceptWithAdvisory",
        "mirror": action == decision.action.value
        and row["label"] == decision.label
        and row["basis"] == decision.basis.value,
        "exit": row["exit"] == expected_exit,
    }


def compare_parity(
    logits: ArrayLike,
    sop_uids: list[str],
    analysis: dict[str, Any],
    calibration: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Compare every position, calibrated volume score and forensic state."""
    python = np.asarray(logits, dtype=np.float32)
    rust = np.asarray(analysis["slice_logits"], dtype=np.float32)
    matching = python.ndim == rust.ndim == 1 and python.shape == rust.shape and python.size > 0
    finite = matching and bool(np.isfinite(python).all() and np.isfinite(rust).all())
    logit_error = float(np.max(np.abs(python - rust))) if finite else float("inf")
    if python.ndim != 1 or not python.size or not np.isfinite(python).all():
        raise E2EError("Parity reference must be a finite nonempty vector")
    probabilities = apply_map(python, calibration["slice_calibration"])
    score = float(np.float32(topk_mean(probabilities, calibration["volume"]["k"])))
    rust_score = analysis["volume_score"]
    score_error = abs(score - rust_score) if np.isfinite(rust_score) else float("inf")
    state = str(states([score], calibration["band"])[0])
    return (
        {
            "parity_logits": logit_error <= 1e-4,
            "parity_score": score_error <= 1e-6,
            "parity_state": state == kind(analysis["model_state"]),
            "parity_order": sop_uids == analysis["content"]["sop_instance_uids"],
        },
        {"logit_max_abs": logit_error, "volume_score_abs": score_error},
    )


def consistency_equal(analysis: dict[str, Any], decision: dict[str, Any]) -> bool:
    """Check that verification recomputed the identical report and configuration hash."""
    return analysis.get("schema") == "medtamper.analysis/2" and (
        "consistency" in analysis and decision.get("consistency") == analysis["consistency"]
    )
