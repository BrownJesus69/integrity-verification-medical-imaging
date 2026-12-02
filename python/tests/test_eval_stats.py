"""Hand cases and independent numerical checks for evaluation statistics."""

import hashlib
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from git_repo import init_repo
from scipy.spatial.distance import cdist

from medtamper.evaluation import (
    BinaryDetector,
    EvaluationError,
    aggregate_regions,
    auprc,
    bootstrap_ci,
    components,
    dice_iou,
    false_authenticity,
    hd95,
    paired_bootstrap_ci,
    region_detection,
    risk_at_coverage,
    sensitivity_at_fp,
    write_results,
)
from medtamper.evaluation.results import require_commit


@pytest.fixture
def seed() -> int:
    """Explicit reproducible seed for synthetic fixtures, not experiment configuration."""
    return 1827


def _mean(frame: pd.DataFrame) -> float:
    return float(frame.value.mean())


def test_bootstrap_cluster_and_reproducibility(seed: int) -> None:
    frame = pd.DataFrame({"subject_id": ["a"] * 10 + ["b"], "value": [0.0] * 10 + [1.0]})
    seen: list[float] = []

    def measure(sample: pd.DataFrame) -> float:
        # Every resampled cluster retains all its original rows, including duplicates.
        for _, part in sample.groupby("subject_id"):
            assert len(part) in {1, 10}
            assert part.value.nunique() == 1
        result = float(sample.groupby("subject_id").value.mean().mean())
        seen.append(result)
        return result

    a = bootstrap_ci(frame, measure, n=80, seed=seed)
    b = bootstrap_ci(frame, measure, n=80, seed=seed)
    assert a == b
    assert a["value"] == 0.5
    assert set(seen) == {0.0, 0.5, 1.0}
    assert (a["low"], a["high"]) == (0.0, 1.0)


def test_undefined_bootstrap(seed: int) -> None:
    frame = pd.DataFrame({"subject_id": ["a", "b"], "value": [0, 1]})

    def metric(sample: pd.DataFrame) -> dict:
        return {"value": _mean(sample) if sample.value.nunique() == 2 else None}

    result = bootstrap_ci(frame, metric, n=100, seed=seed)
    assert 0 < result["n_undefined"] < 100
    undefined = bootstrap_ci(frame, lambda _: None, n=10, seed=seed)
    assert undefined["n_valid"] == 0
    assert undefined["low"] is undefined["high"] is None
    assert undefined["reason"] == "all resamples undefined"
    assert result["n_valid"] + result["n_undefined"] == 100
    result = bootstrap_ci(frame, lambda _: None, n=3, seed=seed)
    assert result["low"] is None and result["high"] is None
    assert result["reason"] == "all resamples undefined"


def test_bootstrap_coverage(seed: int) -> None:
    rng = np.random.default_rng(seed)
    covered = 0
    for repeat in range(50):
        frame = pd.DataFrame({"subject_id": np.arange(250), "value": rng.normal(size=250)})
        result = bootstrap_ci(frame, _mean, n=200, seed=seed + repeat)
        covered += result["low"] <= 0 <= result["high"]
    assert covered >= 45


def test_paired(seed: int) -> None:
    a = pd.DataFrame({"subject_id": ["a", "b", "c"], "value": [1.0, 2.0, 4.0]})
    same = paired_bootstrap_ci(a, a.iloc[::-1], "value", n=50, seed=seed)
    assert same["value"] == same["low"] == same["high"] == 0
    assert same["p_value"] == 1
    b = a.assign(value=a.value - 2)
    shift = paired_bootstrap_ci(a, b, "value", n=50, seed=seed)
    assert shift["value"] == shift["low"] == shift["high"] == 2
    assert shift["p_value"] == 0
    with pytest.raises(EvaluationError, match="identifiers differ"):
        paired_bootstrap_ci(a, b.iloc[:2], "value", seed=seed)


def test_ap_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(100):
        y = rng.integers(2, size=12)
        scores = rng.integers(4, size=12)
        if not y.any():
            continue
        previous = 0.0
        expected = 0.0
        for threshold in sorted(set(scores), reverse=True):
            selected = scores >= threshold
            recall = y[selected].sum() / y.sum()
            expected += (recall - previous) * y[selected].mean()
            previous = recall
        assert auprc(y, scores)["value"] == pytest.approx(expected)
    assert auprc([0, 0], [1, 2])["value"] is None
    assert auprc([1, 1], [1, 1])["value"] == 1


def test_risk() -> None:
    # Confidence order: 0.95 (right), 0.1 (wrong), 0.7 (right), 0.4 (right).
    y, p = [1, 1, 1, 0], [0.95, 0.1, 0.7, 0.4]
    assert risk_at_coverage(y, p, 0.5)["value"] == 0.5
    assert risk_at_coverage(y, p, 1.0)["value"] == 0.25
    rounded = risk_at_coverage(y, p, 0.6)
    assert rounded["n_selected"] == 3 and rounded["coverage"] == 0.75
    assert risk_at_coverage([0, 1], [0.5, 0.5], 0.5)["value"] == 1


def test_binary_detector() -> None:
    detector = BinaryDetector.fit([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.9])
    assert detector.threshold == 0.3
    assert detector.predict([0.3, 0.3001]).tolist() == [False, True]
    assert detector.decisions([0.3, 0.9]).tolist() == ["authentic", "tampered"]
    # J=0.5 at both 0.1 and 0.3: higher wins.
    tied = BinaryDetector.fit([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4])
    assert tied.threshold == 0.3
    fpr = BinaryDetector.fit([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4], "fpr", 0.5)
    assert fpr.threshold == 0.1
    assert BinaryDetector.fit([0, 1], [0.2, 0.2], "fpr", 0).threshold == 0.2
    tied = BinaryDetector.fit([0, 1, 0, 1], [0.0, 1.0, 2.0, 3.0])
    assert tied.threshold == 2.0
    capped = BinaryDetector.fit([0] * 20 + [1], np.arange(21), "fpr", 0.05)
    assert capped.threshold == 18.0
    with pytest.raises(EvaluationError):
        BinaryDetector.fit([1, 1], [0.2, 0.5])


def test_false_authenticity() -> None:
    result = false_authenticity(
        ["Missing", "Missing", "Valid", "Missing", "Missing"],
        [1, 1, 1, 0, 1],
        ["Accept", "ReviewRequired", "Accept", "authentic", "authentic"],
    )
    assert result["n_eligible"] == 3 and result["n_false_authentic"] == 2
    assert result["value"] == pytest.approx(2 / 3)
    assert false_authenticity(["Valid"], [1], ["Accept"])["value"] is None


def test_components_regions() -> None:
    diagonal = np.zeros((3, 3, 3), dtype=bool)
    diagonal[0, 0, 0] = diagonal[1, 1, 1] = True
    assert components(diagonal)[1] == 1
    assert components(diagonal, 6)[1] == 2
    gt = np.zeros((7, 7, 7), dtype=bool)
    gt[1, 1, 1] = gt[5, 5, 5] = True
    p = np.zeros(gt.shape)
    p[1, 1, 1] = 0.9
    p[1, 5, 1] = 0.7
    scan = region_detection(p, gt, [0.5, 0.8], 1)
    assert scan.tp.tolist() == [1, 1]
    assert scan.n_gt.tolist() == [2, 2]
    assert scan.fp.tolist() == [1, 0]
    removed = region_detection(p, gt, [0.5], 2)
    assert removed.tp.item() == removed.fp.item() == 0
    total = aggregate_regions([scan, scan])
    assert total.sensitivity.tolist() == [0.5, 0.5]
    assert total.fp_per_scan.tolist() == [1, 0]
    empty = aggregate_regions([region_detection(p, np.zeros_like(gt), [0.5], 1)])
    assert sensitivity_at_fp(empty, 1)["value"] is None
    with pytest.raises(EvaluationError):
        aggregate_regions([scan, removed])


def test_froc_interpolation() -> None:
    points = pd.DataFrame({"fp_per_scan": [0, 1, 1, 2], "sensitivity": [0.2, 0.5, 0.6, 0.8]})
    assert sensitivity_at_fp(points, 0.5)["value"] == pytest.approx(0.4)
    assert sensitivity_at_fp(points, 1)["value"] == 0.6
    assert sensitivity_at_fp(points, 3) == {"value": 0.8, "reason": None, "in_range": False}


def test_regions() -> None:
    diagonal = np.zeros((3, 3, 3), dtype=bool)
    diagonal[0, 0, 0] = diagonal[1, 1, 1] = True
    assert components(diagonal)[1] == 1
    assert components(diagonal, 6)[1] == 2
    gt = np.zeros((8, 8, 8), dtype=bool)
    gt[1, 1, 1] = gt[6, 6, 6] = True
    p = np.zeros_like(gt, dtype=float)
    p[1, 1, 1] = 0.9
    p[1, 6, 1] = 0.7
    scan = region_detection(p, gt, [0.5, 0.8], 1)
    assert scan.tp.tolist() == [1, 1]
    assert scan.n_gt.tolist() == [2, 2]
    assert scan.fp.tolist() == [1, 0]
    removed = region_detection(p, gt, [0.5], 2)
    assert removed.tp.tolist() == [0] and removed.fp.tolist() == [0]
    pooled = aggregate_regions([scan, region_detection(p, np.zeros_like(gt), [0.5, 0.8], 1)])
    assert pooled.fp_per_scan.tolist() == [1.5, 0.5]
    assert pooled.sensitivity.tolist() == [0.5, 0.5]
    empty = aggregate_regions([region_detection(p, np.zeros_like(gt), [0.5], 1)])
    assert sensitivity_at_fp(empty, 1)["value"] is None


def test_hd95_and_overlap() -> None:
    p = np.zeros((10, 8, 8), dtype=bool)
    g = np.zeros_like(p)
    p[1:4, 2:5, 2:5] = True
    g[3:6, 2:5, 2:5] = True
    assert hd95(p, g, [1, 1, 1])["value"] == 2
    assert hd95(p, g, [2, 1, 1])["value"] == 4
    assert hd95(p, g, [2, 1, 1])["value"] == 4
    # Independent point-pair distances for hollow cube surfaces.
    ps, gs = p.copy(), g.copy()
    ps[2, 3, 3] = gs[4, 3, 3] = False
    spacing = [2, 3, 4]
    distance = cdist(np.argwhere(ps) * spacing, np.argwhere(gs) * spacing)
    expected = np.percentile(np.r_[distance.min(axis=0), distance.min(axis=1)], 95)
    assert hd95(p, g, spacing)["value"] == expected
    assert hd95(p, p, spacing)["value"] == 0
    overlap = dice_iou(p, g)
    assert overlap["dice"] == pytest.approx(1 / 3)
    assert overlap["iou"] == pytest.approx(1 / 5)


def test_empty_masks() -> None:
    empty = np.zeros((3, 3, 3), dtype=bool)
    nonempty = ~empty
    assert dice_iou(empty, empty) == {"dice": None, "iou": None, "reason": "both masks empty"}
    for p, g, reason in [
        (empty, empty, "both masks empty"),
        (empty, nonempty, "prediction empty"),
        (nonempty, empty, "ground truth empty"),
    ]:
        assert hd95(p, g, [1, 1, 1]) == {"value": None, "reason": reason}
    assert dice_iou(empty, nonempty) == {"dice": 0.0, "iou": 0.0, "reason": "prediction empty"}


def test_results_roundtrip(tmp_path: Path, seed: int) -> None:
    predictions, config = tmp_path / "predictions.csv", tmp_path / "config.toml"
    predictions.write_bytes(b"label,score\n1,0.5\n")
    config.write_text(f"seed = {seed}\n", encoding="utf-8")
    frame = pd.DataFrame({"z": [2, 1], "a": [0.25, 0.75]})
    output = tmp_path / "table"
    document = write_results(frame, output, predictions=predictions, config=config, seed=seed)
    json_bytes = output.with_suffix(".json").read_bytes()
    csv_bytes = output.with_suffix(".csv").read_bytes()
    assert json.loads(json_bytes) == document
    csv = pd.read_csv(output.with_suffix(".csv"))
    pd.testing.assert_frame_equal(csv[["a", "z"]], frame[["a", "z"]])
    assert csv.schema.nunique() == 1
    assert document["schema"] == "medtamper.evaluation/1"
    assert document["columns"] == ["a", "z"]
    assert document["input_provenance"] == {
        "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "seed": seed,
    }
    assert {"commit", "dirty", "reason"} == set(document["git"])
    write_results(frame[["a", "z"]], output, predictions=predictions, config=config, seed=seed)
    assert output.with_suffix(".json").read_bytes() == json_bytes
    assert output.with_suffix(".csv").read_bytes() == csv_bytes
    for bad in [np.nan, np.inf, -np.inf]:
        with pytest.raises(EvaluationError):
            write_results(
                pd.DataFrame({"bad": [bad]}),
                tmp_path / "invalid",
                predictions=predictions,
                config=config,
                seed=seed,
            )
    assert not (tmp_path / "invalid.csv").exists()
    null = pd.DataFrame({"value": pd.Series([None], dtype=object)})
    result = write_results(
        null, tmp_path / "null", predictions=predictions, config=config, seed=seed
    )
    assert result["rows"] == [{"value": None}]
    empty = write_results(
        frame.iloc[:0], tmp_path / "empty", predictions=predictions, config=config, seed=seed
    )
    assert empty["rows"] == [] and empty["input_provenance"]["seed"] == seed
    unknown = write_results(
        frame,
        tmp_path / "unknown",
        predictions=predictions,
        config=config,
        seed=seed,
        repo=tmp_path / "absent",
    )
    assert unknown["git"]["commit"] is unknown["git"]["dirty"] is None
    assert unknown["git"]["reason"]


def test_results_commit_required(
    tmp_path: Path, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictions, config = tmp_path / "predictions.csv", tmp_path / "config.toml"
    predictions.write_bytes(b"label,score\n1,0.5\n")
    config.write_text(f"seed = {seed}\n", encoding="utf-8")
    frame = pd.DataFrame({"a": [0.25]})
    absent = tmp_path / "absent"
    with pytest.raises(EvaluationError, match="without a git commit"):
        require_commit(absent)
    output = tmp_path / "refused"
    with pytest.raises(EvaluationError, match="without a git commit"):
        write_results(
            frame,
            output,
            predictions=predictions,
            config=config,
            seed=seed,
            repo=absent,
            commit_required=True,
        )
    assert not output.with_suffix(".csv").exists() and not output.with_suffix(".json").exists()
    commit = init_repo(tmp_path / "repo")
    assert require_commit(tmp_path / "repo")["commit"] == commit
    document = write_results(
        frame,
        tmp_path / "kept",
        predictions=predictions,
        config=config,
        seed=seed,
        repo=tmp_path / "repo",
        commit_required=True,
    )
    assert document["git"]["commit"] == commit

    # A failure with empty stderr keeps the exit code, and a transient failure is retried.
    calls: list[list[str]] = []
    real_run = subprocess.run

    def flaky(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if len(calls) == 1:
            return subprocess.CompletedProcess(args, 128, "", "")
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", flaky)
    assert require_commit(tmp_path / "repo")["commit"] == commit
    assert len(calls) == 4
    monkeypatch.setattr(
        subprocess, "run", lambda args, **_: subprocess.CompletedProcess(args, 128, "", "")
    )
    with pytest.raises(EvaluationError, match="rev-parse HEAD exited 128: no stderr"):
        require_commit(tmp_path / "repo")


@pytest.mark.parametrize(
    "call",
    [
        lambda: auprc([0, 2], [0, 1]),
        lambda: risk_at_coverage([0], [np.nan], 1),
        lambda: risk_at_coverage([0], [0.5], 0),
        lambda: components(np.full((2, 2, 2), np.nan)),
        lambda: hd95(np.ones((2, 2, 2)), np.ones((2, 2, 2)), [0, 1, 1]),
        lambda: dice_iou(np.ones((2, 2, 2)), np.ones((3, 2, 2))),
        lambda: auprc([0, 1], ["invalid", "values"]),
        lambda: hd95([[["invalid"]]], [[[1]]], [1, 1, 1]),
    ],
)
def test_invalid_inputs(call: Callable[[], object]) -> None:
    with pytest.raises(EvaluationError):
        call()
