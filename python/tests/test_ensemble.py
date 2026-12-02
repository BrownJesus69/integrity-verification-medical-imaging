"""Frozen seed probabilities, modality scopes, joint bootstrap, and synthetic drivers."""

import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_fusion import CALIBRATION, matrix_files, slices

from medtamper.calibration.fit import apply_map, topk_mean
from medtamper.config import evaluate_config, repo_root, train_config
from medtamper.evaluation import ensemble, fusion
from medtamper.evaluation.stats import EvaluationError, bootstrap_ci
from medtamper.evaluation.tables import Predictions


def predictions() -> dict[int, Predictions]:
    """Three distinct frozen maps and logits with the same CT slice identities."""
    return {
        seed: Predictions(
            slices(offset, noise, reorder),
            pd.DataFrame(),
            pd.DataFrame(),
            {**CALIBRATION, "slice_calibration": {"method": "platt", "a": a, "b": b}},
            {},
        )
        for seed, offset, noise, reorder, a, b in (
            (11, -1.0, 3.0, 0.0, 1.0, 0.0),
            (12, -2.0, 0.0, 3.0, 0.5, 0.4),
            (13, 0.5, 1.0, -1.0, 1.2, -0.2),
        )
    }


def test_mean_probabilities_and_volumes() -> None:
    jobs = predictions()
    averaged, singles = ensemble.prepare(jobs, "ct")
    expected = np.mean(
        [
            apply_map(p.slices.logit.to_numpy(np.float32), p.calibration["slice_calibration"])
            for p in jobs.values()
        ],
        axis=0,
    )
    # Match by slice identity: the source fixture has a different family order.
    expected_frame = (
        next(iter(jobs.values())).slices.assign(p=expected).sort_values(["sample_id", "z"])
    )
    np.testing.assert_allclose(averaged["slices"].p, expected_frame.p)
    for row in averaged["volumes"].itertuples():
        part = expected_frame.loc[expected_frame.sample_id == row.sample_id]
        assert row.p == pytest.approx(topk_mean(part.p, 2))
    assert set(singles) == set(jobs)


@pytest.mark.parametrize("problem", ["slice", "label", "duplicate", "k", "seed"])
def test_rejections(problem: str) -> None:
    jobs = predictions()
    if problem == "slice":
        jobs[11].slices = jobs[11].slices.iloc[1:]
    elif problem == "label":
        jobs[11].slices.loc[0, "label"] = 1
    elif problem == "duplicate":
        jobs[11].slices = pd.concat([jobs[11].slices, jobs[11].slices.iloc[:1]])
    elif problem == "k":
        jobs[11].calibration = {**CALIBRATION, "volume": {"aggregator": "topk_mean", "k": 3}}
    else:
        del jobs[11]
    with pytest.raises(EvaluationError):
        ensemble.prepare(jobs, "ct")


def test_paired_difference_shared_patient_draw() -> None:
    averaged, singles = ensemble.prepare(predictions(), "ct")
    cfg = {**evaluate_config(), "resamples": 17}
    definitions = {
        seed: {m.identity(): m for m in fusion.fusion_measures(frames, cfg)}
        for seed, frames in singles.items()
    }
    measure = next(
        m
        for m in fusion.fusion_measures(averaged, cfg)
        if m.identity()[:2] == ("volume_auroc", "overall")
    )
    selected = {seed: entries[measure.identity()] for seed, entries in definitions.items()}
    expected = measure.statistic(measure.frame)["value"] - np.mean(
        [m.statistic(m.frame)["value"] for m in selected.values()]
    )
    result = ensemble.paired_difference(measure, selected, cfg)
    assert result["value"] == pytest.approx(expected)
    # Independently draw patient indices once and apply the same rows to all four cells.
    joined = measure.frame.assign(side="ensemble")
    joined = pd.concat([joined, *(m.frame.assign(side=str(s)) for s, m in selected.items())])
    draws: list[float] = []

    def difference(frame: pd.DataFrame) -> float:
        value = measure.statistic(frame.loc[frame.side == "ensemble"])["value"]
        value -= np.mean(
            [m.statistic(frame.loc[frame.side == str(s)])["value"] for s, m in selected.items()]
        )
        draws.append(float(value))
        return float(value)

    reference = bootstrap_ci(
        joined,
        difference,
        "patient",
        cfg["resamples"],
        seed=cfg["seed"],
        confidence=cfg["confidence"],
    )
    assert result["low"] == reference["low"]
    assert result["high"] == reference["high"]
    assert result["fraction_ensemble_gt_single"] == np.mean(np.asarray(draws[:-1]) > 0)


def driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "ensemble_seeds", repo_root() / "python/scripts/ensemble_seeds.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ensemble_files(tmp_path: Path) -> tuple[Path, Path, list[int]]:
    return matrix_files(tmp_path, train_config()["matrix"]["runs"])


@pytest.mark.parametrize("split", ["val", "test"])
def test_driver(ensemble_files: tuple[Path, Path, list[int]], split: str) -> None:
    repo, root, _ = ensemble_files
    module = driver()
    if split == "val":
        # Validation must succeed even when no test prediction directory exists.
        shutil.rmtree(root / "experiments/predictions")
    output = module.evaluate(repo, root, split)
    assert output.name == f"{split}-ensemble"
    point = pd.read_csv(output / "ensemble_per_config.csv")
    paired = pd.read_csv(output / "ensemble_vs_single.csv")
    assert set(point.run) == set(train_config(repo)["matrix"]["runs"])
    assert set(point.metric) == {"volume_auroc", "volume_auprc", "slice_auroc", "slice_hit_rate"}
    assert (point.n_seeds == 3).all() and (paired.n_seeds == 3).all()
    for name in ("naive_2d", "naive_5"):
        assert set(point.loc[point.run == name, "modality"]) == {"ct", "mri"}
    removal = point.loc[(point.family == "lesion_removal") & (point.modality == "mri")]
    assert set(removal.stratum) == {"[0,20000)", "[20000,40000)", "[40000,60001)"}
    assert "fraction_ensemble_gt_single" in paired
    inputs = json.loads((output / "inputs.json").read_text())
    assert inputs["split"] == split and inputs["sha256"]
    assert any(p.endswith("report.json") for p in inputs["sha256"])
    if split == "val":
        assert any(p.endswith("val_predictions.parquet") for p in inputs["sha256"])
        assert not any("predictions/v1/test" in p for p in inputs["sha256"])
    with pytest.raises(EvaluationError, match="overwrite"):
        module.evaluate(repo, root, split)


def test_workers_identical(ensemble_files: tuple[Path, Path, list[int]]) -> None:
    repo, root, _ = ensemble_files
    module = driver()
    serial = module.evaluate(repo, root, "val")
    kept = serial.with_name("val-ensemble-serial")
    serial.rename(kept)
    parallel = module.evaluate(repo, root, "val", workers=2)
    names = sorted(path.name for path in kept.iterdir())
    assert names == sorted(path.name for path in parallel.iterdir())
    for name in names:
        assert (kept / name).read_bytes() == (parallel / name).read_bytes(), name
    with pytest.raises(EvaluationError, match="workers"):
        module.evaluate(repo, root, "test", workers=0)


def test_val_hash_rejection(ensemble_files: tuple[Path, Path, list[int]]) -> None:
    repo, root, seeds = ensemble_files
    path = root / f"experiments/ct_2d-{seeds[0]}/val_predictions.parquet"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(EvaluationError, match="does not match validation"):
        driver().evaluate(repo, root, "val")
    assert not (repo / "results/phase4/v1/val-ensemble").exists()
