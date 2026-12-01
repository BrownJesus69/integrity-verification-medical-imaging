"""Synthetic validation calibration, leakage guards, and artifact contract tests."""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from medtamper.calibration import CalibrationError
from medtamper.calibration.fit import apply_map, fit_band, fit_map, states, topk_mean
from medtamper.calibration.run import calibrate_run, load_predictions, loso
from medtamper.config import ConfigError, calibration_config, repo_root, train_config
from medtamper.data.cache import sha256, write_json
from medtamper.evaluation.calibration_metrics import band_metrics, probability_metrics


@pytest.fixture
def cfg() -> dict[str, Any]:
    """Use the actual strict configuration for deterministic synthetic tests."""
    return calibration_config()


@pytest.fixture
def synthetic(tmp_path: Path) -> tuple[Path, str]:
    """Make three validation subjects, with clean and tampered volumes each."""
    cache = tmp_path / "cache"
    cache.mkdir()
    samples, predictions = [], []
    for subject in ("a", "b", "c"):
        for family in ("clean", "noise"):
            sample_id = f"opaque-{subject}-{family}"
            samples.append(
                {
                    "sample_id": sample_id,
                    "dataset": "lidc",
                    "subject_id": subject,
                    "split": "val",
                    "family": family,
                }
            )
            for z in range(4):
                label = int(family != "clean" and z > 1)
                predictions.append(
                    {
                        "sample_id": sample_id,
                        "family": family,
                        "z": z,
                        "label": label,
                        "score": 0.8 if label else 0.2,
                        "changed_pixels": label,
                        "pixel_dice": 1.0 if label else None,
                    }
                )
    write_json(cache / "manifest.json", {"schema": "medtamper.cache/1", "samples": samples})
    run_id = "synthetic-run"
    run = tmp_path / "experiments" / run_id
    run.mkdir(parents=True)
    write_json(
        run / "config.json",
        {
            "run_id": run_id,
            "run_name": "ct_3",
            "cache_path": str(cache),
            "cache_manifest_sha256": sha256(cache / "manifest.json"),
            "runs": {"ct_3": {"pipeline": "branch", "modality": "ct", "slab": 3}},
        },
    )
    write_json(run / "summary.json", {"run_id": run_id})
    pd.DataFrame(predictions).to_parquet(run / "val_predictions.parquet", index=False)
    return tmp_path, run_id


@pytest.mark.parametrize("scale", [1.0, 2.5, 0.4])
def test_temperature_recovery(scale: float) -> None:
    """For logits z/T0 the normative division map recovers T=1/T0."""
    rng = np.random.default_rng(train_config()["seed"])
    z = rng.normal(size=200_000)
    labels = rng.binomial(1, expit(z))
    mapping = fit_map(z / scale, labels, "temperature", [0.05, 20.0])
    assert mapping["temperature"] == pytest.approx(1 / scale, rel=0.1)
    bounded = fit_map(z * 100, labels, "temperature", [0.2, 0.5])
    assert 0.2 <= bounded["temperature"] <= 0.5


PLATT_BOUNDS = {"slope": [0.05, 20.0], "intercept": [-20.0, 20.0]}


@pytest.mark.parametrize(("slope", "intercept"), [(1.0, 0.0), (0.5, -3.0), (2.0, 1.5)])
def test_platt_recovery(slope: float, intercept: float) -> None:
    """Labels drawn from sigmoid(a * logit + b) recover a and b."""
    rng = np.random.default_rng(train_config()["seed"])
    logits = rng.normal(scale=2.0, size=200_000)
    labels = rng.binomial(1, expit(slope * logits + intercept))
    mapping = fit_map(logits, labels, "platt", PLATT_BOUNDS)
    assert mapping["a"] == pytest.approx(slope, rel=0.05)
    assert mapping["b"] == pytest.approx(intercept, abs=0.05)
    assert apply_map([0.0], mapping)[0] == pytest.approx(expit(mapping["b"]))
    with pytest.raises(CalibrationError, match="Platt"):
        fit_map(logits, labels, "platt", [0.05, 20.0])
    with pytest.raises(CalibrationError, match="Platt"):
        apply_map([0.0], {"method": "platt", "a": -1.0, "b": 0.0})


def test_platt_corrects_prior_shift_temperature_cannot() -> None:
    """Balanced-training logits on a 2% prevalence set: only the intercept fixes the prior."""
    rng = np.random.default_rng(train_config()["seed"])
    labels = rng.binomial(1, 0.02, size=100_000)
    # Logits calibrated for a 50% prior: true log-odds plus the balanced-sampling offset.
    logits = rng.normal(loc=np.where(labels == 1, 1.0, -1.0), scale=1.0)
    prior = labels.mean()
    constant_nll = -(prior * np.log(prior) + (1 - prior) * np.log1p(-prior))

    def nll(p: np.ndarray) -> float:
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log1p(-p)))

    temperature = fit_map(logits, labels, "temperature", [0.05, 20.0])
    platt = fit_map(logits, labels, "platt", PLATT_BOUNDS)
    assert nll(apply_map(logits, platt)) < constant_nll
    assert nll(apply_map(logits, temperature)) > constant_nll
    assert platt["b"] < -2


def test_isotonic_ties_pav_and_clamps() -> None:
    """Compare grouped weighted regression with an independent small PAV solution."""
    logits = [-2, -2, -1, 0, 1, 2]
    labels = [1, 0, 0, 1, 0, 1]
    mapping = fit_map(logits, labels, "isotonic", [0.05, 20])
    assert len(mapping["x"]) == 5
    assert np.all(np.diff(mapping["x"]) > 0)
    # Blocks: [0.5 (weight 2), 0] pool to 1/3; [1, 0] pool to 1/2.
    assert mapping["y"] == pytest.approx([1 / 3, 1 / 3, 0.5, 0.5, 1])
    result = apply_map([-100, -1, 0, 100], mapping)
    assert result[0] == mapping["y"][0]
    assert result[-1] == mapping["y"][-1]
    assert np.all(np.diff(result) >= 0) and np.all((result >= 0) & (result <= 1))
    constant = fit_map([0, 0], [0, 1], "isotonic", [0.05, 20])
    assert constant == {"method": "isotonic", "x": [0.5], "y": [0.5]}


def test_probability_metrics() -> None:
    """Check equal-mass ECE and stable confidence risk accumulation by hand."""
    calibrated = probability_metrics([0, 0, 1, 1], [0, 0, 1, 1])
    assert calibrated["ece"] == 0 and calibrated["brier"] == 0 and calibrated["aurc"] == 0
    assert probability_metrics([0, 1] * 15, [0.5] * 30)["ece"] == 0
    hand = probability_metrics([0, 1, 0, 1], [0.1, 0.4, 0.6, 0.9], bins=2)
    assert hand["ece"] == pytest.approx(0.25)
    # Correct confident predictions first, followed by two errors: 0, 0, 1/3, 2/4.
    assert hand["aurc"] == pytest.approx((1 / 3 + 0.5) / 4)
    assert hand["brier"] == pytest.approx(0.185)
    assert probability_metrics([0, 1], [0.5, 0.5])["aurc"] == pytest.approx(0.75)
    assert probability_metrics([0, 0], [0.1, 0.2])["auroc"]["value"] is None
    with pytest.raises(CalibrationError):
        probability_metrics([0], [float("nan")])


def test_topk() -> None:
    """Use all slices when k exceeds volume depth."""
    assert topk_mean([0.1, 0.4, 0.9], 1) == 0.9
    assert topk_mean([0.1, 0.4, 0.9], 2) == pytest.approx(0.65)
    assert topk_mean([0.1, 0.4, 0.9], 7) == pytest.approx(1.4 / 3)
    with pytest.raises(CalibrationError):
        topk_mean([], 3)


def test_bands() -> None:
    """Check collapse, strict inequalities, finite-sample warnings, and rates."""
    # Non-conflicting targets collapse to the midpoint of the gap above the highest clean score.
    band, warnings = fit_band([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], 0.05, 0.05)
    assert band["t_high"] == pytest.approx(0.5) and band["t_low"] == band["t_high"]
    assert band["collapsed"] and len(warnings) == 2
    assert states([0.1, 0.2, 0.8], band).tolist() == ["NoSuspicion", "NoSuspicion", "Suspicious"]
    # Thresholds sit mid-gap: c_high 0.8 -> (0.8 + 1.0) / 2, c_low 0.2 -> (0.0 + 0.2) / 2.
    band, _ = fit_band([0.7, 0.8, 0.2, 0.3], [0, 0, 1, 1], 0.05, 0.05)
    assert band["t_low"] == pytest.approx(0.1) and band["t_high"] == pytest.approx(0.9)
    assert not band["collapsed"]
    assert states([0.2, 0.8], band).tolist() == ["Inconclusive"] * 2
    assert states([band["t_low"], band["t_high"]], band).tolist() == ["Inconclusive"] * 2
    assert 0 <= band["t_low"] <= band["t_high"] <= 1
    rates = band_metrics([0, 0, 1, 1], ["Suspicious", "Inconclusive", "NoSuspicion", "Suspicious"])
    assert rates["fpr"] == 0.5 and rates["fnr"] == 0.5 and rates["coverage"] == 0.75
    _, warnings = fit_band([0.1] * 20 + [0.9] * 20, [0] * 20 + [1] * 20, 0.05, 0.05)
    assert not warnings


def test_loso_excludes_subject(
    synthetic: tuple[Path, str], cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spy on fitting inputs to prove held identities are excluded from both fits."""
    import medtamper.calibration.run as runner

    root, run_id = synthetic
    frame, _, _ = load_predictions(root / "experiments" / run_id)
    original = runner.fit_apply
    calls = []

    def spy(training: pd.DataFrame, held: pd.DataFrame, settings: dict[str, Any]) -> Any:
        train_subjects = set(zip(training.dataset, training.subject_id, strict=True))
        held_subjects = set(zip(held.dataset, held.subject_id, strict=True))
        assert not train_subjects & held_subjects
        assert len(train_subjects) == 2 and len(held_subjects) == 1
        calls.append(held_subjects)
        return original(training, held, settings)

    monkeypatch.setattr(runner, "fit_apply", spy)
    slices, volume, folds = loso(frame, cfg)
    assert len(calls) == len(folds) == 3 and len(slices) == 24 and len(volume) == 6


@pytest.mark.parametrize("method", ["temperature", "platt", "isotonic"])
def test_missing_class_fold(synthetic: tuple[Path, str], cfg: dict[str, Any], method: str) -> None:
    """A learned map must fail on a fold without positive slices."""
    root, run_id = synthetic
    frame, _, _ = load_predictions(root / "experiments" / run_id)
    frame.loc[frame.subject_id != "a", "label"] = 0
    cfg.update(methods=[method], primary=method)
    with pytest.raises(CalibrationError, match="class"):
        loso(frame, cfg)
    cfg.update(methods=["none"], primary="none")
    loso(frame, cfg)  # Volume families still supply both classes for band fitting.


@pytest.mark.parametrize("method", ["none", "temperature", "platt", "isotonic"])
def test_artifact_schema(synthetic: tuple[Path, str], cfg: dict[str, Any], method: str) -> None:
    """Every primary map writes exactly the Rust interface keys and round-trips."""
    root, run_id = synthetic
    cfg["primary"] = method
    report = calibrate_run(
        root, "experiments", run_id, cfg, repo_root() / "configs/calibration.toml"
    )
    output = root / "experiments/calibration" / cfg["version"] / run_id
    artifact = json.loads((output / "calibration.json").read_text())
    assert set(artifact) == {
        "schema",
        "version",
        "config_sha256",
        "source_run_id",
        "predictions_sha256",
        "cache_manifest_sha256",
        "logit_source",
        "model",
        "slice_calibration",
        "volume",
        "band",
    }
    assert artifact["schema"] == "medtamper.calibration/1"
    assert artifact["volume"] == {"aggregator": "topk_mean", "k": 3}
    assert set(artifact["band"]) == {"t_low", "t_high", "fpr_max", "fnr_max", "collapsed"}
    expected_keys = {
        "none": {"method"},
        "temperature": {"method", "temperature"},
        "platt": {"method", "a", "b"},
        "isotonic": {"method", "x", "y"},
    }
    assert set(artifact["slice_calibration"]) == expected_keys[method]
    mapping = artifact["slice_calibration"]
    assert np.isfinite(apply_map([-2, 0, 2], mapping)).all()
    assert json.loads(json.dumps(artifact, allow_nan=False)) == artifact
    assert report["counts"] == {
        "slices": 24,
        "volumes": 6,
        "subjects": 3,
        "n_clean": 3,
        "n_tampered": 3,
    }
    assert report["warnings"] and report["logit_source"] == "derived_from_probability"
    assert report["in_sample"][method]["volume"]["per_modality"]["ct"]["band"]["n_clean"] == 3
    assert pd.read_parquet(output / "oof_predictions.parquet").shape[0] == 24
    assert "state" in pd.read_parquet(output / "oof_volumes.parquet")
    with pytest.raises(CalibrationError, match="already exists"):
        calibrate_run(root, "experiments", run_id, cfg, repo_root() / "configs/calibration.toml")
    calibrate_run(
        root, "experiments", run_id, cfg, repo_root() / "configs/calibration.toml", overwrite=True
    )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"ct_input": "hu1000", "pos_weight": 1.0}, None),
        ({"ct_input": "windows", "pos_weight": 1.0}, "hu1000 CT input"),
        ({"ct_input": "hu1000", "unexpected": 1}, "Invalid source model"),
    ],
)
def test_resolved_training_keys(
    synthetic: tuple[Path, str], cfg: dict[str, Any], extra: dict[str, Any], message: str | None
) -> None:
    """Runs resolved by train_config carry training-only keys; the artifact keeps Rust's three."""
    root, run_id = synthetic
    path = root / "experiments" / run_id / "config.json"
    config = json.loads(path.read_text())
    config["runs"]["ct_3"].update(extra)
    write_json(path, config)
    calibration_toml = repo_root() / "configs/calibration.toml"
    if message is not None:
        with pytest.raises(CalibrationError, match=message):
            calibrate_run(root, "experiments", run_id, cfg, calibration_toml)
        return
    report = calibrate_run(root, "experiments", run_id, cfg, calibration_toml)
    output = root / "experiments/calibration" / cfg["version"] / run_id
    artifact = json.loads((output / "calibration.json").read_text())
    assert artifact["model"] == {"pipeline": "branch", "modality": "ct", "slab": 3}
    assert report["training_model"] == config["runs"]["ct_3"]


def test_resolved_matrix_run_config(cfg: dict[str, Any]) -> None:
    """Every shipped matrix run, as train_config resolves it, passes the model check."""
    training = train_config()
    for name in training["matrix"]["runs"]:
        model = training["runs"][name]
        assert {"pipeline", "modality", "slab"} <= set(model)
        assert set(model) <= {"pipeline", "modality", "slab", "ct_input", "pos_weight"}
        assert model["ct_input"] == "hu1000"


def test_manifest_and_prediction_guards(synthetic: tuple[Path, str]) -> None:
    """Reject a changed manifest, non-validation samples, and nonfinite logits."""
    root, run_id = synthetic
    run = root / "experiments" / run_id
    manifest_path = root / "cache/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["samples"][0]["split"] = "test"
    write_json(manifest_path, manifest)
    with pytest.raises(CalibrationError, match="hash mismatch"):
        load_predictions(run)
    config = json.loads((run / "config.json").read_text())
    config["cache_manifest_sha256"] = sha256(manifest_path)
    write_json(run / "config.json", config)
    with pytest.raises(CalibrationError, match="validation"):
        load_predictions(run)
    manifest["samples"][0]["split"] = "val"
    write_json(manifest_path, manifest)
    config["cache_manifest_sha256"] = sha256(manifest_path)
    write_json(run / "config.json", config)
    path = run / "val_predictions.parquet"
    predictions = pd.read_parquet(path)
    predictions["logit"] = np.log(predictions.score / (1 - predictions.score))
    predictions.to_parquet(path, index=False)
    assert load_predictions(run)[2] == "column"
    predictions.loc[0, "logit"] = np.inf
    predictions.to_parquet(path, index=False)
    with pytest.raises(CalibrationError, match="finite"):
        load_predictions(run)


def test_manifest_metadata_is_authoritative(synthetic: tuple[Path, str]) -> None:
    """Ignore any prediction-supplied metadata instead of trusting it over the manifest."""
    root, run_id = synthetic
    run = root / "experiments" / run_id
    path = run / "val_predictions.parquet"
    predictions = pd.read_parquet(path)
    predictions["dataset"] = "msd"
    predictions["subject_id"] = "wrong"
    predictions["split"] = "test"
    predictions.to_parquet(path, index=False)
    frame, _, _ = load_predictions(run)
    assert set(frame.dataset) == {"lidc"}
    assert set(frame.subject_id) == {"a", "b", "c"}


def test_naive_pools_modalities(
    synthetic: tuple[Path, str], cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shared model fits one map on both modalities, with separate metric counts."""
    import medtamper.calibration.run as runner

    root, run_id = synthetic
    run = root / "experiments" / run_id
    path = root / "cache/manifest.json"
    manifest = json.loads(path.read_text())
    for row in manifest["samples"]:
        if row["subject_id"] == "c":
            row["dataset"] = "msd"
    write_json(path, manifest)
    config = json.loads((run / "config.json").read_text())
    config["cache_manifest_sha256"] = sha256(path)
    config["runs"]["ct_3"].update(pipeline="naive", modality="both")
    write_json(run / "config.json", config)
    frame, _, _ = load_predictions(run)
    original = runner.fit_map
    counts = []

    def spy(logits: Any, labels: Any, method: str, bounds: list[float]) -> dict[str, Any]:
        counts.append(len(logits))
        return original(logits, labels, method, bounds)

    monkeypatch.setattr(runner, "fit_map", spy)
    slices, volume, _ = runner.fit_apply(frame, frame, cfg)
    assert counts == [24] * len(cfg["methods"])
    metrics = runner.evaluate(slices, volume, cfg["primary"], cfg)
    assert metrics["slice"]["per_modality"]["ct"]["n"] == 16
    assert metrics["slice"]["per_modality"]["mri"]["n"] == 8
    assert metrics["volume"]["per_modality"]["mri"]["warnings"]


@pytest.mark.parametrize("args", [["--run-id", "synthetic-run"], ["--all"]])
def test_cli(synthetic: tuple[Path, str], monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    """Exercise the actual CLI main on a completed synthetic run directory."""
    spec = importlib.util.spec_from_file_location(
        "calibrate_script", repo_root() / "python/scripts/calibrate.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    root, run_id = synthetic
    monkeypatch.setattr(script, "data_root", lambda: root)
    monkeypatch.setattr(script, "train_config", lambda: {"experiments_dir": "experiments"})
    monkeypatch.setattr(sys, "argv", ["calibrate.py", *args])
    assert script.main() == 0
    output = root / "experiments/calibration" / calibration_config()["version"] / run_id
    assert {p.name for p in output.iterdir()} == {
        "calibration.json",
        "report.json",
        "oof_predictions.parquet",
        "oof_volumes.parquet",
    }
    assert script.main() == 1


@pytest.mark.parametrize(
    "replacement",
    [
        'primary = "bogus"',
        "k = 0",
        "k = true",
        "fpr_max = 0.0",
        "fnr_max = 1.0",
        "ece_bins = 1",
        "temperature_bounds = [2.0, 1.0]",
        "platt_slope_bounds = [0.0, 1.0]",
        "platt_intercept_bounds = [1.0, -1.0]",
        'methods = ["none", "logistic"]',
        "report_k = [3]",
        'methods = ["temperature", "temperature"]',
        'version = "../v1"',
        'aggregator = "max"',
    ],
)
def test_strict_config(tmp_path: Path, replacement: str) -> None:
    """Reject malformed settings without fitting anything."""
    source = (repo_root() / "configs/calibration.toml").read_text()
    key = replacement.split(" =")[0]
    assert sum(line.startswith(key + " =") for line in source.splitlines()) == 1
    text = "\n".join(
        replacement if line.startswith(key + " =") else line for line in source.splitlines()
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/calibration.toml").write_text(text)
    with pytest.raises(ConfigError):
        calibration_config(tmp_path)


def test_config_unknown_missing(tmp_path: Path) -> None:
    """Reject both unknown and missing keys."""
    path = tmp_path / "configs/calibration.toml"
    path.parent.mkdir()
    source = (repo_root() / "configs/calibration.toml").read_text()
    for text in (source + "\nextra = 1\n", source.replace("k = 3\n", "")):
        path.write_text(text)
        with pytest.raises(ConfigError):
            calibration_config(tmp_path)


def test_band_keeps_rates_and_leaves_no_volume_on_a_boundary() -> None:
    """Mid-gap thresholds reproduce the observed-score rule's validation outcomes exactly."""
    rng = np.random.default_rng(train_config()["seed"])
    for _ in range(200):
        n_clean, n_tampered = rng.integers(2, 12), rng.integers(2, 40)
        scores = np.round(rng.uniform(size=n_clean + n_tampered), 3)
        labels = np.r_[np.zeros(n_clean), np.ones(n_tampered)]
        fpr_max, fnr_max = rng.uniform(0.01, 0.5, size=2)
        band, _ = fit_band(scores, labels, fpr_max, fnr_max)
        assert 0 <= band["t_low"] <= band["t_high"] <= 1
        on_boundary = np.isin(scores, [band["t_low"], band["t_high"]])
        assert not on_boundary.any() or {band["t_low"], band["t_high"]} & {0.0, 1.0}
        outcome = states(scores, band)
        assert np.mean(outcome[labels == 0] == "Suspicious") <= fpr_max
        assert np.mean(outcome[labels == 1] == "NoSuspicion") <= fnr_max
