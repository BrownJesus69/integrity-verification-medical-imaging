"""E2/E6 trust tables on synthetic predictions and synthetic trust observations."""

import importlib.util
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from git_repo import init_repo

from medtamper.calibration.fit import apply_map, topk_mean
from medtamper.config import ConfigError, evaluate_config, repo_root
from medtamper.data.cache import sha256
from medtamper.evaluation.detection import BinaryDetector, auprc
from medtamper.evaluation.stats import EvaluationError
from medtamper.evaluation.tables import Predictions, prepare
from medtamper.evaluation.trust_tables import (
    build_trust_tables,
    decision_frame,
    fit_detectors,
    systems,
    trust_measures,
    validation_scores,
)

FAMILIES = (
    "clean",
    "copy_move",
    "noise",
    "metadata",
    "slice_delete",
    "inpaint",
    "lesion_removal",
)
SCENARIOS = (
    "expired_signer",
    "foreign_signer",
    "forged_manifest",
    "lossless_derivation",
    "malformed",
    "replayed",
    "signed_after_tamper",
    "source_signed",
    "stripped",
    "stripped_required",
    "unauthorized_modality",
)
MAPS = {
    "none": {"method": "none"},
    "platt": {"method": "platt", "a": 0.7, "b": -0.4},
    "temperature": {"method": "temperature", "temperature": 2.0},
    "isotonic": {"method": "isotonic", "x": [0.0, 1.0], "y": [0.0, 1.0]},
}
BAND = {"t_low": 0.3, "t_high": 0.7}


def _observed(family: str, scenario: str) -> tuple[str, str | None, str]:
    """The verifier's observed outcome per scenario, as in the full trust simulation."""
    clean, metadata = family == "clean", family == "metadata"
    table = {
        "stripped": ("Missing", None, "ReviewRequired"),
        "stripped_required": ("Missing", "require_provenance", "Quarantine"),
        "signed_after_tamper": ("Valid", None, "Accept"),
        "replayed": ("Replayed", None, "Quarantine"),
        "forged_manifest": ("SignatureInvalid", None, "Quarantine"),
        "malformed": ("Malformed", None, "Quarantine"),
        "foreign_signer": ("UntrustedSigner", None, "Quarantine"),
        "expired_signer": ("UntrustedSigner", None, "Quarantine"),
        "unauthorized_modality": ("Valid", "modality_not_authorized", "Quarantine"),
    }
    if scenario in table:
        return table[scenario]
    if scenario == "source_signed":
        if clean:
            return "Valid", None, "Accept"
        return ("Replayed", None, "Quarantine") if metadata else ("ContentMismatch", None, "Reject")
    if clean:
        return "ValidDerivation", None, "Accept"
    if metadata:
        return "Replayed", None, "Quarantine"
    return "ValidDerivation", "derivation_content_changed", "Quarantine"


def _identity(dataset: str, subject: str, family: str, split: str) -> dict[str, Any]:
    return {
        "sample_id": f"{dataset}-{subject}-{family}",
        "dataset": dataset,
        "subject_id": subject,
        "family": family,
        "modality": {"lidc": "ct", "msd": "mri"}[dataset],
        "split": split,
    }


def _test_tables(shift: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    slices, samples, regions = [], [], []
    for dataset in ("lidc", "msd"):
        for subject in range(6):
            for family in FAMILIES:
                identity = _identity(dataset, str(subject), family, "test")
                changed = 0 if family in ("clean", "metadata") else 100 + subject * 10000
                samples.append(
                    {
                        **identity,
                        "changed_voxels": changed,
                        "dice": 0.2 + subject / 10 if changed else 1.0,
                        "dice_fixed": 0.1 + subject / 10 if changed else 1.0,
                        "iou": 0.1 + subject / 20 if changed else 1.0,
                        "hd95_mm": 2.0 if changed else None,
                        "dice_reason": None,
                        "hd95_reason": None,
                    }
                )
                for z in range(3):
                    slices.append(
                        {
                            **identity,
                            "z": z,
                            "label": int(family != "clean"),
                            "logit": (subject - 2) / 2 + z / 2 + 2 * (family != "clean") + shift,
                        }
                    )
                regions.append(
                    {
                        "sample_id": identity["sample_id"],
                        "threshold": 0.5,
                        "tp": 0,
                        "n_gt": 0,
                        "fp": 0,
                    }
                )
    return pd.DataFrame(slices), pd.DataFrame(samples), pd.DataFrame(regions)


def _predictions(modalities: tuple[str, ...] = ("ct", "mri"), shift: float = 0.0) -> Predictions:
    slices, samples, regions = _test_tables(shift)
    keep = samples.modality.isin(modalities)
    samples = samples.loc[keep]
    slices = slices.loc[slices.sample_id.isin(samples.sample_id)]
    regions = regions.loc[regions.sample_id.isin(samples.sample_id)]
    artifact = {
        "slice_calibration": MAPS["platt"],
        "volume": {"aggregator": "topk_mean", "k": 2},
        "band": BAND,
    }
    report = {"fitted": {m: {"slice_calibration": v, "band": BAND} for m, v in MAPS.items()}}
    return Predictions(slices, samples, regions, artifact, report)


def _observations(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample in samples.itertuples(index=False):
        for scenario in SCENARIOS:
            provenance, rule, action = _observed(sample.family, scenario)
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "subject_id": sample.subject_id,
                    "family": sample.family,
                    "split": "test",
                    "is_clean": sample.family == "clean",
                    "scenario": scenario,
                    "observed_provenance": provenance,
                    "observed_policy_rule": rule,
                    "observed_action": action,
                }
            )
    return pd.DataFrame(rows)


def _validation() -> pd.DataFrame:
    rows = []
    for dataset in ("lidc", "msd"):
        for subject in range(4):
            for family in ("clean", "copy_move", "noise"):
                identity = _identity(dataset, f"v{subject}", family, "val")
                for z in range(3):
                    rows.append(
                        {
                            **{k: identity[k] for k in ("sample_id", "dataset", "subject_id")},
                            "family": family,
                            "modality": identity["modality"],
                            "z": z,
                            "label": int(family != "clean"),
                            "logit": float(
                                np.float32((subject - 1.5) / 2 + z / 3 + 1.5 * (family != "clean"))
                            ),
                        }
                    )
    return pd.DataFrame(rows)


@pytest.fixture
def settings() -> dict[str, Any]:
    cfg = evaluate_config()
    cfg["resamples"] = 3
    return cfg


def _decisions(cfg: dict[str, Any], shift: float = 0.0) -> tuple[pd.DataFrame, dict[str, float]]:
    predictions = _predictions(shift=shift)
    calibration = predictions.calibration
    thresholds = fit_detectors(
        validation_scores(_validation(), calibration),
        cfg["trust"]["detector_methods"],
        cfg["trust"]["fpr_max"],
    )
    volume, _, _ = prepare(predictions)
    return decision_frame(volume, _observations(predictions.samples), thresholds), thresholds


def _value(cfg: dict[str, Any], frame: pd.DataFrame, identity: tuple[str, ...]) -> Any:
    found = [
        m
        for m in trust_measures(frame, cfg, systems(cfg["trust"]["detector_methods"]))
        if m.identity() == identity
    ]
    assert len(found) == 1, identity
    return found[0].statistic(found[0].frame)


# --- configuration -------------------------------------------------------------------------


def _config_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    init_repo(root)
    for name in ("evaluate", "predict", "calibration", "train"):
        shutil.copyfile(repo_root() / "configs" / f"{name}.toml", root / "configs" / f"{name}.toml")
    return root


def test_shipped_trust_config() -> None:
    trust = evaluate_config()["trust"]
    assert trust["missing_scenario"] == "stripped"
    assert trust["detector_methods"] == ["youden", "fpr"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('observations_sha256 = "9a', 'observations_sha256 = "zz', "64 lowercase hex"),
        ('detector_methods = ["youden", "fpr"]', 'detector_methods = ["youden", "f1"]', "methods"),
        ('post_sign_scenario = "source_signed"', 'post_sign_scenario = "stripped"', "distinct"),
        ("fpr_max = 0.05", "fpr_max = 0.05\nextra = 1", "keys"),
        ('observations = "derived', 'observations = "../derived', "Unsafe"),
    ],
)
def test_invalid_trust_config(tmp_path: Path, old: str, new: str, message: str) -> None:
    root = _config_repo(tmp_path)
    path = root / "configs/evaluate.toml"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        evaluate_config(root)


# --- decisions and metrics -----------------------------------------------------------------


def test_mirror_and_missing_provenance(settings: dict[str, Any]) -> None:
    frame, thresholds = _decisions(settings)
    assert (frame.action_crypto_only == frame.observed_action).all()
    stripped = frame.loc[frame.scenario == "stripped"]
    assert (stripped.action_full == "ReviewRequired").all()
    ct_overall = ("e2_false_authenticity", "overall", "all", "ct")
    assert _value(settings, frame, (*ct_overall, "full"))["value"] == 0.0
    assert _value(settings, frame, (*ct_overall, "crypto_only"))["value"] == 0.0
    removal = (stripped.dataset == "msd") & (stripped.family == "lesion_removal")
    tampered = stripped.loc[(stripped.modality == "ct") & (stripped.label == 1) & ~removal]
    expected = float((tampered.p_platt <= thresholds["youden"]).mean())
    assert _value(settings, frame, (*ct_overall, "forensic_only_youden"))["value"] == expected
    assert (
        _value(settings, frame, ("e2_review_rate", "overall", "all", "ct", "full"))["value"] == 1.0
    )


def test_corrupted_observation_breaks_mirror(settings: dict[str, Any]) -> None:
    predictions = _predictions()
    observations = _observations(predictions.samples)
    observations.loc[observations.index[0], "observed_action"] = "Accept"
    volume, _, _ = prepare(predictions)
    with pytest.raises(EvaluationError, match="mirror"):
        decision_frame(volume, observations, {"youden": 0.5, "fpr": 0.5})


def test_thresholds_come_from_validation_only(settings: dict[str, Any]) -> None:
    calibration = _predictions().calibration
    validation = _validation()
    volumes = validation_scores(validation, calibration)
    for sample_id, group in validation.groupby("sample_id"):
        probability = apply_map(group.logit.to_numpy(dtype=np.float32), MAPS["platt"])
        assert volumes.set_index("sample_id").p_platt[sample_id] == topk_mean(probability, 2)
    fitted = fit_detectors(volumes, ["youden", "fpr"], 0.05)
    assert fitted["youden"] == BinaryDetector.fit(volumes.label, volumes.p_platt).threshold
    first, thresholds_a = _decisions(settings)
    second, thresholds_b = _decisions(settings, shift=3.0)
    assert thresholds_a == thresholds_b
    assert not first.p_platt.equals(second.p_platt)
    assert (
        (second.decision_forensic_only_youden == "tampered")
        == (second.p_platt > thresholds_b["youden"])
    ).all()


def test_queue_auprc_and_signed_scenarios(settings: dict[str, Any]) -> None:
    frame, _ = _decisions(settings)
    stripped = frame.loc[(frame.scenario == "stripped") & (frame.modality == "mri")]
    scope = stripped.loc[stripped.family.isin(("clean", "copy_move"))]
    direct = auprc(scope.label, scope.queue_priority)["value"]
    measured = _value(settings, frame, ("e2_queue_auprc", "copy_move", "all", "mri", "full"))
    assert measured["value"] == direct
    for system in ("crypto_only", "full"):
        post = ("e6_tampered_accept_rate", "overall", "source_signed", "ct", system)
        assert _value(settings, frame, post)["value"] == 0.0
    signed = frame.loc[(frame.scenario == "signed_after_tamper") & (frame.modality == "ct")]
    expected = float((signed.loc[signed.label == 1].state_platt == "Suspicious").mean())
    advisory = ("e6_advisory_rate_tampered", "overall", "signed_after_tamper", "ct", "full")
    assert _value(settings, frame, advisory)["value"] == expected
    crypto_dice = ("e6_dice", "overall", "stripped", "ct", "crypto_only")
    assert _value(settings, frame, crypto_dice) == {
        "value": None,
        "reason": "no localization without provenance",
    }
    full_dice = _value(settings, frame, ("e6_dice", "overall", "stripped", "ct", "full"))
    assert full_dice["value"] is not None


def test_msd_removal_only_per_stratum(settings: dict[str, Any]) -> None:
    frame, _ = _decisions(settings)
    identities = {
        m.identity()
        for m in trust_measures(frame, settings, systems(settings["trust"]["detector_methods"]))
    }
    removal = {i for i in identities if i[1] == "lesion_removal" and i[3] == "mri"}
    assert removal and all(i[2] != "all" for i in removal)
    assert any(i[1] == "lesion_removal" and i[2] == "all" and i[3] == "ct" for i in identities)
    overall = frame.loc[(frame.scenario == "stripped") & (frame.modality == "mri")]
    measure = next(
        m
        for m in trust_measures(frame, settings, systems(["youden", "fpr"]))
        if m.identity() == ("e2_review_rate", "overall", "all", "mri", "full")
    )
    assert "lesion_removal" not in set(measure.frame.family)
    assert len(measure.frame) < len(overall)


@pytest.mark.parametrize(
    "failure", ["missing_scenario", "extra_prediction", "extra_observation", "family"]
)
def test_join_errors(settings: dict[str, Any], failure: str) -> None:
    predictions = _predictions()
    observations = _observations(predictions.samples)
    volume, _, _ = prepare(predictions)
    if failure == "missing_scenario":
        observations = observations.iloc[1:]
        message = "every scenario"
    elif failure == "extra_prediction":
        observations = observations.loc[observations.sample_id != "lidc-0-noise"]
        message = r"1 only in predictions \(lidc-0-noise\)"
    elif failure == "extra_observation":
        volume = volume.loc[volume.sample_id != "msd-1-noise"]
        message = r"1 only in observations \(msd-1-noise\)"
    else:
        observations.loc[observations.sample_id == "lidc-2-noise", "family"] = "copy_move"
        message = "family disagrees"
    with pytest.raises(EvaluationError, match=message):
        decision_frame(volume, observations, {"youden": 0.5, "fpr": 0.5})


def test_branch_run_uses_its_modality(settings: dict[str, Any]) -> None:
    predictions = _predictions(("mri",))
    volume, _, _ = prepare(predictions)
    frame = decision_frame(volume, _observations(_predictions().samples), {"youden": 0.5})
    assert set(frame.modality) == {"mri"}
    assert len(frame) == len(predictions.samples) * len(SCENARIOS)


def test_seed_tables_and_workers(settings: dict[str, Any]) -> None:
    frame, thresholds = _decisions(settings)
    decisions = {("naive_2d", seed): frame for seed in (1, 2, 3)}
    limits = {job: thresholds for job in decisions}
    serial = build_trust_tables(decisions, limits, settings, workers=1)
    parallel = build_trust_tables(decisions, limits, settings, workers=2)
    for name, table in serial.items():
        pd.testing.assert_frame_equal(table, parallel[name])
    detector = serial["e2_detector"]
    assert set(detector.aggregation) == {"seed", "mean", "sd"}
    sd = detector.loc[(detector.aggregation == "sd") & detector.value.notna()]
    assert np.allclose(sd.value.astype(float), 0.0, rtol=0, atol=1e-12)
    assert set(serial["e6_systems"].scenario) == set(SCENARIOS)
    with pytest.raises(EvaluationError, match="workers"):
        build_trust_tables(decisions, limits, settings, workers=0)


# --- script -------------------------------------------------------------------------------


@pytest.fixture
def driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "evaluate_trust", repo_root() / "python/scripts/evaluate_trust.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _without_matrix(raw: str) -> str:
    return re.sub(r"(?ms)^\[matrix(?:\.[^\]]*)?\]\n.*?(?=^\[(?!matrix)|\Z)", "", raw)


@pytest.fixture
def trust_files(tmp_path: Path, settings: dict[str, Any]) -> tuple[Path, Path]:
    repo = _config_repo(tmp_path)
    root = tmp_path / "data"
    full = _predictions()
    observations = _observations(full.samples)
    obs_path = root / "derived/trust_sim/v2/observations.parquet"
    obs_path.parent.mkdir(parents=True)
    observations.to_parquet(obs_path, index=False)
    evaluate = repo / "configs/evaluate.toml"
    text = evaluate.read_text(encoding="utf-8")
    text = text[: text.index("[[comparisons]]")].replace("resamples = 2000", "resamples = 2")
    text = re.sub(
        r'observations_sha256 = "[0-9a-f]+"', f'observations_sha256 = "{sha256(obs_path)}"', text
    )
    text += '\n[[comparisons]]\nexperiment = "E4"\na = "naive_2d"\nb = "mri_2d"\nmodality = "mri"\n'
    evaluate.write_text(text, encoding="utf-8")
    seeds = [settings["seed"] + offset for offset in range(3)]
    train = repo / "configs/train.toml"
    train.write_text(
        _without_matrix(train.read_text(encoding="utf-8"))
        + '\n[matrix]\nruns = ["naive_2d", "mri_2d"]\n'
        f"seeds = {seeds}\n[matrix.iterations]\nboth = 10\nmri = 10\n",
        encoding="utf-8",
    )
    validation = _validation()
    manifest_samples = pd.concat(
        [
            full.samples[["sample_id", "dataset", "subject_id", "family", "split"]],
            validation[["sample_id", "dataset", "subject_id", "family"]]
            .drop_duplicates()
            .assign(split="val"),
        ]
    )
    cache = root / "cache"
    _write_json(cache / "manifest.json", {"samples": manifest_samples.to_dict("records")})
    cache_sha = sha256(cache / "manifest.json")
    models = {"naive_2d": ("naive", "both"), "mri_2d": ("branch", "mri")}
    for name, (pipeline, modality) in models.items():
        for seed in seeds:
            run_id = f"{name}-{seed}"
            experiment = root / "experiments" / run_id
            _write_json(
                experiment / "config.json",
                {
                    "run_name": name,
                    "run_id": run_id,
                    "seed": seed,
                    "optim": {"iterations": 10},
                    "cache_backend": "delta",
                    "cache_manifest_sha256": cache_sha,
                    "cache_path": str(cache),
                    "runs": {name: {"pipeline": pipeline, "modality": modality, "slab": 1}},
                },
            )
            _write_json(experiment / "summary.json", {"run_id": run_id})
            val = validation if modality == "both" else validation.loc[validation.dataset == "msd"]
            val.assign(score=1 / (1 + np.exp(-val.logit)))[
                ["sample_id", "family", "z", "label", "score", "logit"]
            ].to_parquet(experiment / "val_predictions.parquet", index=False)
            checkpoint = root / "checkpoints" / run_id / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"synthetic checkpoint identity")
            predictions = _predictions(("ct", "mri") if modality == "both" else ("mri",))
            pred = root / "experiments/predictions/v1/test" / run_id
            pred.mkdir(parents=True)
            for table in ("samples", "slices", "regions"):
                getattr(predictions, table).to_parquet(pred / f"{table}.parquet", index=False)
            threshold = root / "experiments/pixel_threshold/v1" / run_id / "pixel_threshold.json"
            _write_json(threshold, {"run_id": run_id, "threshold": 0.5})
            _write_json(
                pred / "manifest.json",
                {
                    "schema": "medtamper.predictions/1",
                    "version": "v1",
                    "run_id": run_id,
                    "split": "test",
                    "cache_manifest_sha256": cache_sha,
                    "table_sha256": {
                        t: sha256(pred / f"{t}.parquet") for t in ("samples", "slices", "regions")
                    },
                    "run_config_sha256": sha256(experiment / "config.json"),
                    "checkpoint_sha256": sha256(checkpoint),
                    "pixel_threshold_sha256": sha256(threshold),
                },
            )
            cal = root / "experiments/calibration/v2" / run_id
            common = {
                "source_run_id": run_id,
                "version": "v2",
                "cache_manifest_sha256": cache_sha,
                "predictions_sha256": sha256(experiment / "val_predictions.parquet"),
            }
            _write_json(
                cal / "calibration.json",
                {**predictions.calibration, **common, "schema": "medtamper.calibration/1"},
            )
            _write_json(
                cal / "report.json",
                {**predictions.report, **common, "schema": "medtamper.calibration-report/1"},
            )
    return repo, root


def test_script_determinism_and_overwrite(driver: Any, trust_files: tuple[Path, Path]) -> None:
    repo, root = trust_files
    output = driver.evaluate_trust(repo, root)
    assert output.name == "test-trust"
    expected = {path.name: path.read_bytes() for path in output.glob("*.csv")}
    assert set(expected) == {
        "e2_detector.csv",
        "e2_triage.csv",
        "e2_thresholds.csv",
        "e6_systems.csv",
        "e6_actions.csv",
    }
    with pytest.raises(EvaluationError, match="overwrite"):
        driver.evaluate_trust(repo, root)
    output.rename(output.with_name("saved"))
    output = driver.evaluate_trust(repo, root, workers=2)
    assert expected == {path.name: path.read_bytes() for path in output.glob("*.csv")}
    inputs = json.loads((output / "inputs.json").read_text())["sha256"]
    assert any(key.endswith("val_predictions.parquet") for key in inputs)


def test_script_refusals(driver: Any, trust_files: tuple[Path, Path]) -> None:
    repo, root = trust_files
    observations = root / "derived/trust_sim/v2/observations.parquet"
    original = observations.read_bytes()
    observations.write_bytes(original + b"x")
    with pytest.raises(EvaluationError, match="observations hash mismatch"):
        driver.evaluate_trust(repo, root)
    observations.write_bytes(original)
    validation = next((root / "experiments").glob("mri_2d-*/val_predictions.parquet"))
    validation.write_bytes(validation.read_bytes() + b"x")
    with pytest.raises(EvaluationError, match="changed since calibration"):
        driver.evaluate_trust(repo, root)
    next((root / "experiments/predictions/v1/test").glob("naive_2d-*/manifest.json")).unlink()
    with pytest.raises(EvaluationError, match=r"naive_2d seed=.*manifest\.json"):
        driver.evaluate_trust(repo, root)
    assert not (repo / "results").exists()


def test_arrow_string_null_rule_is_compliant(settings: dict[str, Any]) -> None:
    """The real observations store missing rules as pandas NA in an Arrow string column."""
    predictions = _predictions()
    observations = _observations(predictions.samples)
    observations["observed_policy_rule"] = observations.observed_policy_rule.astype(
        "string[pyarrow]"
    )
    assert observations.observed_policy_rule.isna().any()
    volume, _, _ = prepare(predictions)
    frame = decision_frame(volume, observations, {"youden": 0.5, "fpr": 0.5})
    assert (frame.action_crypto_only == frame.observed_action).all()
