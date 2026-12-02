"""Synthetic frozen-prediction evaluation and complete-matrix driver checks."""

import copy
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
from medtamper.config import ConfigError, evaluate_config, repo_root, train_config
from medtamper.data.cache import sha256
from medtamper.evaluation.detection import auprc
from medtamper.evaluation.metrics import auroc
from medtamper.evaluation.stats import EvaluationError, paired_bootstrap_ci
from medtamper.evaluation.tables import (
    SLICE_EDITS,
    Measure,
    Predictions,
    build_tables,
    interval,
    measures,
    paired_comparison,
    prepare,
)


@pytest.fixture
def settings() -> dict[str, Any]:
    """Use configured seeds and a small bootstrap for integration tests."""
    cfg = evaluate_config()
    cfg["resamples"] = 3
    cfg["comparisons"] = [{"experiment": "E4", "a": "naive_2d", "b": "mri_2d", "modality": "mri"}]
    return cfg


@pytest.fixture
def synthetic() -> Predictions:
    """Twelve subjects across modalities, with every controlled prediction family."""
    families = (
        "clean",
        "copy_move",
        "noise",
        "intensity",
        "lesion_insertion",
        "inpaint",
        "lesion_removal",
        "slice_delete",
        "slice_duplicate",
        "slice_reorder",
        "slice_substitute",
        "metadata",
    )
    slices, samples, regions = [], [], []
    for modality, dataset in (("ct", "lidc"), ("mri", "msd")):
        for subject in range(6):
            for family in families:
                sid = f"{dataset}-{subject}-{family}"
                changed = 0 if family in ("clean", "metadata") else 100 + subject * 10000
                identity = {
                    "sample_id": sid,
                    "subject_id": str(subject),
                    "dataset": dataset,
                    "modality": modality,
                    "family": family,
                    "split": "test",
                }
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
                            "logit": (subject - 2) / 2 + z + (family != "clean"),
                        }
                    )
                if family in (
                    "clean",
                    "copy_move",
                    "lesion_insertion",
                    "inpaint",
                    "lesion_removal",
                ):
                    for threshold in (0.2, 0.8):
                        regions.append(
                            {
                                "sample_id": sid,
                                "threshold": threshold,
                                "tp": int(changed > 0),
                                "n_gt": int(changed > 0),
                                "fp": int(threshold < 0.5),
                            }
                        )
    band = {"t_low": 0.3, "t_high": 0.7}
    maps = {
        "none": {"method": "none"},
        "platt": {"method": "platt", "a": 0.7, "b": -0.4},
        "temperature": {"method": "temperature", "temperature": 2.0},
        "isotonic": {"method": "isotonic", "x": [0.0, 1.0], "y": [0.0, 1.0]},
    }
    artifact = {
        "slice_calibration": maps["platt"],
        "volume": {"aggregator": "topk_mean", "k": 2},
        "band": band,
    }
    report = {
        "fitted": {m: {"slice_calibration": mapping, "band": band} for m, mapping in maps.items()}
    }
    return Predictions(
        pd.DataFrame(slices), pd.DataFrame(samples), pd.DataFrame(regions), artifact, report
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _without_matrix(raw: str) -> str:
    """Drop the shipped [matrix] tables so a test can declare its own."""
    return re.sub(r"(?ms)^\[matrix(?:\.[^\]]*)?\]\n.*?(?=^\[(?!matrix)|\Z)", "", raw)


def _config_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    init_repo(root)
    for name in ("evaluate", "predict", "calibration"):
        shutil.copyfile(repo_root() / "configs" / f"{name}.toml", root / "configs" / f"{name}.toml")
    raw = (repo_root() / "configs/train.toml").read_text(encoding="utf-8")
    (root / "configs/train.toml").write_text(_without_matrix(raw), encoding="utf-8")
    return root


def test_shipped_config() -> None:
    cfg = evaluate_config()
    assert len(cfg["comparisons"]) == 8
    assert cfg["resamples"] == 2000


def test_matrix_membership(tmp_path: Path) -> None:
    root = _config_repo(tmp_path)
    with (root / "configs/train.toml").open("a", encoding="utf-8") as stream:
        stream.write(
            '\n[matrix]\nruns = ["ct_3"]\nseeds = [1, 2, 3]\n[matrix.iterations]\nct = 10\n'
        )
    with pytest.raises(ConfigError, match="non-matrix"):
        evaluate_config(root)


@pytest.mark.parametrize(
    "old,new",
    [
        ('a = "ct_2d"', 'a = "unknown"'),
        ('b = "ct_3"', 'b = "mri_3"'),
        ("[0, 20000, 40000, 60001]", "[0, 40000, 20000, 60001]"),
        ('version = "v1"', 'extra = true\nversion = "v1"'),
    ],
)
def test_invalid_config(tmp_path: Path, old: str, new: str) -> None:
    root = _config_repo(tmp_path)
    path = root / "configs" / "evaluate.toml"
    path.write_text(path.read_text().replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ConfigError):
        evaluate_config(root)


def _measure(
    entries: list[Measure],
    metric: str,
    family: str = "overall",
    modality: str = "ct",
    stratum: str = "all",
    method: str = "platt",
) -> Measure:
    return next(m for m in entries if m.identity() == (metric, family, stratum, modality, method))


def test_detection_and_localization(synthetic: Predictions, settings: dict[str, Any]) -> None:
    volume, slices, _ = prepare(synthetic)
    entries = measures(synthetic, settings)
    ct = volume.loc[volume.modality == "ct"]
    for metric, direct in (("volume_auroc", auroc), ("volume_auprc", auprc)):
        measure = _measure(entries, metric)
        assert measure.statistic(measure.frame) == direct(ct.label, ct.p_platt)
    measure = _measure(entries, "slice_auroc")
    ct_slices = slices.loc[slices.modality == "ct"]
    assert measure.statistic(measure.frame) == auroc(ct_slices.label, ct_slices.p_platt)
    pixel = ct.loc[(ct.changed_voxels > 0) & ~ct.family.isin(SLICE_EDITS)]
    for column in ("dice", "dice_fixed", "iou"):
        measure = _measure(entries, column)
        assert measure.statistic(measure.frame)["value"] == pytest.approx(pixel[column].mean())
        assert measure.frame.changed_voxels.min() > 0
        assert not measure.frame.family.isin(SLICE_EDITS).any()


def test_slice_edits_scored_by_slice(synthetic: Predictions, settings: dict[str, Any]) -> None:
    slices = synthetic.slices
    edited = slices.family.isin(SLICE_EDITS)
    # Only z=1 is edited; subject 0 puts its maximum on z=1, subject 1 ties z=0 and z=1
    # (lowest z wins, so a miss), every other subject peaks on unedited z=2.
    slices.loc[edited, "label"] = (slices.loc[edited, "z"] == 1).astype(int)
    slices.loc[edited, "logit"] = slices.loc[edited, "z"].astype(float)
    first = edited & (slices.subject_id == "0")
    slices.loc[first, "logit"] = slices.loc[first, "z"].map({0: 0.0, 1: 5.0, 2: 1.0})
    second = edited & (slices.subject_id == "1")
    slices.loc[second, "logit"] = slices.loc[second, "z"].map({0: 5.0, 1: 5.0, 2: 1.0})
    entries = measures(synthetic, settings)
    for family in SLICE_EDITS:
        assert not any(
            m.family == family and m.metric in ("dice", "iou", "dice_fixed", "hd95_mm")
            for m in entries
        )
        measure = _measure(entries, "slice_hit_rate", family)
        assert measure.statistic(measure.frame)["value"] == pytest.approx(1 / 6)
    measure = _measure(entries, "slice_hit_rate")
    assert measure.statistic(measure.frame)["value"] == pytest.approx(1 / 6)
    measure = _measure(entries, "slice_hit_rate", "volumetric")
    assert measure.statistic(measure.frame)["value"] == pytest.approx(1 / 6)
    assert not any(m.metric == "slice_hit_rate" and m.family == "copy_move" for m in entries)
    synthetic.samples = synthetic.samples.drop(columns="dice_fixed")
    with pytest.raises(EvaluationError, match="pre-registered"):
        prepare(synthetic)


def test_removal_strata(synthetic: Predictions, settings: dict[str, Any]) -> None:
    entries = measures(synthetic, settings)
    for measure in entries:
        removal = measure.frame.loc[
            (measure.frame.dataset == "msd") & (measure.frame.family == "lesion_removal")
        ]
        if len(removal):
            assert measure.family == "lesion_removal"
            assert measure.stratum != "all"
    for stratum in ("[0,20000)", "[20000,40000)", "[40000,60001)"):
        measure = _measure(entries, "dice", "lesion_removal", "mri", stratum)
        assert measure.frame.sample_id.nunique() == 2
    assert not any(
        m.family == "lesion_removal" and m.modality == "mri" and m.stratum == "all" for m in entries
    )


def test_empty_and_configured_bootstrap(synthetic: Predictions, settings: dict[str, Any]) -> None:
    clean = copy.deepcopy(synthetic)
    clean.samples = clean.samples.loc[clean.samples.family == "clean"]
    clean.slices = clean.slices.loc[clean.slices.family == "clean"]
    clean.regions = clean.regions.loc[clean.regions.sample_id.isin(clean.samples.sample_id)]
    measure = _measure(measures(clean, settings), "volume_auroc")
    result = interval(measure.frame, measure.statistic, evaluate_config())
    assert result["value"] is None and result["reason"] == "class empty"
    assert result["n_undefined"] == 2000
    measure = _measure(measures(clean, settings), "dice")
    assert interval(measure.frame, measure.statistic, settings)["reason"] == "no eligible samples"


def test_frozen_volume_scores(synthetic: Predictions) -> None:
    before = copy.deepcopy(synthetic.calibration)
    volume, _, _ = prepare(synthetic)
    sample_id = volume.iloc[0].sample_id
    logits = synthetic.slices.loc[synthetic.slices.sample_id == sample_id, "logit"]
    assert volume.iloc[0].p_platt == topk_mean(apply_map(logits, before["slice_calibration"]), 2)
    synthetic.slices["logit"] *= -9
    prepare(synthetic)
    assert synthetic.calibration == before
    synthetic.calibration["volume"]["k"] = 1
    maximum, _, _ = prepare(synthetic)
    assert maximum.iloc[0].p_platt == topk_mean(
        apply_map(logits * -9, before["slice_calibration"]), 1
    )


def test_heldout_drop_and_missing_overlap(synthetic: Predictions, settings: dict[str, Any]) -> None:
    changed = synthetic.samples.changed_voxels > 0
    held = synthetic.samples.family.isin(["inpaint", "lesion_removal"])
    synthetic.samples.loc[changed & ~held, "dice"] = 0.8
    synthetic.samples.loc[changed & held, "dice"] = 0.3
    entries = measures(synthetic, settings)
    measure = _measure(entries, "dice_drop", "inpaint")
    assert measure.statistic(measure.frame)["value"] == pytest.approx(0.5)
    measure = _measure(entries, "dice_drop", "lesion_removal", "mri", "[0,20000)")
    assert measure.statistic(measure.frame)["value"] == pytest.approx(0.5)
    synthetic.samples.loc[changed & ~held, "dice"] = None
    measure = _measure(measures(synthetic, settings), "dice", "trained")
    assert measure.statistic(measure.frame)["reason"] == "eligible dice missing"


def _mean(frame: pd.DataFrame) -> dict[str, Any]:
    return {"value": float(frame.score.mean()), "reason": None}


@pytest.mark.parametrize("improvement", [0.0, 0.1])
def test_paired_joint(settings: dict[str, Any], improvement: float) -> None:
    settings["resamples"] = 200
    items = {}
    for seed in range(3):
        for side in ("a", "b"):
            frame = pd.DataFrame(
                {
                    "patient": ["lidc/a", "lidc/b", "msd/a"],
                    "score": np.array([0.2, 0.5, 0.8])
                    + seed / 100
                    + (improvement if side == "b" else 0),
                }
            )
            items[side, seed] = Measure("dice", "overall", "all", "ct", "platt", frame, _mean)
    result = paired_comparison(items, "a", "b", settings)
    assert result["value"] == pytest.approx(improvement)
    assert result["low"] == pytest.approx(improvement)
    assert result["high"] == pytest.approx(improvement)
    assert result["fraction_b_gt_a"] == (1.0 if improvement else 0.0)


def test_paired_hand_draw_and_shared_subjects(settings: dict[str, Any]) -> None:
    settings["resamples"] = 1
    items = {}
    for seed in range(3):
        for side in ("a", "b"):
            scores = [0.0, 0.0] if side == "a" else [0.1, 0.7 + seed / 100]
            frame = pd.DataFrame({"patient": ["a", "b"], "score": scores})
            items[side, seed] = Measure("dice", "overall", "all", "ct", "platt", frame, _mean)
    draws = np.random.default_rng(settings["seed"]).integers(2, size=2)
    expected = np.mean([np.mean(np.array([0.1, 0.7 + seed / 100])[draws]) for seed in range(3)])
    result = paired_comparison(items, "a", "b", settings)
    assert result["low"] == pytest.approx(expected)
    # The existing paired helper agrees for linear one-seed patient means.
    one_seed = {job: measure for job, measure in items.items() if job[1] == 0}
    result = paired_comparison(one_seed, "a", "b", settings)
    direct = paired_bootstrap_ci(
        items["b", 0].frame, items["a", 0].frame, "score", "patient", 1, seed=settings["seed"]
    )
    assert result["low"] == direct["low"]
    items["a", 0].frame = items["a", 0].frame.iloc[:1]
    assert paired_comparison(items, "a", "b", settings)["n_patients"] == 1


def test_paired_nonlinear_ranking(settings: dict[str, Any]) -> None:
    settings["resamples"] = 200
    items = {}
    for seed in range(3):
        for side, scores in (("a", [0.6, 0.7, 0.4, 0.5]), ("b", [0.1, 0.2, 0.8, 0.9])):
            frame = pd.DataFrame(
                {"patient": ["a", "b", "c", "d"], "label": [0, 0, 1, 1], "score": scores}
            )
            items[side, seed] = Measure(
                "volume_auroc",
                "overall",
                "all",
                "ct",
                "platt",
                frame,
                lambda f: auroc(f.label, f.score),
            )
    result = paired_comparison(items, "a", "b", settings)
    assert result["value"] == pytest.approx(1.0)
    assert result["fraction_b_gt_a"] == 1.0
    assert result["n_undefined"] > 0


@pytest.fixture
def driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "evaluate_matrix", repo_root() / "python/scripts/evaluate_matrix.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def matrix_files(
    tmp_path: Path, synthetic: Predictions, settings: dict[str, Any]
) -> tuple[Path, Path]:
    repo = _config_repo(tmp_path)
    config_path = repo / "configs/evaluate.toml"
    original = config_path.read_text()
    original = original[: original.index("[[comparisons]]")].replace(
        "resamples = 2000", "resamples = 2"
    )
    original += (
        '\n[[comparisons]]\nexperiment = "E4"\na = "naive_2d"\nb = "mri_2d"\nmodality = "mri"\n'
    )
    config_path.write_text(original, encoding="utf-8")
    training = train_config(repo)
    seeds = [settings["seed"] + offset for offset in range(3)]
    with (repo / "configs/train.toml").open("a", encoding="utf-8") as stream:
        stream.write(
            '\n[matrix]\nruns = ["naive_2d", "mri_2d"]\n'
            f"seeds = {seeds}\n[matrix.iterations]\nboth = 10\nmri = 10\n"
        )
    root = tmp_path / "data"
    for name in ("naive_2d", "mri_2d"):
        for seed in seeds:
            run_id = f"{name}-{seed}"
            experiment = root / training["experiments_dir"] / run_id
            _write_json(
                experiment / "config.json",
                {
                    "run_name": name,
                    "run_id": run_id,
                    "seed": seed,
                    "optim": {"iterations": 10},
                    "cache_backend": "delta",
                    "cache_manifest_sha256": "synthetic-cache",
                },
            )
            _write_json(experiment / "summary.json", {"run_id": run_id})
            checkpoint = root / training["checkpoints_dir"] / run_id / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"synthetic checkpoint identity")
            pred = root / "experiments/predictions/v1/test" / run_id
            pred.mkdir(parents=True)
            mask = (
                synthetic.samples.modality == "mri"
                if name == "mri_2d"
                else synthetic.samples.modality.isin(["ct", "mri"])
            )
            samples = synthetic.samples.loc[mask]
            slices = synthetic.slices.loc[synthetic.slices.sample_id.isin(samples.sample_id)]
            regions = synthetic.regions.loc[synthetic.regions.sample_id.isin(samples.sample_id)]
            for table, frame in (("samples", samples), ("slices", slices), ("regions", regions)):
                frame.to_parquet(pred / f"{table}.parquet", index=False)
            threshold = root / "experiments/pixel_threshold/v1" / run_id / "pixel_threshold.json"
            _write_json(threshold, {"run_id": run_id, "threshold": 0.5})
            _write_json(
                pred / "manifest.json",
                {
                    "schema": "medtamper.predictions/1",
                    "version": "v1",
                    "run_id": run_id,
                    "split": "test",
                    "cache_manifest_sha256": "synthetic-cache",
                    "table_sha256": {
                        t: sha256(pred / f"{t}.parquet") for t in ("samples", "slices", "regions")
                    },
                    "run_config_sha256": sha256(experiment / "config.json"),
                    "checkpoint_sha256": sha256(checkpoint),
                    "pixel_threshold_sha256": sha256(threshold),
                },
            )
            cal = root / "experiments/calibration/v2" / run_id
            _write_json(
                cal / "calibration.json",
                {
                    **synthetic.calibration,
                    "schema": "medtamper.calibration/1",
                    "version": "v2",
                    "source_run_id": run_id,
                    "cache_manifest_sha256": "synthetic-cache",
                },
            )
            _write_json(
                cal / "report.json",
                {
                    **synthetic.report,
                    "source_run_id": run_id,
                    "schema": "medtamper.calibration-report/1",
                    "version": "v2",
                    "cache_manifest_sha256": "synthetic-cache",
                },
            )
    return repo, root


def test_driver_missing(driver: Any, matrix_files: tuple[Path, Path]) -> None:
    repo, root = matrix_files
    missing = next((root / "experiments/predictions/v1/test").glob("mri_2d-*/manifest.json"))
    missing.unlink()
    with pytest.raises(EvaluationError, match=r"mri_2d seed=.*manifest\.json"):
        driver.evaluate_matrix(repo, root)
    assert not (repo / "results").exists()


def test_driver_hash(driver: Any, matrix_files: tuple[Path, Path]) -> None:
    repo, root = matrix_files
    table = next((root / "experiments/predictions/v1/test").glob("*/slices.parquet"))
    table.write_bytes(b"changed")
    with pytest.raises(EvaluationError, match="Table hash mismatch"):
        driver.evaluate_matrix(repo, root)
    assert not (repo / "results").exists()


def test_driver_pixel_threshold(driver: Any, matrix_files: tuple[Path, Path]) -> None:
    repo, root = matrix_files
    artifact = next((root / "experiments/pixel_threshold/v1").glob("mri_2d-*/*.json"))
    artifact.write_text('{"threshold": 0.3}', encoding="utf-8")
    with pytest.raises(EvaluationError, match="Pixel threshold artifact mismatch"):
        driver.evaluate_matrix(repo, root)
    artifact.unlink()
    with pytest.raises(EvaluationError, match=r"missing pixel_threshold.json"):
        driver.evaluate_matrix(repo, root)
    assert not (repo / "results").exists()


@pytest.mark.parametrize("failure", ["calibration", "duplicate", "few_seeds"])
def test_matrix_preflight(driver: Any, matrix_files: tuple[Path, Path], failure: str) -> None:
    repo, root = matrix_files
    training = train_config(repo)
    if failure == "calibration":
        next((root / "experiments/calibration/v2").glob("*/report.json")).unlink()
        message = "missing report.json"
    elif failure == "duplicate":
        source = next((root / "experiments").glob("naive_2d-*"))
        shutil.copytree(source, source.with_name(source.name + "-duplicate"))
        checkpoint = root / "checkpoints" / source.name
        shutil.copytree(checkpoint, checkpoint.with_name(source.name + "-duplicate"))
        message = "found 2"
    else:
        training["matrix"]["seeds"] = training["matrix"]["seeds"][:2]
        message = "three seeds"
    with pytest.raises(EvaluationError, match=message):
        driver.load_matrix(
            root,
            training,
            {"output_dir": "experiments/predictions", "version": "v1"},
            {"version": "v2"},
            "test",
        )


def test_driver_determinism_and_overwrite(driver: Any, matrix_files: tuple[Path, Path]) -> None:
    repo, root = matrix_files
    output = driver.evaluate_matrix(repo, root)
    expected = {path.name: path.read_bytes() for path in output.glob("*.csv")}
    assert len(expected) == 5
    assert all(path.with_suffix(".json").is_file() for path in output.glob("*.csv"))
    with pytest.raises(EvaluationError, match="overwrite"):
        driver.evaluate_matrix(repo, root)
    saved = output.with_name("saved")
    output.rename(saved)
    output = driver.evaluate_matrix(repo, root)
    assert expected == {path.name: path.read_bytes() for path in output.glob("*.csv")}
    assert json.loads((output / "inputs.json").read_text())["sha256"]


def test_seed_summaries_and_drop(synthetic: Predictions, settings: dict[str, Any]) -> None:
    settings["comparisons"] = []
    settings["resamples"] = 1
    jobs = {}
    for seed in range(3):
        prediction = copy.deepcopy(synthetic)
        prediction.samples.loc[prediction.samples.changed_voxels > 0, "dice"] += seed / 10
        jobs["run", seed] = prediction
    tables = build_tables(jobs, settings)
    rows = tables["per_run_metrics"]
    selected = rows.loc[
        (rows.metric == "dice") & (rows.modality == "ct") & (rows.family == "overall")
    ]
    assert selected.loc[selected.aggregation == "mean", "value"].iloc[0] == pytest.approx(0.55)
    assert selected.loc[selected.aggregation == "sd", "value"].iloc[0] == pytest.approx(0.1)
    assert "dice_drop" in set(tables["e7_heldout"].metric)


def test_cli_parallel_csv_equivalence(
    driver: Any, matrix_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both CLI worker counts reproduce every table, including positive paired fractions."""
    repo, root = matrix_files
    with (repo / "configs/evaluate.toml").open("a", encoding="utf-8") as stream:
        stream.write(
            '\n[[comparisons]]\nexperiment = "E3"\na = "naive_2d"\nb = "mri_2d"\nmodality = "mri"\n'
        )
    for prediction in (root / "experiments/predictions/v1/test").glob("mri_2d-*"):
        path = prediction / "samples.parquet"
        samples = pd.read_parquet(path)
        samples.loc[samples.changed_voxels > 0, "dice"] += 0.1
        samples.to_parquet(path, index=False)
        manifest_path = prediction / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["table_sha256"]["samples"] = sha256(path)
        _write_json(manifest_path, manifest)
    monkeypatch.setattr(driver, "repo_root", lambda: repo)
    monkeypatch.setattr(driver, "data_root", lambda: root)
    output = repo / "results/phase4/v1/test"
    monkeypatch.setattr("sys.argv", ["evaluate_matrix.py", "--workers", "1"])
    assert driver.main() == 0
    expected = {p.name: p.read_bytes() for p in output.glob("*.csv")}
    assert len(expected) == 5
    comparisons = pd.read_csv(output / "e4_comparisons.csv")
    dice = comparisons.loc[(comparisons.metric == "dice") & (comparisons.family == "overall")]
    assert len(dice) == 1 and dice.fraction_b_gt_a.iloc[0] == 1.0
    output.rename(output.with_name("serial"))
    monkeypatch.setattr("sys.argv", ["evaluate_matrix.py", "--workers", "2"])
    assert driver.main() == 0
    assert expected == {p.name: p.read_bytes() for p in output.glob("*.csv")}


def test_worker_exception_names_measure(synthetic: Predictions, settings: dict[str, Any]) -> None:
    """Invalid bootstrap settings fail inside an actual worker and retain measure context."""
    settings["resamples"] = 0
    with pytest.raises(EvaluationError, match="volume_auroc") as error:
        build_tables({("run", settings["seed"]): synthetic}, settings, workers=2)
    assert "Require positive n" in str(error.value)
    assert "seed" in str(error.value)


@pytest.mark.parametrize("workers", [0, -1])
def test_cli_workers_validation(
    driver: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    monkeypatch.setattr(driver, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(driver, "data_root", lambda: tmp_path)
    monkeypatch.setattr("sys.argv", ["evaluate_matrix.py", "--workers", str(workers)])
    assert driver.main() == 1
    assert not (tmp_path / "results").exists()


def test_cli_workers_integer(driver: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["evaluate_matrix.py", "--workers", "1.5"])
    with pytest.raises(SystemExit) as error:
        driver.main()
    assert error.value.code == 2


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_build_tables_workers_validation(workers: Any) -> None:
    with pytest.raises(EvaluationError, match="workers must be an integer"):
        build_tables({}, {}, workers=workers)
