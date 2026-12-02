"""E8 tables on synthetic CT-GAN and MedForge prediction outputs."""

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
from medtamper.config import evaluate_config, repo_root
from medtamper.data.cache import sha256
from medtamper.evaluation.external_tables import (
    ctgan_inputs,
    ctgan_measures,
    describe,
    medforge_inputs,
    medforge_measures,
)
from medtamper.evaluation.intervals import seed_intervals
from medtamper.evaluation.metrics import auroc
from medtamper.evaluation.stats import EvaluationError

PLATT = {"method": "platt", "a": 0.7, "b": -0.4}
CALIBRATION = {
    "slice_calibration": PLATT,
    "volume": {"aggregator": "topk_mean", "k": 2},
    "band": {"t_low": 0.3, "t_high": 0.7},
}


def _ctgan_tables(shift: float = 0.0) -> dict[str, pd.DataFrame]:
    samples, slices = [], []
    scans = [(f"EXP1_blind/{1000 + i}", f"LIDC-IDRI-{i % 4:04d}", i < 5) for i in range(8)]
    for sid, subject, tampered in scans:
        state = "tampered" if tampered else "untampered_control"
        for level in (1, 2, 3):
            changed = (4 - level) * 100 if tampered else 0
            samples.append(
                {
                    "sample_id": sid,
                    "subject_id": subject,
                    "state": state,
                    "gt_level": level,
                    "hu_threshold": [0, 10, 50][level - 1],
                    "changed_voxels": changed,
                    "dice": (0.1 * level + int(sid[-1]) / 50) if tampered else 0.0,
                    "iou": (0.05 * level) if tampered else 0.0,
                }
            )
        for z in range(4):
            label = int(tampered and z in (1, 2))
            slices.append(
                {
                    "sample_id": sid,
                    "subject_id": subject,
                    "z": z,
                    "label": label,
                    "logit": int(sid[-1]) / 4 - 1 + 1.5 * label + z / 10 + shift,
                    "gt_level": 1,
                }
            )
    points = pd.DataFrame(
        [
            {
                "sample_id": "EXP1_blind/1000",
                "type": "FM",
                "probability_max": 0.9,
                "mask_hit": True,
                "point_reason": None,
            },
            {
                "sample_id": "EXP1_blind/1001",
                "type": "FM",
                "probability_max": 0.2,
                "mask_hit": False,
                "point_reason": None,
            },
            {
                "sample_id": "EXP1_blind/1402",
                "type": "FM",
                "probability_max": 0.7,
                "mask_hit": True,
                "point_reason": None,
            },
            {
                "sample_id": "EXP1_blind/1999",
                "type": "FM",
                "probability_max": None,
                "mask_hit": None,
                "point_reason": "Label coordinate outside volume",
            },
            {
                "sample_id": "EXP1_blind/1002",
                "type": "FB",
                "probability_max": 0.6,
                "mask_hit": True,
                "point_reason": None,
            },
            {
                "sample_id": "EXP1_blind/1005",
                "type": "TM",
                "probability_max": 0.1,
                "mask_hit": False,
                "point_reason": None,
            },
        ]
    )
    return {"samples": pd.DataFrame(samples), "slices": pd.DataFrame(slices), "points": points}


def _medforge_images(shift: float = 0.0) -> pd.DataFrame:
    rows = []
    for i in range(4):
        rows.append(
            {
                "sample_id": f"real/brain-mri/normal/r{i}.jpg",
                "kind": "real",
                "label": 0,
                "source": f"real/brain-mri/normal/r{i}.jpg",
                "editor": None,
                "operation": None,
                "disease": "normal",
                "logit": i / 4 - 1 + shift,
                "predicted_pixels": 0,
                "peak_probability": 0.1,
                "box_pixels": None,
                "intersection": None,
                "box_iou": None,
                "peak_in_box": None,
            }
        )
    for j, (editor, operation) in enumerate(
        [(e, o) for e in ("gemini", "qwen") for o in ("edit", "remove")] * 2
    ):
        rows.append(
            {
                "sample_id": f"deepfake/{editor}/brain-mri-{operation}/f{j}.jpeg",
                "kind": "fake",
                "label": 1,
                "source": f"real/brain-mri/normal/r{j % 4}.jpg",
                "editor": editor,
                "operation": operation,
                "disease": "glioma",
                "logit": j / 5 - 0.6 + shift,
                "predicted_pixels": 10,
                "peak_probability": 0.8,
                "box_pixels": 100,
                "intersection": j,
                "box_iou": j / 20,
                "peak_in_box": j % 2 == 0,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def settings() -> dict[str, Any]:
    cfg = evaluate_config()
    cfg["resamples"] = 3
    return cfg


def _measure(measures: list[Any], identity: tuple[str, ...]) -> Any:
    found = [m for m in measures if m.identity() == identity]
    assert len(found) == 1, identity
    return found[0]


def test_ctgan_preregistered_measures(settings: dict[str, Any]) -> None:
    tables = _ctgan_tables()
    inputs = ctgan_inputs(tables, CALIBRATION)
    measures = ctgan_measures(inputs, settings)
    slices = tables["slices"]
    probability = apply_map(slices.logit.to_numpy(dtype=np.float32), PLATT)
    scores = slices.assign(p=probability).groupby("sample_id").p.apply(lambda p: topk_mean(p, 2))
    labels = tables["samples"].drop_duplicates("sample_id").set_index("sample_id").state
    expected = auroc((labels == "tampered").astype(int), scores.reindex(labels.index))["value"]
    scan = _measure(measures, ("scan_auroc", "ctgan", "all", "ct", "platt"))
    assert scan.statistic(scan.frame)["value"] == expected
    slice_measure = _measure(measures, ("slice_auroc", "ctgan", "all", "ct", "platt"))
    assert (
        slice_measure.statistic(slice_measure.frame)["value"]
        == auroc(slices.label, probability)["value"]
    )
    for level in (1, 2, 3):
        dice = _measure(measures, ("dice", "ctgan", f"level_{level}", "ct", "platt"))
        rows = tables["samples"]
        rows = rows.loc[(rows.gt_level == level) & (rows.state == "tampered")]
        assert dice.statistic(dice.frame)["value"] == pytest.approx(rows.dice.mean())
    fm = _measure(measures, ("point_hit_rate", "ctgan", "FM", "ct", "platt"))
    assert fm.statistic(fm.frame) == {"value": 2 / 3, "reason": None, "n_unavailable": 1}
    assert set(fm.frame.patient) >= {"ctgan/EXP1_blind/1402", "ctgan/EXP1_blind/1999"}
    fb = _measure(measures, ("point_hit_rate", "ctgan", "FB", "ct", "platt"))
    assert fb.statistic(fb.frame)["value"] == 1.0
    names = {m.metric for m in measures}
    assert not names & {"hd95_mm", "sensitivity_at_fp_1"}
    assert not any(m.stratum == "TM" for m in measures)


@pytest.mark.parametrize("failure", ["state", "levels", "labels", "slices"])
def test_ctgan_validation(failure: str) -> None:
    tables = _ctgan_tables()
    if failure == "state":
        tables["samples"].loc[0, "state"] = "inconsistent"
        message = "tampered scans or untampered controls"
    elif failure == "levels":
        tables["samples"] = tables["samples"].iloc[1:]
        message = "same ground-truth levels"
    elif failure == "labels":
        tables["slices"].loc[tables["slices"].sample_id == "EXP1_blind/1007", "label"] = 1
        message = "disagree with CT-GAN scan states"
    else:
        tables["slices"] = tables["slices"].loc[tables["slices"].sample_id != "EXP1_blind/1006"]
        message = "cover exactly the metric scans"
    with pytest.raises(EvaluationError, match=message):
        ctgan_inputs(tables, CALIBRATION)


def test_medforge_measures(settings: dict[str, Any]) -> None:
    images = _medforge_images()
    frame = medforge_inputs(images, CALIBRATION)
    measures = medforge_measures(frame, settings)
    probability = apply_map(images.logit.to_numpy(dtype=np.float32), PLATT)
    scored = images.assign(p=probability)
    subset = scored.loc[(scored.kind == "real") | (scored.editor == "qwen")]
    editor = _measure(measures, ("image_auroc", "medforge", "editor=qwen", "mri", "platt"))
    assert editor.statistic(editor.frame)["value"] == auroc(subset.label, subset.p)["value"]
    removal = _measure(measures, ("box_iou", "medforge", "operation=remove", "mri", "platt"))
    forged = images.loc[images.operation == "remove"]
    assert removal.statistic(removal.frame)["value"] == pytest.approx(forged.box_iou.mean())
    peak = _measure(measures, ("peak_in_box_rate", "medforge", "all", "mri", "platt"))
    fakes = images.loc[images.kind == "fake"]
    assert peak.statistic(peak.frame)["value"] == fakes.peak_in_box.astype(float).mean()
    assert set(frame.patient) == {f"medforge/real/brain-mri/normal/r{i}.jpg" for i in range(4)}


@pytest.mark.parametrize("failure", ["orphan", "label", "box"])
def test_medforge_validation(failure: str) -> None:
    images = _medforge_images()
    fake = images.index[images.kind == "fake"][0]
    if failure == "orphan":
        images.loc[fake, "source"] = "real/brain-mri/normal/absent.jpg"
        message = "source is missing"
    elif failure == "label":
        images.loc[fake, "label"] = 0
        message = "disagree with image kind"
    else:
        images.loc[fake, "box_iou"] = None
        message = "box metrics"
    with pytest.raises(EvaluationError, match=message):
        medforge_inputs(images, CALIBRATION)


def test_seed_summaries(settings: dict[str, Any]) -> None:
    inputs = {("naive_2d", s): medforge_inputs(_medforge_images(), CALIBRATION) for s in (1, 2, 3)}
    serial = seed_intervals(inputs, medforge_measures, settings, describe, workers=1)
    parallel = seed_intervals(inputs, medforge_measures, settings, describe, workers=2)
    pd.testing.assert_frame_equal(serial, parallel)
    assert set(serial.aggregation) == {"seed", "mean", "sd"}
    assert set(serial.dataset) == {"medforge"} and set(serial.experiment) == {"E8"}


# --- script -------------------------------------------------------------------------------


@pytest.fixture
def driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "evaluate_external", repo_root() / "python/scripts/evaluate_external.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def external_files(tmp_path: Path, settings: dict[str, Any]) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    init_repo(repo)
    for name in ("evaluate", "predict", "calibration", "train"):
        shutil.copyfile(repo_root() / "configs" / f"{name}.toml", repo / "configs" / f"{name}.toml")
    evaluate = repo / "configs/evaluate.toml"
    text = evaluate.read_text(encoding="utf-8")
    text = text[: text.index("[[comparisons]]")].replace("resamples = 2000", "resamples = 2")
    text += '\n[[comparisons]]\nexperiment = "E4"\na = "naive_2d"\nb = "ct_2d"\nmodality = "ct"\n'
    evaluate.write_text(text, encoding="utf-8")
    seeds = [settings["seed"] + offset for offset in range(3)]
    train = repo / "configs/train.toml"
    raw = re.sub(
        r"(?ms)^\[matrix(?:\.[^\]]*)?\]\n.*?(?=^\[(?!matrix)|\Z)",
        "",
        train.read_text(encoding="utf-8"),
    )
    train.write_text(
        raw + '\n[matrix]\nruns = ["ct_2d", "naive_2d"]\n'
        f"seeds = {seeds}\n[matrix.iterations]\nct = 10\nboth = 10\n",
        encoding="utf-8",
    )
    root = tmp_path / "data"
    for name, dataset in (("ct_2d", "ctgan"), ("naive_2d", "medforge")):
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
                },
            )
            _write_json(experiment / "summary.json", {"run_id": run_id})
            checkpoint = root / "checkpoints" / run_id / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"synthetic checkpoint identity")
            calibration = root / "experiments/calibration/v2" / run_id / "calibration.json"
            _write_json(calibration, CALIBRATION)
            output = root / f"experiments/predictions/v1/external_{dataset}/{run_id}"
            output.mkdir(parents=True)
            tables = _ctgan_tables() if dataset == "ctgan" else {"images": _medforge_images()}
            for table, frame in tables.items():
                frame.to_parquet(output / f"{table}.parquet", index=False)
            source = "external_manifest_sha256" if dataset == "ctgan" else "external_index_sha256"
            _write_json(
                output / "manifest.json",
                {
                    "schema": "medtamper.predictions/1",
                    "dataset": dataset,
                    "run_id": run_id,
                    "version": "v1",
                    "run_config_sha256": sha256(experiment / "config.json"),
                    "checkpoint_sha256": sha256(checkpoint),
                    "calibration_sha256": sha256(calibration),
                    source: "synthetic-source",
                    "table_sha256": {t: sha256(output / f"{t}.parquet") for t in tables},
                },
            )
    return repo, root


@pytest.mark.parametrize("dataset", ["ctgan", "medforge"])
def test_script_determinism_and_overwrite(
    driver: Any, external_files: tuple[Path, Path], dataset: str
) -> None:
    repo, root = external_files
    output = driver.evaluate_external(repo, root, dataset)
    csv = output / f"e8_{dataset}.csv"
    expected = csv.read_bytes()
    with pytest.raises(EvaluationError, match="overwrite"):
        driver.evaluate_external(repo, root, dataset)
    output.rename(output.with_name("saved"))
    output = driver.evaluate_external(repo, root, dataset, workers=2)
    assert (output / f"e8_{dataset}.csv").read_bytes() == expected
    runs = set(pd.read_csv(output / f"e8_{dataset}.csv").run)
    assert runs == ({"ct_2d"} if dataset == "ctgan" else {"naive_2d"})


@pytest.mark.parametrize("failure", ["missing", "hash", "source", "calibration"])
def test_script_refusals(driver: Any, external_files: tuple[Path, Path], failure: str) -> None:
    repo, root = external_files
    base = root / "experiments/predictions/v1/external_ctgan"
    first = sorted(base.iterdir())[0]
    if failure == "missing":
        (first / "manifest.json").unlink()
        message = r"ct_2d seed=.*missing manifest\.json"
    elif failure == "hash":
        (first / "points.parquet").write_bytes(b"changed")
        message = "Table hash mismatch"
    elif failure == "source":
        manifest = json.loads((first / "manifest.json").read_text())
        manifest["external_manifest_sha256"] = "other-source"
        _write_json(first / "manifest.json", manifest)
        message = "different external inputs"
    else:
        calibration = root / "experiments/calibration/v2" / first.name / "calibration.json"
        _write_json(calibration, {**CALIBRATION, "band": {"t_low": 0.1, "t_high": 0.9}})
        message = "identity mismatch"
    with pytest.raises(EvaluationError, match=message):
        driver.evaluate_external(repo, root, "ctgan")
    assert not (repo / "results").exists()
