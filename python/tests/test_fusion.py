"""D-028 CT 2D + 5-slice fusion: rules, selection, and the frozen-rule test driver."""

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
from medtamper.config import evaluate_config, repo_root, train_config
from medtamper.data.cache import sha256
from medtamper.evaluation import fusion
from medtamper.evaluation.metrics import auroc
from medtamper.evaluation.stats import EvaluationError

FAMILIES = ("clean", "copy_move", "noise", "slice_reorder")
PLATT = {"method": "platt", "a": 1.0, "b": 0.0}
CALIBRATION = {"slice_calibration": PLATT, "volume": {"aggregator": "topk_mean", "k": 2}}


def slices(offset: float, noise_bonus: float, reorder_bonus: float) -> pd.DataFrame:
    """Six CT subjects; one run is told apart by which family it scores high."""
    rows = []
    for subject in range(6):
        for family in FAMILIES:
            for z in range(4):
                edited = family != "clean" and z == 1
                logit = offset + subject / 10 - z / 100
                if edited:
                    logit += {"noise": noise_bonus, "slice_reorder": reorder_bonus}.get(family, 1.0)
                rows.append(
                    {
                        "sample_id": f"lidc/{subject}/{family}",
                        "dataset": "lidc",
                        "subject_id": str(subject),
                        "family": family,
                        "modality": "ct",
                        "split": "test",
                        "z": z,
                        "label": int(edited),
                        "logit": logit,
                    }
                )
    return pd.DataFrame(rows)


def parts() -> dict[str, pd.DataFrame]:
    # ct_2d sees noise but not reordering; ct_5 the reverse (the D-028 motivation).
    return {
        "ct_2d": fusion.calibrated(slices(-1.0, 3.0, 0.0), CALIBRATION, "ct_fused"),
        "ct_5": fusion.calibrated(slices(-1.0, 0.0, 3.0), CALIBRATION, "ct_fused"),
    }


def test_rules_and_volumes() -> None:
    a, b = parts().values()
    assert np.allclose(a.p, apply_map(slices(-1.0, 3.0, 0.0).logit.to_numpy(np.float32), PLATT))
    fused = {rule: fusion.combine(a, b, rule, "ct_fused") for rule in fusion.RULES}
    assert np.array_equal(fused["max"].p, np.maximum(a.p, b.p))
    assert np.allclose(fused["mean"].p, (a.p + b.p) / 2)
    volume = fusion.volume_frame(fused["max"], 2)
    one = fused["max"].loc[fused["max"].sample_id == "lidc/0/noise"].p.to_numpy()
    row = volume.set_index("sample_id").loc["lidc/0/noise"]
    assert row.p == topk_mean(one, 2) and row.label == 1 and row.top_slice_edited == 1
    assert row.edited_slices == 1 and row.patient == "lidc/0"
    assert volume.set_index("sample_id").loc["lidc/0/clean"].label == 0
    # Each component misses one family; the fused max sees both.
    for name, frame in (("ct_2d", a), ("ct_5", b), ("fused", fused["max"])):
        v = fusion.volume_frame(frame, 2)
        scores = {
            family: auroc(part.label, part.p)["value"]
            for family in ("noise", "slice_reorder")
            for part in [v.loc[v.family.isin(("clean", family))]]
        }
        if name == "fused":
            assert min(scores.values()) == 1.0
        else:
            assert min(scores.values()) < 1.0


def test_rejections() -> None:
    a, b = parts().values()
    with pytest.raises(EvaluationError, match="Unknown fusion rule"):
        fusion.combine(a, b, "min", "ct_fused")
    with pytest.raises(EvaluationError, match="same slices"):
        fusion.combine(a, b.iloc[1:], "max", "ct_fused")
    shifted = b.assign(label=b.label.where(b.z != 0, 1))
    with pytest.raises(EvaluationError, match="same slices"):
        fusion.combine(a, shifted, "max", "ct_fused")
    other = {**CALIBRATION, "volume": {"aggregator": "topk_mean", "k": 3}}
    with pytest.raises(EvaluationError, match="top-k"):
        fusion.frozen_k([CALIBRATION, other])
    with pytest.raises(EvaluationError, match="Platt"):
        fusion.frozen_k([{**CALIBRATION, "slice_calibration": {"method": "none"}}])
    with pytest.raises(EvaluationError, match="CT volumes only"):
        fusion.calibrated(slices(0, 0, 0).assign(modality="mri"), CALIBRATION, "ct_fused")
    with pytest.raises(EvaluationError, match="exactly"):
        fusion.system_inputs({"ct_2d": a}, 2, "max", "ct_fused")


def test_select_rule() -> None:
    result = fusion.select_rule({1: parts(), 2: parts()}, 2, "ct_fused")
    assert set(result["volume_auroc"]) == {"ct_2d", "ct_5", "max", "mean"}
    means = result["seed_mean_volume_auroc"]
    best = max(means["max"], means["mean"])
    assert means[result["rule"]] == best
    assert result["rule"] == ("mean" if means["mean"] == best else "max")
    same = {"ct_2d": parts()["ct_2d"], "ct_5": parts()["ct_2d"]}
    # Identical components make max and mean tie exactly: the tie goes to mean.
    assert fusion.select_rule({1: same}, 2, "ct_fused")["rule"] == "mean"


def test_identical_measures_across_systems() -> None:
    cfg = evaluate_config()
    inputs = fusion.system_inputs(parts(), 2, "max", "ct_fused")
    identities = {
        name: [m.identity() for m in fusion.fusion_measures(frames, cfg)]
        for name, frames in inputs.items()
    }
    assert identities["ct_2d"] == identities["ct_5"] == identities["ct_fused"]
    metrics = {i[0] for i in identities["ct_fused"]}
    assert metrics == {"volume_auroc", "volume_auprc", "slice_auroc", "slice_hit_rate"}
    hit = next(
        m
        for m in fusion.fusion_measures(inputs["ct_fused"], cfg)
        if m.identity()[:2] == ("slice_hit_rate", "slice_reorder")
    )
    assert hit.statistic(hit.frame)["value"] == 1.0


def _driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "fuse_pair", repo_root() / "python/scripts/fuse_pair.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def matrix_files(tmp_path: Path, names: list[str]) -> tuple[Path, Path, list[int]]:
    """A synthetic matrix with validation inputs, calibrations and test predictions."""
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    init_repo(repo)
    for name in ("predict", "calibration"):
        shutil.copyfile(repo_root() / f"configs/{name}.toml", repo / f"configs/{name}.toml")
    evaluate = (repo_root() / "configs/evaluate.toml").read_text(encoding="utf-8")
    evaluate = evaluate[: evaluate.index("[[comparisons]]")].replace(
        "resamples = 2000", "resamples = 2"
    )
    modality = train_config()["runs"][names[0]]["modality"]
    evaluate += (
        f'\n[[comparisons]]\nexperiment = "E3"\na = "{names[0]}"\nb = "{names[1]}"\n'
        f'modality = "{modality}"\n'
    )
    (repo / "configs/evaluate.toml").write_text(evaluate, encoding="utf-8")
    raw = (repo_root() / "configs/train.toml").read_text(encoding="utf-8")
    raw = re.sub(r"(?ms)^\[matrix(?:\.[^\]]*)?\]\n.*?(?=^\[(?!matrix)|\Z)", "", raw)
    seeds = [11, 12, 13]
    modalities = {train_config()["runs"][name]["modality"] for name in names}
    raw += f"\n[matrix]\nruns = {json.dumps(names)}\nseeds = {seeds}\n[matrix.iterations]\n"
    raw += "".join(f"{modality} = 10\n" for modality in sorted(modalities))
    (repo / "configs/train.toml").write_text(raw, encoding="utf-8")
    training = train_config(repo)
    root = tmp_path / "data"
    bonuses = {"ct_2d": (3.0, 0.0), "ct_5": (0.0, 3.0)}
    for name in names:
        for seed in seeds:
            run_id = f"{name}-{seed}"
            experiment = root / training["experiments_dir"] / run_id
            modality = training["runs"][name]["modality"]
            frame = slices(-1.0 + seed / 100, *bonuses.get(name, (2.0, 1.0)))
            mri = frame.assign(
                dataset="msd",
                modality="mri",
                sample_id=frame.sample_id.str.replace("lidc/", "msd/"),
            )
            removal = mri.loc[mri.family == "copy_move"].assign(
                family="lesion_removal",
                sample_id=lambda f: f.sample_id.str.replace("copy_move", "lesion_removal"),
            )
            mri = pd.concat([mri, removal], ignore_index=True)
            if modality == "mri":
                frame = mri
            elif modality == "both":
                frame = pd.concat([frame, mri], ignore_index=True)
            cache = root / "cache" / run_id
            manifest_samples = (
                frame[["sample_id", "dataset", "subject_id", "family"]]
                .drop_duplicates()
                .assign(split="val")
                .to_dict("records")
            )
            for sample in manifest_samples:
                if sample["family"] == "lesion_removal":
                    recipe = cache / f"samples/{sample['sample_id']}/recipe.json"
                    _write(recipe, {"effects": {"n_changed_voxels": 25000}})
                    sample["recipe_sha256"] = sha256(recipe)
            _write(cache / "manifest.json", {"samples": manifest_samples})
            cache_hash = sha256(cache / "manifest.json")
            config = {
                "run_name": name,
                "run_id": run_id,
                "seed": seed,
                "optim": {"iterations": 10},
                "cache_backend": "delta",
                "cache_path": str(cache),
                "runs": training["runs"],
                "cache_manifest_sha256": cache_hash,
            }
            _write(experiment / "config.json", config)
            _write(experiment / "summary.json", {"run_id": run_id})
            frame.assign(split="val", score=0.5).to_parquet(
                experiment / "val_predictions.parquet", index=False
            )
            checkpoint = root / training["checkpoints_dir"] / run_id / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            pred = root / "experiments/predictions/v1/test" / run_id
            pred.mkdir(parents=True)
            samples = (
                frame[["sample_id", "dataset", "subject_id", "family", "modality", "split"]]
                .drop_duplicates()
                .assign(
                    changed_voxels=lambda f: np.where(f.family == "lesion_removal", 25000, 0),
                    dice=None,
                    iou=None,
                    dice_fixed=None,
                    hd95_mm=None,
                )
            )
            tables = {
                "slices": frame,
                "samples": samples,
                "regions": pd.DataFrame(columns=["sample_id", "threshold", "tp", "n_gt", "fp"]),
            }
            for table, value in tables.items():
                value.to_parquet(pred / f"{table}.parquet", index=False)
            threshold = root / "experiments/pixel_threshold/v1" / run_id / "pixel_threshold.json"
            _write(threshold, {"threshold": 0.5})
            _write(
                pred / "manifest.json",
                {
                    "schema": "medtamper.predictions/1",
                    "version": "v1",
                    "run_id": run_id,
                    "split": "test",
                    "cache_manifest_sha256": cache_hash,
                    "table_sha256": {t: sha256(pred / f"{t}.parquet") for t in tables},
                    "run_config_sha256": sha256(experiment / "config.json"),
                    "checkpoint_sha256": sha256(checkpoint),
                    "pixel_threshold_sha256": sha256(threshold),
                },
            )
            cal = root / "experiments/calibration/v2" / run_id
            band = {"t_low": 0.3, "t_high": 0.7}
            common = {
                "source_run_id": run_id,
                "version": "v2",
                "cache_manifest_sha256": cache_hash,
            }
            _write(
                cal / "calibration.json",
                {**CALIBRATION, **common, "band": band, "schema": "medtamper.calibration/1"},
            )
            _write(
                cal / "report.json",
                {
                    **common,
                    "schema": "medtamper.calibration-report/1",
                    "predictions_sha256": sha256(experiment / "val_predictions.parquet"),
                    "fitted": {"platt": {"slice_calibration": PLATT, "band": band}},
                },
            )
    return repo, root, seeds


@pytest.fixture
def fusion_files(tmp_path: Path) -> tuple[Path, Path, list[int]]:
    """A CT pair with complete synthetic validation and test artifacts."""
    return matrix_files(tmp_path, list(fusion.PAIRS["ct_fused"]))


def _validation(run_dir: Path) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Stand-in for the cache-backed loader: the synthetic runs have no delta cache."""
    frame = pd.read_parquet(run_dir / "val_predictions.parquet")
    return frame.drop(columns="split"), {}, "column"


def test_driver_select_then_test(
    fusion_files: tuple[Path, Path, list[int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, root, _ = fusion_files
    driver = _driver()
    monkeypatch.setattr(driver, "load_predictions", _validation)
    with pytest.raises(EvaluationError, match="Freeze the fusion rule"):
        driver.test(repo, root, "ct_fused")
    document = driver.select(repo, root, "ct_fused")
    assert document["criterion"] == (
        "seed-mean validation volume AUROC over all CT volumes; ties go to mean"
    )
    assert document["rule"] in fusion.RULES and document["k"] == 2
    assert len(document["sources"]) == 6
    with pytest.raises(EvaluationError, match="already frozen"):
        driver.select(repo, root, "ct_fused")
    output = driver.test(repo, root, "ct_fused")
    per_run = pd.read_csv(output / "fusion_per_run.csv")
    assert set(per_run.run) == {"ct_2d", "ct_5", "ct_fused"}
    comparisons = pd.read_csv(output / "fusion_comparisons.csv")
    assert set(comparisons.a) == set(fusion.PAIRS["ct_fused"]) and set(comparisons.b) == {
        "ct_fused"
    }
    assert set(comparisons.metric) == set(fusion.COMPARED)
    assert json.loads((output / "inputs.json").read_text())["rule"] == document["rule"]
    with pytest.raises(EvaluationError, match="overwrite"):
        driver.test(repo, root, "ct_fused")


def test_driver_refuses_changed_calibration(
    fusion_files: tuple[Path, Path, list[int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, root, seeds = fusion_files
    driver = _driver()
    monkeypatch.setattr(driver, "load_predictions", _validation)
    path = root / f"experiments/ct_5-{seeds[0]}/val_predictions.parquet"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(EvaluationError, match="does not match validation"):
        driver.select(repo, root, "ct_fused")


def test_mri_pair(tmp_path: Path) -> None:
    repo, root, seeds = matrix_files(tmp_path, list(fusion.PAIRS["mri_fused"]))
    driver = _driver()
    document = driver.select(repo, root, "mri_fused")
    assert document["system"] == "mri_fused"
    assert document["parts"] == ["mri_2d", "mri_5"]
    assert "MRI volumes" in document["criterion"]
    assert len(document["sources"]) == 2 * len(seeds)
    output = driver.test(repo, root, "mri_fused")
    assert output.name == "test-fusion-mri_fused"
    table = pd.read_csv(output / "fusion_per_run.csv")
    assert set(table.run) == {"mri_2d", "mri_5", "mri_fused"}
    assert set(table.modality) == {"mri"}
    assert set(table.loc[table.family == "lesion_removal", "stratum"]) == {
        "[0,20000)",
        "[20000,40000)",
        "[40000,60001)",
    }
    with pytest.raises(EvaluationError, match="Freeze the fusion rule"):
        driver.test(repo, root, "ct_fused")
    with pytest.raises(EvaluationError, match="overwrite"):
        driver.test(repo, root, "mri_fused")
    with pytest.raises(EvaluationError, match="already frozen"):
        driver.select(repo, root, "mri_fused")


def test_mri_modality_and_tie() -> None:
    raw = slices(0, 0, 0)
    mri = raw.assign(
        dataset="msd", modality="mri", sample_id=raw.sample_id.str.replace("lidc/", "msd/")
    )
    with pytest.raises(EvaluationError, match="MRI volumes only"):
        fusion.calibrated(raw, CALIBRATION, "mri_fused")
    a = fusion.calibrated(mri, CALIBRATION, "mri_fused")
    pair = {name: a for name in fusion.PAIRS["mri_fused"]}
    assert fusion.select_rule({1: pair}, 2, "mri_fused")["rule"] == "mean"
    tied = a.assign(p=0.5)
    volume = fusion.volume_frame(tied, 2)
    assert (volume.top_slice_edited == 0).all()
    assert volume.patient.str.startswith("msd/").all()


def test_changed_frozen_map_rejected(fusion_files: tuple[Path, Path, list[int]]) -> None:
    repo, root, seeds = fusion_files
    driver = _driver()
    driver.select(repo, root, "ct_fused")
    path = root / f"experiments/calibration/v2/ct_2d-{seeds[0]}/calibration.json"
    artifact = json.loads(path.read_text())
    artifact["slice_calibration"]["b"] = 0.25
    _write(path, artifact)
    with pytest.raises(EvaluationError, match="Frozen calibration differs"):
        driver.test(repo, root, "ct_fused")
    assert not (repo / "results/phase4/v1/test-fusion-ct_fused").exists()
