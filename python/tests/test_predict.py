"""Small CPU prediction checks using hash-verified synthetic delta volumes."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from medtamper.calibration import CalibrationError, pixel
from medtamper.config import ConfigError, predict_config, repo_root, train_config
from medtamper.data.cache import sha256, write_json
from medtamper.data.slabs import SlabDataset, input_channels
from medtamper.delta.format import SCHEMA, encode, image_digest
from medtamper.delta.reader import DeltaCache
from medtamper.evaluation import lesion, predict
from medtamper.models.localizer import Localizer
from medtamper.tamper.families import REGISTRY


@pytest.fixture(autouse=True)
def cpu_threads() -> Any:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def synthetic(tmp_path: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    root = tmp_path / "artifacts"
    cache = root / "cache"
    subjects, samples = [], []
    for dataset in ("lidc", "msd"):
        for split in ("val", "test"):
            subject = f"{split}-subject"
            key = f"{dataset}/{subject}"
            folder = cache / "subjects" / key
            folder.mkdir(parents=True)
            if dataset == "lidc":
                clean = (np.arange(4 * 16 * 16).reshape(4, 16, 16) - 800).astype(np.int16)
            else:
                clean = (np.arange(4 * 4 * 16 * 16).reshape(4, 4, 16, 16) + 1).astype(np.float32)
                clean[:, :, :2] = 0
            np.save(folder / "clean.npy", clean)
            subjects.append(
                {
                    "subject_key": key,
                    "clean_sha256": sha256(folder / "clean.npy"),
                    "shape": list(clean.shape),
                    "source": {"split": split},
                }
            )
            for family in reversed(list(REGISTRY)):
                sid = f"{key}/{family}"
                folder = cache / "samples" / sid
                folder.mkdir(parents=True)
                mask = np.zeros((4, 16, 16), dtype=np.uint8)
                image = clean.copy()
                if family not in ("clean", "metadata"):
                    mask[1:3, 4:8, 4:8] = 1
                    image[1:3, ..., 4:8, 4:8] += 5
                row = {
                    "sample_id": sid,
                    "dataset": dataset,
                    "subject_id": subject,
                    "split": split,
                    "family": family,
                    "held_out": family in ("inpaint", "lesion_removal"),
                }
                recipe = {**row, "effects": {"slice_ops": []}}
                write_json(folder / "recipe.json", recipe)
                np.savez(folder / "delta.npz", **encode(clean, image, mask, recipe))
                files = {name: sha256(folder / name) for name in ("recipe.json", "delta.npz")}
                meta = {
                    **row,
                    "shape": list(image.shape),
                    "spacing": [0.7, 1.3, 2.5],
                    "bbox": [0, 16, 0, 16],
                    "slice_labels": mask.any(axis=(1, 2)).astype(int).tolist(),
                    "recipe_sha256": files["recipe.json"],
                    "files": files,
                    "image_sha256": image_digest(image),
                    "mask_sha256": image_digest(mask),
                }
                write_json(folder / "meta.json", meta)
                samples.append(
                    {**meta, "hashes": {**files, "meta.json": sha256(folder / "meta.json")}}
                )
    write_json(
        cache / "manifest.json", {"schema": SCHEMA, "subjects": subjects, "samples": samples}
    )
    return root, cache, samples


def make_run(root: Path, cache: Path, run: dict[str, Any], run_id: str = "frozen") -> str:
    cfg = train_config()
    torch.manual_seed(cfg["seed"])
    cfg.update(
        run_id=run_id,
        run_name="fixture",
        cache_backend="delta",
        cache_path=str(cache),
        cache_manifest_sha256=sha256(cache / "manifest.json"),
    )
    cfg["runs"] = {"fixture": run}
    cfg["model"] = {"features": [2, 4, 8, 16, 32], "norm": "group"}
    folder = root / "experiments" / run_id
    folder.mkdir(parents=True)
    write_json(folder / "config.json", cfg)
    write_json(folder / "summary.json", {"run_id": run_id})
    checkpoint = root / cfg["checkpoints_dir"] / run_id
    checkpoint.mkdir(parents=True)
    model = Localizer(input_channels(run), **cfg["model"])
    torch.save({"model": model.state_dict(), "config": cfg}, checkpoint / "last.pt")
    return run_id


def output(root: Path, split: str = "val", run_id: str = "frozen") -> Path:
    return root / "experiments/predictions/v1" / split / run_id


def freeze(root: Path, cfg: dict[str, Any], run_id: str = "frozen") -> dict[str, Any]:
    """Validation prediction followed by the D-028 threshold selection."""
    predict.predict_split(root, run_id, "val", cfg, device="cpu")
    return pixel.write_selection(root, run_id, cfg)


@pytest.mark.parametrize("k", [1, 5])
@pytest.mark.parametrize(
    ("dataset", "pipeline", "ct_input"),
    [
        ("lidc", "branch", "hu1000"),
        ("lidc", "branch", "hu1000_residual"),
        ("msd", "branch", "hu1000"),
        ("lidc", "naive", "hu1000"),
        ("msd", "naive", "hu1000"),
    ],
)
def test_input_parity(synthetic: tuple, dataset: str, pipeline: str, ct_input: str, k: int) -> None:
    _, cache, rows = synthetic
    row = next(
        r
        for r in rows
        if r["dataset"] == dataset and r["split"] == "val" and r["family"] == "noise"
    )
    run = dict(
        pipeline=pipeline,
        modality="both" if pipeline == "naive" else ("ct" if dataset == "lidc" else "mri"),
        slab=k,
        ct_input=ct_input,
    )
    reference = SlabDataset(cache, [row], run, "val", 16, cache_backend="delta")
    image, _ = DeltaCache(cache).sample(row["sample_id"]).reconstruct()
    actual = list(predict.sample_inputs(image, row, run, batch_size=3))
    assert [z for zs, _ in actual for z in zs] == list(range(len(image)))
    for zs, batch in actual:
        assert batch.dtype == torch.float32
        for z, tensor in zip(zs, batch, strict=True):
            assert torch.equal(tensor, reference[z]["image"])


def test_logits_and_metrics(synthetic: tuple) -> None:
    root, cache, rows = synthetic
    run = dict(pipeline="branch", modality="ct", slab=5)
    make_run(root, cache, run)
    model, _, identity = predict.load_run(root, "frozen")
    assert not model.training and len(identity["checkpoint_sha256"]) == 64
    row = next(
        r
        for r in rows
        if r["dataset"] == "lidc" and r["split"] == "val" and r["family"] == "copy_move"
    )
    image, mask = DeltaCache(cache).sample(row["sample_id"]).reconstruct()
    cfg = predict_config()
    cfg["batch_size"] = 3
    slices, sample, _, predicted = predict.predict_sample(model, image, mask, row, run, cfg)
    reference = SlabDataset(cache, [row], run, "val", 16, cache_backend="delta")
    logits = []
    with torch.inference_mode():
        for i in range(len(reference)):
            _, score = model(reference[i]["image"][None])
            logits.append(float(score[0]))
    np.testing.assert_allclose([r["logit"] for r in slices], logits, atol=1e-5, rtol=0)
    cfg["batch_size"] = 1
    serial = predict.predict_sample(model, image, mask, row, run, cfg)
    np.testing.assert_allclose([r["logit"] for r in serial[0]], logits, atol=1e-5, rtol=0)
    assert sample["n_slices"] == 4
    assert sample["changed_voxels"] == int(mask.sum())
    assert sample["predicted_voxels"] == int(predicted.sum())
    assert sum(r["intersection"] for r in slices) == int((predicted & mask.astype(bool)).sum())
    assert sample["dice"] == lesion.dice_iou(predicted, mask)["dice"]


@pytest.mark.parametrize("border", [False, True])
def test_cropped_metrics(border: bool) -> None:
    gt = np.zeros((12, 16, 20), dtype=bool)
    z = 0 if border else 4
    gt[z : z + 3, 3:6, 5:9] = True
    p = np.zeros(gt.shape, dtype=np.float32)
    p[z : z + 4, 4:7, 6:10] = 0.8
    p[9:11, 12:14, 16:18] = 0.4
    cfg = predict_config()
    row = {"family": "copy_move", "spacing": [0.7, 1.3, 2.5]}
    actual = predict._hd95(p >= 0.5, gt, row, cfg, 1)
    assert actual == lesion.hd95(p >= 0.5, gt, row["spacing"][::-1])
    pd.testing.assert_frame_equal(
        predict._regions(p, gt, cfg),
        lesion.region_detection(p, gt, cfg["region_thresholds"], cfg["region_min_voxels"]),
    )
    p[:] = 0
    gt[:] = False
    pd.testing.assert_frame_equal(
        predict._regions(p, gt, cfg),
        lesion.region_detection(p, gt, cfg["region_thresholds"], cfg["region_min_voxels"]),
    )


@pytest.mark.parametrize(
    ("family", "truth", "prediction", "reason"),
    [
        ("copy_move", "multi", True, "ground truth not a single component"),
        ("copy_move", "single", False, "prediction empty"),
        ("noise", "single", True, "family not pre-specified"),
        ("copy_move", "empty", True, "ground truth empty"),
    ],
)
def test_hd95_reasons(family: str, truth: str, prediction: bool, reason: str) -> None:
    gt = np.zeros((4, 8, 8), dtype=bool)
    if truth != "empty":
        gt[0, 0, 0] = True
    if truth == "multi":
        gt[-1, -1, -1] = True
    _, count = lesion.components(gt)
    actual = predict._hd95(
        np.full(gt.shape, prediction),
        gt,
        {"family": family, "spacing": [1, 2, 3]},
        predict_config(),
        count,
    )
    assert actual == {"value": None, "reason": reason}


@pytest.mark.parametrize("modality", ["ct", "mri", "both"])
def test_split_end_to_end(synthetic: tuple, modality: str) -> None:
    root, cache, rows = synthetic
    run = dict(pipeline="naive" if modality == "both" else "branch", modality=modality, slab=1)
    make_run(root, cache, run)
    manifest = predict.predict_split(root, "frozen", "val", predict_config(), device="cpu")
    expected = sorted(
        r["sample_id"]
        for r in rows
        if r["split"] == "val"
        and (modality == "both" or (r["dataset"] == "lidc") == (modality == "ct"))
    )
    folder = output(root)
    samples = pd.read_parquet(folder / "samples.parquet")
    slices = pd.read_parquet(folder / "slices.parquet")
    assert samples.sample_id.tolist() == expected
    assert slices.sample_id.drop_duplicates().tolist() == expected
    assert set(samples.family) == set(REGISTRY)
    assert manifest["counts"] == {
        "samples": len(expected),
        "slices": 4 * len(expected),
        "regions": len(predict_config()["region_families"]) * 9 * (2 if modality == "both" else 1),
    }
    assert manifest["counts_per_family"] == dict.fromkeys(REGISTRY, 2 if modality == "both" else 1)
    assert manifest["cache_manifest_sha256"] == sha256(cache / "manifest.json")
    for row in samples.to_dict("records"):
        path = folder / "masks" / (row["sample_id"] + ".npz")
        assert sha256(path) == row["pred_mask_sha256"]
        with np.load(path, allow_pickle=False) as packed:
            shape = tuple(packed["shape"])
            mask = (
                np.unpackbits(packed["bits"], count=int(np.prod(shape))).reshape(shape).astype(bool)
            )
        assert shape == (4, 16, 16)
        assert int(mask.sum()) == row["predicted_voxels"]
        assert np.array_equal(np.packbits(mask), packed_bits(path))


def packed_bits(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as packed:
        return packed["bits"]


def test_cache_mismatch(synthetic: tuple) -> None:
    root, cache, _ = synthetic
    make_run(root, cache, dict(pipeline="branch", modality="ct", slab=1))
    path = cache / "manifest.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(predict.PredictionError, match="Cache manifest hash mismatch"):
        predict.predict_split(root, "frozen", "val", predict_config(), device="cpu")


@pytest.mark.parametrize("tamper", [None, "parquet", "json", "mask", "missing_hashes"])
def test_resume(synthetic: tuple, monkeypatch: pytest.MonkeyPatch, tamper: str | None) -> None:
    root, cache, _ = synthetic
    make_run(root, cache, dict(pipeline="branch", modality="ct", slab=1))
    cfg = predict_config()
    baseline = copy.deepcopy(cfg)
    baseline["output_dir"] = "experiments/reference"
    predict.predict_split(root, "frozen", "val", baseline, device="cpu")
    real = predict.predict_sample
    calls = []

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[3]["sample_id"])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return real(*args, **kwargs)

    monkeypatch.setattr(predict, "predict_sample", interrupted)
    with pytest.raises(predict.PredictionError, match="interrupted"):
        predict.predict_split(root, "frozen", "val", cfg, device="cpu")
    progress = json.loads((output(root) / "progress.json").read_text())
    assert len(progress["parts"]) == 1
    kept = next(iter(progress["parts"]))
    if tamper == "missing_hashes":
        progress["parts"][kept]["hashes"] = {}
        write_json(output(root) / "progress.json", progress)
    elif tamper:
        relative = {
            "parquet": f"parts/{kept}.parquet",
            "json": f"parts/{kept}.json",
            "mask": f"masks/{kept}.npz",
        }[tamper]
        path = output(root) / relative
        path.write_bytes(path.read_bytes() + b"changed")
    calls.clear()

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[3]["sample_id"])
        return real(*args, **kwargs)

    monkeypatch.setattr(predict, "predict_sample", counting)
    predict.predict_split(root, "frozen", "val", cfg, device="cpu")
    assert len(calls) == len(REGISTRY) - (tamper is None)
    assert (kept in calls) == (tamper is not None)
    for name in ("slices", "samples", "regions"):
        pd.testing.assert_frame_equal(
            pd.read_parquet(output(root) / f"{name}.parquet"),
            pd.read_parquet(root / f"experiments/reference/v1/val/frozen/{name}.parquet"),
        )
    changed = copy.deepcopy(cfg)
    changed["pixel_threshold"] = 0.6
    with pytest.raises(predict.PredictionError, match="Resume identity"):
        predict.predict_split(root, "frozen", "val", changed, device="cpu")


def test_test_discipline_and_val_overwrite(synthetic: tuple) -> None:
    root, cache, _ = synthetic
    make_run(root, cache, dict(pipeline="branch", modality="ct", slab=1))
    cfg = predict_config()
    log = root / "experiments/predictions/v1/test_access.jsonl"
    with pytest.raises(predict.PredictionError, match="Missing calibration"):
        predict.predict_split(root, "frozen", "test", cfg, device="cpu")
    assert len(log.read_text().splitlines()) == 1
    version = predict.calibration_config()["version"]
    calibration = root / f"experiments/calibration/{version}/frozen/calibration.json"
    calibration.parent.mkdir(parents=True)
    write_json(calibration, {"source_run_id": "frozen"})
    with pytest.raises(predict.PredictionError, match="Missing frozen pixel threshold"):
        predict.predict_split(root, "frozen", "test", cfg, device="cpu")
    artifact = freeze(root, cfg)
    predict.predict_split(root, "frozen", "test", cfg, device="cpu")
    frozen = (output(root, "test") / "manifest.json").read_bytes()
    manifest = json.loads(frozen)
    assert manifest["pixel_threshold"] == artifact["threshold"]
    assert manifest["pixel_threshold_sha256"] == sha256(
        pixel.artifact_path(root, "frozen", cfg, "experiments")
    )
    for overwrite, reason in ((False, "cannot be rerun"), (True, "overwrite is forbidden")):
        with pytest.raises(predict.PredictionError, match=reason):
            predict.predict_split(root, "frozen", "test", cfg, device="cpu", overwrite=overwrite)
    assert (output(root, "test") / "manifest.json").read_bytes() == frozen
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(entries) == 5
    assert [e["resumed"] for e in entries] == [False, False, False, True, True]
    assert all(e["checkpoint_sha256"] == entries[0]["checkpoint_sha256"] for e in entries)
    predict.predict_split(root, "frozen", "val", cfg, device="cpu")
    sentinel = output(root) / "obsolete"
    sentinel.write_text("old")
    predict.predict_split(root, "frozen", "val", cfg, device="cpu", overwrite=True)
    assert not sentinel.exists()


def test_test_resume_access(synthetic: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    root, cache, _ = synthetic
    make_run(root, cache, dict(pipeline="branch", modality="ct", slab=1))
    version = predict.calibration_config()["version"]
    calibration = root / f"experiments/calibration/{version}/frozen/calibration.json"
    calibration.parent.mkdir(parents=True)
    write_json(calibration, {"source_run_id": "frozen"})
    freeze(root, predict_config())
    real = predict.predict_sample
    calls: list[str] = []

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[3]["sample_id"])
        if len(calls) == 2:
            raise RuntimeError("interrupted test")
        return real(*args, **kwargs)

    monkeypatch.setattr(predict, "predict_sample", interrupted)
    with pytest.raises(predict.PredictionError, match="interrupted test"):
        predict.predict_split(root, "frozen", "test", predict_config(), device="cpu")
    monkeypatch.setattr(predict, "predict_sample", real)
    predict.predict_split(root, "frozen", "test", predict_config(), device="cpu")
    log = root / "experiments/predictions/v1/test_access.jsonl"
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["resumed"] for e in entries] == [False, True]
    manifest = json.loads((output(root, "test") / "manifest.json").read_text())
    assert manifest["counts"]["samples"] == len(REGISTRY)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("batch_size = 8", "batch_size = 0"),
        ("batch_size = 8", "batch_size = true"),
        ("region_min_voxels = 10", "region_min_voxels = 0"),
        ("pixel_threshold = 0.5", "pixel_threshold = nan"),
        ("pixel_threshold = 0.5", "pixel_threshold = 0.52"),
        ("0.45, 0.5, 0.55", "0.45, 0.55"),
        ("0.9, 0.95]", "0.95, 0.9]"),
        (
            'pixel_threshold_families = ["copy_move", "intensity", "lesion_insertion", "noise"]',
            "pixel_threshold_families = []",
        ),
        ('"lesion_insertion", "noise"]', '"lesion_insertion", "lesion_insertion"]'),
        ('"clean", "copy_move"', '"unknown", "copy_move"'),
        ("0.1, 0.2", "0.2, 0.1"),
        ("0.1, 0.2", "0.1, 0.1"),
        ("0.1, 0.2", "0.0, 0.2"),
        ('version = "v1"', 'version = "../bad"'),
        ('output_dir = "experiments/predictions"', 'output_dir = "../bad"'),
    ],
)
def test_config_invalid(tmp_path: Path, old: str, new: str) -> None:
    raw = (repo_root() / "configs/predict.toml").read_text()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/predict.toml").write_text(raw.replace(old, new))
    with pytest.raises(ConfigError):
        predict_config(tmp_path)


def test_nonfinite(synthetic: tuple) -> None:
    _, cache, rows = synthetic
    row = rows[0]
    image, mask = DeltaCache(cache).sample(row["sample_id"]).reconstruct()

    class Nonfinite(torch.nn.Module):
        def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return batch[:, :1] * float("inf"), torch.zeros(len(batch))

    with pytest.raises(predict.PredictionError, match="nonfinite"):
        predict.predict_sample(
            Nonfinite(),
            image,
            mask,
            row,
            dict(pipeline="branch", modality="ct", slab=1),
            predict_config(),
        )


def test_cli(synthetic: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    root, cache, _ = synthetic
    make_run(root, cache, dict(pipeline="branch", modality="ct", slab=1))
    spec = importlib.util.spec_from_file_location(
        "predict_cli", repo_root() / "python/scripts/predict_split.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "data_root", lambda: root)
    monkeypatch.setattr(
        sys, "argv", ["predict_split", "--run-id", "frozen", "--split", "val", "--device", "cpu"]
    )
    assert module.main() == 0
    monkeypatch.setattr(
        sys, "argv", ["predict_split", "--run-id", "missing", "--split", "val", "--device", "cpu"]
    )
    assert module.main() == 1


def test_grid_counts_and_threshold(synthetic: tuple) -> None:
    root, cache, rows = synthetic
    make_run(root, cache, dict(pipeline="branch", modality="ct", slab=1))
    model, _, _ = predict.load_run(root, "frozen")
    cfg = predict_config()
    row = next(r for r in rows if r["dataset"] == "lidc" and r["family"] == "copy_move")
    image, mask = DeltaCache(cache).sample(row["sample_id"]).reconstruct()
    run = dict(pipeline="branch", modality="ct", slab=1)
    outputs = {
        t: predict.predict_sample(model, image, mask, row, run, cfg, threshold=t)
        for t in (0.3, 0.5)
    }
    probability = np.zeros(mask.shape, dtype=np.float32)
    with torch.inference_mode():
        for zs, batch in predict.sample_inputs(image, row, run, cfg["batch_size"]):
            probability[zs] = model(batch)[0].float().sigmoid().numpy()[:, 0]
    gt = mask.astype(bool)
    for t, (_, sample, _, predicted) in outputs.items():
        assert sample["pixel_threshold"] == t
        assert np.array_equal(predicted, probability >= t)
        assert sample["dice"] == lesion.dice_iou(probability >= t, gt)["dice"]
        assert sample["dice_fixed"] == lesion.dice_iou(probability >= 0.5, gt)["dice"]
        assert sample["grid_predicted_voxels"] == [
            int((probability >= g).sum()) for g in cfg["pixel_threshold_grid"]
        ]
        assert sample["grid_intersection"] == [
            int((probability[gt] >= g).sum()) for g in cfg["pixel_threshold_grid"]
        ]
    with pytest.raises(predict.PredictionError, match="grid value"):
        predict.predict_sample(model, image, mask, row, run, cfg, threshold=0.33)


def test_validation_family_filter(synthetic: tuple) -> None:
    root, cache, _ = synthetic
    make_run(root, cache, dict(pipeline="branch", modality="ct", slab=1))
    cfg = predict_config()
    manifest = predict.predict_split(
        root, "frozen", "val", cfg, device="cpu", families=["noise", "clean"]
    )
    samples = pd.read_parquet(output(root) / "samples.parquet")
    assert sorted(samples.family) == ["clean", "noise"]
    assert manifest["families"] == ["clean", "noise"]
    for families in (["noise", "noise"], []):
        with pytest.raises(predict.PredictionError, match="distinct"):
            predict.predict_split(root, "frozen", "val", cfg, device="cpu", families=families)
    with pytest.raises(predict.PredictionError, match="Only validation"):
        predict.predict_split(root, "frozen", "test", cfg, device="cpu", families=["noise"])
    with pytest.raises(CalibrationError, match="omit a selection family"):
        pixel.write_selection(root, "frozen", cfg)


def test_frozen_threshold_identity(synthetic: tuple) -> None:
    root, cache, _ = synthetic
    make_run(root, cache, dict(pipeline="branch", modality="ct", slab=1))
    cfg = predict_config()
    freeze(root, cfg)
    with pytest.raises(CalibrationError, match="already frozen"):
        pixel.write_selection(root, "frozen", cfg)
    path = pixel.artifact_path(root, "frozen", cfg, "experiments")
    _, _, identity = predict.load_run(root, "frozen")
    artifact = json.loads(path.read_text())
    artifact["threshold"] = 0.3
    write_json(path, artifact)
    assert pixel.load_threshold(root, "frozen", cfg, identity) == (0.3, sha256(path))
    for key, value in (("checkpoint_sha256", "0" * 64), ("threshold", 0.33), ("run_id", "x")):
        write_json(path, {**artifact, key: value})
        with pytest.raises(CalibrationError, match="identity mismatch"):
            pixel.load_threshold(root, "frozen", cfg, identity)
    changed = {**cfg, "batch_size": 4}
    write_json(path, artifact)
    with pytest.raises(CalibrationError, match="identity mismatch"):
        pixel.load_threshold(root, "frozen", changed, identity)
