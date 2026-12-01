"""Frozen-model split inference with resumable, hash-identified statistical outputs."""

import hashlib
import importlib.metadata
import json
import logging
import pickle
import shutil
import time
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from medtamper.calibration import CalibrationError
from medtamper.calibration.pixel import load_threshold
from medtamper.config import ConfigError, calibration_config
from medtamper.data.cache import external_directory, safe_path, sha256, write_json
from medtamper.data.slabs import input_channels, normalization_stats, normalize, slab_indices
from medtamper.delta.reader import DeltaCache
from medtamper.evaluation import lesion
from medtamper.models.localizer import Localizer
from medtamper.train.loop import _git_revision

IDENTITY = ["sample_id", "dataset", "subject_id", "split", "family", "held_out", "modality"]
REGION_COLUMNS = ["sample_id", "threshold", "tp", "n_gt", "fp"]


class PredictionError(RuntimeError):
    """Invalid prediction inputs, artifact identity, or inference outputs."""


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PredictionError(f"Expected JSON object: {path}")
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def load_run(
    root: Path, run_id: str, experiments_dir: str = "experiments"
) -> tuple[Localizer, dict[str, Any], dict[str, Any]]:
    """Resolve a completed training run and safely load strict fp32 evaluation weights."""
    try:
        if "/" in run_id:
            raise PredictionError("run_id must be one path component")
        folder = safe_path(root, f"{experiments_dir}/{run_id}")
        config_path = safe_path(folder, "config.json")
        cfg = _json(config_path)
        summary = _json(safe_path(folder, "summary.json"))
        if cfg["run_id"] != run_id or summary["run_id"] != run_id:
            raise PredictionError("Training run identity differs from directory")
        if cfg["experiments_dir"] != experiments_dir:
            raise PredictionError("Run experiments_dir differs from the configured directory")
        if cfg["cache_backend"] != "delta":
            raise PredictionError("Prediction requires a delta cache")
        run = cfg["runs"][cfg["run_name"]]
        if (
            (run["pipeline"], run["modality"])
            not in (("branch", "ct"), ("branch", "mri"), ("naive", "both"))
            or type(run["slab"]) is not int
            or run["slab"] not in (1, 3, 5)
        ):
            raise PredictionError("Invalid run model identity")
        checkpoint_path = safe_path(root, f"{cfg['checkpoints_dir']}/{run_id}/last.pt")
        checkpoint_hash = sha256(checkpoint_path)
        # Training stores the legacy numpy MT19937 state alongside the weights.
        with torch.serialization.safe_globals(
            [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
        ):
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "config" in checkpoint and checkpoint["config"] != cfg:
            raise PredictionError("Checkpoint and resolved run configurations differ")
        model = Localizer(input_channels(run), **cfg["model"])
        model.load_state_dict(checkpoint["model"], strict=True)
        return (
            model.float().eval(),
            cfg,
            {
                "run_id": run_id,
                "run_config_sha256": sha256(config_path),
                "checkpoint_sha256": checkpoint_hash,
            },
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, pickle.UnpicklingError) as exc:
        raise PredictionError(f"Cannot load run {run_id}: {exc}") from exc


def sample_inputs(
    image: np.ndarray, row: dict[str, Any], run: dict[str, Any], batch_size: int = 8
) -> Iterator[tuple[list[int], torch.Tensor]]:
    """Yield fp32 full-field slabs with validation-identical per-volume normalization."""
    if type(batch_size) is not int or batch_size < 1:
        raise PredictionError("batch_size must be an integer >= 1")
    modality = row.get("modality", "ct" if row["dataset"] == "lidc" else "mri")
    stats = normalization_stats(image, modality, run["pipeline"])
    for start in range(0, len(image), batch_size):
        zs = list(range(start, min(start + batch_size, len(image))))
        indices = np.concatenate([slab_indices(z, len(image), run["slab"]) for z in zs])
        data = normalize(
            image,
            modality,
            run["pipeline"],
            stats,
            indices,
            ct_input=run.get("ct_input", "hu1000"),
        )
        data = data.reshape(len(zs), -1, *image.shape[-2:])
        yield zs, torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))


def _bounds(union: np.ndarray) -> tuple[slice, ...]:
    # Axis projections avoid allocating coordinates for every foreground voxel.
    bounds = []
    for axis, size in enumerate(union.shape):
        occupied = np.flatnonzero(union.any(axis=tuple(a for a in range(3) if a != axis)))
        bounds.append(slice(max(0, int(occupied[0]) - 1), min(size, int(occupied[-1]) + 2)))
    return tuple(bounds)


def _hd95(
    predicted: np.ndarray, gt: np.ndarray, row: dict[str, Any], cfg: dict[str, Any], count: int
) -> dict[str, Any]:
    if row["family"] not in cfg["hd95_families"]:
        reason = "family not pre-specified"
    elif not gt.any():
        reason = "ground truth empty"
    elif count != 1:
        reason = "ground truth not a single component"
    elif not predicted.any():
        reason = "prediction empty"
    else:
        bounds = _bounds(predicted | gt)
        # write_sample stores volume spacing as x,y,z; masks have array axes z,y,x.
        return lesion.hd95(predicted[bounds], gt[bounds], row["spacing"][::-1])
    return {"value": None, "reason": reason}


def _regions(probability: np.ndarray, gt: np.ndarray, cfg: dict[str, Any]) -> pd.DataFrame:
    levels = cfg["region_thresholds"]
    union = (probability >= min(levels)) | gt
    if not union.any():
        return pd.DataFrame({"threshold": levels, "tp": 0, "n_gt": 0, "fp": 0})
    bounds = _bounds(union)
    return lesion.region_detection(
        probability[bounds], gt[bounds], levels, cfg["region_min_voxels"]
    )


def predict_sample(
    model: torch.nn.Module,
    image: np.ndarray,
    mask: np.ndarray,
    row: dict[str, Any],
    run: dict[str, Any],
    cfg: dict[str, Any],
    *,
    device: str | torch.device = "cpu",
    threshold: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], np.ndarray]:
    """Return raw slice logits, volume metrics, region counts and a binary z,y,x mask.

    ``threshold`` is the run's frozen validation-chosen mask threshold (D-028); by default the
    pre-registered ``pixel_threshold``. Dice at the pre-registered value and the per-grid
    predicted/intersecting voxel counts are always recorded.
    """
    threshold = cfg["pixel_threshold"] if threshold is None else threshold
    try:
        if threshold not in cfg["pixel_threshold_grid"]:
            raise PredictionError("Mask threshold must be a configured grid value")
        if image.shape[-2:] != mask.shape[-2:] or len(image) != len(mask):
            raise PredictionError("Image and mask geometry differ")
        if any(n % 16 for n in image.shape[-2:]):
            raise PredictionError("Prediction dimensions must be divisible by 16")
        if len(row["slice_labels"]) != len(image):
            raise PredictionError("Slice label count differs from image depth")
        gt = mask.astype(bool)
        probability = np.empty(gt.shape, dtype=np.float32)
        identity = {key: row[key] for key in IDENTITY if key != "modality"}
        identity["modality"] = row.get("modality", "ct" if row["dataset"] == "lidc" else "mri")
        slices = []
        model.to(device).float().eval()
        with torch.inference_mode():
            for zs, batch in sample_inputs(image, row, run, cfg["batch_size"]):
                pixel, score = model(batch.to(device))
                if (
                    pixel.shape != (len(zs), 1, *gt.shape[-2:])
                    or score.shape != (len(zs),)
                    or not torch.isfinite(pixel).all()
                    or not torch.isfinite(score).all()
                ):
                    raise PredictionError("Invalid shape or nonfinite prediction outputs")
                p = pixel.float().sigmoid().cpu().numpy()[:, 0]
                logits = score.float().cpu().numpy()
                probability[zs] = p
                for i, z in enumerate(zs):
                    predicted = p[i] >= threshold
                    slices.append(
                        {
                            **identity,
                            "z": z,
                            "label": int(row["slice_labels"][z]),
                            "logit": float(logits[i]),
                            "changed_pixels": int(gt[z].sum()),
                            "predicted_pixels": int(predicted.sum()),
                            "intersection": int((predicted & gt[z]).sum()),
                        }
                    )
        predicted = probability >= threshold
        overlap = lesion.dice_iou(predicted, gt)
        fixed = lesion.dice_iou(probability >= cfg["pixel_threshold"], gt)
        inside = probability[gt]
        grid_predicted = [
            int(np.count_nonzero(probability >= t)) for t in cfg["pixel_threshold_grid"]
        ]
        grid_intersection = [
            int(np.count_nonzero(inside >= t)) for t in cfg["pixel_threshold_grid"]
        ]
        count = lesion.components(gt)[1]
        distance = _hd95(predicted, gt, row, cfg, count)
        sample = {
            **identity,
            "n_slices": len(image),
            "changed_voxels": int(gt.sum()),
            "predicted_voxels": int(predicted.sum()),
            "pixel_threshold": float(threshold),
            "dice": overlap["dice"],
            "iou": overlap["iou"],
            "dice_reason": overlap["reason"],
            "dice_fixed": fixed["dice"],
            "grid_predicted_voxels": grid_predicted,
            "grid_intersection": grid_intersection,
            "hd95_mm": distance["value"],
            "hd95_reason": distance["reason"],
            "gt_components": count,
        }
        regions = []
        if row["family"] in cfg["region_families"]:
            regions = _regions(probability, gt, cfg).assign(sample_id=row["sample_id"])
            regions = regions[REGION_COLUMNS].to_dict("records")
        return slices, sample, regions, predicted
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise PredictionError(f"Cannot predict sample {row.get('sample_id')}: {exc}") from exc


def _parquet(path: Path, table: pd.DataFrame) -> None:
    temporary = safe_path(path.parent, path.name + ".tmp")
    table.to_parquet(temporary, index=False)
    temporary.replace(path)


def _verified(output: Path, sid: str, entry: dict[str, Any]) -> bool:
    expected_names = {f"parts/{sid}.parquet", f"parts/{sid}.json", f"masks/{sid}.npz"}
    if not isinstance(entry.get("hashes"), dict) or set(entry["hashes"]) != expected_names:
        logging.warning("Recomputing prediction with incomplete artifact hashes: %s", sid)
        return False
    for name, expected in entry["hashes"].items():
        path = safe_path(output, name)
        if not path.is_file() or sha256(path) != expected:
            logging.warning("Recomputing prediction with missing or changed artifact: %s", path)
            return False
    return True


def predict_split(
    root: Path,
    run_id: str,
    split: str,
    cfg: dict[str, Any],
    *,
    device: str = "cuda",
    overwrite: bool = False,
    experiments_dir: str = "experiments",
    families: list[str] | None = None,
) -> dict[str, Any]:
    """Predict every matching split sample, resuming verified parts under frozen identities.

    ``families`` restricts validation prediction (for threshold selection); test always
    predicts every sample.
    """
    try:
        return _predict_split(
            root,
            run_id,
            split,
            cfg,
            device=device,
            overwrite=overwrite,
            experiments_dir=experiments_dir,
            families=families,
        )
    except PredictionError:
        raise
    except CalibrationError as exc:
        raise PredictionError(str(exc)) from exc
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ConfigError) as exc:
        raise PredictionError(f"Prediction failed for {run_id}/{split}: {exc}") from exc


def _predict_split(
    root: Path,
    run_id: str,
    split: str,
    cfg: dict[str, Any],
    *,
    device: str,
    overwrite: bool,
    experiments_dir: str,
    families: list[str] | None = None,
) -> dict[str, Any]:
    start = time.monotonic()
    if split not in ("val", "test"):
        raise PredictionError("split must be val or test")
    if families is not None:
        if split != "val":
            raise PredictionError("Only validation prediction may be restricted to families")
        if not families or len(set(families)) != len(families):
            raise PredictionError("families must be a non-empty list of distinct names")
        families = sorted(families)
    root = external_directory(root)
    model, resolved, identity = load_run(root, run_id, experiments_dir)
    run = resolved["runs"][resolved["run_name"]]
    base = external_directory(safe_path(root, f"{cfg['output_dir']}/{cfg['version']}"))
    output = safe_path(base, f"{split}/{run_id}")
    progress_path = safe_path(output, "progress.json")
    resumed = progress_path.exists()
    commit, dirty, git_reason = _git_revision()
    if split == "test":
        base.mkdir(parents=True, exist_ok=True)
        with safe_path(base, "test_access.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "time": datetime.now(UTC).isoformat(),
                        "run_id": run_id,
                        "checkpoint_sha256": identity["checkpoint_sha256"],
                        "git_commit": commit,
                        "git_dirty": dirty,
                        "resumed": resumed,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
        if overwrite:
            raise PredictionError("Test overwrite is forbidden")
        if safe_path(output, "manifest.json").exists():
            raise PredictionError("Completed test output cannot be rerun")
        version = calibration_config()["version"]
        calibration = safe_path(
            root, f"{experiments_dir}/calibration/{version}/{run_id}/calibration.json"
        )
        if not calibration.is_file():
            raise PredictionError("Missing calibration artifact before test access")
        threshold, threshold_hash = load_threshold(root, run_id, cfg, identity, experiments_dir)
    else:
        threshold, threshold_hash = float(cfg["pixel_threshold"]), None
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise PredictionError("Only CPU and CUDA devices are supported")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise PredictionError("CUDA requested but unavailable")
    cache_path = external_directory(Path(resolved["cache_path"]))
    cache_hash = sha256(safe_path(cache_path, "manifest.json"))
    if cache_hash != resolved["cache_manifest_sha256"]:
        raise PredictionError("Cache manifest hash mismatch")
    cache = DeltaCache(cache_path)
    rows = sorted(
        (
            r
            for r in cache.samples.values()
            if r["split"] == split
            and (families is None or r["family"] in families)
            and (run["modality"] == "both" or (r["dataset"] == "lidc") == (run["modality"] == "ct"))
        ),
        key=lambda r: r["sample_id"],
    )
    if not rows:
        raise PredictionError("No matching split samples")
    # Guard replacement against accidentally overlapping training or cache inputs.
    protected = [
        cache_path,
        safe_path(root, f"{experiments_dir}/{run_id}"),
        safe_path(root, f"{resolved['checkpoints_dir']}/{run_id}"),
    ]
    if any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise PredictionError("Prediction output and source directories must be disjoint")
    if overwrite and output.exists():
        # safe_path and external_directory above resolve and validate the exact target.
        shutil.rmtree(output)
    identity.update(
        {
            "cache_manifest_sha256": cache_hash,
            "predict_config_sha256": _digest(cfg),
            "split": split,
            "device": str(target),
            "families": families,
            "pixel_threshold": threshold,
            "pixel_threshold_sha256": threshold_hash,
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    progress = (
        _json(progress_path) if progress_path.exists() else {"identity": identity, "parts": {}}
    )
    if progress["identity"] != identity:
        raise PredictionError("Resume identity differs from frozen prediction inputs")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)
    model.to(target)
    for row in rows:
        sid = row["sample_id"]
        entry = progress["parts"].get(sid)
        if entry is not None and _verified(output, sid, entry):
            continue
        subject = cache.subjects[f"{row['dataset']}/{row['subject_id']}"]
        if subject["source"]["split"] != split:
            raise PredictionError(f"Subject/sample split mismatch: {sid}")
        image, mask = cache.sample(sid).reconstruct()
        slices, sample, regions, predicted = predict_sample(
            model, image, mask, row, run, cfg, device=target, threshold=threshold
        )
        names = [f"parts/{sid}.parquet", f"parts/{sid}.json", f"masks/{sid}.npz"]
        paths = [safe_path(output, name) for name in names]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
        with safe_path(paths[2].parent, paths[2].name + ".tmp").open("wb") as stream:
            np.savez_compressed(stream, bits=np.packbits(predicted), shape=predicted.shape)
        safe_path(paths[2].parent, paths[2].name + ".tmp").replace(paths[2])
        sample["pred_mask_sha256"] = sha256(paths[2])
        _parquet(paths[0], pd.DataFrame(slices))
        write_json(paths[1], {"sample": sample, "regions": regions})
        progress["parts"][sid] = {
            "hashes": {n: sha256(p) for n, p in zip(names, paths, strict=True)}
        }
        write_json(progress_path, progress)
        del image, mask, predicted
    slices, samples, regions = [], [], []
    for row in rows:
        sid = row["sample_id"]
        if not _verified(output, sid, progress["parts"][sid]):
            raise PredictionError(f"Part changed during assembly: {sid}")
        slices.append(pd.read_parquet(safe_path(output, f"parts/{sid}.parquet")))
        part = _json(safe_path(output, f"parts/{sid}.json"))
        samples.append(part["sample"])
        regions.extend(part["regions"])
    tables = {
        "slices": pd.concat(slices, ignore_index=True),
        "samples": pd.DataFrame(samples),
        "regions": pd.DataFrame(regions, columns=REGION_COLUMNS),
    }
    for name, table in tables.items():
        _parquet(safe_path(output, f"{name}.parquet"), table)
    manifest = {
        "schema": "medtamper.predictions/1",
        "version": cfg["version"],
        **identity,
        "git_commit": commit,
        "git_dirty": dirty,
        "git_commit_reason": git_reason,
        "software_versions": {
            p: importlib.metadata.version(p)
            for p in ("torch", "numpy", "pandas", "scipy", "medtamper")
        },
        "counts_per_family": dict(sorted(Counter(r["family"] for r in rows).items())),
        "counts": {name: len(table) for name, table in tables.items()},
        "wall_time_seconds": time.monotonic() - start,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(target)
        if target.type == "cuda"
        else None,
        "table_sha256": {name: sha256(safe_path(output, f"{name}.parquet")) for name in tables},
    }
    write_json(safe_path(output, "manifest.json"), manifest)
    return manifest
