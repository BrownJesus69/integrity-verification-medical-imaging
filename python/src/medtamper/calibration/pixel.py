"""Validation-chosen pixel mask threshold per run (D-028), frozen before test access.

The rule: over validation volumes with changed voxels in the configured trained local
families, pick the grid value with the highest mean per-volume Dice. Ties go to the value
closest to the pre-registered threshold, then to the lower value. The artifact lives beside,
not inside, ``calibration.json``, whose closed schema the Rust reader enforces.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from medtamper.calibration import CalibrationError
from medtamper.data.cache import external_directory, safe_path, sha256, write_json

SCHEMA = "medtamper.pixel-threshold/1"
GRID_COLUMNS = ("grid_predicted_voxels", "grid_intersection")


def config_digest(cfg: dict[str, Any]) -> str:
    """Digest of the prediction settings, identical to the prediction identity's."""
    return hashlib.sha256(
        json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def artifact_path(root: Path, run_id: str, cfg: dict[str, Any], experiments_dir: str) -> Path:
    """Location of one run's threshold artifact under the data root."""
    if "/" in run_id or "\\" in run_id:
        raise CalibrationError("run_id must be one path component")
    return safe_path(
        root, f"{experiments_dir}/pixel_threshold/{cfg['version']}/{run_id}/pixel_threshold.json"
    )


def dice_curve(samples: pd.DataFrame, grid: list[float]) -> np.ndarray:
    """Per-volume Dice at every grid value, shape (volumes, grid)."""
    absent = {"changed_voxels", *GRID_COLUMNS} - set(samples)
    if absent:
        raise CalibrationError(f"Samples lack columns: {', '.join(sorted(absent))}")
    predicted = np.array(samples.grid_predicted_voxels.tolist(), dtype=np.int64)
    intersection = np.array(samples.grid_intersection.tolist(), dtype=np.int64)
    changed = samples.changed_voxels.to_numpy(dtype=np.int64)[:, None]
    if predicted.shape != (len(samples), len(grid)) or intersection.shape != predicted.shape:
        raise CalibrationError("Grid counts do not match the configured threshold grid")
    if (
        (intersection < 0).any()
        or (intersection > predicted).any()
        or (intersection > changed).any()
        or (np.diff(predicted, axis=1) > 0).any()
        or (np.diff(intersection, axis=1) > 0).any()
    ):
        raise CalibrationError("Inconsistent grid counts")
    if (changed <= 0).any():
        raise CalibrationError("Dice curve requires volumes with changed voxels")
    return 2 * intersection / (predicted + changed)


def select_threshold(samples: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply the D-028 rule to one run's validation sample table."""
    grid = [float(v) for v in cfg["pixel_threshold_grid"]]
    families = list(cfg["pixel_threshold_families"])
    fixed = float(cfg["pixel_threshold"])
    if "family" not in samples or "split" not in samples or (samples.split != "val").any():
        raise CalibrationError("Threshold selection requires validation samples")
    eligible = samples.loc[samples.family.isin(families) & (samples.changed_voxels > 0)]
    missing = sorted(set(families) - set(eligible.family))
    if missing:
        raise CalibrationError(f"No eligible validation volumes for: {', '.join(missing)}")
    curve = dice_curve(eligible, grid)
    mean = curve.mean(axis=0)
    best = mean.max()
    # Exact ties only: equal means come from identical count vectors.
    tied = [i for i, value in enumerate(mean) if value == best]
    index = min(tied, key=lambda i: (abs(grid[i] - fixed), grid[i]))
    per_family = {
        family: [float(v) for v in curve[(eligible.family == family).to_numpy()].mean(axis=0)]
        for family in families
    }
    return {
        "threshold": grid[index],
        "mean_dice": float(mean[index]),
        "mean_dice_at_fixed": float(mean[grid.index(fixed)]),
        "fixed_threshold": fixed,
        "grid": grid,
        "families": families,
        "curve_mean_dice": [float(v) for v in mean],
        "curve_per_family": per_family,
        "n_volumes": len(eligible),
        "n_volumes_per_family": {f: int((eligible.family == f).sum()) for f in families},
    }


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CalibrationError(f"Expected JSON object: {path}")
    return value


def write_selection(
    root: Path, run_id: str, cfg: dict[str, Any], experiments_dir: str = "experiments"
) -> dict[str, Any]:
    """Select from verified validation predictions and publish the frozen artifact once."""
    root = external_directory(root)
    predictions = safe_path(root, f"{cfg['output_dir']}/{cfg['version']}/val/{run_id}")
    manifest_path = safe_path(predictions, "manifest.json")
    if not manifest_path.is_file():
        raise CalibrationError(f"Missing validation predictions for {run_id}")
    manifest = _read(manifest_path)
    samples_path = safe_path(predictions, "samples.parquet")
    digest = sha256(samples_path)
    if (
        manifest.get("schema") != "medtamper.predictions/1"
        or manifest.get("run_id") != run_id
        or manifest.get("split") != "val"
        or manifest.get("version") != cfg["version"]
        or manifest.get("predict_config_sha256") != config_digest(cfg)
        or manifest.get("table_sha256", {}).get("samples") != digest
    ):
        raise CalibrationError(f"Validation prediction identity mismatch: {run_id}")
    families = manifest.get("families")
    if families is not None and not set(cfg["pixel_threshold_families"]) <= set(families):
        raise CalibrationError("Validation predictions omit a selection family")
    target = artifact_path(root, run_id, cfg, experiments_dir)
    if target.exists():
        raise CalibrationError(f"Pixel threshold already frozen: {target}")
    selection = select_threshold(pd.read_parquet(samples_path), cfg)
    artifact = {
        "schema": SCHEMA,
        "run_id": run_id,
        "version": cfg["version"],
        "predict_config_sha256": config_digest(cfg),
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "run_config_sha256": manifest["run_config_sha256"],
        "validation_samples_sha256": digest,
        "validation_manifest_sha256": sha256(manifest_path),
        "git_commit": manifest.get("git_commit"),
        "git_dirty": manifest.get("git_dirty"),
        **selection,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, artifact)
    return artifact


def load_threshold(
    root: Path,
    run_id: str,
    cfg: dict[str, Any],
    identity: dict[str, Any],
    experiments_dir: str = "experiments",
) -> tuple[float, str]:
    """Return a run's frozen threshold and artifact hash after checking its identity."""
    path = artifact_path(root, run_id, cfg, experiments_dir)
    if not path.is_file():
        raise CalibrationError(f"Missing frozen pixel threshold for {run_id}")
    artifact = _read(path)
    if (
        artifact.get("schema") != SCHEMA
        or artifact.get("run_id") != run_id
        or artifact.get("version") != cfg["version"]
        or artifact.get("predict_config_sha256") != config_digest(cfg)
        or artifact.get("checkpoint_sha256") != identity["checkpoint_sha256"]
        or artifact.get("run_config_sha256") != identity["run_config_sha256"]
        or artifact.get("threshold") not in cfg["pixel_threshold_grid"]
    ):
        raise CalibrationError(f"Pixel threshold identity mismatch: {run_id}")
    return float(artifact["threshold"]), sha256(path)
