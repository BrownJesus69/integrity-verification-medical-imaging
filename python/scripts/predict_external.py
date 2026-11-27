"""Run frozen calibrated CT models on a verified external CT-GAN cache."""

import argparse
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from medtamper.config import (  # noqa: E402
    ConfigError,
    calibration_config,
    data_root,
    predict_config,
    train_config,
)
from medtamper.data.cache import external_directory, safe_path, sha256, write_json  # noqa: E402
from medtamper.evaluation.predict import (  # noqa: E402
    REGION_COLUMNS,
    PredictionError,
    load_run,
    predict_sample,
    sample_inputs,
)
from medtamper.external.ctgan import (  # noqa: E402
    CTGANError,
    config,
    digest,
    tolerance_box,
    verify_cache,
)


def point_predictions(
    model: torch.nn.Module,
    image: np.ndarray,
    meta: dict[str, Any],
    row: dict[str, Any],
    run: dict[str, Any],
    cfg: dict[str, Any],
    tolerance: dict[str, int],
    device: str,
) -> list[dict[str, Any]]:
    """Stream sigmoid maxima in tolerance boxes, preserving unavailable point coordinates."""
    points = meta["label_voxels"]
    boxes = [
        tolerance_box(p["voxel"], image.shape, tolerance) if p["voxel"] else None for p in points
    ]
    maxima: list[float | None] = [None] * len(points)
    with torch.inference_mode():
        for zs, batch in sample_inputs(image, row, run, cfg["batch_size"]):
            pixel, _ = model(batch.to(device))
            if pixel.shape != (len(zs), 1, *image.shape[-2:]) or not torch.isfinite(pixel).all():
                raise PredictionError("Invalid point prediction logits")
            probability = pixel.float().sigmoid().cpu().numpy()[:, 0]
            for i, box in enumerate(boxes):
                if box is None:
                    continue
                indices = [j for j, z in enumerate(zs) if box[0].start <= z < box[0].stop]
                if indices:
                    value = float(probability[indices, box[1], box[2]].max())
                    maxima[i] = max(maxima[i], value) if maxima[i] is not None else value
    return [
        {
            "sample_id": row["sample_id"],
            "state": meta["state"],
            **point,
            "probability_max": value,
            "mask_hit": value >= 0.5 if value is not None else None,
            "point_reason": None if value is not None else "Label coordinate outside volume",
            "alignment_verified": meta["alignment_verified"],
        }
        for point, value in zip(points, maxima, strict=True)
    ]


def predict_external(
    root: Path,
    run_id: str,
    cfg: dict[str, Any],
    external_cfg: dict[str, Any],
    *,
    device: str = "cpu",
    experiments_dir: str = "experiments",
) -> dict[str, Any]:
    """Verify cache, log access, enforce calibration, and publish immutable prediction tables."""
    root = external_directory(root)
    model, resolved, identity = load_run(root, run_id, experiments_dir)
    run = resolved["runs"][resolved["run_name"]]
    if run["modality"] != "ct":
        raise PredictionError("External CT-GAN prediction requires a CT run")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise PredictionError("Requested prediction device unavailable")
    if cfg["pixel_threshold"] != 0.5:
        raise PredictionError("External mask threshold must be 0.5")
    base = external_directory(safe_path(root, f"{cfg['output_dir']}/{cfg['version']}"))
    output = safe_path(base, f"external_ctgan/{run_id}")
    cache = external_directory(
        safe_path(root, f"{external_cfg['out_dir']}/{external_cfg['version']}")
    )
    protected = [
        cache,
        safe_path(root, f"{experiments_dir}/{run_id}"),
        safe_path(root, f"{resolved['checkpoints_dir']}/{run_id}"),
        safe_path(root, "raw"),
    ]
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise PredictionError("External prediction output overlaps protected inputs")
    base.mkdir(parents=True, exist_ok=True)
    with (base / "external_access.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "time": datetime.now(UTC).isoformat(),
                    **identity,
                    "dataset": "ctgan",
                    "device": device,
                }
            )
            + "\n"
        )
    if (output / "manifest.json").exists():
        raise PredictionError("Completed external output cannot be rerun")
    version = calibration_config()["version"]
    calibration = safe_path(
        root, f"{experiments_dir}/calibration/{version}/{run_id}/calibration.json"
    )
    if not calibration.is_file():
        raise PredictionError("Missing calibration artifact before external test access")
    manifest = verify_cache(cache)
    if manifest["config_sha256"] != digest(external_cfg):
        raise PredictionError("External configuration differs from cache")
    external_hash = sha256(cache / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model.to(device).float().eval()
    slices, samples, regions, points = [], [], [], []
    for entry in manifest["scans"]:
        folder = safe_path(cache, entry["key"])
        meta = json.loads((folder / "meta.json").read_text())
        image = np.load(folder / "image.npy", mmap_mode="r", allow_pickle=False)
        row = {
            "sample_id": entry["key"],
            "dataset": "ctgan",
            "modality": "ct",
            "subject_id": meta["source_patient"],
            "split": "test",
            "family": "ctgan",
            "held_out": True,
            "spacing": meta["spacing"][::-1],
        }
        # The shared predictor expects x,y,z spacing; external metadata records z,y,x.
        if meta["eligible_metrics"]:
            mask = np.load(folder / "mask.npy", mmap_mode="r", allow_pickle=False)
            row["slice_labels"] = (mask >= 1).any(axis=(1, 2)).astype(int).tolist()
            metrics_cfg = {**cfg, "region_families": ["ctgan"], "hd95_families": ["ctgan"]}
            for level, threshold in enumerate(manifest["hu_thresholds"], 1):
                sl, sample, regs, predicted = predict_sample(
                    model, image, mask >= level, row, run, metrics_cfg, device=device
                )
                if level == 1:
                    slices.extend({**slice_row, "gt_level": 1} for slice_row in sl)
                samples.append(
                    {**sample, "state": meta["state"], "gt_level": level, "hu_threshold": threshold}
                )
                regions.extend({**region, "gt_level": level} for region in regs)
                del predicted
            del mask
        points.extend(
            point_predictions(model, image, meta, row, run, cfg, manifest["tolerance"], device)
        )
        del image
    tables = {
        "slices": pd.DataFrame(slices),
        "samples": pd.DataFrame(samples),
        "regions": pd.DataFrame(regions, columns=[*REGION_COLUMNS, "gt_level"]),
        "points": pd.DataFrame(points),
    }
    for name, table in tables.items():
        temporary = safe_path(output, f"{name}.parquet.tmp")
        table.to_parquet(temporary, index=False)
        temporary.replace(output / f"{name}.parquet")
    if sha256(cache / "manifest.json") != external_hash:
        raise PredictionError("External manifest changed during prediction")
    result = {
        "schema": "medtamper.predictions/1",
        **identity,
        "external_manifest_sha256": external_hash,
        "predict_config_sha256": digest(cfg),
        "calibration_sha256": sha256(calibration),
        "dataset": "ctgan",
        "split": "test",
        "version": cfg["version"],
        "device": device,
        "hu_thresholds": manifest["hu_thresholds"],
        "primary_gt_level": 1,
        "gt_interpretation": (
            "Level 1 is primary; higher levels are pre-registered sensitivity analyses"
        ),
        "counts": {k: len(v) for k, v in tables.items()},
        "table_sha256": {k: sha256(output / f"{k}.parquet") for k in tables},
    }
    write_json(output / "manifest.json", result)
    return result


def main() -> int:
    """Predict a single frozen CT run, refusing replacement of completed external outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset", choices=("ctgan",), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    try:
        result = predict_external(
            data_root(),
            args.run_id,
            predict_config(),
            config(),
            device=args.device,
            experiments_dir=train_config()["experiments_dir"],
        )
        logging.info("External prediction counts: %s", result["counts"])
    except (CTGANError, ConfigError, PredictionError, OSError, ValueError, KeyError) as exc:
        logging.error("External prediction failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
