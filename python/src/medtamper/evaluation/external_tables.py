"""E8 external tables: CT-GAN (CT branch runs) and MedForge brain MRI (naive 2D runs).

CT-GAN follows the analysis rule fixed before any model saw it (D-027): scan and slice
AUROC (tampered vs untampered controls), label-point hit rate for FM and FB separately,
and Dice/IoU at each ground-truth level with level 1 primary. No region sensitivity or
HD95. MedForge reports image AUROC (real vs forged) and box localization, overall, per
operation and per editor. Every value comes from the run's frozen validation calibration.
"""

from typing import Any

import numpy as np
import pandas as pd

from medtamper.calibration.fit import apply_map, topk_mean
from medtamper.evaluation.stats import EvaluationError
from medtamper.evaluation.tables import Measure, _average, _rank, _undefined

CTGAN_STATES = ("tampered", "untampered_control")
POINT_TYPES = ("FM", "FB")
OPERATIONS = ("edit", "remove")


def _require(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    absent = columns - set(frame)
    if absent:
        raise EvaluationError(f"{name} lacks columns: {', '.join(sorted(absent))}")


def _platt(logits: pd.Series, calibration: dict[str, Any]) -> np.ndarray:
    mapping = calibration["slice_calibration"]
    if mapping.get("method") != "platt":
        raise EvaluationError("Require the frozen Platt map")
    # Validation fitting and every evaluation round logits to fp32 before the map.
    return apply_map(logits.to_numpy(dtype=np.float32), mapping)


def ctgan_inputs(
    tables: dict[str, pd.DataFrame], calibration: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """Validate one run's CT-GAN tables and attach frozen volume scores and clusters."""
    samples, slices, points = tables["samples"], tables["slices"], tables["points"]
    _require(
        samples,
        {"sample_id", "subject_id", "state", "gt_level", "dice", "iou", "changed_voxels"},
        "CT-GAN samples",
    )
    _require(slices, {"sample_id", "subject_id", "z", "label", "logit"}, "CT-GAN slices")
    _require(points, {"sample_id", "type", "probability_max", "mask_hit", "point_reason"}, "points")
    if not samples.state.isin(CTGAN_STATES).all():
        raise EvaluationError("CT-GAN metric rows must be tampered scans or untampered controls")
    levels = sorted(set(samples.gt_level))
    per_scan = samples.groupby("sample_id").gt_level.apply(lambda s: sorted(s.tolist()))
    if not levels or any(level != levels for level in per_scan):
        raise EvaluationError("Every CT-GAN scan needs the same ground-truth levels")
    if samples.duplicated(["sample_id", "gt_level"]).any():
        raise EvaluationError("Duplicate CT-GAN sample rows")
    if (
        set(slices.sample_id) != set(samples.sample_id)
        or slices.duplicated(["sample_id", "z"]).any()
    ):
        raise EvaluationError("CT-GAN slices must cover exactly the metric scans, once per z")
    volume_cfg = calibration["volume"]
    k = volume_cfg["k"]
    if volume_cfg["aggregator"] != "topk_mean" or type(k) is not int or k < 1:
        raise EvaluationError("Require the frozen top-k volume aggregator")
    slices = slices.sort_values(["sample_id", "z"], kind="stable").copy()
    slices["p_platt"] = _platt(slices.logit, calibration)
    scans = samples.loc[samples.gt_level == levels[0], ["sample_id", "subject_id", "state"]]
    volumes = scans.merge(
        slices.groupby("sample_id")
        .p_platt.apply(lambda p: topk_mean(p.to_numpy(), k))
        .rename("p_platt")
        .reset_index(),
        on="sample_id",
        validate="one_to_one",
    )
    volumes["label"] = (volumes.state == "tampered").astype(int)
    positive = slices.groupby("sample_id").label.max()
    if (positive.reindex(volumes.sample_id).to_numpy() != volumes.label.to_numpy()).any():
        raise EvaluationError("Slice labels disagree with CT-GAN scan states")
    patient = dict(zip(scans.sample_id, "lidc/" + scans.subject_id.astype(str), strict=True))
    for frame in (volumes, slices):
        frame["patient"] = frame.sample_id.map(patient)
    samples = samples.copy()
    samples["patient"] = samples.sample_id.map(patient)
    points = points.copy()
    # Scans without voxel ground truth enter only the point report, clustered by scan.
    points["patient"] = points.sample_id.map(patient).fillna("ctgan/" + points.sample_id)
    return {"volumes": volumes, "slices": slices, "samples": samples, "points": points}


def _hit_rate(frame: pd.DataFrame) -> dict[str, Any]:
    available = frame.loc[frame.probability_max.notna()]
    unavailable = int(len(frame) - len(available))
    if available.empty:
        return {**_undefined("no label point inside the volume"), "n_unavailable": unavailable}
    rate = float(available.mask_hit.astype(bool).mean())
    return {"value": rate, "reason": None, "n_unavailable": unavailable}


def ctgan_measures(inputs: dict[str, pd.DataFrame], cfg: dict[str, Any]) -> list[Measure]:
    """Pre-registered CT-GAN measures (D-027)."""
    result = [
        Measure(
            "scan_auroc",
            "ctgan",
            "all",
            "ct",
            "platt",
            inputs["volumes"],
            lambda f: _rank(f, "scan_auroc", "p_platt"),
        ),
        Measure(
            "slice_auroc",
            "ctgan",
            "all",
            "ct",
            "platt",
            inputs["slices"],
            lambda f: _rank(f, "slice_auroc", "p_platt"),
        ),
    ]
    samples = inputs["samples"]
    for level in sorted(set(samples.gt_level)):
        tampered = samples.loc[(samples.gt_level == level) & (samples.state == "tampered")]
        for column in ("dice", "iou"):
            result.append(
                Measure(
                    column,
                    "ctgan",
                    f"level_{int(level)}",
                    "ct",
                    "platt",
                    tampered,
                    lambda f, c=column: _average(f, c),
                )
            )
    points = inputs["points"]
    for kind in POINT_TYPES:
        result.append(
            Measure(
                "point_hit_rate",
                "ctgan",
                kind,
                "ct",
                "platt",
                points.loc[points.type == kind],
                _hit_rate,
            )
        )
    return result


def medforge_inputs(images: pd.DataFrame, calibration: dict[str, Any]) -> pd.DataFrame:
    """Validate one run's MedForge image table and attach Platt scores and clusters."""
    _require(
        images,
        {
            "sample_id",
            "kind",
            "label",
            "source",
            "editor",
            "operation",
            "logit",
            "box_iou",
            "peak_in_box",
        },
        "MedForge images",
    )
    if images.sample_id.duplicated().any() or not images.kind.isin(("real", "fake")).all():
        raise EvaluationError("Duplicate MedForge images or unknown kind")
    if (images.label != (images.kind == "fake").astype(int)).any():
        raise EvaluationError("MedForge labels disagree with image kind")
    fakes = images.loc[images.kind == "fake"]
    if (
        not fakes.operation.isin(OPERATIONS).all()
        or fakes.editor.isna().any()
        or fakes.box_iou.isna().any()
        or fakes.peak_in_box.isna().any()
    ):
        raise EvaluationError("Every forgery needs an operation, an editor and box metrics")
    reals = set(images.loc[images.kind == "real", "sample_id"])
    if not set(fakes.source) <= reals:
        raise EvaluationError("A forgery source is missing from the real images")
    frame = images.copy()
    frame["p_platt"] = _platt(frame.logit, calibration)
    frame["patient"] = "medforge/" + frame.source.astype(str)
    return frame


def _mean(column: str) -> Any:
    def statistic(frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return _undefined("no eligible samples")
        return {"value": float(frame[column].astype(float).mean()), "reason": None}

    return statistic


def medforge_measures(frame: pd.DataFrame, cfg: dict[str, Any]) -> list[Measure]:
    """Image AUROC and box localization, overall, per operation and per editor."""
    reals, fakes = frame.loc[frame.kind == "real"], frame.loc[frame.kind == "fake"]
    scopes = [("all", fakes)]
    scopes += [(f"operation={op}", fakes.loc[fakes.operation == op]) for op in OPERATIONS]
    scopes += [
        (f"editor={editor}", fakes.loc[fakes.editor == editor])
        for editor in sorted(fakes.editor.unique())
    ]
    result = []
    for stratum, forged in scopes:
        result.append(
            Measure(
                "image_auroc",
                "medforge",
                stratum,
                "mri",
                "platt",
                pd.concat([reals, forged]),
                lambda f: _rank(f, "image_auroc", "p_platt"),
            )
        )
        for metric, column in (("box_iou", "box_iou"), ("peak_in_box_rate", "peak_in_box")):
            result.append(
                Measure(metric, "medforge", stratum, "mri", "platt", forged, _mean(column))
            )
    return result


def describe(identity: tuple[str, ...]) -> dict[str, Any]:
    """Descriptive columns shared by both E8 tables."""
    metric, family, stratum, modality, method = identity
    return {
        "experiment": "E8",
        "dataset": family,
        "metric": metric,
        "stratum": stratum,
        "modality": modality,
        "method": method,
    }
