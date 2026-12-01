"""Paired 2D + 5-slice detection fusion (D-029).

Per training seed, the 2D and 5-slice runs of that seed are scored with their own
frozen Platt maps. The fused slice probability is the validation-chosen rule (max or mean) of
the two, and the volume score is the frozen top-k mean. Fusion is detection only: pixel
localization and trust decisions stay with the component runs.
"""

from typing import Any

import numpy as np
import pandas as pd

from medtamper.calibration.fit import apply_map, topk_mean
from medtamper.evaluation.metrics import auroc
from medtamper.evaluation.stats import EvaluationError
from medtamper.evaluation.tables import SLICE_EDITS, Measure, _rank, _scopes, _slice_hit

RULES = ("max", "mean")
PAIRS = {"ct_fused": ("ct_2d", "ct_5"), "mri_fused": ("mri_2d", "mri_5")}
COMPARED = ("volume_auroc", "volume_auprc", "slice_hit_rate")
KEYS = ["sample_id", "dataset", "subject_id", "family", "modality", "z", "label"]


def frozen_k(calibrations: list[dict[str, Any]]) -> int:
    """The shared frozen top-k; component runs must agree on aggregator and k."""
    ks = set()
    for calibration in calibrations:
        volume, mapping = calibration["volume"], calibration["slice_calibration"]
        k = volume["k"]
        if volume["aggregator"] != "topk_mean" or type(k) is not int or k < 1:
            raise EvaluationError("Require the frozen top-k volume aggregator")
        if mapping.get("method") != "platt":
            raise EvaluationError("Require the frozen Platt map")
        ks.add(k)
    if len(ks) != 1:
        raise EvaluationError("Fused runs disagree on the frozen top-k")
    return ks.pop()


def calibrated(slices: pd.DataFrame, calibration: dict[str, Any], system: str) -> pd.DataFrame:
    """Apply a run's frozen Platt map, checking the selected pair's modality."""
    return calibrated_slices(slices, calibration, pair_modality(system))


def calibrated_slices(
    slices: pd.DataFrame, calibration: dict[str, Any], modality: str
) -> pd.DataFrame:
    """Slice identities with the run's frozen Platt probability ``p``."""
    absent = {*KEYS, "logit"} - set(slices)
    if absent:
        raise EvaluationError(f"Slices lack columns: {', '.join(sorted(absent))}")
    frame = slices[[*KEYS, "logit"]]
    if frame.empty or frame.isna().any().any() or frame.duplicated(["sample_id", "z"]).any():
        raise EvaluationError("Null or duplicate slice identities")
    allowed = ("ct", "mri") if modality == "both" else (modality,)
    if modality not in ("ct", "mri", "both") or not frame.modality.isin(allowed).all():
        raise EvaluationError(f"Expected {modality.upper()} volumes only")
    if (frame.dataset.map({"lidc": "ct", "msd": "mri"}) != frame.modality).any():
        raise EvaluationError("Dataset and modality disagree")
    if not frame.label.isin([0, 1]).all():
        raise EvaluationError("Slice labels must be binary")
    frame = frame.sort_values(["sample_id", "z"], kind="stable").reset_index(drop=True)
    # Validation fitting and test scoring both round logits to fp32 before the map.
    probability = apply_map(
        frame.logit.to_numpy(dtype=np.float32), calibration["slice_calibration"]
    )
    result = frame.drop(columns="logit").assign(p=probability)
    if "changed_voxels" in slices:
        sizes = slices[["sample_id", "z", "changed_voxels"]]
        result = result.merge(sizes, on=["sample_id", "z"], validate="one_to_one")
    return result


def combine(a: pd.DataFrame, b: pd.DataFrame, rule: str, system: str) -> pd.DataFrame:
    """Fuse two calibrated slice tables covering exactly the same slices."""
    if rule not in RULES:
        raise EvaluationError(f"Unknown fusion rule: {rule}")
    modality = pair_modality(system)
    if any((frame.modality != modality).any() for frame in (a, b)):
        raise EvaluationError(f"Expected {modality.upper()} volumes only")
    if ("changed_voxels" in a) != ("changed_voxels" in b):
        raise EvaluationError("Fused runs disagree on changed voxel counts")
    merged = a.merge(b, on=KEYS, how="outer", suffixes=("_a", "_b"), indicator=True)
    if (merged._merge != "both").any() or len(merged) != len(a) or len(a) != len(b):
        raise EvaluationError("Fused runs must score exactly the same slices")
    pair = merged[["p_a", "p_b"]].to_numpy(dtype=np.float64)
    p = pair.max(axis=1) if rule == "max" else pair.mean(axis=1)
    fused = merged[KEYS].assign(p=p)
    if "changed_voxels_a" in merged and "changed_voxels_b" in merged:
        if not merged.changed_voxels_a.equals(merged.changed_voxels_b):
            raise EvaluationError("Fused runs disagree on changed voxel counts")
        fused["changed_voxels"] = merged.changed_voxels_a
    return fused.sort_values(["sample_id", "z"], kind="stable").reset_index(drop=True)


def volume_frame(slices: pd.DataFrame, k: int) -> pd.DataFrame:
    """Top-k volume scores with the slice-hit fields of ``tables`` (lowest z on ties)."""
    ordered = slices.sort_values(["sample_id", "z"], kind="stable").reset_index(drop=True)
    groups = ordered.groupby("sample_id", sort=True)
    identity = groups[["dataset", "subject_id", "family", "modality"]].first()
    if (groups[["dataset", "subject_id", "family", "modality"]].nunique() != 1).any().any():
        raise EvaluationError("Inconsistent identity within a volume")
    top = ordered.loc[groups.p.idxmax(), ["sample_id", "label"]].set_index("sample_id").label
    volume = identity.assign(
        p=groups.p.apply(lambda p: topk_mean(p.to_numpy(), k)),
        top_slice_edited=top,
        edited_slices=groups.label.sum(),
    ).reset_index()
    if "changed_voxels" in ordered:
        if (groups.changed_voxels.nunique(dropna=False) != 1).any():
            raise EvaluationError("Inconsistent changed voxel counts within a volume")
        volume["changed_voxels"] = volume.sample_id.map(groups.changed_voxels.first())
    else:
        if ((volume.modality == "mri") & (volume.family == "lesion_removal")).any():
            raise EvaluationError("MRI removal measures require changed voxel counts")
        volume["changed_voxels"] = np.nan
    removal = (volume.modality == "mri") & (volume.family == "lesion_removal")
    counts = volume.loc[removal, "changed_voxels"]
    if counts.isna().any() or (counts < 0).any() or (counts % 1 != 0).any():
        raise EvaluationError("MRI removal measures require valid changed voxel counts")
    volume["label"] = (volume.family != "clean").astype(int)
    volume["patient"] = volume.dataset + "/" + volume.subject_id.astype(str)
    return volume


def system_inputs(
    parts: dict[str, pd.DataFrame], k: int, rule: str, system: str
) -> dict[str, dict[str, pd.DataFrame]]:
    """Volume and slice tables for both components and the fused system of one seed."""
    pair_modality(system)
    pair = PAIRS[system]
    if set(parts) != set(pair):
        raise EvaluationError(f"Fusion requires exactly {', '.join(pair)}")
    slices = {**parts, system: combine(parts[pair[0]], parts[pair[1]], rule, system)}
    result = {}
    for name, frame in slices.items():
        frame = frame.assign(patient=frame.dataset + "/" + frame.subject_id.astype(str))
        result[name] = {"volumes": volume_frame(frame, k), "slices": frame}
    return result


def fusion_measures(inputs: dict[str, pd.DataFrame], cfg: dict[str, Any]) -> list[Measure]:
    """Detection measures, identical for components and the fused system."""
    volumes, slices = inputs["volumes"], inputs["slices"]
    result = []
    for modality, group in volumes.groupby("modality", sort=True):
        for family, stratum, frame in _scopes(group, cfg):
            for metric in ("volume_auroc", "volume_auprc"):
                result.append(
                    Measure(
                        metric,
                        family,
                        stratum,
                        str(modality),
                        "platt",
                        frame,
                        lambda f, m=metric: _rank(f, m, "p"),
                    )
                )
            part = slices.loc[slices.sample_id.isin(frame.sample_id)]
            result.append(
                Measure(
                    "slice_auroc",
                    family,
                    stratum,
                    str(modality),
                    "platt",
                    part,
                    lambda f: _rank(f, "slice_auroc", "p"),
                )
            )
            if family in (*SLICE_EDITS, "overall", "volumetric", "trained"):
                result.append(
                    Measure(
                        "slice_hit_rate", family, stratum, str(modality), "platt", frame, _slice_hit
                    )
                )
    return result


def select_rule(seeds: dict[int, dict[str, pd.DataFrame]], k: int, system: str) -> dict[str, Any]:
    """Pick the rule with the higher seed-mean overall validation volume AUROC; ties go to mean."""
    if not seeds:
        raise EvaluationError("Rule selection needs at least one seed")
    pair_modality(system)
    pair = PAIRS[system]
    scores: dict[str, dict[str, float]] = {name: {} for name in (*pair, *RULES)}
    for seed, parts in sorted(seeds.items()):
        if set(parts) != set(pair):
            raise EvaluationError(f"Fusion requires exactly {', '.join(pair)}")
        for rule in RULES:
            fused = volume_frame(combine(parts[pair[0]], parts[pair[1]], rule, system), k)
            scores[rule][str(seed)] = _overall(fused)
        for name in pair:
            scores[name][str(seed)] = _overall(volume_frame(parts[name], k))
    means = {name: float(np.mean(list(values.values()))) for name, values in scores.items()}
    best = max(means[rule] for rule in RULES)
    rule = "mean" if means["mean"] == best else "max"
    return {
        "rule": rule,
        "criterion": (
            f"seed-mean validation volume AUROC over all {pair_modality(system).upper()} "
            "volumes; ties go to mean"
        ),
        "k": k,
        "volume_auroc": scores,
        "seed_mean_volume_auroc": means,
    }


def _overall(volume: pd.DataFrame) -> float:
    value = auroc(volume.label, volume.p)["value"]
    if value is None:
        raise EvaluationError("Validation volume AUROC undefined")
    return float(value)


def describe(identity: tuple[str, ...]) -> dict[str, Any]:
    """Descriptive columns of the fusion table."""
    metric, family, stratum, modality, method = identity
    return {
        "experiment": "E3-fusion",
        "metric": metric,
        "family": family,
        "stratum": stratum,
        "modality": modality,
        "method": method,
    }


def pair_modality(system: str) -> str:
    """Return the modality of a supported fusion pair."""
    if system not in PAIRS:
        raise EvaluationError(f"Unknown fusion system: {system}")
    return system.removesuffix("_fused")
