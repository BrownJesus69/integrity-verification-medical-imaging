"""Frozen Platt seed ensembles with paired patient uncertainty, detection only."""

from typing import Any

import numpy as np
import pandas as pd

from medtamper.evaluation import fusion
from medtamper.evaluation.stats import EvaluationError
from medtamper.evaluation.tables import Measure, Predictions, interval


def prepare(
    seeds: dict[int, Predictions], modality: str
) -> tuple[dict[str, pd.DataFrame], dict[int, dict[str, pd.DataFrame]]]:
    """Mean three calibrated slice probabilities, requiring identical slices and frozen k."""
    if len(seeds) != 3:
        raise EvaluationError("A seed ensemble requires exactly three seeds")
    k = fusion.frozen_k([prediction.calibration for prediction in seeds.values()])
    slices = {
        seed: fusion.calibrated_slices(prediction.slices, prediction.calibration, modality)
        for seed, prediction in sorted(seeds.items())
    }
    first = next(iter(slices.values()))
    for frame in slices.values():
        if not first[fusion.KEYS].equals(frame[fusion.KEYS]):
            raise EvaluationError("Ensemble seeds must score exactly the same slices")
        if ("changed_voxels" in first) != ("changed_voxels" in frame) or (
            "changed_voxels" in first and not first.changed_voxels.equals(frame.changed_voxels)
        ):
            raise EvaluationError("Ensemble seeds disagree on changed voxel counts")
    averaged = first.assign(p=np.mean([frame.p.to_numpy() for frame in slices.values()], axis=0))

    def frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        frame = frame.assign(patient=frame.dataset + "/" + frame.subject_id.astype(str))
        return {"slices": frame, "volumes": fusion.volume_frame(frame, k)}

    return frames(averaged), {seed: frames(frame) for seed, frame in slices.items()}


def paired_difference(
    ensemble: Measure, singles: dict[int, Measure], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Bootstrap ensemble minus seed-mean statistic using one shared patient draw."""
    if len(singles) != 3:
        raise EvaluationError("A paired ensemble comparison requires three seeds")
    if any(single.identity() != ensemble.identity() for single in singles.values()):
        raise EvaluationError("Ensemble comparison measure identities differ")
    common = set.intersection(
        set(ensemble.frame.patient), *(set(m.frame.patient) for m in singles.values())
    )
    pieces = [ensemble.frame.loc[ensemble.frame.patient.isin(common)].assign(side="ensemble")]
    pieces.extend(
        single.frame.loc[single.frame.patient.isin(common)].assign(side=str(seed))
        for seed, single in sorted(singles.items())
    )
    frame = pd.concat(pieces, ignore_index=True)
    draws: list[float] = []

    def difference(sample: pd.DataFrame) -> dict[str, Any]:
        value = ensemble.statistic(sample.loc[sample.side == "ensemble"])["value"]
        values = [
            single.statistic(sample.loc[sample.side == str(seed)])["value"]
            for seed, single in sorted(singles.items())
        ]
        if value is None or any(v is None for v in values):
            return {"value": None, "reason": "paired statistic undefined"}
        delta = float(value - np.mean(values))
        draws.append(delta)
        return {"value": delta, "reason": None}

    result = interval(frame, difference, cfg)
    # interval evaluates the point after bootstrap_ci; neither point is a replicate.
    valid = draws[: result["n_valid"]]
    result["fraction_ensemble_gt_single"] = float(np.mean(np.asarray(valid) > 0)) if valid else None
    result["n_seeds"] = len(singles)
    return result


def build_tables(
    jobs: dict[tuple[str, int], Predictions], training: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """Report per-configuration ensemble intervals and paired seed-mean differences."""
    points, comparisons = [], []
    for name in training["matrix"]["runs"]:
        seeds = {seed: prediction for (run, seed), prediction in jobs.items() if run == name}
        if set(seeds) != set(training["matrix"]["seeds"]):
            raise EvaluationError(f"Incomplete ensemble seeds: {name}")
        averaged, single_frames = prepare(seeds, training["runs"][name]["modality"])
        singles = {
            seed: {m.identity(): m for m in fusion.fusion_measures(frames, cfg)}
            for seed, frames in single_frames.items()
        }
        for measure in fusion.fusion_measures(averaged, cfg):
            identity = measure.identity()
            description = {**fusion.describe(identity), "experiment": "E3-ensemble", "run": name}
            points.append(
                {
                    **description,
                    "n_seeds": len(seeds),
                    "n_samples": measure.frame.sample_id.nunique(),
                    **interval(measure.frame, measure.statistic, cfg),
                }
            )
            comparisons.append(
                {
                    **description,
                    **paired_difference(
                        measure, {s: entries[identity] for s, entries in singles.items()}, cfg
                    ),
                }
            )
    return {
        "ensemble_per_config": pd.DataFrame(points, dtype=object),
        "ensemble_vs_single": pd.DataFrame(comparisons, dtype=object),
    }
