"""Frozen Platt seed ensembles with paired patient uncertainty, detection only.

Every interval restarts the bootstrap generator from the configured seed, so evaluating
measures in worker processes returns exactly the serial values.
"""

from concurrent.futures import ProcessPoolExecutor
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
        # One grouping pass per draw; groups keep the draw's row order, as boolean masks did.
        sides = dict(iter(sample.groupby("side", sort=False)))
        empty = sample.iloc[:0]
        value = ensemble.statistic(sides.get("ensemble", empty))["value"]
        values = [
            single.statistic(sides.get(str(seed), empty))["value"]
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


_FRAMES: dict[str, Any] = {}


def _initialize(
    averaged: dict[str, pd.DataFrame],
    single_frames: dict[int, dict[str, pd.DataFrame]],
    cfg: dict[str, Any],
) -> None:
    """Build one configuration's measures once per process; tasks carry identities only."""
    _FRAMES.clear()
    _FRAMES["cfg"] = cfg
    _FRAMES["ensemble"] = {m.identity(): m for m in fusion.fusion_measures(averaged, cfg)}
    _FRAMES["singles"] = {
        seed: {m.identity(): m for m in fusion.fusion_measures(frames, cfg)}
        for seed, frames in single_frames.items()
    }


def _evaluate(task: tuple[str, tuple[str, ...]]) -> dict[str, Any]:
    kind, identity = task
    try:
        measure, cfg = _FRAMES["ensemble"][identity], _FRAMES["cfg"]
        if kind == "point":
            return interval(measure.frame, measure.statistic, cfg)
        singles = {seed: entries[identity] for seed, entries in _FRAMES["singles"].items()}
        return paired_difference(measure, singles, cfg)
    except Exception as exc:
        raise EvaluationError(f"Ensemble measure {identity} ({kind}) failed: {exc}") from exc


def _results(
    tasks: list[tuple[str, tuple[str, ...]]],
    initargs: tuple[Any, ...],
    workers: int,
) -> list[dict[str, Any]]:
    if workers == 1:
        _initialize(*initargs)
        try:
            return [_evaluate(task) for task in tasks]
        finally:
            _FRAMES.clear()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_initialize, initargs=initargs
    ) as pool:
        futures = [pool.submit(_evaluate, task) for task in tasks]
        results = []
        for future in futures:
            try:
                results.append(future.result())
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise
        return results


def build_tables(
    jobs: dict[tuple[str, int], Predictions],
    training: dict[str, Any],
    cfg: dict[str, Any],
    *,
    workers: int = 1,
) -> dict[str, pd.DataFrame]:
    """Report per-configuration ensemble intervals and paired seed-mean differences.

    ``workers`` > 1 evaluates the bootstrap intervals in that many processes, one
    configuration at a time; values are identical to the serial run.
    """
    if type(workers) is not int or workers < 1:
        raise EvaluationError("workers must be an integer >= 1")
    points, comparisons = [], []
    for name in training["matrix"]["runs"]:
        seeds = {seed: prediction for (run, seed), prediction in jobs.items() if run == name}
        if set(seeds) != set(training["matrix"]["seeds"]):
            raise EvaluationError(f"Incomplete ensemble seeds: {name}")
        averaged, single_frames = prepare(seeds, training["runs"][name]["modality"])
        singles = {
            seed: {m.identity() for m in fusion.fusion_measures(frames, cfg)}
            for seed, frames in single_frames.items()
        }
        measures = fusion.fusion_measures(averaged, cfg)
        for measure in measures:
            if any(measure.identity() not in entries for entries in singles.values()):
                raise EvaluationError(f"Missing single-seed measure: {measure.identity()}")
        descriptions = [
            {
                **fusion.describe(measure.identity()),
                "experiment": "E3-ensemble",
                "run": name,
                "n_seeds": len(seeds),
                "n_samples": measure.frame.sample_id.nunique(),
            }
            for measure in measures
        ]
        identities = [measure.identity() for measure in measures]
        del measures, singles
        tasks = [(kind, identity) for identity in identities for kind in ("point", "paired")]
        results = _results(tasks, (averaged, single_frames, cfg), workers)
        for index, description in enumerate(descriptions):
            point, paired = results[2 * index], results[2 * index + 1]
            n_samples = description.pop("n_samples")
            points.append({**description, "n_samples": n_samples, **point})
            comparisons.append({**description, **paired})
    return {
        "ensemble_per_config": pd.DataFrame(points, dtype=object),
        "ensemble_vs_single": pd.DataFrame(comparisons, dtype=object),
    }
