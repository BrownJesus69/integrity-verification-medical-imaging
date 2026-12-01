"""Frozen-map evaluation tables from scalar predictions, with patient uncertainty."""

from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from medtamper.calibration.fit import apply_map, states
from medtamper.calibration.run import volumes
from medtamper.evaluation.calibration_metrics import band_metrics, probability_metrics
from medtamper.evaluation.detection import auprc, risk_at_coverage
from medtamper.evaluation.lesion import aggregate_regions, sensitivity_at_fp
from medtamper.evaluation.metrics import auroc
from medtamper.evaluation.stats import EvaluationError, bootstrap_ci

METHODS = ("none", "temperature", "platt", "isotonic")
HELD = ("inpaint", "lesion_removal")
VOLUMETRIC = (
    "copy_move",
    "lesion_insertion",
    "slice_delete",
    "slice_duplicate",
    "slice_reorder",
    "slice_substitute",
)
# Slice-structure edits mark whole slices: scored by the flagged slice, never by pixels (D-028).
SLICE_EDITS = ("slice_delete", "slice_duplicate", "slice_reorder", "slice_substitute")
# Dice and IoU at the run's validation-chosen threshold, and Dice at the pre-registered 0.5.
OVERLAP = ("dice", "iou", "dice_fixed")
COMPARED = ("dice", "iou", "volume_auroc", "volume_auprc", "slice_hit_rate")
type Statistic = Callable[[pd.DataFrame], dict[str, Any]]


@dataclass
class Predictions:
    """One completed run's loaded scalar tables and validation-fitted artifacts."""

    slices: pd.DataFrame
    samples: pd.DataFrame
    regions: pd.DataFrame
    calibration: dict[str, Any]
    report: dict[str, Any]


@dataclass
class Measure:
    """A named statistic, its eligible rows, and its reporting stratum."""

    metric: str
    family: str
    stratum: str
    modality: str
    method: str
    frame: pd.DataFrame
    statistic: Statistic

    def identity(self) -> tuple[str, ...]:
        """Return the stable key shared across runs and seeds."""
        return self.metric, self.family, self.stratum, self.modality, self.method


def _undefined(reason: str) -> dict[str, Any]:
    return {"value": None, "reason": reason}


def prepare(predictions: Predictions) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply saved maps and top-k aggregation, never fitting on evaluation inputs."""
    slices = predictions.slices.sort_values(["sample_id", "z"], kind="stable").copy()
    samples = predictions.samples
    identity = ["sample_id", "dataset", "subject_id", "family", "modality"]
    if (
        samples.empty
        or samples.sample_id.duplicated().any()
        or slices.duplicated(["sample_id", "z"]).any()
        or set(slices.sample_id) != set(samples.sample_id)
        or samples[identity].isna().any().any()
    ):
        raise EvaluationError("Missing or duplicate sample/slice identities")
    joined = (
        slices[identity]
        .drop_duplicates()
        .merge(
            samples[identity], on="sample_id", suffixes=("_slice", "_sample"), validate="one_to_one"
        )
    )
    if any((joined[f"{c}_slice"] != joined[f"{c}_sample"]).any() for c in identity[1:]):
        raise EvaluationError("Slice/sample identity mismatch")
    if (
        not slices.label.isin([0, 1]).all()
        or ((slices.family == "clean") & (slices.label != 0)).any()
        or not samples.modality.isin(["ct", "mri"]).all()
        or not samples.dataset.isin(["lidc", "msd"]).all()
        or (samples.dataset.map({"lidc": "ct", "msd": "mri"}) != samples.modality).any()
        or (samples.changed_voxels < 0).any()
    ):
        raise EvaluationError("Invalid labels, modality or changed voxel counts")
    if "dice_fixed" not in samples:
        raise EvaluationError("Predictions lack Dice at the pre-registered threshold")
    for column in (*OVERLAP, "hd95_mm"):
        values = samples[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise EvaluationError(f"Invalid localization values: {column}")
        if column != "hd95_mm" and (values > 1).any():
            raise EvaluationError(f"Overlap values outside [0, 1]: {column}")
    artifact = predictions.calibration
    volume_cfg = artifact["volume"]
    if volume_cfg["aggregator"] != "topk_mean":
        raise EvaluationError("Unsupported frozen volume aggregator")
    k = volume_cfg["k"]
    if type(k) is not int or k < 1 or artifact["slice_calibration"]["method"] != "platt":
        raise EvaluationError("Require positive frozen k and primary Platt map")
    for method in METHODS:
        mapping = predictions.report["fitted"][method]["slice_calibration"]
        if mapping["method"] != method:
            raise EvaluationError(f"Calibration method mismatch: {method}")
        if method == "platt" and mapping != artifact["slice_calibration"]:
            raise EvaluationError("Primary calibration and report maps disagree")
        # Validation fitting rounds logits to fp32 before applying maps.
        slices[f"p_{method}"] = apply_map(slices.logit.to_numpy(dtype=np.float32), mapping)
    volume = volumes(slices, list(METHODS), [k])
    for method in METHODS:
        volume[f"p_{method}"] = volume.pop(f"score_{method}_topk_mean_{k}")
        band = (
            artifact["band"] if method == "platt" else predictions.report["fitted"][method]["band"]
        )
        volume[f"state_{method}"] = states(volume[f"p_{method}"], band)
    volume = volume.merge(samples, on=identity, validate="one_to_one")
    # Slices are sorted by z, so idxmax keeps the lowest z among tied maxima.
    top = slices.loc[slices.groupby("sample_id").p_platt.idxmax(), ["sample_id", "label"]]
    edited = slices.groupby("sample_id").label.sum().rename("edited_slices").reset_index()
    volume = volume.merge(
        top.rename(columns={"label": "top_slice_edited"}), on="sample_id", validate="one_to_one"
    ).merge(edited, on="sample_id", validate="one_to_one")
    for frame in (volume, slices):
        frame["patient"] = frame.dataset + "/" + frame.subject_id
    regions = predictions.regions.copy()
    if not set(regions.sample_id) <= set(samples.sample_id):
        raise EvaluationError("Unknown region sample")
    if regions.duplicated(["sample_id", "threshold"]).any():
        raise EvaluationError("Duplicate region thresholds")
    regions = regions.merge(volume, on="sample_id", validate="many_to_one")
    return volume, slices, regions


def _scopes(frame: pd.DataFrame, cfg: dict[str, Any]) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """Exclude MSD removal from every pooled result; retain empty size bins."""
    removal = (frame.dataset == "msd") & (frame.family == "lesion_removal")
    base = frame.loc[~removal]
    yield "overall", "all", base
    yield "volumetric", "all", base.loc[base.family.isin(("clean", *VOLUMETRIC))]
    yield "trained", "all", base.loc[~base.family.isin(HELD)]
    families = {"clean", "noise", "intensity", "metadata", *VOLUMETRIC, *HELD}
    for family in sorted(set(frame.family) | families):
        # The MRI removal row is exclusively stratified, including when empty.
        if family != "clean" and (
            family != "lesion_removal" or not (frame.modality == "mri").all()
        ):
            yield family, "all", base.loc[base.family.isin(("clean", family))]
    if (frame.modality == "mri").all():
        edges = cfg["removal_strata_voxels"]
        if (frame.loc[removal, "changed_voxels"] >= edges[-1]).any():
            raise EvaluationError("MSD removal size outside configured strata")
        for low, high in pairwise(edges):
            selected = removal & frame.changed_voxels.between(low, high, inclusive="left")
            yield (
                "lesion_removal",
                f"[{low},{high})",
                frame.loc[selected | (frame.family == "clean")],
            )


def _rank(frame: pd.DataFrame, metric: str, column: str) -> dict[str, Any]:
    if frame.empty or frame.label.nunique() < 2:
        return _undefined("class empty")
    return (auroc if metric.endswith("auroc") else auprc)(frame.label, frame[column])


def _average(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    values = frame.loc[frame.changed_voxels > 0, column]
    if column == "hd95_mm":
        values = values.dropna()
    elif values.isna().any():
        return _undefined(f"eligible {column} missing")
    if values.empty:
        return _undefined("no eligible samples")
    value = values.median() if column == "hd95_mm" else values.mean()
    return {"value": float(value), "reason": None}


def _pixel_eligible(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[(frame.changed_voxels > 0) & ~frame.family.isin(SLICE_EDITS)]


def _slice_hit(frame: pd.DataFrame) -> dict[str, Any]:
    """Share of slice-edited volumes whose top-scoring slice is an edited slice."""
    eligible = frame.loc[frame.family.isin(SLICE_EDITS) & (frame.edited_slices > 0)]
    if eligible.empty:
        return _undefined("no slice-edited volume with an edited slice")
    return {"value": float((eligible.top_slice_edited == 1).mean()), "reason": None}


def _froc(frame: pd.DataFrame, target: float) -> dict[str, Any]:
    if frame.empty:
        return _undefined("no eligible region scans")
    # A repeated patient draw is a distinct scan occurrence in the bootstrap.
    scans = [
        g[["threshold", "tp", "n_gt", "fp"]] for _, g in frame.groupby(["patient", "sample_id"])
    ]
    points = aggregate_regions(scans)
    return {
        **sensitivity_at_fp(points, target),
        "n_scans": len(scans),
        "n_gt": int(points.n_gt.iloc[0]),
    }


def measures(predictions: Predictions, cfg: dict[str, Any]) -> list[Measure]:
    """Construct per-modality metric definitions including explicit empty strata."""
    return _measures(prepare(predictions), cfg)


def _measures(
    prepared: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    cfg: dict[str, Any],
    identity: tuple[str, ...] | None = None,
) -> list[Measure]:
    """Build only the requested scope when executing a worker's measure description."""
    volume, slices, regions = prepared
    result = []
    for modality, group in volume.groupby("modality", sort=True):
        for family, stratum, frame in _scopes(group, cfg):
            if identity is not None and (family, stratum, str(modality)) != identity[1:4]:
                continue

            def add(
                metric: str,
                data: pd.DataFrame,
                statistic: Statistic,
                method: str = "platt",
                family: str = family,
                stratum: str = stratum,
                modality: str = str(modality),
            ) -> None:
                measure = Measure(metric, family, stratum, str(modality), method, data, statistic)
                if identity is None or measure.identity() == identity:
                    result.append(measure)

            for metric in ("volume_auroc", "volume_auprc"):
                add(metric, frame, lambda f, m=metric: _rank(f, m, "p_platt"))
            slice_frame = slices.loc[slices.sample_id.isin(frame.sample_id)]
            add("slice_auroc", slice_frame, lambda f: _rank(f, "slice_auroc", "p_platt"))
            if family not in SLICE_EDITS:
                for column in (*OVERLAP, "hd95_mm"):
                    eligible = _pixel_eligible(frame)
                    if column == "hd95_mm":
                        eligible = eligible.loc[eligible[column].notna()]
                    add(column, eligible, lambda f, c=column: _average(f, c))
            if family in (*SLICE_EDITS, "overall", "volumetric", "trained"):
                add("slice_hit_rate", frame, _slice_hit)
            region_frame = regions.loc[regions.sample_id.isin(frame.sample_id)]
            for target in cfg["fp_per_scan"]:
                add(f"sensitivity_at_fp_{target:g}", region_frame, lambda f, t=target: _froc(f, t))
            if family == "overall" or (family == "lesion_removal" and stratum != "all"):
                for method in METHODS:
                    for metric in ("ece", "brier", "aurc"):

                        def calibration(
                            f: pd.DataFrame, m: str = method, key: str = metric
                        ) -> dict[str, Any]:
                            if f.empty:
                                return _undefined("no eligible samples")
                            return {
                                "value": probability_metrics(f.label, f[f"p_{m}"], cfg["ece_bins"])[
                                    key
                                ],
                                "reason": None,
                            }

                        add(metric, frame, calibration, method)
                    for coverage in cfg["coverages"]:
                        add(
                            f"risk_at_coverage_{coverage:g}",
                            frame,
                            lambda f, m=method, c=coverage: (
                                risk_at_coverage(f.label, f[f"p_{m}"], c)
                                if len(f)
                                else _undefined("no eligible samples")
                            ),
                            method,
                        )
                    for metric in ("coverage", "fpr", "fnr"):

                        def band(
                            f: pd.DataFrame, m: str = method, key: str = metric
                        ) -> dict[str, Any]:
                            if f.empty:
                                return _undefined("no eligible samples")
                            output = band_metrics(f.label, f[f"state_{m}"])
                            return {
                                "value": output[key],
                                "reason": output["undefined_reason"]
                                if output[key] is None
                                else None,
                            }

                        add(f"band_{metric}", frame, band, method)
            if family in HELD:
                trained = group.loc[~group.family.isin(HELD)]
                combined = pd.concat(
                    [trained.assign(cohort="trained"), frame.assign(cohort="held")]
                )
                for metric in ("dice", "volume_auroc"):

                    def drop(f: pd.DataFrame, m: str = metric) -> dict[str, Any]:
                        values = []
                        for cohort in ("trained", "held"):
                            part = f.loc[f.cohort == cohort]
                            values.append(
                                (
                                    _average(_pixel_eligible(part), "dice")
                                    if m == "dice"
                                    else _rank(part, m, "p_platt")
                                )["value"]
                            )
                        if any(v is None for v in values):
                            return _undefined("trained or held-out statistic undefined")
                        return {"value": values[0] - values[1], "reason": None}

                    add(f"{metric}_drop", combined, drop)
    return result


def interval(frame: pd.DataFrame, statistic: Statistic, cfg: dict[str, Any]) -> dict[str, Any]:
    """Bootstrap a statistic with explicit empty-input and point-undefined reasons."""
    if frame.empty:
        return {
            "value": None,
            "low": None,
            "high": None,
            "reason": "no eligible samples",
            "confidence": cfg["confidence"],
            "n_resamples": cfg["resamples"],
            "n_valid": 0,
            "n_undefined": cfg["resamples"],
            "n_patients": 0,
        }
    result = bootstrap_ci(
        frame,
        statistic,
        "patient",
        cfg["resamples"],
        seed=cfg["seed"],
        confidence=cfg["confidence"],
    )
    point = statistic(frame)
    result.update({key: value for key, value in point.items() if key not in ("value", "reason")})
    if point["value"] is None:
        result["reason"] = point["reason"]
    return result


def paired_comparison(
    items: dict[tuple[str, int], Measure], a: str, b: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Joint patient bootstrap of the seed-mean b minus a statistic.

    Intersect patients across both runs and every seed. Concatenating all cells
    before bootstrap_ci ensures that each replicate uses one common patient draw.
    Nonlinear ranking statistics are recomputed rather than differenced per row.
    """
    seeds_a = {seed for name, seed in items if name == a}
    seeds_b = {seed for name, seed in items if name == b}
    if seeds_a != seeds_b or not seeds_a:
        raise EvaluationError(f"Comparison seed sets differ: {a}/{b}")
    selected = {(name, seed): items[name, seed] for name in (a, b) for seed in sorted(seeds_a)}
    common = set.intersection(*(set(m.frame.patient) for m in selected.values()))
    pieces = [
        m.frame.loc[m.frame.patient.isin(common)].assign(side=name, training_seed=seed)
        for (name, seed), m in selected.items()
    ]
    frame = pd.concat(pieces, ignore_index=True)
    draws = []

    def difference(sample: pd.DataFrame) -> dict[str, Any]:
        differences = []
        for seed in sorted(seeds_a):
            values = []
            for name in (a, b):
                cell = sample.loc[(sample.side == name) & (sample.training_seed == seed)]
                values.append(selected[name, seed].statistic(cell)["value"])
            if any(v is None for v in values):
                return _undefined("paired statistic undefined")
            differences.append(values[1] - values[0])
        value = float(np.mean(differences))
        draws.append(value)
        return {"value": value, "reason": None}

    result = interval(frame, difference, cfg)
    # bootstrap_ci calls the point statistic after all replicates; interval calls it again.
    valid = draws[: result["n_valid"]]
    result["fraction_b_gt_a"] = float(np.mean(np.asarray(valid) > 0)) if valid else None
    result["n_seeds"] = len(seeds_a)
    return result


def _serial_tables(
    jobs: dict[tuple[str, int], Predictions], cfg: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """Evaluate all seeds and matched comparisons into deterministic scalar tables."""
    definitions = {
        job: {m.identity(): m for m in measures(p, cfg)} for job, p in sorted(jobs.items())
    }
    rows = []
    for (name, seed), entries in definitions.items():
        for identity, measure in entries.items():
            metric, family, stratum, modality, method = identity
            count_frame = measure.frame
            eligible = count_frame.loc[count_frame.family != "clean"]
            rows.append(
                {
                    "run": name,
                    "training_seed": seed,
                    "aggregation": "seed",
                    "metric": metric,
                    "family": family,
                    "stratum": stratum,
                    "modality": modality,
                    "method": method,
                    "n_samples": count_frame.sample_id.nunique(),
                    "n_eligible": eligible.sample_id.nunique(),
                    **interval(measure.frame, measure.statistic, cfg),
                }
            )
    per_seed = pd.DataFrame(rows, dtype=object)
    summaries = []
    keys = ["run", "metric", "family", "stratum", "modality", "method"]
    for identity, group in per_seed.groupby(keys, sort=True):
        values = [float(v) for v in group.value if v is not None]
        run, *measure_identity = identity
        cells = {
            seed: entries[tuple(measure_identity)]
            for (name, seed), entries in definitions.items()
            if name == run
        }
        combined = pd.concat(
            [measure.frame.assign(training_seed=seed) for seed, measure in cells.items()],
            ignore_index=True,
        )
        for aggregation in ("mean", "sd"):

            def summary(
                frame: pd.DataFrame,
                aggregation: str = aggregation,
                cells: dict[int, Measure] = cells,
            ) -> dict[str, Any]:
                estimates = []
                for seed, measure in cells.items():
                    value = measure.statistic(frame.loc[frame.training_seed == seed])["value"]
                    if value is None:
                        return _undefined("one or more seeds undefined")
                    estimates.append(value)
                if aggregation == "sd" and len(estimates) < 2:
                    return _undefined("insufficient seeds")
                value = np.mean(estimates) if aggregation == "mean" else np.std(estimates, ddof=1)
                return {"value": float(value), "reason": None}

            summaries.append(
                {
                    **dict(zip(keys, identity, strict=True)),
                    "aggregation": aggregation,
                    "n_seeds": len(group),
                    "n_valid_seeds": len(values),
                    **interval(combined, summary, cfg),
                }
            )
    per_run = pd.DataFrame([*rows, *summaries], dtype=object)
    comparisons = {"E3": [], "E4": []}
    for row in cfg["comparisons"]:
        a, b = row["a"], row["b"]
        identities = set.intersection(
            *(set(d) for (name, _), d in definitions.items() if name in (a, b))
        )
        for identity in sorted(identities):
            metric, family, stratum, modality, method = identity
            if modality != row["modality"] or method != "platt":
                continue
            if metric not in COMPARED and not metric.startswith("sensitivity_at_fp_"):
                continue
            if row["experiment"] == "E3" and family not in ("volumetric", "lesion_removal"):
                continue
            items = {job: d[identity] for job, d in definitions.items() if job[0] in (a, b)}
            comparisons[row["experiment"]].append(
                {
                    **row,
                    "metric": metric,
                    "family": family,
                    "stratum": stratum,
                    **paired_comparison(items, a, b, cfg),
                }
            )
    return _assemble_tables(per_run, comparisons)


def _assemble_tables(
    per_run: pd.DataFrame, comparisons: dict[str, list[dict[str, Any]]]
) -> dict[str, pd.DataFrame]:
    """Select reporting tables without changing row order or scalar representations."""
    calibration_metrics = {"ece", "brier", "aurc"}
    e5 = per_run.loc[
        per_run.metric.map(
            lambda m: m in calibration_metrics or m.startswith(("risk_at_coverage_", "band_"))
        )
    ]
    e7 = per_run.loc[per_run.family.isin(("trained", *HELD))]
    return {
        "per_run_metrics": per_run,
        "e3_comparisons": pd.DataFrame(comparisons["E3"], dtype=object),
        "e4_comparisons": pd.DataFrame(comparisons["E4"], dtype=object),
        "e5_calibration": e5,
        "e7_heldout": e7,
    }


@dataclass(frozen=True)
class _BootstrapTask:
    """Picklable interval identity; frames and statistic closures stay inside workers."""

    jobs: tuple[tuple[str, int], ...]
    identity: tuple[str, ...]
    aggregation: str
    a: str = ""
    b: str = ""


_WORKER_JOBS: dict[tuple[str, int], Predictions] = {}
_WORKER_PREPARED: dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
_WORKER_CONFIG: dict[str, Any] = {}


def _initialize_worker(jobs: dict[tuple[str, int], Predictions], cfg: dict[str, Any]) -> None:
    """Receive predictions once; replace each raw job with its prepared tables on first use."""
    global _WORKER_JOBS, _WORKER_PREPARED, _WORKER_CONFIG
    _WORKER_JOBS, _WORKER_PREPARED, _WORKER_CONFIG = jobs, {}, cfg


def _worker_measure(job: tuple[str, int], identity: tuple[str, ...]) -> Measure:
    if job not in _WORKER_PREPARED:
        _WORKER_PREPARED[job] = prepare(_WORKER_JOBS.pop(job))
    entries = _measures(_WORKER_PREPARED[job], _WORKER_CONFIG, identity)
    if len(entries) != 1:
        raise EvaluationError(f"Expected one measure for {job}: {identity}")
    return entries[0]


def _summary_interval(
    cells: dict[int, Measure], aggregation: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    combined = pd.concat(
        [measure.frame.assign(training_seed=seed) for seed, measure in cells.items()],
        ignore_index=True,
    )

    def summary(frame: pd.DataFrame) -> dict[str, Any]:
        estimates = []
        for seed, measure in cells.items():
            value = measure.statistic(frame.loc[frame.training_seed == seed])["value"]
            if value is None:
                return _undefined("one or more seeds undefined")
            estimates.append(value)
        if aggregation == "sd" and len(estimates) < 2:
            return _undefined("insufficient seeds")
        value = np.mean(estimates) if aggregation == "mean" else np.std(estimates, ddof=1)
        return {"value": float(value), "reason": None}

    return interval(combined, summary, cfg)


def _bootstrap_worker(task: _BootstrapTask) -> dict[str, Any]:
    """Compute a complete interval, including paired replicate collection, in one process."""
    try:
        items = {job: _worker_measure(job, task.identity) for job in task.jobs}
        if task.aggregation == "seed":
            measure = items[task.jobs[0]]
            return interval(measure.frame, measure.statistic, _WORKER_CONFIG)
        if task.aggregation in ("mean", "sd"):
            return _summary_interval(
                {seed: measure for (_, seed), measure in items.items()},
                task.aggregation,
                _WORKER_CONFIG,
            )
        if task.aggregation == "paired":
            # paired_comparison collects replicates locally and returns their fraction.
            # No parent-process mutable list is captured or shared across tasks.
            return paired_comparison(items, task.a, task.b, _WORKER_CONFIG)
        raise EvaluationError(f"Unknown aggregation: {task.aggregation}")
    except Exception as exc:
        raise EvaluationError(
            f"Measure {task.identity} ({task.aggregation}, jobs={task.jobs}) failed: {exc}"
        ) from exc


def _intervals(pool: ProcessPoolExecutor, tasks: list[_BootstrapTask]) -> list[dict[str, Any]]:
    """Resolve independently scheduled intervals in submission order, cancelling on failure."""
    futures = [pool.submit(_bootstrap_worker, task) for task in tasks]
    results = []
    for task, future in zip(tasks, futures, strict=True):
        try:
            results.append(future.result())
        except Exception as exc:
            for pending in futures:
                pending.cancel()
            raise EvaluationError(
                f"Measure {task.identity} ({task.aggregation}, jobs={task.jobs}) failed: {exc}"
            ) from exc
    return results


def _parallel_tables(
    jobs: dict[tuple[str, int], Predictions], cfg: dict[str, Any], pool: ProcessPoolExecutor
) -> dict[str, pd.DataFrame]:
    """Schedule all interval kinds without retaining scoped frames in the parent."""
    definitions = {}
    rows, tasks = [], []
    keys = ["run", "metric", "family", "stratum", "modality", "method"]
    for job, predictions in sorted(jobs.items()):
        entries = measures(predictions, cfg)
        definitions[job] = {m.identity() for m in entries}
        name, seed = job
        for measure in entries:
            metric, family, stratum, modality, method = measure.identity()
            eligible = measure.frame.loc[measure.frame.family != "clean"]
            rows.append(
                dict(
                    run=name,
                    training_seed=seed,
                    aggregation="seed",
                    metric=metric,
                    family=family,
                    stratum=stratum,
                    modality=modality,
                    method=method,
                    n_samples=measure.frame.sample_id.nunique(),
                    n_eligible=eligible.sample_id.nunique(),
                )
            )
            tasks.append(_BootstrapTask((job,), measure.identity(), "seed"))
        del entries, measure, eligible
    for row, result in zip(rows, _intervals(pool, tasks), strict=True):
        row.update(result)
    per_seed = pd.DataFrame(rows, dtype=object)
    summaries, tasks = [], []
    for identity, group in per_seed.groupby(keys, sort=True):
        values = [float(v) for v in group.value if v is not None]
        run, *measure_identity = identity
        selected = tuple(job for job in definitions if job[0] == run)
        for aggregation in ("mean", "sd"):
            summaries.append(
                {
                    **dict(zip(keys, identity, strict=True)),
                    "aggregation": aggregation,
                    "n_seeds": len(group),
                    "n_valid_seeds": len(values),
                }
            )
            tasks.append(_BootstrapTask(selected, tuple(measure_identity), aggregation))
    for row, result in zip(summaries, _intervals(pool, tasks), strict=True):
        row.update(result)
    per_run = pd.DataFrame([*rows, *summaries], dtype=object)
    comparisons = {"E3": [], "E4": []}
    comparison_rows, tasks = [], []
    for row in cfg["comparisons"]:
        a, b = row["a"], row["b"]
        selected = tuple(job for job in definitions if job[0] in (a, b))
        identities = set.intersection(*(definitions[job] for job in selected))
        for identity in sorted(identities):
            metric, family, stratum, modality, method = identity
            if modality != row["modality"] or method != "platt":
                continue
            if metric not in COMPARED and not metric.startswith("sensitivity_at_fp_"):
                continue
            if row["experiment"] == "E3" and family not in ("volumetric", "lesion_removal"):
                continue
            record = {**row, "metric": metric, "family": family, "stratum": stratum}
            comparisons[row["experiment"]].append(record)
            comparison_rows.append(record)
            tasks.append(_BootstrapTask(selected, identity, "paired", a, b))
    for row, result in zip(comparison_rows, _intervals(pool, tasks), strict=True):
        row.update(result)
    return _assemble_tables(per_run, comparisons)


def build_tables(
    jobs: dict[tuple[str, int], Predictions], cfg: dict[str, Any], *, workers: int = 1
) -> dict[str, pd.DataFrame]:
    """Evaluate independent intervals in deterministic order, retaining the serial default."""
    if type(workers) is not int or workers < 1:
        raise EvaluationError("workers must be an integer >= 1")
    if workers == 1:
        return _serial_tables(jobs, cfg)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_initialize_worker, initargs=(jobs, cfg)
    ) as pool:
        return _parallel_tables(jobs, cfg, pool)
