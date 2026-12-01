"""Per-seed and seed-summary bootstrap intervals for named measures, serial or in workers.

A builder turns one job's prepared inputs into ``Measure`` objects. Intervals are evaluated
in a fixed task order with the configured seed, so worker processes never change values.
"""

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import pandas as pd

from medtamper.evaluation.stats import EvaluationError
from medtamper.evaluation.tables import Measure, _summary_interval, interval

type Job = tuple[str, int]
type Builder = Callable[[Any, dict[str, Any]], list[Measure]]
type Describe = Callable[[tuple[str, ...]], dict[str, Any]]


@dataclass(frozen=True)
class _Task:
    """Picklable interval identity; frames and closures are rebuilt where evaluated."""

    jobs: tuple[Job, ...]
    identity: tuple[str, ...]
    aggregation: str


_INPUTS: dict[Job, Any] = {}
_CONFIG: dict[str, Any] = {}
_BUILDER: list[Builder] = []
_CACHE: OrderedDict[Job, dict[tuple[str, ...], Measure]] = OrderedDict()
_CACHE_SIZE = 4


def _initialize(inputs: dict[Job, Any], cfg: dict[str, Any], builder: Builder | None) -> None:
    global _INPUTS, _CONFIG
    _INPUTS, _CONFIG = inputs, cfg
    _BUILDER[:] = [] if builder is None else [builder]
    _CACHE.clear()


def _measure(job: Job, identity: tuple[str, ...]) -> Measure:
    """Return one job's measure, keeping a few jobs' measures for seed summaries."""
    if job not in _CACHE:
        _CACHE[job] = {m.identity(): m for m in _BUILDER[0](_INPUTS[job], _CONFIG)}
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    _CACHE.move_to_end(job)
    try:
        return _CACHE[job][identity]
    except KeyError as exc:
        raise EvaluationError(f"Missing measure for {job}: {identity}") from exc


def _evaluate(task: _Task) -> dict[str, Any]:
    try:
        if task.aggregation == "seed":
            measure = _measure(task.jobs[0], task.identity)
            return interval(measure.frame, measure.statistic, _CONFIG)
        if task.aggregation in ("mean", "sd"):
            cells = {seed: _measure((run, seed), task.identity) for run, seed in task.jobs}
            return _summary_interval(cells, task.aggregation, _CONFIG)
        raise EvaluationError(f"Unknown aggregation: {task.aggregation}")
    except Exception as exc:
        raise EvaluationError(
            f"Measure {task.identity} ({task.aggregation}, jobs={task.jobs}) failed: {exc}"
        ) from exc


def seed_intervals(
    inputs: dict[Job, Any],
    builder: Builder,
    cfg: dict[str, Any],
    describe: Describe,
    *,
    workers: int = 1,
) -> pd.DataFrame:
    """One row per (job, measure), then mean and SD rows per run over its seeds."""
    if type(workers) is not int or workers < 1:
        raise EvaluationError("workers must be an integer >= 1")
    rows, tasks, definitions = [], [], {}
    for job in sorted(inputs):
        entries = builder(inputs[job], cfg)
        definitions[job] = [m.identity() for m in entries]
        for measure in entries:
            rows.append(
                {
                    "run": job[0],
                    "training_seed": job[1],
                    "aggregation": "seed",
                    **describe(measure.identity()),
                    "n_samples": measure.frame.sample_id.nunique(),
                }
            )
            tasks.append(_Task((job,), measure.identity(), "seed"))
        del entries
    runs: dict[str, list[Job]] = {}
    for job in sorted(inputs):
        runs.setdefault(job[0], []).append(job)
    summaries = []
    for run, jobs in runs.items():
        shared = [i for i in definitions[jobs[0]] if all(i in definitions[j] for j in jobs)]
        for identity in shared:
            for aggregation in ("mean", "sd"):
                summaries.append(
                    {
                        "run": run,
                        "training_seed": None,
                        "aggregation": aggregation,
                        **describe(identity),
                        "n_seeds": len(jobs),
                    }
                )
                tasks.append(_Task(tuple(jobs), identity, aggregation))
    if workers == 1:
        _initialize(inputs, cfg, builder)
        try:
            results = [_evaluate(task) for task in tasks]
        finally:
            _initialize({}, {}, None)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_initialize, initargs=(inputs, cfg, builder)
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
    for row, result in zip([*rows, *summaries], results, strict=True):
        row.update(result)
    return pd.DataFrame([*rows, *summaries], dtype=object)
