"""Verify frozen external predictions and report the E8 tables (CT-GAN or MedForge)."""

# Thread limits must precede numerical-library imports.
# ruff: noqa: E402

import os

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from medtamper.config import (
    ConfigError,
    calibration_config,
    data_root,
    evaluate_config,
    predict_config,
    repo_root,
    train_config,
)
from medtamper.data.cache import safe_path, sha256
from medtamper.evaluation.external_tables import (
    ctgan_inputs,
    ctgan_measures,
    describe,
    medforge_inputs,
    medforge_measures,
)
from medtamper.evaluation.intervals import seed_intervals
from medtamper.evaluation.results import require_commit, write_results
from medtamper.evaluation.stats import EvaluationError

TABLES = {"ctgan": ("samples", "slices", "points"), "medforge": ("images",)}
SOURCE_HASH = {"ctgan": "external_manifest_sha256", "medforge": "external_index_sha256"}


def _read(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise EvaluationError(f"Expected JSON object: {path}")
    return document


def eligible_runs(training: dict[str, Any], dataset: str) -> list[str]:
    """CT-GAN takes every CT branch run; MedForge only the single-channel naive 2D run."""
    runs = training["runs"]
    if dataset == "ctgan":
        selected = [r for r in training["matrix"]["runs"] if runs[r]["modality"] == "ct"]
    else:
        selected = [
            r
            for r in training["matrix"]["runs"]
            if (runs[r]["pipeline"], runs[r]["slab"]) == ("naive", 1)
        ]
    if not selected:
        raise EvaluationError(f"No matrix run is eligible for {dataset}")
    return selected


def resolve(
    root: Path,
    training: dict[str, Any],
    prediction: dict[str, Any],
    calibration: dict[str, Any],
    dataset: str,
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, str]]:
    """Resolve every eligible matrix job to verified external predictions, or list the gaps."""
    matrix = training.get("matrix")
    if not matrix or len(matrix["seeds"]) < 3:
        raise EvaluationError("Require a frozen [matrix] with at least three seeds")
    experiment = safe_path(root, training["experiments_dir"])
    attempts = []
    if experiment.exists():
        for directory in sorted(experiment.iterdir()):
            if directory.is_dir() and (directory / "config.json").is_file():
                attempts.append((directory, _read(directory / "config.json")))
    missing, jobs, inputs = [], {}, {}
    for name in eligible_runs(training, dataset):
        budget = matrix["iterations"][training["runs"][name]["modality"]]
        for seed in matrix["seeds"]:
            job = f"{name} seed={seed}"
            matches = []
            for directory, cfg in attempts:
                checkpoint = safe_path(
                    root, f"{training['checkpoints_dir']}/{directory.name}/last.pt"
                )
                if (
                    cfg.get("run_name") == name
                    and type(cfg.get("seed")) is int
                    and cfg["seed"] == seed
                    and cfg.get("optim", {}).get("iterations") == budget
                    and cfg.get("cache_backend") == "delta"
                    and (directory / "summary.json").is_file()
                    and checkpoint.is_file()
                ):
                    matches.append((directory, checkpoint))
            if len(matches) != 1:
                missing.append(f"{job}: expected one completed run, found {len(matches)}")
                continue
            directory, checkpoint = matches[0]
            run_id = directory.name
            output = safe_path(
                root,
                f"{prediction['output_dir']}/{prediction['version']}/external_{dataset}/{run_id}",
            )
            cal = safe_path(experiment, f"calibration/{calibration['version']}/{run_id}")
            required = [
                directory / "config.json",
                checkpoint,
                cal / "calibration.json",
                output / "manifest.json",
                *(output / f"{table}.parquet" for table in TABLES[dataset]),
            ]
            absent = [p.name for p in required if not p.is_file()]
            if absent:
                missing.append(f"{job}: missing {', '.join(absent)}")
                continue
            manifest = _read(output / "manifest.json")
            if (
                manifest.get("schema") != "medtamper.predictions/1"
                or manifest.get("dataset") != dataset
                or manifest.get("run_id") != run_id
                or manifest.get("version") != prediction["version"]
                or manifest.get("run_config_sha256") != sha256(required[0])
                or manifest.get("checkpoint_sha256") != sha256(checkpoint)
                or manifest.get("calibration_sha256") != sha256(required[2])
            ):
                raise EvaluationError(f"External prediction identity mismatch: {job}")
            for table in TABLES[dataset]:
                if sha256(output / f"{table}.parquet") != manifest.get("table_sha256", {}).get(
                    table
                ):
                    raise EvaluationError(f"Table hash mismatch: {job} {table}")
            for path in required:
                inputs[path.relative_to(root).as_posix()] = sha256(path)
            jobs[(name, seed)] = {
                "output": output,
                "calibration": _read(required[2]),
                "source": manifest.get(SOURCE_HASH[dataset]),
            }
    if missing:
        raise EvaluationError(f"Incomplete {dataset} predictions:\n" + "\n".join(missing))
    sources = {entry["source"] for entry in jobs.values()}
    if len(sources) != 1 or None in sources:
        raise EvaluationError(f"{dataset} predictions come from different external inputs")
    return jobs, inputs


def evaluate_external(repo: Path, root: Path, dataset: str, *, workers: int = 1) -> Path:
    """Write one dataset's E8 table atomically, refusing existing output."""
    if dataset not in TABLES:
        raise EvaluationError(f"Unknown external dataset: {dataset}")
    if type(workers) is not int or workers < 1:
        raise EvaluationError("workers must be an integer >= 1")
    cfg = evaluate_config(repo)
    require_commit(repo)
    output = safe_path(repo, f"{cfg['output_dir']}/{cfg['version']}/test-external-{dataset}")
    if output.exists():
        raise EvaluationError(f"Refusing to overwrite evaluation output: {output}")
    training = train_config(repo)
    jobs, inputs = resolve(root, training, predict_config(repo), calibration_config(repo), dataset)
    prepared: dict[tuple[str, int], Any] = {}
    for job, entry in sorted(jobs.items()):
        tables = {
            table: pd.read_parquet(entry["output"] / f"{table}.parquet")
            for table in TABLES[dataset]
        }
        if dataset == "ctgan":
            prepared[job] = ctgan_inputs(tables, entry["calibration"])
        else:
            prepared[job] = medforge_inputs(tables["images"], entry["calibration"])
    builder = ctgan_measures if dataset == "ctgan" else medforge_measures
    table = seed_intervals(prepared, builder, cfg, describe, workers=workers)
    for name in ("train", "predict", "calibration", "evaluate"):
        inputs[f"repo/configs/{name}.toml"] = sha256(repo / "configs" / f"{name}.toml")
    for relative in (
        "python/scripts/evaluate_external.py",
        "python/src/medtamper/evaluation/external_tables.py",
        "python/src/medtamper/evaluation/intervals.py",
        "python/src/medtamper/evaluation/tables.py",
        "python/src/medtamper/evaluation/stats.py",
        "python/src/medtamper/calibration/fit.py",
    ):
        path = repo / relative
        if path.is_file():
            inputs[f"repo/{relative}"] = sha256(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".evaluate-external-", dir=output.parent))
    try:
        provenance = staging / "inputs.json"
        provenance.write_text(
            json.dumps({"dataset": dataset, "sha256": inputs}, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        write_results(
            table.astype(object).where(pd.notna(table), None),
            staging / f"e8_{dataset}",
            predictions=provenance,
            config=repo / "configs" / "evaluate.toml",
            seed=cfg["seed"],
            repo=repo,
            commit_required=True,
        )
        staging.rename(output)
    finally:
        if staging.exists():
            # The exact temporary directory was created under the validated output parent.
            shutil.rmtree(staging)
    return output


def main() -> int:
    """Evaluate one external set for every eligible matrix job; refuses partial inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(TABLES), required=True)
    parser.add_argument("--workers", type=int, default=1, help="Bootstrap worker processes (>= 1)")
    args = parser.parse_args()
    try:
        output = evaluate_external(repo_root(), data_root(), args.dataset, workers=args.workers)
        logging.info("Wrote E8 %s table to %s", args.dataset, output)
    except (ConfigError, EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
        logging.error("External evaluation stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
