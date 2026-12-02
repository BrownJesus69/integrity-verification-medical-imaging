"""Verify a complete frozen matrix and report E3, E4, E5 and E7 scalar tables."""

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

from medtamper.calibration import CalibrationError
from medtamper.calibration.pixel import artifact_path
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
from medtamper.evaluation.results import require_commit, write_results
from medtamper.evaluation.stats import EvaluationError
from medtamper.evaluation.tables import Predictions, build_tables


def _read(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise EvaluationError(f"Expected JSON object: {path}")
    return document


def completed_runs(
    root: Path, training: dict[str, Any], names: list[str] | None = None
) -> tuple[dict[tuple[str, int], tuple[Path, dict[str, Any], Path]], list[str]]:
    """Match each matrix job to exactly one completed run directory and checkpoint."""
    matrix = training.get("matrix")
    if not matrix or len(matrix["seeds"]) < 3:
        raise EvaluationError("Require a frozen [matrix] with at least three seeds")
    selected = matrix["runs"] if names is None else names
    if not set(selected) <= set(matrix["runs"]):
        raise EvaluationError("Requested runs are not matrix runs")
    experiment = safe_path(root, training["experiments_dir"])
    attempts = []
    if experiment.exists():
        for directory in sorted(experiment.iterdir()):
            if directory.is_dir() and (directory / "config.json").is_file():
                attempts.append((directory, _read(directory / "config.json")))
    missing, found = [], {}
    for name in selected:
        for seed in matrix["seeds"]:
            job = f"{name} seed={seed}"
            matches = []
            budget = matrix["iterations"][training["runs"][name]["modality"]]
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
                    matches.append((directory, cfg, checkpoint))
            if len(matches) != 1:
                missing.append(f"{job}: expected one completed run, found {len(matches)}")
                continue
            directory, run_cfg, _ = matches[0]
            if (
                run_cfg.get("run_id") != directory.name
                or _read(directory / "summary.json").get("run_id") != directory.name
            ):
                raise EvaluationError(f"Completed run identity mismatch: {job}")
            found[name, seed] = matches[0]
    return found, missing


def load_matrix(
    root: Path,
    training: dict[str, Any],
    prediction: dict[str, Any],
    calibration: dict[str, Any],
    split: str,
    names: list[str] | None = None,
) -> tuple[dict[tuple[str, int], Predictions], dict[str, str]]:
    """Resolve every completed job, then verify all hashes before reading any table."""
    found, missing = completed_runs(root, training, names)
    experiment = safe_path(root, training["experiments_dir"])
    inputs, resolved_jobs = {}, []
    for (name, seed), (directory, run_cfg, checkpoint) in found.items():
        job = f"{name} seed={seed}"
        run_id = directory.name
        pred = safe_path(
            root, f"{prediction['output_dir']}/{prediction['version']}/{split}/{run_id}"
        )
        cal = safe_path(experiment, f"calibration/{calibration['version']}/{run_id}")
        required = [
            directory / "config.json",
            directory / "summary.json",
            checkpoint,
            pred / "manifest.json",
            cal / "calibration.json",
            cal / "report.json",
            *(pred / f"{table}.parquet" for table in ("slices", "samples", "regions")),
        ]
        if split == "test":
            # D-028: test masks use the run's frozen validation-chosen threshold.
            required.append(artifact_path(root, run_id, prediction, training["experiments_dir"]))
        absent = [p.name for p in required if not p.is_file()]
        if absent:
            missing.append(f"{job}: missing {', '.join(absent)}")
            continue
        resolved_jobs.append(((name, seed), run_id, run_cfg, pred, cal, required))
    if missing:
        raise EvaluationError("Incomplete matrix:\n" + "\n".join(missing))
    verified = []
    for job, run_id, run_cfg, pred, cal, required in resolved_jobs:
        manifest = _read(pred / "manifest.json")
        artifact, report = _read(cal / "calibration.json"), _read(cal / "report.json")
        if (
            manifest.get("schema") != "medtamper.predictions/1"
            or manifest.get("run_id") != run_id
            or manifest.get("split") != split
            or manifest.get("version") != prediction["version"]
            or artifact.get("schema") != "medtamper.calibration/1"
            or artifact.get("version") != calibration["version"]
            or report.get("schema") != "medtamper.calibration-report/1"
            or report.get("version") != calibration["version"]
            or artifact.get("source_run_id") != run_id
            or report.get("source_run_id") != run_id
            or artifact.get("cache_manifest_sha256") != run_cfg.get("cache_manifest_sha256")
            or manifest.get("cache_manifest_sha256") != run_cfg.get("cache_manifest_sha256")
            or manifest.get("run_config_sha256") != sha256(required[0])
            or manifest.get("checkpoint_sha256") != sha256(required[2])
            or report.get("cache_manifest_sha256") != artifact.get("cache_manifest_sha256")
            or report.get("fitted", {}).get("platt", {}).get("band") != artifact.get("band")
        ):
            raise EvaluationError(f"Prediction/calibration identity mismatch: {job}")
        expected = sha256(required[-1]) if split == "test" else None
        if manifest.get("pixel_threshold_sha256") != expected:
            raise EvaluationError(f"Pixel threshold artifact mismatch: {job}")
        for table in ("slices", "samples", "regions"):
            if sha256(pred / f"{table}.parquet") != manifest.get("table_sha256", {}).get(table):
                raise EvaluationError(f"Table hash mismatch: {job} {table}")
        for path in required:
            inputs[path.relative_to(root).as_posix()] = sha256(path)
        verified.append((job, pred, artifact, report))
    jobs = {}
    for job, pred, artifact, report in verified:
        jobs[job] = Predictions(
            *(
                pd.read_parquet(pred / f"{table}.parquet")
                for table in ("slices", "samples", "regions")
            ),
            artifact,
            report,
        )
        for frame in (jobs[job].samples, jobs[job].slices):
            modality = training["runs"][job[0]]["modality"]
            if (
                "split" not in frame
                or (frame.split != split).any()
                or (modality != "both" and (frame.modality != modality).any())
            ):
                raise EvaluationError(f"Prediction split or modality mismatch: {job}")
    return jobs, inputs


def evaluate_matrix(repo: Path, root: Path, *, split: str | None = None, workers: int = 1) -> Path:
    """Write a complete result directory atomically, refusing existing output."""
    if type(workers) is not int or workers < 1:
        raise EvaluationError("workers must be an integer >= 1")
    cfg = evaluate_config(repo)
    split = split if split is not None else cfg["split"]
    if split not in ("val", "test"):
        raise EvaluationError("split must be val or test")
    output = safe_path(repo, f"{cfg['output_dir']}/{cfg['version']}/{split}")
    if output.exists():
        raise EvaluationError(f"Refusing to overwrite evaluation output: {output}")
    if split == "test":
        require_commit(repo)
    jobs, inputs = load_matrix(
        root, train_config(repo), predict_config(repo), calibration_config(repo), split
    )
    tables = build_tables(jobs, cfg, workers=workers)
    for name in ("train", "predict", "calibration", "evaluate"):
        inputs[f"repo/configs/{name}.toml"] = sha256(repo / "configs" / f"{name}.toml")
    for path in sorted((repo / "python" / "src" / "medtamper" / "evaluation").glob("*.py")):
        inputs[f"repo/{path.relative_to(repo).as_posix()}"] = sha256(path)
    for relative in (
        "python/scripts/evaluate_matrix.py",
        "python/src/medtamper/config.py",
        "python/src/medtamper/calibration/run.py",
        "python/src/medtamper/calibration/fit.py",
        "python/src/medtamper/calibration/pixel.py",
    ):
        path = repo / relative
        if path.is_file():
            inputs[f"repo/{relative}"] = sha256(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".evaluate-", dir=output.parent))
    try:
        provenance = staging / "inputs.json"
        provenance.write_text(
            json.dumps({"split": split, "sha256": inputs}, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        for name, table in tables.items():
            table = table.astype(object).where(pd.notna(table), None)
            write_results(
                table,
                staging / name,
                predictions=provenance,
                config=repo / "configs" / "evaluate.toml",
                seed=cfg["seed"],
                repo=repo,
                commit_required=split == "test",
            )
        staging.rename(output)
    finally:
        if staging.exists():
            # The exact temporary directory was created under the validated output parent.
            shutil.rmtree(staging)
    return output


def main() -> int:
    """Evaluate configured scalar predictions; --split val selects a separate dry run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"))
    parser.add_argument("--workers", type=int, default=1, help="Bootstrap worker processes (>= 1)")
    args = parser.parse_args()
    try:
        output = evaluate_matrix(repo_root(), data_root(), split=args.split, workers=args.workers)
        logging.info("Wrote evaluation tables to %s", output)
    except (
        ConfigError,
        EvaluationError,
        CalibrationError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        logging.error("Evaluation stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
