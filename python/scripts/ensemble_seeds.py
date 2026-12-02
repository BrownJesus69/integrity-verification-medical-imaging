"""Evaluate each matrix configuration's frozen three-seed detection ensemble (D-029)."""

# Thread limits must precede numerical-library imports.
# ruff: noqa: E402

import os

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_matrix import load_matrix
from fuse_pair import test_slices, validation_inputs

from medtamper.calibration import CalibrationError
from medtamper.config import (
    ConfigError,
    calibration_config,
    data_root,
    evaluate_config,
    predict_config,
    repo_root,
    train_config,
)
from medtamper.data.cache import external_directory, safe_path, sha256
from medtamper.evaluation.ensemble import build_tables
from medtamper.evaluation.results import require_commit, write_results
from medtamper.evaluation.stats import EvaluationError


def evaluate(repo: Path, root: Path, split: str, *, workers: int = 1) -> Path:
    """Write validation dry-run or test ensemble tables once, with input hashes."""
    if type(workers) is not int or workers < 1:
        raise EvaluationError("workers must be an integer >= 1")
    if split not in ("val", "test"):
        raise EvaluationError("split must be val or test")
    if split == "test":
        require_commit(repo)
    cfg, training = evaluate_config(repo), train_config(repo)
    output = safe_path(repo, f"{cfg['output_dir']}/{cfg['version']}/{split}-ensemble")
    if output.exists():
        raise EvaluationError(f"Refusing to overwrite evaluation output: {output}")
    root = external_directory(root)
    # One configuration (its three seeds) at a time: all 24 runs' slice tables together do
    # not fit in laptop memory.
    inputs: dict[str, str] = {}
    parts: dict[str, list[pd.DataFrame]] = {}
    for name in training["matrix"]["runs"]:
        if split == "val":
            jobs, found = validation_inputs(root, training, calibration_config(repo), [name])
        else:
            jobs, found = load_matrix(
                root,
                training,
                predict_config(repo),
                calibration_config(repo),
                split="test",
                names=[name],
            )
            for prediction in jobs.values():
                prediction.slices = test_slices(prediction)
        inputs.update(found)
        single = {**training, "matrix": {**training["matrix"], "runs": [name]}}
        for table, frame in build_tables(jobs, single, cfg, workers=workers).items():
            parts.setdefault(table, []).append(frame)
        del jobs
    tables = {table: pd.concat(frames, ignore_index=True) for table, frames in parts.items()}
    for name in ("train", "predict", "calibration", "evaluate"):
        inputs[f"repo/configs/{name}.toml"] = sha256(repo / "configs" / f"{name}.toml")
    for relative in (
        "python/scripts/ensemble_seeds.py",
        "python/scripts/fuse_pair.py",
        "python/scripts/evaluate_matrix.py",
        "python/src/medtamper/evaluation/ensemble.py",
        "python/src/medtamper/evaluation/fusion.py",
        "python/src/medtamper/evaluation/tables.py",
        "python/src/medtamper/evaluation/stats.py",
        "python/src/medtamper/calibration/run.py",
        "python/src/medtamper/calibration/fit.py",
    ):
        path = repo / relative
        if path.is_file():
            inputs[f"repo/{relative}"] = sha256(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".ensemble-", dir=output.parent))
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
            # The temporary directory was created under the validated output parent.
            shutil.rmtree(staging)
    return output


def main() -> int:
    """Evaluate the explicitly requested split without fitting or selecting on test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--workers", type=int, default=1, help="Bootstrap worker processes (>= 1)")
    args = parser.parse_args()
    try:
        logging.info(
            "Wrote ensemble tables to %s",
            evaluate(repo_root(), data_root(), args.split, workers=args.workers),
        )
    except (
        ConfigError,
        EvaluationError,
        CalibrationError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        logging.error("Ensemble stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
