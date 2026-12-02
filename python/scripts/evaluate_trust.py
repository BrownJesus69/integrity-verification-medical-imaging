"""Verify the frozen matrix and the trust observations, then report the E2 and E6 tables."""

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

from medtamper.calibration import CalibrationError
from medtamper.calibration.run import load_predictions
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
from medtamper.evaluation.tables import prepare
from medtamper.evaluation.trust_tables import (
    OBSERVATION_COLUMNS,
    build_trust_tables,
    decision_frame,
    fit_detectors,
    validation_scores,
)

SPLIT = "test"


def evaluate_trust(repo: Path, root: Path, *, workers: int = 1) -> Path:
    """Write the E2/E6 result directory atomically, refusing existing output."""
    if type(workers) is not int or workers < 1:
        raise EvaluationError("workers must be an integer >= 1")
    cfg = evaluate_config(repo)
    require_commit(repo)
    if "trust" not in cfg:
        raise EvaluationError("configs/evaluate.toml has no [trust] table")
    trust = cfg["trust"]
    # A sibling of <version>/test, so the E3-E7 driver's own output stays unclaimed.
    output = safe_path(repo, f"{cfg['output_dir']}/{cfg['version']}/{SPLIT}-trust")
    if output.exists():
        raise EvaluationError(f"Refusing to overwrite evaluation output: {output}")
    observations_path = safe_path(root, trust["observations"])
    if not observations_path.is_file():
        raise EvaluationError(f"Trust observations not found: {observations_path}")
    if sha256(observations_path) != trust["observations_sha256"]:
        raise EvaluationError("Trust observations hash mismatch")
    training = train_config(repo)
    jobs, inputs = load_matrix(
        root, training, predict_config(repo), calibration_config(repo), SPLIT
    )
    observations = pd.read_parquet(observations_path, columns=[*OBSERVATION_COLUMNS, "split"])
    if (observations.split != SPLIT).any():
        raise EvaluationError("Trust observations must all come from the test split")
    inputs[trust["observations"]] = trust["observations_sha256"]
    experiment = safe_path(root, training["experiments_dir"])
    decisions, thresholds = {}, {}
    for job, predictions in sorted(jobs.items()):
        run_id = predictions.calibration["source_run_id"]
        run_dir = safe_path(experiment, run_id)
        validation_path = safe_path(run_dir, "val_predictions.parquet")
        digest = sha256(validation_path)
        if digest != predictions.report.get("predictions_sha256"):
            raise EvaluationError(f"Validation predictions changed since calibration: {job}")
        inputs[validation_path.relative_to(root).as_posix()] = digest
        frame, _, _ = load_predictions(run_dir)
        validation = validation_scores(frame, predictions.calibration)
        thresholds[job] = fit_detectors(validation, trust["detector_methods"], trust["fpr_max"])
        volume, _, _ = prepare(predictions)
        decisions[job] = decision_frame(volume, observations, thresholds[job])
        del frame, validation, volume
    tables = build_trust_tables(decisions, thresholds, cfg, workers=workers)
    for name in ("train", "predict", "calibration", "evaluate"):
        inputs[f"repo/configs/{name}.toml"] = sha256(repo / "configs" / f"{name}.toml")
    for path in sorted((repo / "python" / "src" / "medtamper" / "evaluation").glob("*.py")):
        inputs[f"repo/{path.relative_to(repo).as_posix()}"] = sha256(path)
    for relative in (
        "python/scripts/evaluate_trust.py",
        "python/scripts/evaluate_matrix.py",
        "python/src/medtamper/config.py",
        "python/src/medtamper/trust.py",
        "python/src/medtamper/calibration/run.py",
        "python/src/medtamper/calibration/fit.py",
    ):
        path = repo / relative
        if path.is_file():
            inputs[f"repo/{relative}"] = sha256(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".evaluate-trust-", dir=output.parent))
    try:
        provenance = staging / "inputs.json"
        provenance.write_text(
            json.dumps({"split": SPLIT, "sha256": inputs}, sort_keys=True, indent=2) + "\n",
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
                commit_required=True,
            )
        staging.rename(output)
    finally:
        if staging.exists():
            # The exact temporary directory was created under the validated output parent.
            shutil.rmtree(staging)
    return output


def main() -> int:
    """Evaluate E2/E6 on the test split; refuses incomplete inputs and existing output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="Bootstrap worker processes (>= 1)")
    args = parser.parse_args()
    try:
        output = evaluate_trust(repo_root(), data_root(), workers=args.workers)
        logging.info("Wrote trust evaluation tables to %s", output)
    except (
        ConfigError,
        EvaluationError,
        CalibrationError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        logging.error("Trust evaluation stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
