"""Paired 2D + 5-slice detection fusion (D-029): freeze the rule on validation, then test tables.

``--select`` reads only validation predictions and frozen calibrations and writes the rule
artifact once. ``--test`` refuses to run without it, scores the selected pair and fused
system with the same measures, and adds paired patient-bootstrap comparisons against
each component.
"""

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
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_matrix import completed_runs, load_matrix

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
from medtamper.data.cache import external_directory, safe_path, sha256, write_json
from medtamper.evaluation import fusion
from medtamper.evaluation.intervals import seed_intervals
from medtamper.evaluation.results import require_commit, write_results
from medtamper.evaluation.stats import EvaluationError
from medtamper.evaluation.tables import Predictions, paired_comparison

SCHEMA = "medtamper.fusion-selection/1"


def _read(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise EvaluationError(f"Expected JSON object: {path}")
    return document


def selection_path(root: Path, training: dict[str, Any], version: str, system: str) -> Path:
    """Data-root location of the frozen fusion rule."""
    return safe_path(
        root, f"{training['experiments_dir']}/fusion/{version}/{system}/selection.json"
    )


def test_slices(prediction: Predictions) -> pd.DataFrame:
    """Attach verified sample size metadata to scalar test slices."""
    if "changed_voxels" in prediction.slices:
        raise EvaluationError("Changed voxel counts must come from the sample table")
    return prediction.slices.merge(
        prediction.samples[["sample_id", "changed_voxels"]],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )


def validation_inputs(
    root: Path, training: dict[str, Any], cal_cfg: dict[str, Any], names: list[str]
) -> tuple[dict[tuple[str, int], Predictions], dict[str, str]]:
    """Load training validation logits after checking the frozen calibration hashes."""
    found, missing = completed_runs(root, training, names)
    if missing:
        raise EvaluationError("Incomplete fusion/ensemble runs:\n" + "\n".join(missing))
    jobs, inputs = {}, {}
    for job, (directory, resolved, _) in found.items():
        cal = safe_path(
            root, f"{training['experiments_dir']}/calibration/{cal_cfg['version']}/{directory.name}"
        )
        artifact, report = _read(cal / "calibration.json"), _read(cal / "report.json")
        validation = safe_path(directory, "val_predictions.parquet")
        if (
            artifact.get("source_run_id") != directory.name
            or report.get("source_run_id") != directory.name
            or report.get("predictions_sha256") != sha256(validation)
        ):
            raise EvaluationError(f"Calibration does not match validation predictions: {job}")
        frame, _, _ = load_predictions(directory)
        for path in (
            validation,
            directory / "config.json",
            cal / "calibration.json",
            cal / "report.json",
        ):
            inputs[path.relative_to(root).as_posix()] = sha256(path)
        removal = frame.loc[(frame.modality == "mri") & (frame.family == "lesion_removal")]
        sizes: dict[str, int] = {}
        if not removal.empty:
            cache = external_directory(Path(resolved["cache_path"]))
            manifest_path = safe_path(cache, "manifest.json")
            if sha256(manifest_path) != resolved["cache_manifest_sha256"]:
                raise EvaluationError("Validation cache manifest hash mismatch")
            inputs[manifest_path.relative_to(root).as_posix()] = sha256(manifest_path)
            samples = {row["sample_id"]: row for row in _read(manifest_path)["samples"]}
            for sample_id in removal.sample_id.unique():
                recipe_path = safe_path(cache, f"samples/{sample_id}/recipe.json")
                digest = sha256(recipe_path)
                if digest != samples[sample_id]["recipe_sha256"]:
                    raise EvaluationError("Validation removal recipe hash mismatch")
                recipe = _read(recipe_path)
                count = recipe["effects"]["n_changed_voxels"]
                if type(count) is not int or count < 0:
                    raise EvaluationError("Invalid removal changed voxel count")
                sizes[sample_id] = count
                inputs[recipe_path.relative_to(root).as_posix()] = digest
        frame = frame.assign(changed_voxels=frame.sample_id.map(sizes))
        jobs[job] = Predictions(frame, pd.DataFrame(), pd.DataFrame(), artifact, report)
    return jobs, inputs


def select(repo: Path, root: Path, system: str) -> dict[str, Any]:
    """Choose the fusion rule from validation predictions and frozen calibrations only."""
    fusion.pair_modality(system)
    pair = fusion.PAIRS[system]
    root = external_directory(root)
    training, cal_cfg = train_config(repo), calibration_config(repo)
    version = evaluate_config(repo)["version"]
    target = selection_path(root, training, version, system)
    if target.exists():
        raise EvaluationError(f"Fusion rule already frozen: {target}")
    jobs, inputs = validation_inputs(root, training, cal_cfg, list(pair))
    seeds: dict[int, dict[str, pd.DataFrame]] = {}
    calibrations, sources = [], {}
    for (name, seed), prediction in jobs.items():
        artifact = prediction.calibration
        run_id = artifact["source_run_id"]
        directory = safe_path(root, f"{training['experiments_dir']}/{run_id}")
        cal = safe_path(
            root, f"{training['experiments_dir']}/calibration/{cal_cfg['version']}/{run_id}"
        )
        seeds.setdefault(seed, {})[name] = fusion.calibrated(prediction.slices, artifact, system)
        calibrations.append(artifact)
        sources[f"{name} seed={seed}"] = {
            "run_id": run_id,
            "val_predictions_sha256": sha256(directory / "val_predictions.parquet"),
            "calibration_sha256": sha256(cal / "calibration.json"),
        }
    k = fusion.frozen_k(calibrations)
    document = {
        "schema": SCHEMA,
        "system": system,
        "parts": list(pair),
        "version": version,
        "calibration_version": cal_cfg["version"],
        "sources": sources,
        "inputs_sha256": inputs,
        **fusion.select_rule(seeds, k, system),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, document)
    return document


def test(repo: Path, root: Path, system: str, *, workers: int = 1) -> Path:
    """Write per-run and paired fusion tables for the test split, refusing existing output."""
    fusion.pair_modality(system)
    pair = fusion.PAIRS[system]
    cfg = evaluate_config(repo)
    require_commit(repo)
    training = train_config(repo)
    output = safe_path(repo, f"{cfg['output_dir']}/{cfg['version']}/test-fusion-{system}")
    if output.exists():
        raise EvaluationError(f"Refusing to overwrite evaluation output: {output}")
    rule_path = selection_path(external_directory(root), training, cfg["version"], system)
    if not rule_path.is_file():
        raise EvaluationError("Freeze the fusion rule on validation before test access")
    selection = _read(rule_path)
    if (
        selection.get("schema") != SCHEMA
        or selection.get("rule") not in fusion.RULES
        or selection.get("system") != system
        or selection.get("parts") != list(pair)
        or selection.get("version") != cfg["version"]
        or selection.get("calibration_version") != calibration_config(repo)["version"]
    ):
        raise EvaluationError("Invalid fusion selection artifact")
    jobs, inputs = load_matrix(
        root,
        training,
        predict_config(repo),
        calibration_config(repo),
        "test",
        names=list(pair),
    )
    if {f"{n} seed={s}": jobs[n, s].calibration["source_run_id"] for n, s in jobs} != {
        job: source["run_id"] for job, source in selection["sources"].items()
    }:
        raise EvaluationError("Test runs differ from the runs the rule was chosen on")
    for source in selection["sources"].values():
        relative = (
            f"{training['experiments_dir']}/calibration/{selection['calibration_version']}/"
            f"{source['run_id']}/calibration.json"
        )
        if inputs.get(relative) != source["calibration_sha256"]:
            raise EvaluationError("Frozen calibration differs from the selection")
    k = fusion.frozen_k([p.calibration for p in jobs.values()])
    if k != selection["k"]:
        raise EvaluationError("Frozen top-k differs from the selection")
    prepared: dict[tuple[str, int], dict[str, pd.DataFrame]] = {}
    for seed in sorted({s for _, s in jobs}):
        parts = {
            n: fusion.calibrated(test_slices(jobs[n, seed]), jobs[n, seed].calibration, system)
            for n in pair
        }
        for name, frames in fusion.system_inputs(parts, k, selection["rule"], system).items():
            prepared[name, seed] = frames
    del jobs
    per_run = seed_intervals(
        prepared, fusion.fusion_measures, cfg, fusion.describe, workers=workers
    )
    measures = {
        job: {m.identity(): m for m in fusion.fusion_measures(v, cfg)}
        for job, v in prepared.items()
    }
    comparisons = []
    for a in pair:
        selected = {job: entries for job, entries in measures.items() if job[0] in (a, system)}
        identities = set.intersection(*(set(entries) for entries in selected.values()))
        for identity in sorted(identities):
            metric, family, stratum, modality, _ = identity
            if metric not in fusion.COMPARED:
                continue
            items = {job: entries[identity] for job, entries in selected.items()}
            comparisons.append(
                {
                    "experiment": "E3-fusion",
                    "a": a,
                    "b": system,
                    "modality": modality,
                    "metric": metric,
                    "family": family,
                    "stratum": stratum,
                    **paired_comparison(items, a, system, cfg),
                }
            )
    inputs[rule_path.relative_to(external_directory(root)).as_posix()] = sha256(rule_path)
    for name in ("train", "predict", "calibration", "evaluate"):
        inputs[f"repo/configs/{name}.toml"] = sha256(repo / "configs" / f"{name}.toml")
    for relative in (
        "python/scripts/fuse_pair.py",
        "python/scripts/evaluate_matrix.py",
        "python/src/medtamper/evaluation/fusion.py",
        "python/src/medtamper/evaluation/intervals.py",
        "python/src/medtamper/evaluation/tables.py",
        "python/src/medtamper/evaluation/stats.py",
        "python/src/medtamper/calibration/fit.py",
    ):
        path = repo / relative
        if path.is_file():
            inputs[f"repo/{relative}"] = sha256(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".fusion-", dir=output.parent))
    try:
        provenance = staging / "inputs.json"
        provenance.write_text(
            json.dumps(
                {"split": "test", "rule": selection["rule"], "sha256": inputs},
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        for name, table in (
            ("fusion_per_run", per_run),
            ("fusion_comparisons", pd.DataFrame(comparisons, dtype=object)),
        ):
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
    """Freeze the rule (--select) or write the test tables (--test)."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select", action="store_true")
    mode.add_argument("--test", action="store_true")
    parser.add_argument("--system", choices=tuple(fusion.PAIRS), required=True)
    parser.add_argument("--workers", type=int, default=1, help="Bootstrap worker processes (>= 1)")
    args = parser.parse_args()
    try:
        if args.select:
            document = select(repo_root(), data_root(), args.system)
            logging.info(
                "Fusion rule %s (seed-mean validation volume AUROC %s)",
                document["rule"],
                document["seed_mean_volume_auroc"],
            )
        else:
            logging.info(
                "Wrote fusion tables to %s",
                test(repo_root(), data_root(), args.system, workers=args.workers),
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
        logging.error("Fusion stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
