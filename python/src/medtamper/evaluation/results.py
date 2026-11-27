"""Deterministic CSV tables and JSON metadata with input and code provenance."""

import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from medtamper.evaluation.stats import EvaluationError

SCHEMA = "medtamper.evaluation/1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision(directory: Path) -> dict[str, Any]:
    try:
        head, status = [
            subprocess.run(
                ["git", "-C", str(directory), *args], capture_output=True, text=True, check=False
            )
            for args in (("rev-parse", "HEAD"), ("status", "--porcelain"))
        ]
    except OSError as exc:
        return {"commit": None, "dirty": None, "reason": str(exc)}
    if head.returncode or status.returncode:
        return {"commit": None, "dirty": None, "reason": (head.stderr or status.stderr).strip()}
    return {"commit": head.stdout.strip(), "dirty": bool(status.stdout.strip()), "reason": None}


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_results(
    table: pd.DataFrame,
    output: Path,
    *,
    predictions: Path,
    config: Path,
    seed: int,
    repo: Path | None = None,
) -> dict[str, Any]:
    """Write <output>.csv and <output>.json, preserving row order and sorting columns.

    JSON contains schema, input_provenance, git, columns and rows. CSV repeats
    schema/provenance fields in every row; the JSON companion retains metadata
    even for empty tables. None is allowed; NaN and infinity are refused in either
    format before any output is written. Cells must be JSON scalar values.
    Git failure is recorded explicitly as unknown, not interpreted as a clean tree.
    Files have UTF-8 encoding, LF newlines and no timestamp or absolute input paths.
    """
    output, predictions, config = Path(output), Path(predictions), Path(config)
    if type(seed) is not int or seed < 0:
        raise EvaluationError("Seed must be a nonnegative integer")
    if not table.columns.is_unique or not all(isinstance(c, str) for c in table.columns):
        raise EvaluationError("Column names must be unique strings")
    columns = sorted(table.columns)
    rows = [[_scalar(v) for v in row] for row in table[columns].itertuples(index=False, name=None)]
    if any(not isinstance(v, (str, bool, int, float, type(None))) for row in rows for v in row):
        raise EvaluationError("Table cells must be JSON scalars")
    csv_path, json_path = output.with_suffix(".csv"), output.with_suffix(".json")
    if any(p.resolve() in {csv_path.resolve(), json_path.resolve()} for p in (predictions, config)):
        raise EvaluationError("Output must not overwrite input provenance files")
    try:
        provenance = {
            "predictions_sha256": _sha256(predictions),
            "config_sha256": _sha256(config),
            "seed": seed,
        }
        git = _git_revision(Path(repo) if repo is not None else Path(__file__).resolve().parent)
        document = {
            "schema": SCHEMA,
            "input_provenance": provenance,
            "git": git,
            "columns": columns,
            "rows": [dict(zip(columns, row, strict=True)) for row in rows],
        }
        encoded = json.dumps(document, allow_nan=False, sort_keys=True, indent=2) + "\n"
        metadata = {
            "schema": SCHEMA,
            **provenance,
            "git_commit": git["commit"],
            "git_dirty": git["dirty"],
            "git_reason": git["reason"],
        }
        if set(metadata) & set(columns):
            raise EvaluationError("Table columns collide with reserved metadata fields")
        # csv.writer avoids pandas' coercion of explicit None into floating NaN.
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow([*metadata, *columns])
        for row in rows:
            writer.writerow([*metadata.values(), *row])
        output.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text(buffer.getvalue(), encoding="utf-8", newline="")
        json_path.write_text(encoded, encoding="utf-8", newline="")
    except (OSError, ValueError, TypeError) as exc:
        raise EvaluationError(f"Could not write evaluation results: {exc}") from exc
    return document
