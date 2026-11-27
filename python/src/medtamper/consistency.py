"""Strict wrapper for heuristic series consistency, which is never proof."""

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

INTERPRETATION = (
    "Series consistency is statistical/heuristic evidence, never proof. "
    "Image content is never modified. Tolerances must be fixed on train/val only."
)
CHECKS = {
    "orientation_inconsistent": "Hard",
    "partial_geometry": "Hard",
    "duplicate_position": "Hard",
    "slice_gap": "Hard",
    "instance_number_order": "Hard",
    "frame_of_reference_mismatch": "Hard",
    "patient_id_mismatch": "Hard",
    "dimension_mismatch": "Hard",
    "pixel_spacing_mismatch": "Hard",
    "nonuniform_spacing": "Soft",
    "thickness_spacing_mismatch": "Soft",
    "no_geometry": "Soft",
}


class ConsistencyError(RuntimeError):
    """Invalid consistency input, CLI execution, or output contract."""


def validate(value: Any, config_sha256: str) -> dict[str, Any]:
    """Validate the complete versioned CLI contract and exact configuration hash."""
    try:
        if not isinstance(value, dict) or set(value) != {
            "schema",
            "interpretation",
            "config_sha256",
            "content",
            "report",
        }:
            raise ConsistencyError("Invalid consistency envelope")
        if value["schema"] != "medtamper.consistency/1":
            raise ConsistencyError("Unsupported consistency schema")
        if value["config_sha256"] != config_sha256 or not re.fullmatch(
            r"[0-9a-f]{64}", config_sha256
        ):
            raise ConsistencyError("Consistency configuration hash mismatch")
        content, report = value["content"], value["report"]
        if set(content) != {"study_uid", "series_uid", "series_structure_sha256", "n_instances"}:
            raise ConsistencyError("Invalid content binding")
        n = content["n_instances"]
        if type(n) is not int or n < 1:
            raise ConsistencyError("Invalid instance count")
        if not isinstance(content["series_structure_sha256"], str) or not re.fullmatch(
            r"[0-9a-f]{64}", content["series_structure_sha256"]
        ):
            raise ConsistencyError("Invalid structure digest")
        if set(report) != {"applicable", "findings", "hard", "interpretation"} or any(
            type(report[k]) is not bool for k in ("applicable", "hard")
        ):
            raise ConsistencyError("Invalid consistency report")
        for text in (value["interpretation"], report["interpretation"]):
            if not isinstance(text, str) or "never proof" not in text:
                raise ConsistencyError("Missing evidence interpretation")
        if report["applicable"]:
            if any(
                not isinstance(content[k], str) or not content[k]
                for k in ("study_uid", "series_uid")
            ):
                raise ConsistencyError("Missing DICOM identity")
        elif content["study_uid"] is not None or content["series_uid"] is not None:
            raise ConsistencyError("Non-DICOM identity")
        findings = report["findings"]
        if not isinstance(findings, list):
            raise ConsistencyError("Invalid findings")
        order = []
        for f in findings:
            if not isinstance(f, dict) or set(f) != {"check", "severity", "positions", "detail"}:
                raise ConsistencyError("Invalid finding")
            if f["check"] not in CHECKS or f["severity"] != CHECKS[f["check"]]:
                raise ConsistencyError("Unknown check or incorrect severity")
            positions = f["positions"]
            if (
                not isinstance(positions, list)
                or not positions
                or any(type(p) is not int or not 0 <= p < n for p in positions)
                or len(set(positions)) != len(positions)
            ):
                raise ConsistencyError("Invalid finding positions")
            if not isinstance(f["detail"], str) or not f["detail"]:
                raise ConsistencyError("Missing finding reason")
            order.append((f["check"], positions[0]))
        if (
            order != sorted(order)
            or report["hard"] != any(f["severity"] == "Hard" for f in findings)
            or (not report["applicable"] and findings)
        ):
            raise ConsistencyError("Inconsistent finding summary")
    except (KeyError, TypeError, ValueError) as exc:
        raise ConsistencyError(f"Invalid consistency JSON: {exc}") from exc
    return value


def check(series: Path, config: Path, binary: Path) -> dict[str, Any]:
    """Run the standalone verifier check once and validate its JSON output."""
    try:
        digest = hashlib.sha256(config.read_bytes()).hexdigest()
        result = subprocess.run(
            [str(binary), "check", "--consistency", str(config), str(series)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise ConsistencyError(f"Consistency CLI exited {result.returncode}: {result.stderr}")
        value = json.loads(result.stdout)
    except (OSError, ValueError) as exc:
        raise ConsistencyError(f"Cannot run consistency check: {exc}") from exc
    return validate(value, digest)
