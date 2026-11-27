"""Strict independent smoke-test configuration."""

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from medtamper.config import ConfigError, load_toml, repo_root


class E2EError(RuntimeError):
    """An invalid smoke-test contract, input, or execution."""


DEFAULTS: dict[str, Any] = {
    "consistency_config": "configs/consistency.toml",
    "scenarios": ["source_signed", "stripped", "signed_after_tamper"],
    "parity_subjects": 1,
    "threads": 1,
    "batch": 8,
    "pixel_threshold": 0.5,
    "now": "2026-11-23T00:00:00Z",
}


def load_config(root: Path | None = None) -> dict[str, Any]:
    """Load known keys only and validate portable identifiers and finite settings."""
    try:
        supplied = load_toml((root or repo_root()) / "configs/e2e.toml")
    except (ConfigError, OSError, ValueError) as exc:
        raise E2EError(f"Cannot read e2e settings: {exc}") from exc
    required = {"version", "run_id", "calibration_version"}
    if set(supplied) - (required | DEFAULTS.keys()) or not required <= supplied.keys():
        raise E2EError("Unexpected or missing e2e keys")
    cfg = {**DEFAULTS, **supplied}
    for key in required:
        if not isinstance(cfg[key], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", cfg[key]):
            raise E2EError(f"Unsafe {key}")
    config_path = cfg["consistency_config"]
    if (
        not isinstance(config_path, str)
        or not config_path
        or "\\" in config_path
        or ":" in config_path
    ):
        raise E2EError("Unsafe consistency_config")
    relative = Path(config_path)
    base = (root or repo_root()).resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.suffix != ".toml"
        or not (base / relative).resolve().is_relative_to(base)
    ):
        raise E2EError("Unsafe consistency_config")
    if not (base / relative).is_file():
        raise E2EError("Missing consistency_config")
    for key in ("parity_subjects", "threads", "batch"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise E2EError(f"{key} must be a positive integer")
    threshold = cfg["pixel_threshold"]
    if (
        type(threshold) not in (float, int)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise E2EError("Invalid pixel_threshold")
    scenarios = cfg["scenarios"]
    if (
        not isinstance(scenarios, list)
        or not scenarios
        or any(not isinstance(s, str) or s not in DEFAULTS["scenarios"] for s in scenarios)
        or len(set(scenarios)) != len(scenarios)
    ):
        raise E2EError("Invalid scenarios")
    try:
        now = datetime.fromisoformat(cfg["now"])
    except (ValueError, TypeError) as exc:
        raise E2EError("Invalid verification time") from exc
    if now.tzinfo is None:
        raise E2EError("Verification time must have an explicit timezone")
    return cfg
