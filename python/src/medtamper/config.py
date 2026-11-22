"""Resolve repository configuration and external artifact locations."""

import math
import os
import tomllib
from pathlib import Path
from typing import Any, Literal

DataKind = Literal["raw", "derived", "experiments", "checkpoints", "logs", "cache"]
_KINDS = ("raw", "derived", "experiments", "checkpoints", "logs", "cache")


class ConfigError(RuntimeError):
    """Configuration is missing, unreadable, or invalid."""


def repo_root(start: Path | None = None) -> Path:
    """Walk upward from this module (or a test location) to storage configuration."""
    origin = (start if start is not None else Path(__file__)).resolve()
    if origin.is_file():
        origin = origin.parent
    for candidate in (origin, *origin.parents):
        if (candidate / "configs" / "storage.toml").is_file():
            return candidate
    raise ConfigError(f"No configs/storage.toml found above {origin}")


def load_toml(path: str | Path) -> dict[str, Any]:
    """Load TOML and preserve the underlying failure as a configuration error."""
    try:
        with Path(path).open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Cannot load configuration {path}: {exc}") from exc


def _storage(root: Path | None) -> dict[str, Any]:
    base = root if root is not None else repo_root()
    for name in ("storage.local.toml", "storage.toml"):
        path = base / "configs" / name
        if path.is_file():
            storage = load_toml(path).get("storage")
            if not isinstance(storage, dict):
                raise ConfigError(f"Missing [storage] table in {path}")
            return storage
    raise ConfigError(f"No storage configuration found in {base / 'configs'}")


def data_root(root: Path | None = None) -> Path:
    """Resolve environment override, then local config, then default config."""
    override = os.environ.get("MEDTAMPER_DATA_ROOT")
    if override:
        return Path(override)
    configured = _storage(root).get("data_root")
    if not isinstance(configured, str) or not configured.strip():
        raise ConfigError("storage.data_root must be a nonempty path string")
    return Path(configured)


def data_dir(kind: DataKind, root: Path | None = None) -> Path:
    """Return a configured artifact subdirectory without creating it."""
    if kind not in _KINDS:
        raise ConfigError(f"Unknown data directory kind: {kind}")
    storage = _storage(root)
    subdirs = storage.get("subdirs", {})
    if not isinstance(subdirs, dict):
        raise ConfigError("storage.subdirs must be a table")
    subdir = subdirs.get(kind, kind)
    if not isinstance(subdir, str) or not subdir.strip():
        raise ConfigError(f"storage.subdirs.{kind} must be a nonempty relative path")
    relative = Path(subdir)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ConfigError(f"storage.subdirs.{kind} must stay within data_root")
    return data_root(root) / relative


def data_config(root: Path | None = None) -> dict[str, Any]:
    """Load validated metadata settings, resolving paths without creating directories.

    ``root`` selects a repository root, including its storage configuration.
    """
    base = (root if root is not None else repo_root()).resolve()
    cfg = load_toml(base / "configs" / "data.toml")
    required = {
        "lidc": ("dicom_root", "xml_zip", "tcia_listing_glob", "hash_index"),
        "msd": ("root",),
        "metadata": ("out_dir", "version"),
        "nodules": ("cluster_distance_mm",),
        "splits": (
            "version",
            "seed",
            "fractions",
            "out_dir",
            "force_test_file",
            "msd_near_duplicate_r",
            "msd_longitudinal_r",
            "msd_longitudinal_max_gap",
            "msd_longitudinal_min_dice",
        ),
    }
    for section, keys in required.items():
        if not isinstance(cfg.get(section), dict):
            raise ConfigError(f"Missing [{section}] table")
        for key in keys:
            if key not in cfg[section]:
                raise ConfigError(f"Missing {section}.{key}")
    fractions = cfg["splits"]["fractions"]
    if (
        not isinstance(fractions, dict)
        or set(fractions) != {"train", "val", "test"}
        or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
            for v in fractions.values()
        )
        or not math.isclose(sum(fractions.values()), 1.0, rel_tol=0, abs_tol=1e-9)
    ):
        raise ConfigError("splits.fractions must contain train/val/test and sum to 1")
    for section in ("metadata", "splits"):
        if not isinstance(cfg[section]["version"], str) or not cfg[section]["version"]:
            raise ConfigError(f"{section}.version must be a nonempty string")
        if Path(cfg[section]["version"]).name != cfg[section]["version"]:
            raise ConfigError(f"{section}.version must be a filename component")
    if not isinstance(cfg["splits"]["seed"], int) or cfg["splits"]["seed"] < 0:
        raise ConfigError("splits.seed must be a nonnegative integer")
    for section, key, lower, upper in (
        ("nodules", "cluster_distance_mm", 0, math.inf),
        ("splits", "msd_near_duplicate_r", -1, 1),
        ("splits", "msd_longitudinal_r", -1, 1),
        ("splits", "msd_longitudinal_max_gap", 0, math.inf),
        ("splits", "msd_longitudinal_min_dice", 0, 1),
    ):
        value = cfg[section][key]
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not lower <= value <= upper
        ):
            raise ConfigError(f"Invalid {section}.{key}")
    splits = cfg["splits"]
    if not isinstance(splits["msd_longitudinal_max_gap"], int):
        raise ConfigError("splits.msd_longitudinal_max_gap must be an integer")
    if splits["msd_longitudinal_r"] > splits["msd_near_duplicate_r"]:
        raise ConfigError("MSD link thresholds must satisfy longitudinal <= near")
    artifact_root = data_root(base).resolve()
    for section, keys in {
        "lidc": required["lidc"],
        "msd": ("root",),
        "metadata": ("out_dir",),
        "splits": ("out_dir", "force_test_file"),
    }.items():
        anchor = base if section == "splits" else artifact_root
        for key in keys:
            value = cfg[section][key]
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{section}.{key} must be a nonempty relative path")
            relative = Path(value)
            if relative.is_absolute() or relative.drive or ".." in relative.parts:
                raise ConfigError(f"{section}.{key} must stay within its root")
            cfg[section][key] = anchor / relative
    cfg["data_root"] = artifact_root
    return cfg
