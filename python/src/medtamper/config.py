"""Resolve repository configuration and external artifact locations."""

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
