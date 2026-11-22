"""Shared helpers for dataset acquisition scripts.

Standard library only, so these scripts run before the research environment
exists. Every download is resumable and every completed item is recorded in
an append-only JSONL ledger under ``<data_root>/logs/acquisition``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
import tomllib
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def data_root() -> Path:
    """Resolve the large-artifact root from env, local config, or default config."""
    env = os.environ.get("MEDTAMPER_DATA_ROOT")
    if env:
        return Path(env)
    for name in ("storage.local.toml", "storage.toml"):
        cfg = REPO_ROOT / "configs" / name
        if cfg.is_file():
            with cfg.open("rb") as fh:
                return Path(tomllib.load(fh)["storage"]["data_root"])
    raise SystemExit("No storage config found (configs/storage.toml) and MEDTAMPER_DATA_ROOT unset")


def utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def append_ledger(ledger: Path, record: dict) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def safe_extract_zip(zip_path: Path, dest: Path) -> list[Path]:
    """Extract a zip, refusing absolute paths and parent-directory traversal."""
    dest = dest.resolve()
    out: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest) + os.sep) and target != dest:
                raise ValueError(f"Unsafe path in archive {zip_path.name}: {member.filename!r}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                while block := src.read(1 << 20):
                    dst.write(block)
            out.append(target)
    return out


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True, file=sys.stderr)
