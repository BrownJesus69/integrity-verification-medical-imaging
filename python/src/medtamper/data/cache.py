"""Lossless, hash-identified training caches, excluding held-out data."""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from medtamper.config import repo_root
from medtamper.tamper.families import REGISTRY
from medtamper.tamper.io import read_ct, read_mri
from medtamper.tamper.regions import anatomy
from medtamper.tamper.types import Array

FILES = ("image.npy", "mask_changed.npy", "meta.json")
HELD_OUT = {"inpaint", "lesion_removal"}
MANIFEST = "manifest.json"
# Written after every built sample; its presence marks the cache as incomplete.
PARTIAL = "manifest.partial.json"
PARTIAL_SCHEMA = "medtamper.cache-partial/1"


class LocalizerError(RuntimeError):
    """Invalid localizer inputs, cache identity, or execution settings."""


def _resolve_existing(path: Path) -> Path:
    """Strictly resolve the deepest existing ancestor and append the missing tail."""
    path = Path(os.path.abspath(path))
    missing: list[str] = []
    while not os.path.lexists(path):
        missing.append(path.name)
        path = path.parent
    return path.resolve(strict=True).joinpath(*reversed(missing))


def safe_path(root: Path, relative: str) -> Path:
    """Join a portable relative path under ``root``, rejecting escapes through links.

    Only the deepest existing ancestor is resolved (strictly). Non-strict resolution of
    a not-yet-created path is unreliable on Windows while other workers create sibling
    directories: it can return a ``//?/``-prefixed path that fails a correct check.
    """
    if (
        not isinstance(relative, str)
        or not relative
        or any(p in ("", ".", "..") for p in relative.split("/"))
        or any(c in relative for c in '\\:<>"|?*')
        or Path(relative).is_absolute()
        or Path(relative).drive
    ):
        raise LocalizerError(f"Unsafe relative path: {relative}")
    base = _resolve_existing(root)
    target = base.joinpath(*relative.split("/"))
    existing = target
    while not os.path.lexists(existing):
        existing = existing.parent
    real = existing.resolve(strict=True)
    # If nothing below a not-yet-created root exists, the deepest existing path is an
    # ancestor of the root and no link below the root can redirect the target.
    if not (real.is_relative_to(base) or base.is_relative_to(real)):
        raise LocalizerError(f"Path escapes root: {relative}")
    return target


def external_directory(path: Path) -> Path:
    """Refuse artifacts anywhere inside the repository."""
    target = path.resolve()
    if target.is_relative_to(repo_root().resolve()):
        raise LocalizerError("Artifacts must be outside the repository")
    return target


def sha256(path: Path) -> str:
    """Stream a file's SHA256 without loading its contents into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Publish finite JSON via a sibling temporary file."""
    temp = safe_path(path.parent, path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def slice_labels(mask: Array, family: str, recipe: dict[str, Any]) -> Array:
    """Derive slice targets only from exact masks and recorded deletion gaps (z,y,x)."""
    if mask.ndim != 3 or not mask.shape[0]:
        raise LocalizerError("Expected nonempty z,y,x changed mask")
    labels = mask.any(axis=(1, 2)).astype(np.uint8)
    if family == "clean" and labels.any():
        raise LocalizerError("Clean sample contains changed pixels")
    if family == "slice_delete":
        ops = recipe.get("effects", {}).get("slice_ops", [])
        deletions = [op for op in ops if op.get("op") == "delete"]
        if not deletions:
            raise LocalizerError("Deletion recipe has no gap")
        for op in deletions:
            gap = op.get("gap_after_output_position")
            if type(gap) is not int:
                raise LocalizerError("Deletion gap must be an integer")
            labels[np.clip([gap, gap + 1], 0, len(labels) - 1)] = 1
    return labels


def _eligible(row: dict[str, Any]) -> None:
    if row["split"] not in ("train", "val"):
        raise LocalizerError("Only train/val samples are permitted")
    held = row.get("held_out", False)
    if str(held).lower() not in ("false", "0") or row["family"] in HELD_OUT:
        raise LocalizerError("Held-out sample is forbidden in train/val")
    if row["family"] not in REGISTRY or row["family"] == "metadata":
        raise LocalizerError("Unsupported cache family")
    if row["dataset"] not in ("lidc", "msd"):
        raise LocalizerError("Unknown dataset")


def _build_sample(args: tuple[Path, Path, dict[str, Any]]) -> dict[str, Any]:
    source, destination, row = args
    _eligible(row)
    src = safe_path(source, row["sample_id"])
    out = safe_path(destination, row["sample_id"])
    recipe_path = safe_path(src, "recipe.json")
    if sha256(recipe_path) != row["recipe_sha256"]:
        raise LocalizerError("Source recipe hash differs from index")
    recipe = json.loads(recipe_path.read_text())
    for key in ("sample_id", "dataset", "subject_id", "split", "family"):
        if recipe[key] != row[key]:
            raise LocalizerError(f"Recipe/index mismatch: {key}")
    if recipe["held_out"]:
        raise LocalizerError("Held-out recipe")
    for name, expected in recipe["outputs"].items():
        if sha256(safe_path(src, name)) != expected:
            raise LocalizerError(f"Source output hash mismatch: {name}")
    ct = row["dataset"] == "lidc"
    vol = read_ct(safe_path(src, "image")) if ct else read_mri(safe_path(src, "image.nii.gz"))
    if ct:
        if any(
            float(ds.RescaleSlope) != 1 or not float(ds.RescaleIntercept).is_integer()
            for ds in vol.datasets
        ):
            raise LocalizerError("Lossless CT cache requires slope 1 and integer intercept")
        hu = vol.values()
        if hu.min() < -32768 or hu.max() > 32767:
            raise LocalizerError("CT HU exceeds int16 range")
        image = hu.transpose(2, 1, 0).astype(np.int16)
    else:
        if vol.data.shape[3] != 4 or not np.isfinite(vol.data).all():
            raise LocalizerError("MRI requires four finite float32 channels")
        image = vol.data.transpose(2, 3, 1, 0).astype(np.float32)
    mask_image = nib.load(safe_path(src, "mask_changed.nii.gz"))
    mask = np.asanyarray(mask_image.dataobj)
    if (
        mask.shape != vol.data.shape[:3]
        or not np.allclose(mask_image.affine, vol.affine)
        or mask.dtype != np.uint8
        or not np.isin(mask, [0, 1]).all()
    ):
        raise LocalizerError("Changed mask has invalid geometry or values")
    mask = mask.transpose(2, 1, 0)
    body = anatomy(vol).transpose(2, 1, 0)
    _, ys, xs = np.nonzero(body)
    if not len(ys):
        raise LocalizerError("Empty body/brain mask")
    meta = {
        **{k: row[k] for k in ("sample_id", "dataset", "subject_id", "split", "family")},
        "shape": list(image.shape),
        "spacing": list(vol.spacing),
        "bbox": [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1],
        "slice_labels": slice_labels(mask, row["family"], recipe).tolist(),
        "recipe_sha256": row["recipe_sha256"],
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, array in (("image.npy", image), ("mask_changed.npy", mask)):
        with safe_path(out, name + ".tmp").open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        safe_path(out, name + ".tmp").replace(safe_path(out, name))
    write_json(safe_path(out, "meta.json"), meta)
    return {**meta, "hashes": {name: sha256(safe_path(out, name)) for name in FILES}}


def build_cache(
    source: Path,
    destination: Path,
    *,
    workers: int = 1,
    rebuild: bool = False,
    subject: str | None = None,
) -> dict[str, Any]:
    """Cache written train/val samples, skipping test rows before any sample reads."""
    destination = external_directory(destination)
    source = source.resolve()
    if (
        source == destination
        or source.is_relative_to(destination)
        or destination.is_relative_to(source)
    ):
        raise LocalizerError("Cache and tampered set must be disjoint")
    if type(workers) is not int or workers < 1:
        raise LocalizerError("workers must be positive")
    index = pd.read_csv(safe_path(source, "index.csv"), keep_default_na=False)
    rows = index.loc[
        (index.status == "written") & (index.split != "test") & (index.family != "metadata")
    ].to_dict("records")
    if subject is not None:
        rows = [r for r in rows if r["subject_id"] == subject]
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)) or not rows:
        raise LocalizerError("Require unique, nonempty train/val samples")
    for row in rows:
        _eligible(row)
        safe_path(source, row["sample_id"])
        safe_path(destination, row["sample_id"])
    manifest_path = safe_path(destination, MANIFEST)
    partial_path = safe_path(destination, PARTIAL)
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"samples": []}
    previous = {r["sample_id"]: r for r in old["samples"]}
    if partial_path.exists():
        # Entries from an interrupted build are reused only after the hash checks below.
        partial = json.loads(partial_path.read_text())
        if partial.get("schema") != PARTIAL_SCHEMA:
            raise LocalizerError("Invalid partial cache manifest")
        previous.update({r["sample_id"]: r for r in partial["samples"]})
    ready: list[dict[str, Any]] = []
    pending = []
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        cached = previous.get(row["sample_id"])
        folder = safe_path(destination, row["sample_id"])
        if (
            not rebuild
            and cached
            and all(
                cached.get(k) == row[k]
                for k in ("sample_id", "dataset", "subject_id", "split", "family", "recipe_sha256")
            )
            and set(cached["hashes"]) == set(FILES)
            and all(
                safe_path(folder, n).is_file() and sha256(safe_path(folder, n)) == h
                for n, h in cached["hashes"].items()
            )
        ):
            ready.append(cached)
        else:
            pending.append((source, destination, row))
    destination.mkdir(parents=True, exist_ok=True)

    def record(sample: dict[str, Any]) -> None:
        # Persist progress after every sample so a crash loses at most in-flight work.
        ready.append(sample)
        samples = sorted(ready, key=lambda r: r["sample_id"])
        write_json(partial_path, {"schema": PARTIAL_SCHEMA, "samples": samples})

    if pending and workers == 1:
        for arg in pending:
            record(_build_sample(arg))
    elif pending:
        failures: list[tuple[str, BaseException]] = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_build_sample, arg): arg[2]["sample_id"] for arg in pending}
            for future in as_completed(futures):
                error = future.exception()
                if error is None:
                    record(future.result())
                else:
                    failures.append((futures[future], error))
        if failures:
            sample_id, error = min(failures, key=lambda f: f[0])
            raise LocalizerError(
                f"{len(failures)} cache samples failed; progress kept in {PARTIAL}; "
                f"first: {sample_id}: {error!r}"
            ) from error
    if subject is not None:
        # A subject-filtered build adds to the manifest; it must not drop other subjects.
        selected = {r["sample_id"] for r in ready}
        ready.extend(r for r in old["samples"] if r["sample_id"] not in selected)
    manifest = {
        "schema": "medtamper.cache/1",
        "samples": sorted(ready, key=lambda r: r["sample_id"]),
    }
    write_json(manifest_path, manifest)
    if partial_path.exists():
        partial_path.unlink()
    return manifest


def load_cache(root: Path) -> tuple[dict[str, Any], str]:
    """Verify the complete dataset identity before constructing training datasets."""
    if safe_path(root, PARTIAL).exists():
        raise LocalizerError(f"Cache build is incomplete or interrupted ({PARTIAL} present)")
    path = safe_path(root, MANIFEST)
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "medtamper.cache/1" or not manifest.get("samples"):
        raise LocalizerError("Invalid cache manifest")
    ids = []
    for row in manifest["samples"]:
        _eligible(row)
        ids.append(row["sample_id"])
        folder = safe_path(root, row["sample_id"])
        if set(row["hashes"]) != set(FILES):
            raise LocalizerError("Missing cache hashes")
        for name, expected in row["hashes"].items():
            if sha256(safe_path(folder, name)) != expected:
                raise LocalizerError(f"Cache hash mismatch: {row['sample_id']}/{name}")
        meta = json.loads(safe_path(folder, "meta.json").read_text())
        if any(meta[k] != v for k, v in row.items() if k != "hashes"):
            raise LocalizerError("Cache metadata differs from manifest")
    if len(set(ids)) != len(ids):
        raise LocalizerError("Duplicate cache samples")
    return manifest, sha256(path)
