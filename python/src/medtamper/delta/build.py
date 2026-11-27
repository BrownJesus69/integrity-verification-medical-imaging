"""Subject-bounded, resumable delta cache construction."""

import json
import logging
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from medtamper.data.cache import external_directory, sha256, slice_labels, write_json
from medtamper.delta.format import (
    MANIFEST,
    PARTIAL,
    SCHEMA,
    DeltaError,
    bounding_box,
    encode,
    image_digest,
    path,
    training_image,
    verify,
)
from medtamper.delta.reader import check_files, read_json
from medtamper.tamper.families import REGISTRY
from medtamper.tamper.pipeline import _source
from medtamper.tamper.recipes import (
    canonical,
    digest,
    make_sample,
    software_versions,
    write_result,
)
from medtamper.tamper.regions import anatomy
from medtamper.tamper.types import Array, FamilyResult


def _verified(folder: Path, hashes: dict[str, str], names: set[str]) -> bool:
    try:
        check_files(folder, hashes, names)
    except DeltaError as exc:
        logging.info("Rebuilding unverified artifact: %s", exc)
        return False
    return True


def write_sample(
    clean: Array,
    result: FamilyResult,
    row: dict[str, Any],
    recipe: dict[str, Any],
    folder: Path,
    level: int,
) -> dict[str, Any]:
    """Write a verified sample, retaining byte-identical legacy recipe hashes."""
    folder.mkdir(parents=True, exist_ok=True)
    # Legacy recipes bind serialized outputs. Keep only one temporary result at a time.
    with tempfile.TemporaryDirectory(prefix=".outputs-", dir=folder) as temp:
        recipe = {**recipe, "outputs": write_result(result, Path(temp), level)}
    raw = (json.dumps(recipe, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path(folder, "recipe.json").write_bytes(raw)
    recipe_hash = sha256(path(folder, "recipe.json"))
    image = training_image(result.volume)
    mask = result.mask_changed.transpose(2, 1, 0).astype(np.uint8)
    delta = encode(clean, image, mask, recipe)
    np.savez(path(folder, "delta.npz"), allow_pickle=False, **delta)
    # Verify what was actually persisted, rather than only the arrays before serialization.
    with np.load(path(folder, "delta.npz"), allow_pickle=False) as archive:
        verify(clean, {name: archive[name] for name in archive.files}, image, mask)
    body = anatomy(result.volume).transpose(2, 1, 0)
    body_box = bounding_box(body)
    if not body_box.any():
        raise DeltaError("Empty body/brain mask")
    meta = {
        **{k: row[k] for k in ("sample_id", "dataset", "subject_id", "split", "family")},
        "shape": list(image.shape),
        "spacing": list(result.volume.spacing),
        "bbox": body_box[2:].tolist(),
        "slice_labels": slice_labels(mask, row["family"], recipe).tolist(),
        "recipe_sha256": recipe_hash,
        "held_out": row["held_out"],
        "image_sha256": image_digest(image),
        "mask_sha256": image_digest(mask),
        "files": {name: sha256(path(folder, name)) for name in ("delta.npz", "recipe.json")},
    }
    write_json(path(folder, "meta.json"), meta)
    return {**meta, "hashes": {**meta["files"], "meta.json": sha256(path(folder, "meta.json"))}}


def _subject(
    subject: dict[str, Any],
    cfg: dict[str, Any],
    root: Path,
    destination: Path,
    previous: dict[str, Any] | None,
    old_samples: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], int]:
    key = f"{subject['dataset']}/{subject['subject_id']}"
    source_identity = {
        k: subject[k]
        for k in ("dataset", "subject_id", "split", "source_id", "source_rel", "label_rel")
        if k in subject
    }
    clean_folder = path(destination, f"subjects/{key}")
    families = [
        f for f in REGISTRY if subject["split"] == "test" or f not in cfg["held_out_families"]
    ]
    same = previous is not None and previous.get("source") == source_identity
    clean_ok = bool(
        same
        and previous is not None
        and _verified(clean_folder, {"clean.npy": previous["clean_sha256"]}, {"clean.npy"})
    )
    reused, pending, skipped = [], [], []
    old_skips = {r["family"]: r for r in previous.get("skipped", [])} if same and previous else {}
    for family in families:
        sample_id = f"{key}/{family}"
        old = old_samples.get(sample_id)
        if (
            clean_ok
            and old
            and _verified(
                path(destination, f"samples/{sample_id}"),
                old["hashes"],
                {"delta.npz", "recipe.json", "meta.json"},
            )
        ):
            reused.append(old)
        elif clean_ok and family in old_skips:
            skipped.append(old_skips[family])
        else:
            pending.append(family)
    if not pending and previous:
        return previous, reused, skipped, len(reused)
    vol, ctx = _source(subject, root)
    clean = training_image(vol)
    with tempfile.TemporaryDirectory(prefix=".subject-", dir=destination) as temp:
        stage = Path(temp)
        np.save(path(stage, "clean.npy"), clean, allow_pickle=False)
        clean_hash = sha256(path(stage, "clean.npy"))
        if clean_ok and previous and clean_hash != previous["clean_sha256"]:
            raise DeltaError(f"Source changed while resuming {key}")
        built = []
        for family in pending:
            row, recipe, result = make_sample(vol, subject, family, cfg, ctx)
            if recipe is None or result is None:
                skipped.append(row)
            else:
                built.append(
                    write_sample(
                        clean, result, row, recipe, path(stage, family), cfg["write"]["gzip_level"]
                    )
                )
            del result
        # No published manifest can reference these files until the entire subject verifies.
        clean_folder.mkdir(parents=True, exist_ok=True)
        if not clean_ok:
            path(stage, "clean.npy").replace(path(clean_folder, "clean.npy"))
        for meta in built:
            target = path(destination, f"samples/{meta['sample_id']}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.rmtree(path(destination, f"samples/{meta['sample_id']}"))
            path(stage, meta["family"]).rename(target)
        entry = {
            "subject_key": key,
            "clean_sha256": clean_hash,
            "shape": list(clean.shape),
            "source": source_identity,
            "skipped": skipped,
        }
    return entry, [*reused, *built], skipped, len(reused)


def build_delta_cache(
    subjects: list[dict[str, Any]],
    cfg: dict[str, Any],
    root: Path,
    destination: Path | None = None,
    *,
    workers: int = 1,
) -> dict[str, Any]:
    """Build or extend a cache, checkpointing only complete verified subjects."""
    start = time.monotonic()
    try:
        root = root.resolve()
        destination = external_directory(
            destination
            if destination is not None
            else path(root, f"derived/delta/{cfg['version']}")
        )
        if destination == root or not destination.is_relative_to(root):
            raise DeltaError("Delta destination must be strictly inside the data root")
        if type(workers) is not int or workers < 1 or not subjects:
            raise DeltaError("Require positive workers and a nonempty subject selection")
        keys = []
        for subject in subjects:
            for field in ("dataset", "subject_id"):
                value = subject[field]
                if not isinstance(value, str) or "/" in value:
                    raise DeltaError(f"Invalid {field}")
                path(destination, value)
            if subject["dataset"] not in ("lidc", "msd") or subject["split"] not in (
                "train",
                "val",
                "test",
            ):
                raise DeltaError("Unknown dataset or split")
            for field in ("source_rel", "label_rel"):
                if field in subject:
                    path(root, subject[field])
            keys.append(f"{subject['dataset']}/{subject['subject_id']}")
        if len(set(keys)) != len(keys):
            raise DeltaError("Duplicate subjects")
        destination.mkdir(parents=True, exist_ok=True)
        manifest_path, partial_path = path(destination, MANIFEST), path(destination, PARTIAL)
        identity = {
            "schema": SCHEMA,
            "config_sha256": digest(canonical(cfg)),
            "software": software_versions(),
        }
        previous = {**identity, "subjects": [], "samples": []}
        if partial_path.exists() or manifest_path.exists():
            previous = read_json(partial_path if partial_path.exists() else manifest_path)
            if any(previous.get(k) != v for k, v in identity.items()):
                raise DeltaError("Existing delta build has different configuration or software")
        entries = {s["subject_key"]: s for s in previous["subjects"]}
        samples = {s["sample_id"]: s for s in previous["samples"]}

        def checkpoint() -> dict[str, Any]:
            value = {
                **identity,
                "subjects": sorted(entries.values(), key=lambda r: r["subject_key"]),
                "samples": sorted(samples.values(), key=lambda r: r["sample_id"]),
            }
            write_json(partial_path, value)
            return value

        checkpoint()
        args = [
            (s, cfg, root, destination, entries.get(k), samples)
            for s, k in zip(subjects, keys, strict=True)
        ]

        def record(
            batch: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], int],
        ) -> None:
            entry, ready, skipped, reused = batch
            key = entry["subject_key"]
            entries[key] = entry
            for sample_id in list(samples):
                if sample_id.rsplit("/", 1)[0] == key:
                    del samples[sample_id]
            samples.update({r["sample_id"]: r for r in ready})
            checkpoint()
            logging.info(
                "Verified %s: %d samples (%d reused), %d skipped",
                key,
                len(ready),
                reused,
                len(skipped),
            )

        # A failed subject never blocks the others: each verified subject is checkpointed as
        # soon as it completes, each failure is logged at once, and the build raises at the end.
        failures: list[tuple[str, Exception]] = []

        def failed(key: str, exc: Exception) -> None:
            failures.append((key, exc))
            logging.error("Failed %s: %s: %s", key, type(exc).__name__, exc, exc_info=exc)

        if workers == 1:
            for arg, key in zip(args, keys, strict=True):
                try:
                    batch = _subject(*arg)
                except Exception as exc:  # logged, then reported as DeltaError
                    failed(key, exc)
                    continue
                record(batch)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_subject, *arg): key for arg, key in zip(args, keys, strict=True)
                }
                for future in as_completed(futures):
                    try:
                        batch = future.result()
                    except Exception as exc:  # logged, then reported as DeltaError
                        failed(futures[future], exc)
                        continue
                    record(batch)
        if failures:
            key, exc = failures[0]
            raise DeltaError(
                f"{len(failures)} subject(s) failed; verified subjects are checkpointed and a "
                f"rerun resumes. First: {key}: {type(exc).__name__}: {exc}. All: "
                + ", ".join(k for k, _ in failures)
            )
        manifest = checkpoint()
        write_json(manifest_path, manifest)
        partial_path.unlink()
        logging.info("Delta build finished in %.2f seconds", time.monotonic() - start)
        return manifest
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        if isinstance(exc, DeltaError):
            raise
        raise DeltaError(f"Delta build failed: {exc}") from exc
