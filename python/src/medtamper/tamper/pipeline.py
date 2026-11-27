"""Subject-bounded generation and replay with deterministic index ordering."""

import json
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from medtamper.tamper.families import REGISTRY
from medtamper.tamper.io import read_ct, read_mri
from medtamper.tamper.recipes import (
    canonical,
    digest,
    file_hashes,
    generate_sample,
    resample_matches,
    software_versions,
    verify_sample,
)
from medtamper.tamper.types import TamperError, Volume


def _safe(root: Path, relative: str) -> Path:
    path = Path(relative)
    if (
        path.is_absolute()
        or path.drive
        or ".." in path.parts
        or "\\" in relative
        or ":" in relative
    ):
        raise TamperError(f"Unsafe relative path: {relative}")
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise TamperError(f"Path escapes root: {relative}")
    return target


def _source(subject: dict[str, Any], root: Path) -> tuple[Volume, dict[str, Any]]:
    path = _safe(root, subject["source_rel"])
    if subject["dataset"] == "lidc":
        return read_ct(path), {
            "nodules": subject.get("nodules", []),
            "annotations": subject.get("annotations", []),
        }
    if subject["dataset"] != "msd":
        raise TamperError("Unknown dataset")
    vol = read_mri(path)
    label_img = nib.load(_safe(root, subject["label_rel"]))
    label = np.asanyarray(label_img.dataobj)
    if label.shape != vol.data.shape[:3] or not np.allclose(label_img.affine, vol.affine):
        raise TamperError("Tumour label geometry differs from image")
    return vol, {"label": label}


def _generate_subject(
    args: tuple[dict[str, Any], dict[str, Any], Path, Path],
) -> list[dict[str, Any]]:
    subject, cfg, root, output = args
    vol, ctx = _source(subject, root)
    rows = []
    for family in REGISTRY:
        if family in cfg["held_out_families"] and subject["split"] != "test":
            continue
        destination = _safe(output, f"{subject['dataset']}/{subject['subject_id']}/{family}")
        rows.append(generate_sample(vol, subject, family, cfg, ctx, destination))
    return rows


def prepare_subjects(
    pilot: pd.DataFrame, metadata: Path, version: str, *, split: str = "all"
) -> list[dict[str, Any]]:
    """Attach source paths and annotations to pilot or full split selections.

    Full selections supply ``dataset,id,split``. CT sources prefer gap-free series,
    then greater slice counts, then UID; explicit pilot sources remain unchanged.
    """
    if split not in ("all", "train", "val", "test"):
        raise TamperError("Unknown split selection")
    pilot = pilot.copy()
    if split != "all":
        pilot = pilot.loc[pilot.split == split]
    if "subject_id" not in pilot:
        pilot = pilot.rename(columns={"id": "subject_id"})
    nodules = pd.read_parquet(metadata / f"lidc_nodules_{version}.parquet")
    annotations = pd.read_parquet(metadata / f"lidc_annotations_{version}.parquet")
    cases = pd.read_parquet(metadata / f"msd_cases_{version}.parquet").set_index("case_id")
    subjects = []
    series = None
    for row in pilot.to_dict("records"):
        if row["dataset"] == "lidc":
            if not isinstance(row.get("source_id"), str):
                if series is None:
                    series = pd.read_parquet(metadata / f"lidc_series_{version}.parquet")
                choices = series.loc[series.patient_id == row["subject_id"]].sort_values(
                    ["has_gaps", "n_slices", "series_uid"], ascending=[True, False, True]
                )
                if choices.empty:
                    raise TamperError(f"No source series for {row['subject_id']}")
                chosen = choices.iloc[0]
                row.update(source_id=str(chosen.series_uid), source_rel=str(chosen.rel_dir))
            row["nodules"] = nodules.loc[nodules.series_uid == row["source_id"]].to_dict("records")
            row["annotations"] = annotations.loc[
                annotations.series_uid == row["source_id"]
            ].to_dict("records")
        elif row["dataset"] == "msd":
            if not isinstance(row.get("source_id"), str):
                row["source_id"] = row["subject_id"]
                row["source_rel"] = str(cases.loc[row["source_id"], "image_rel"])
            row["label_rel"] = str(cases.loc[row["source_id"], "label_rel"])
        else:
            raise TamperError("Unknown pilot dataset")
        subjects.append(row)
    return subjects


def generate_cohort(
    subjects: list[dict[str, Any]],
    cfg: dict[str, Any],
    root: Path,
    output: Path,
    workers: int = 3,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Stage all samples and publish only after all subject workers succeed."""
    if workers < 1:
        raise TamperError("workers must be positive")
    if output.resolve() == root.resolve() or not output.resolve().is_relative_to(root.resolve()):
        raise TamperError("Output target must stay within data root")
    if output.parent.exists() and not overwrite:
        raise TamperError(f"Version directory already exists: {output.parent}; use --overwrite")
    for subject in subjects:
        for key in ("dataset", "subject_id"):
            value = subject[key]
            if (
                not isinstance(value, str)
                or not value
                or any(c in value for c in '/\\:<>"|?*')
                or value in (".", "..")
            ):
                raise TamperError(f"Unsafe {key}")
    keys = [(s["dataset"], s["subject_id"]) for s in subjects]
    if len(set(keys)) != len(keys) or not subjects:
        raise TamperError("Cohort must have unique, nonempty subjects")
    if any(s["split"] not in ("train", "val", "test") for s in subjects):
        raise TamperError("Unknown subject split")
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        args = [(s, cfg, root, temp) for s in subjects]
        if workers == 1:
            batches = [_generate_subject(a) for a in args]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                batches = list(pool.map(_generate_subject, args))
        index = (
            pd.DataFrame([row for batch in batches for row in batch])
            .sort_values("sample_id")
            .reset_index(drop=True)
        )
        (temp / "index.csv").write_text(
            index.to_csv(index=False, lineterminator="\n"), encoding="utf-8"
        )
        counts = [
            {"dataset": d, "split": s, "family": f, "status": status, "count": int(n)}
            for (d, s, f, status), n in index.groupby(["dataset", "split", "family", "status"])
            .size()
            .items()
        ]
        manifest = {
            "counts": counts,
            "config_sha256": digest(canonical(cfg)),
            "software": software_versions(),
            "wall_time_seconds": time.monotonic() - start,
        }
        (temp / "index.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if output.exists():
            resolved = output.resolve()
            if not resolved.is_relative_to(root.resolve()):
                raise TamperError("Overwrite target must stay within data root")
            shutil.rmtree(resolved)
        temp.rename(output)
        return index
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def verify_cohort(
    subjects: list[dict[str, Any]], cfg: dict[str, Any], root: Path, output: Path, cache: Path
) -> list[str]:
    """Verify recipe, existing outputs, and independently replayed file digests."""
    index = pd.read_csv(output / "index.csv", keep_default_na=False, dtype=str)
    failures: list[str] = []
    expected_config = digest(canonical(cfg))
    manifest = json.loads((output / "index.json").read_text(encoding="utf-8"))
    if manifest["config_sha256"] != expected_config:
        failures.append("index.json/config_sha256")
    for subject in subjects:
        try:
            vol, ctx = _source(subject, root)
        except (OSError, ValueError, TamperError) as exc:
            failures.append(f"{subject['dataset']}/{subject['subject_id']}/source: {exc}")
            continue
        rows = index[
            (index.dataset == subject["dataset"]) & (index.subject_id == subject["subject_id"])
        ]
        expected_families = {
            f for f in REGISTRY if subject["split"] == "test" or f not in cfg["held_out_families"]
        }
        if set(rows.family) != expected_families or rows.family.duplicated().any():
            failures.append(f"{subject['dataset']}/{subject['subject_id']}/index families")
        for row in rows.to_dict("records"):
            if row["status"] == "skipped":
                if not row["skip_reason"]:
                    failures.append(f"{row['sample_id']}/missing skip reason")
                continue
            if row["status"] != "written":
                failures.append(f"{row['sample_id']}/unknown status")
                continue
            try:
                sample = _safe(output, row["sample_id"])
                raw = (sample / "recipe.json").read_bytes()
                recipe = json.loads(raw)
                if digest(raw) != row["recipe_sha256"]:
                    failures.append(f"{row['sample_id']}/recipe.json")
                if recipe["config_sha256"] != expected_config:
                    failures.append(f"{row['sample_id']}/config_sha256")
                actual = file_hashes(sample)
                expected = recipe["outputs"]
                failures.extend(
                    f"{row['sample_id']}/{name}"
                    for name in sorted(set(actual) | set(expected))
                    if actual.get(name) != expected.get(name)
                )
                if not resample_matches(recipe, vol, ctx, cfg):
                    failures.append(f"{row['sample_id']}/params differ when resampled from seed")
                failures.extend(verify_sample(recipe, vol, cache, cfg["write"]["gzip_level"]))
            except (OSError, ValueError, KeyError, TamperError) as exc:
                failures.append(f"{row['sample_id']}/verification: {exc}")
    return sorted(set(failures))
