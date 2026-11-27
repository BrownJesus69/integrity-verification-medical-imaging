"""Measure provisional consistency tolerances on train/val only, never test."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from medtamper.config import ConfigError, data_root, load_toml, repo_root
from medtamper.consistency import CHECKS, INTERPRETATION, ConsistencyError, check


def selected_splits(text: str) -> tuple[str, ...]:
    """Refuse any split outside train/val before opening data."""
    splits = tuple(text.split(","))
    if not splits or len(set(splits)) != len(splits) or set(splits) - {"train", "val"}:
        raise ConsistencyError("Only train,val splits are permitted; test is forbidden")
    return splits


def contained(root: Path, relative: str) -> Path:
    """Resolve metadata paths while refusing traversal and links outside the root."""
    rel = Path(relative)
    if rel.is_absolute() or rel.drive or ".." in rel.parts or "\\" in relative or ":" in relative:
        raise ConsistencyError(f"Unsafe source path: {relative}")
    path = (root / rel).resolve()
    if path == root.resolve() or not path.is_relative_to(root.resolve()):
        raise ConsistencyError(f"Source escapes root: {relative}")
    return path


def rates(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Count each check once per series, with explicit denominators including zero."""
    total = len(reports)
    reports = [r for r in reports if r["applicable"]]
    n = len(reports)
    counts = {
        name: sum(any(f["check"] == name for f in r["findings"]) for r in reports)
        for name in sorted(CHECKS)
    }
    return {
        "n_series": total,
        "n_not_applicable": total - n,
        "n_applicable": sum(r["applicable"] for r in reports),
        "hard_fire_rate": sum(r["hard"] for r in reports) / n if n else None,
        "soft_fire_rate": sum(any(f["severity"] == "Soft" for f in r["findings"]) for r in reports)
        / n
        if n
        else None,
        "per_check": {
            name: {"severity": CHECKS[name], "count": count, "rate": count / n if n else None}
            for name, count in counts.items()
        },
    }


def study(
    repository: Path, storage: Path, splits: tuple[str, ...], binary: Path, config: Path
) -> dict[str, Any]:
    """Check all raw LIDC series and written pilot samples in permitted splits."""
    selected_splits(",".join(splits))
    cfg = load_toml(repository / "configs/data.toml")
    assignments = pd.read_csv(
        repository / cfg["splits"]["out_dir"] / f"lidc_{cfg['splits']['version']}.csv",
        dtype=str,
        keep_default_na=False,
    )
    if assignments.id.duplicated().any():
        raise ConsistencyError("Duplicate LIDC split assignment")
    membership = assignments.set_index("id").split.to_dict()
    metadata = contained(storage, cfg["metadata"]["out_dir"])
    sources = pd.read_parquet(metadata / f"lidc_series_{cfg['metadata']['version']}.parquet")
    if sources.series_uid.duplicated().any():
        raise ConsistencyError("Duplicate raw series identity")
    clean, families, records = [], {}, []
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()

    def evaluate(image: Path, group: str, identity: str, split: str) -> dict[str, Any]:
        result = check(image, config, binary)
        if result["config_sha256"] != config_hash:
            raise ConsistencyError("Configuration changed during study")
        records.append({"group": group, "identity": identity, "split": split, **result})
        return result["report"]

    for row in sources.sort_values("series_uid").to_dict("records"):
        subject = row["patient_id"]
        if subject not in membership:
            raise ConsistencyError(f"Raw subject has no split: {subject}")
        split = membership[subject]
        if split not in splits:
            continue
        relative = row.get("source_rel", row.get("rel_dir"))
        if not isinstance(relative, str) or not relative.startswith("raw/"):
            raise ConsistencyError("Clean source must come from raw metadata")
        clean.append(evaluate(contained(storage, relative), "raw_clean", row["series_uid"], split))
    pilot = storage / "derived/tampered/v2/pilot"
    index = pd.read_csv(pilot / "index.csv", dtype=str, keep_default_na=False)
    if index.sample_id.duplicated().any():
        raise ConsistencyError("Duplicate pilot sample")
    memberships = {"lidc": membership}
    if "msd" in set(index.dataset):
        msd = pd.read_csv(
            repository / cfg["splits"]["out_dir"] / f"msd_{cfg['splits']['version']}.csv",
            dtype=str,
            keep_default_na=False,
        )
        if msd.id.duplicated().any():
            raise ConsistencyError("Duplicate MSD split assignment")
        memberships["msd"] = msd.set_index("id").split.to_dict()
    for row in index.sort_values("sample_id").to_dict("records"):
        if row["status"] != "written" or row["split"] not in splits:
            continue
        if memberships.get(row["dataset"], {}).get(row["subject_id"]) != row["split"]:
            raise ConsistencyError("Pilot split disagrees with subject split")
        # LIDC samples are DICOM series directories; MSD samples are NIfTI files, for which
        # the checks report "not applicable" (no per-slice geometry).
        name = "image" if row["dataset"] == "lidc" else "image.nii.gz"
        report = evaluate(
            contained(pilot, f"{row['sample_id']}/{name}"),
            row["family"],
            row["sample_id"],
            row["split"],
        )
        families.setdefault(row["family"], []).append(report)
    if not clean:
        raise ConsistencyError("No raw clean series in requested splits")
    return {
        "schema": "medtamper.consistency_study/1",
        "interpretation": INTERPRETATION,
        "config_sha256": config_hash,
        "splits": list(splits),
        "raw_clean": rates(clean),
        "families": {
            name: {**rates(reports), "detection_rate": rates(reports)["hard_fire_rate"]}
            for name, reports in sorted(families.items())
        },
        "series": records,
    }


def main(argv: list[str] | None = None) -> int:
    """Run a sequential reviewer study and write strict JSON measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="train,val")
    parser.add_argument("--consistency", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        splits = selected_splits(args.splits)
        repository = repo_root()
        storage = data_root()
        binary = args.binary or repository / "rust/target/release" / (
            "medtamper-verify.exe" if platform.system() == "Windows" else "medtamper-verify"
        )
        config = args.consistency or repository / "configs/consistency.toml"
        result = study(repository, storage, splits, binary, config)
        out = args.out or storage / "experiments/consistency/study.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "output": str(out),
                    "config_sha256": result["config_sha256"],
                    "interpretation": INTERPRETATION,
                }
            )
        )
    except (ConsistencyError, ConfigError, OSError, ValueError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
