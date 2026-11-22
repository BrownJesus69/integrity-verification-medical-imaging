"""Build versioned metadata tables from configured dataset inputs."""

import argparse
import importlib.metadata
import json
import logging
import time
from typing import Any

import pandas as pd

from medtamper.config import data_config
from medtamper.data.lidc import annotation_table, nodule_table, series_table
from medtamper.data.msd import case_table, near_duplicates


def build(cfg: dict[str, Any], dataset: str, workers: int) -> dict[str, Any]:
    """Write only the selected dataset's tables and merge its summary with prior counts."""
    started = time.perf_counter()
    if workers < 1:
        raise ValueError("workers must be positive")
    out = cfg["metadata"]["out_dir"]
    version = cfg["metadata"]["version"]
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / f"metadata_{version}_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    tables: dict[str, pd.DataFrame] = {}
    details: dict[str, Any] = {}
    if dataset in {"lidc", "all"}:
        series = series_table(cfg, workers)
        annotations = annotation_table(cfg)
        nodules = nodule_table(annotations, series, cfg)
        tables.update(lidc_series=series, lidc_annotations=annotations, lidc_nodules=nodules)
        details["lidc"] = {
            "patients": int(series.patient_id.nunique()),
            "slices": series.n_slices.describe().to_dict(),
            "manufacturers": series.manufacturer.value_counts(dropna=False).to_dict(),
            "annotation_size_classes": annotations.size_class.value_counts().to_dict(),
            "non_nodule_count": annotations.attrs["non_nodule_count"],
            "radiograph_count": annotations.attrs["radiograph_count"],
            "unknown_patient_annotations": int(annotations.patient_id.isna().sum()),
            "readers_per_cluster": nodules.n_readers.value_counts().to_dict(),
        }
    if dataset in {"msd", "all"}:
        cases = case_table(cfg, workers)
        duplicates = near_duplicates(cases, cfg["splits"]["msd_near_duplicate_r"])
        tables.update(msd_cases=cases, msd_near_duplicates=duplicates)
        details["msd"] = {
            "whole_tumour_voxels": cases.whole_tumour_voxels.describe().to_dict(),
            "constant_fingerprints": sum(
                not any(fingerprint) for fingerprint in cases.flair_fingerprint
            ),
        }
    for name, table in tables.items():
        if name == "msd_near_duplicates":
            table.to_csv(out / f"{name}_{version}.csv", index=False)
        else:
            table.to_parquet(out / f"{name}_{version}.parquet", index=False)
        logging.info("Wrote %s (%d rows)", name, len(table))
    summary.setdefault("row_counts", {}).update(
        {name: len(table) for name, table in tables.items()}
    )
    summary.setdefault("distributions", {}).update(details)
    summary["runtime_seconds"] = time.perf_counter() - started
    summary["packages"] = {
        name: importlib.metadata.version(name)
        for name in ("medtamper", "numpy", "pandas", "pyarrow", "pydicom", "nibabel", "scipy")
    }
    # JSON null represents undefined distribution statistics for empty tables.
    summary = json.loads(pd.Series({"summary": summary}).to_json())["summary"]
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    """Parse command-line settings and log failures with nonzero exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("lidc", "msd", "all"), default="all")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        build(data_config(), args.dataset, args.workers)
    except Exception:
        logging.exception("Metadata build failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
