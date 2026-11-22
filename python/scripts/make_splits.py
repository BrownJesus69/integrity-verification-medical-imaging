"""Write patient and duplicate-group split manifests from metadata tables."""

import argparse
import logging
from typing import Any

import pandas as pd

from medtamper.config import data_config
from medtamper.data.msd import patient_links
from medtamper.data.splits import check_no_leakage, lidc_splits, msd_splits, write_split


def make(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load both datasets, check leakage before writing, and return summary counts."""
    metadata = cfg["metadata"]["out_dir"]
    mv = cfg["metadata"]["version"]
    sv = cfg["splits"]["version"]
    series = pd.read_parquet(metadata / f"lidc_series_{mv}.parquet")
    nodules = pd.read_parquet(metadata / f"lidc_nodules_{mv}.parquet")
    cases = pd.read_parquet(metadata / f"msd_cases_{mv}.parquet")
    # Near-duplicates and repeat scans of one patient share a group (D-018).
    links = patient_links(cases, cfg)
    lidc = lidc_splits(series, nodules, cfg)
    msd = msd_splits(cases, links, cfg)
    check_no_leakage(lidc, msd)
    by_case = msd.set_index("id").group
    if (links.case_a.map(by_case) != links.case_b.map(by_case)).any():
        raise ValueError("A linked MSD pair was assigned to different groups")
    links_path = cfg["splits"]["out_dir"] / f"msd_patient_links_{sv}.csv"
    links_path.parent.mkdir(parents=True, exist_ok=True)
    links.to_csv(links_path, index=False, lineterminator="\n", float_format="%.6f")
    summaries = []
    for name, frame in (("lidc", lidc), ("msd", msd)):
        write_split(frame, cfg["splits"]["out_dir"] / f"{name}_{sv}.csv")
        counts = frame.groupby(["split", "stratum"]).size().rename("count").reset_index()
        counts.insert(0, "dataset", name)
        summaries.append(counts)
    return pd.concat(summaries, ignore_index=True)


def main() -> int:
    """Run the split workflow and print a compact summary table."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        summary = make(data_config())
        print(summary.to_string(index=False))
    except Exception:
        logging.exception("Split generation failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
