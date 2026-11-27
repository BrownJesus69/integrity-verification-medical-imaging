"""Select the pilot cohort from existing metadata and split manifests."""

import argparse
import logging
from typing import Any

import pandas as pd

from medtamper.config import data_config, repo_root, tamper_config
from medtamper.tamper.cohort import select_pilot, write_pilot


def make(data: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    """Read metadata only and persist deterministic pilot membership."""
    metadata = data["metadata"]["out_dir"]
    mv = data["metadata"]["version"]
    splits = data["splits"]["out_dir"]
    sv = data["splits"]["version"]
    pilot = select_pilot(
        pd.read_parquet(metadata / f"lidc_series_{mv}.parquet"),
        pd.read_parquet(metadata / f"lidc_nodules_{mv}.parquet"),
        pd.read_csv(splits / f"lidc_{sv}.csv", dtype=str),
        pd.read_parquet(metadata / f"msd_cases_{mv}.parquet"),
        pd.read_csv(splits / f"msd_{sv}.csv", dtype=str),
        cfg,
    )
    write_pilot(pilot, repo_root() / cfg["pilot"]["csv"])
    return pilot


def main() -> int:
    """Run pilot selection with logged errors and nonzero failure exit."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        pilot = make(data_config(), tamper_config())
        logging.info("Pilot counts:\n%s", pilot.groupby(["dataset", "split"]).size())
    except Exception:
        logging.exception("Pilot selection failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
