"""Generate or verify a deterministic tampered pilot cohort."""

import argparse
import logging

import pandas as pd

from medtamper.config import data_config, data_dir, data_root, repo_root, tamper_config
from medtamper.tamper.cohort import check_pilot
from medtamper.tamper.pipeline import generate_cohort, prepare_subjects, verify_cohort
from medtamper.tamper.types import TamperError


def main() -> int:
    """Dispatch subject-bounded generation or replay without acquiring data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", default="pilot", choices=["pilot"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--subject", nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.workers < 1:
            raise TamperError("workers must be positive")
        cfg, data = tamper_config(), data_config()
        pilot = pd.read_csv(repo_root() / cfg["pilot"]["csv"], dtype=str)
        splits, sv = data["splits"]["out_dir"], data["splits"]["version"]
        check_pilot(
            pilot,
            pd.read_csv(splits / f"lidc_{sv}.csv", dtype=str),
            pd.read_csv(splits / f"msd_{sv}.csv", dtype=str),
        )
        if args.subject:
            unknown = set(args.subject) - set(pilot.subject_id)
            if unknown:
                raise TamperError(f"Unknown pilot subjects: {sorted(unknown)}")
            pilot = pilot[pilot.subject_id.isin(args.subject)]
        subjects = prepare_subjects(pilot, data["metadata"]["out_dir"], data["metadata"]["version"])
        root = data_root()
        output = root / cfg["out_dir"] / cfg["version"] / args.cohort
        if args.verify:
            failures = verify_cohort(subjects, cfg, root, output, data_dir("cache"))
            if failures:
                for failure in failures:
                    logging.error("Verification mismatch: %s", failure)
                return 1
            logging.info("Verified all selected subjects")
        else:
            index = generate_cohort(subjects, cfg, root, output, args.workers, args.overwrite)
            logging.info("Generation counts:\n%s", index.groupby(["dataset", "status"]).size())
    except Exception:
        logging.exception("Tampered cohort operation failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
