"""Calibrate validation statistical suspicion scores and report within-validation LOSO."""

import argparse
import logging

from medtamper.calibration import CalibrationError
from medtamper.calibration.run import calibrate_run
from medtamper.config import ConfigError, calibration_config, data_root, repo_root, train_config
from medtamper.data.cache import LocalizerError, safe_path


def main() -> int:
    """Select explicit run IDs or all completed runs; log failures with exit status one."""
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-id", action="append")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        cfg, train, root = calibration_config(), train_config(), data_root()
        experiment = safe_path(root, train["experiments_dir"])
        runs = args.run_id
        if args.all:
            runs = sorted(
                p.name
                for p in experiment.iterdir()
                if p.is_dir()
                and (p / "val_predictions.parquet").is_file()
                and (p / "summary.json").is_file()
            )
            if not runs:
                raise CalibrationError("No completed validation runs found")
        for run_id in dict.fromkeys(runs):
            report = calibrate_run(
                root,
                train["experiments_dir"],
                run_id,
                cfg,
                repo_root() / "configs" / "calibration.toml",
                overwrite=args.overwrite,
            )
            logging.info("Calibrated %s: %s", run_id, report["counts"])
    except (
        ConfigError,
        CalibrationError,
        LocalizerError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        logging.error("Calibration failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
