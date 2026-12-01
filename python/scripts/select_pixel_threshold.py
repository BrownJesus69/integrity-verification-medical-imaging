"""Freeze each run's validation-chosen pixel mask threshold (D-028) before test access."""

import argparse
import logging

from medtamper.calibration import CalibrationError
from medtamper.calibration.pixel import write_selection
from medtamper.config import ConfigError, data_root, predict_config, train_config


def main() -> int:
    """Select and publish one artifact per run, refusing to replace a frozen threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", required=True)
    args = parser.parse_args()
    try:
        cfg, experiments = predict_config(), train_config()["experiments_dir"]
        for run_id in dict.fromkeys(args.run_id):
            artifact = write_selection(data_root(), run_id, cfg, experiments)
            logging.info(
                "%s: threshold %.2f (mean Dice %.4f; %.4f at %.2f; %d volumes)",
                run_id,
                artifact["threshold"],
                artifact["mean_dice"],
                artifact["mean_dice_at_fixed"],
                artifact["fixed_threshold"],
                artifact["n_volumes"],
            )
    except (ConfigError, CalibrationError, OSError, ValueError, KeyError) as exc:
        logging.error("Threshold selection failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
