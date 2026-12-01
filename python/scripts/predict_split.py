"""Log raw split predictions and volumetric statistical suspicion metrics."""

import argparse
import logging

from medtamper.config import ConfigError, data_root, predict_config, train_config
from medtamper.evaluation.predict import PredictionError, predict_split


def main() -> int:
    """Predict explicit frozen runs, logging contextual failures with status one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--overwrite", action="store_true", help="Replace validation outputs only")
    parser.add_argument(
        "--families",
        help="Comma-separated families; validation only (threshold selection, D-028)",
    )
    args = parser.parse_args()
    families = args.families.split(",") if args.families else None
    try:
        cfg, experiments = predict_config(), train_config()["experiments_dir"]
        for run_id in dict.fromkeys(args.run_id):
            result = predict_split(
                data_root(),
                run_id,
                args.split,
                cfg,
                device=args.device,
                overwrite=args.overwrite,
                experiments_dir=experiments,
                families=families,
            )
            logging.info("Predicted %s/%s: %s", run_id, args.split, result["counts"])
    except (ConfigError, PredictionError) as exc:
        logging.error("Prediction failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
