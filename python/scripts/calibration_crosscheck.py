"""Write Python reference volume scores and states for the Rust calibration cross-check."""

import argparse
import json
import logging

import numpy as np

from medtamper.calibration import CalibrationError
from medtamper.calibration.fit import apply_map, states, topk_mean
from medtamper.calibration.run import load_predictions
from medtamper.config import ConfigError, calibration_config, data_root, train_config
from medtamper.data.cache import LocalizerError, safe_path, sha256, write_json


def main() -> int:
    """Apply each run's fitted calibration.json to its validation logits, as Rust will."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", required=True)
    args = parser.parse_args()
    try:
        cfg, experiments = calibration_config(), train_config()["experiments_dir"]
        experiment = safe_path(data_root(), experiments)
        for run_id in args.run_id:
            folder = safe_path(experiment, f"calibration/{cfg['version']}/{run_id}")
            path = safe_path(folder, "calibration.json")
            artifact = json.loads(path.read_text())
            frame, _, _ = load_predictions(safe_path(experiment, run_id))
            # Rust receives fp32 logits; round once here so both sides start identically.
            frame["logit"] = frame.logit.astype(np.float32).astype(np.float64)
            frame["p"] = apply_map(frame.logit, artifact["slice_calibration"])
            volumes = []
            for sample_id, group in frame.sort_values("z").groupby("sample_id", sort=True):
                score = topk_mean(group.p, artifact["volume"]["k"])
                volumes.append(
                    {
                        "sample_id": sample_id,
                        "logits": group.logit.tolist(),
                        "score": score,
                        "state": str(states([score], artifact["band"])[0]),
                    }
                )
            write_json(
                safe_path(folder, "crosscheck.json"),
                {
                    "schema": "medtamper.calibration-crosscheck/1",
                    "calibration_sha256": sha256(path),
                    "volumes": volumes,
                },
            )
            logging.info("Wrote %s (%d volumes)", folder / "crosscheck.json", len(volumes))
    except (CalibrationError, ConfigError, LocalizerError, OSError, ValueError, KeyError) as exc:
        logging.error("Cross-check fixture failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
