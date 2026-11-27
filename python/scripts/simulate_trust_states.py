"""Simulate eleven controlled provenance scenarios on selected pilot subjects."""

import argparse
import logging
import os

from medtamper.config import ConfigError, data_root, repo_root, tamper_config, trust_sim_config
from medtamper.trust_sim import TrustSimError
from medtamper.trust_sim.runner import print_summary, run_simulation


def main() -> int:
    """Run the configured simulation and fail after persisting any disagreements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--subject", nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        cfg, tamper = trust_sim_config(), tamper_config()
        if args.workers is not None:
            if args.workers < 1:
                raise TrustSimError("workers must be >= 1")
            cfg["workers"] = args.workers
        binary = repo_root() / cfg["verifier"]
        if os.name == "nt":
            binary = binary.with_suffix(".exe")
        data = data_root().resolve()
        pilot = data / tamper["out_dir"] / tamper["version"] / "pilot"
        frame, summary = run_simulation(
            cfg, data, pilot, binary, tamper["version"], args.subject, args.overwrite
        )
        print_summary(frame, summary)
        return int(not frame.match.all() or not frame.python_mirror_match.all())
    except (TrustSimError, ConfigError, OSError, ValueError) as exc:
        logging.error("Trust simulation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
