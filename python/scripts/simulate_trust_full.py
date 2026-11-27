"""Simulate full-cohort test provenance states with subject-bounded staging."""

import argparse
import logging
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from medtamper.config import (  # noqa: E402
    ConfigError,
    data_root,
    repo_root,
    tamper_config,
    trust_sim_full_config,
)
from medtamper.delta.format import DeltaError  # noqa: E402
from medtamper.delta.reader import DeltaCache  # noqa: E402
from medtamper.trust_sim import TrustSimError  # noqa: E402
from medtamper.trust_sim.runner import print_summary  # noqa: E402
from medtamper.trust_sim.stream import run_streaming  # noqa: E402


def main() -> int:
    """Persist and print all observations, returning nonzero for any mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        cfg, tamper = trust_sim_full_config(), tamper_config()
        binary = repo_root() / cfg["verifier"]
        if os.name == "nt":
            binary = binary.with_suffix(".exe")
        data = data_root().resolve()
        cache = DeltaCache(data / "derived/delta" / tamper["version"])
        frame, summary = run_streaming(
            cfg,
            data,
            cache,
            binary,
            tamper,
            args.subject,
            args.overwrite,
        )
        print_summary(frame, summary)
        return int(not frame.match.all() or not frame.python_mirror_match.all())
    except (TrustSimError, ConfigError, DeltaError, OSError, ValueError) as exc:
        logging.error("Full trust simulation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
