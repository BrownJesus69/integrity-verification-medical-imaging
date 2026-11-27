"""Prepare verified CT-GAN HU volumes and exact difference masks from DICOM data."""

import argparse
import json
import logging
import os

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

from medtamper.config import ConfigError, data_root  # noqa: E402
from medtamper.external.ctgan import CTGANError, config, prepare  # noqa: E402


def main() -> int:
    """Prepare serially, leaving an evidence report if label interpretation is ambiguous."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        result = prepare(data_root(), config(), overwrite=args.overwrite)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "convention",
                        "equivalent_conventions",
                        "convention_evidence",
                        "state_counts",
                    )
                },
                indent=2,
            )
        )
    except (CTGANError, ConfigError, OSError, ValueError, KeyError) as exc:
        logging.error("CT-GAN preparation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
