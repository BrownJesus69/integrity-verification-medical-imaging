"""Build the verified MedForge brain-MRI index (file hashes and geometry); refuses overwrite."""

import argparse
import logging

from medtamper.config import ConfigError, data_root
from medtamper.external.medforge import MedForgeError, build_index, config


def main() -> int:
    """Index the pinned MedForge release under the configured derived directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        manifest = build_index(data_root(), config(), overwrite=args.overwrite)
        logging.info("MedForge index: %s, editors %s", manifest["counts"], manifest["editors"])
    except (ConfigError, MedForgeError, OSError, ValueError, KeyError) as exc:
        logging.error("MedForge indexing failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
