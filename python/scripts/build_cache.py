"""Build lossless train/val caches without opening test samples."""

import argparse
import logging

from medtamper.config import ConfigError, data_root, tamper_config, train_config
from medtamper.data.cache import LocalizerError, build_cache, safe_path
from medtamper.tamper.types import TamperError


def main() -> int:
    """Resolve configuration and publish a verified preprocessing manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--subject")
    args = parser.parse_args()
    try:
        train, tamper, root = train_config(), tamper_config(), data_root()
        manifest = build_cache(
            safe_path(root, f"{tamper['out_dir']}/{tamper['version']}/pilot"),
            safe_path(root, f"{train['cache_dir']}/{tamper['version']}"),
            workers=args.workers,
            rebuild=args.rebuild,
            subject=args.subject,
        )
    except (ConfigError, LocalizerError, TamperError, OSError, ValueError) as exc:
        logging.error("Cache build failed: %s", exc)
        return 1
    logging.info("Cached %d samples", len(manifest["samples"]))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
