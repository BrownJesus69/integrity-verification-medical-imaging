"""Train a configured pilot localizer using only verified train/val cache entries."""

import argparse
import logging

import torch

from medtamper.config import ConfigError, data_root, tamper_config, train_config
from medtamper.data.cache import LocalizerError, safe_path
from medtamper.train.loop import train_localizer


def main() -> int:
    """Select one configured experiment; optional iteration override is for smoke runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    try:
        cfg, tamper, root = train_config(), tamper_config(), data_root()
        if args.seed is not None:
            if not 0 <= args.seed < 2**32:
                raise ConfigError("--seed must be in [0, 2**32)")
            if "matrix" in cfg and args.seed not in cfg["matrix"]["seeds"]:
                raise ConfigError("--seed must be one of matrix.seeds")
        summary = train_localizer(
            cfg,
            args.run,
            safe_path(root, f"{cfg['cache_dir']}/{tamper['version']}"),
            root,
            iterations=args.iterations,
            device=args.device,
            seed=args.seed,
        )
    except (ConfigError, LocalizerError, OSError, ValueError) as exc:
        logging.error("Training failed: %s", exc)
        return 1
    logging.info("Completed %s: %d parameters", summary["run_id"], summary["params"])
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
