"""Export localizer checkpoints with CPU parity checks and binary fixtures."""

import argparse
import logging

from medtamper.config import ConfigError, data_root, train_config
from medtamper.data.cache import LocalizerError, safe_path
from medtamper.export.onnx import ExportError, export_run


def main(argv: list[str] | None = None) -> int:
    """Export selected run directories, returning one on any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-id", action="append")
    group.add_argument("--all", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        checkpoints = safe_path(data_root(), train_config()["checkpoints_dir"])
        runs = args.run_id
        if args.all:
            runs = sorted(p.parent.name for p in checkpoints.glob("*/last.pt"))
        if not runs:
            raise ExportError("No checkpoints selected")
        for run_id in dict.fromkeys(runs):
            logging.info("Exported %s", export_run(run_id, overwrite=args.overwrite))
        return 0
    except (ExportError, ConfigError, LocalizerError, OSError) as exc:
        logging.error("Export failed: %s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
