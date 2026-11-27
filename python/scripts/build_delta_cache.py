"""Build verified full-cohort sparse deltas without retaining tampered image files."""

import argparse
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from medtamper.config import data_config, data_root, repo_root, tamper_config
from medtamper.delta.build import build_delta_cache
from medtamper.delta.format import DeltaError, path
from medtamper.tamper.pipeline import prepare_subjects


def select_subjects(
    data: dict[str, Any], cfg: dict[str, Any], args: argparse.Namespace
) -> list[dict[str, Any]]:
    """Select full split rows, preserving explicit pilot source series exactly."""
    frames = []
    datasets = ("lidc", "msd") if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        splits = pd.read_csv(
            data["splits"]["out_dir"] / f"{dataset}_{data['splits']['version']}.csv", dtype=str
        )
        if splits.id.duplicated().any() or not splits.split.isin(["train", "val", "test"]).all():
            raise DeltaError("Invalid full split manifest")
        splits = splits.rename(columns={"id": "subject_id"})
        splits["dataset"] = dataset
        frames.append(splits[["dataset", "subject_id", "split"]])
    selection = pd.concat(frames, ignore_index=True)
    if args.split != "all":
        selection = selection.loc[selection.split == args.split]
    if args.subjects:
        file = Path(args.subjects).resolve()
        if not any(file.is_relative_to(base.resolve()) for base in (repo_root(), data_root())):
            raise DeltaError("Subject selection file must stay within the repository or data root")
        ids = {line.strip() for line in file.read_text().splitlines() if line.strip()}
        unknown = ids - set(selection.subject_id)
        if unknown:
            raise DeltaError(f"Unknown subjects in selected dataset/split: {sorted(unknown)}")
        selection = selection.loc[selection.subject_id.isin(ids)]
    selection = selection.sort_values(["dataset", "subject_id"])
    if args.limit is not None:
        if args.limit < 1:
            raise DeltaError("limit must be positive")
        selection = selection.head(args.limit)
    # Pilot series selection has extra eligibility criteria. Preserve that exact source
    # rather than choosing a different series for a patient with multiple acquisitions.
    pilot = pd.read_csv(path(repo_root(), cfg["pilot"]["csv"]), dtype=str)
    selection = selection.merge(
        pilot[["dataset", "subject_id", "source_id", "source_rel"]],
        on=["dataset", "subject_id"],
        how="left",
        validate="one_to_one",
    )
    return prepare_subjects(selection, data["metadata"]["out_dir"], data["metadata"]["version"])


def main() -> int:
    """Build selected subjects and log split/family counts, skips, bytes and duration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["lidc", "msd", "all"], default="all")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    parser.add_argument("--subjects", help="File containing one subject ID per line")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    start = time.monotonic()
    try:
        data, cfg, root = data_config(), tamper_config(), data_root()
        subjects = select_subjects(data, cfg, args)
        destination = path(root, f"derived/delta/{cfg['version']}")
        manifest = build_delta_cache(subjects, cfg, root, destination, workers=args.workers)
        counts = Counter((r["split"], r["family"]) for r in manifest["samples"])
        for (split, family), count in sorted(counts.items()):
            logging.info("%s / %s: %d", split, family, count)
        skipped = [r for s in manifest["subjects"] for r in s["skipped"]]
        for row in skipped:
            logging.info("Skipped %s: %s", row["sample_id"], row["skip_reason"])
        total = sum(
            path(destination, file.relative_to(destination).as_posix()).stat().st_size
            for file in destination.rglob("*")
            if file.is_file()
        )
        logging.info(
            "%d subjects, %d samples, %d skipped; %d bytes; %.2f seconds",
            len(manifest["subjects"]),
            len(manifest["samples"]),
            len(skipped),
            total,
            time.monotonic() - start,
        )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logging.error("Delta build failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
