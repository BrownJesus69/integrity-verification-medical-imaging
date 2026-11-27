"""Time single-process training batches and check lossless loader parity."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from medtamper.config import data_root, tamper_config, train_config
from medtamper.data.cache import LocalizerError, load_cache, safe_path
from medtamper.data.slabs import SlabDataset, SliceSampler, collate_slices
from medtamper.data.sources import load_delta_cache


def benchmark(
    cfg: dict[str, Any],
    run_name: str,
    root: Path,
    version: str,
    batches: int,
    backend: str,
    crop_first: bool,
    verify_reconstruction: bool = False,
) -> dict[str, float]:
    """Time batches after warm-up and compare shared samples with the legacy path."""
    if batches < 1:
        raise LocalizerError("batches must be positive")
    legacy_root = safe_path(root, cfg["cache_dir"] + "/" + version)
    legacy, _ = load_cache(legacy_root)
    cache = legacy_root
    samples = legacy["samples"]
    if backend == "delta":
        cache = safe_path(root, cfg["delta_dir"] + "/" + version)
        samples, _ = load_delta_cache(cache)
        if verify_reconstruction:
            from medtamper.delta.reader import DeltaCache

            delta = DeltaCache(cache)
            for row in samples:
                delta.sample(row["sample_id"]).reconstruct()
    run = cfg["runs"][run_name]
    dataset = SlabDataset(
        cache,
        samples,
        run,
        "train",
        cfg["sampling"]["ct_crop"],
        cache_backend=backend,
        crop_first=crop_first,
    )
    reference = SlabDataset(
        legacy_root,
        legacy["samples"],
        run,
        "train",
        cfg["sampling"]["ct_crop"],
        crop_first=False,
    )
    lookup = {
        (reference.samples[i]["sample_id"], z): index
        for index, (i, z) in enumerate(reference.slices)
    }
    # Full cohorts can exceed the pilot: compare shared samples by identity, not position.
    shared = [
        (index, lookup[(dataset.samples[i]["sample_id"], z)])
        for index, (i, z) in enumerate(dataset.slices)
        if (dataset.samples[i]["sample_id"], z) in lookup
    ]
    if not shared:
        raise LocalizerError("No shared legacy samples for equality checks")
    rng = np.random.default_rng(cfg["seed"])
    checked = min(8, len(shared))
    actual_items, expected_items = [], []
    for position in rng.choice(len(shared), size=checked, replace=False):
        index, reference_index = shared[position]
        seed = int(rng.integers(0, 2**63))
        actual_items.append(dataset[(index, seed)])
        expected_items.append(reference[(reference_index, seed)])
    actual, expected = collate_slices(actual_items), collate_slices(expected_items)
    if any(not torch.equal(actual[key], expected[key]) for key in actual):
        raise LocalizerError("Batch equality failed against legacy normalize-then-crop")
    batch_size = cfg["optim"]["batch_size"]
    warmup = 3
    sampler = iter(
        SliceSampler(
            dataset,
            (batches + warmup) * batch_size,
            cfg["sampling"]["p_positive"],
            cfg["seed"],
        )
    )
    timings = []
    for index in range(batches + warmup):
        keys = [next(sampler) for _ in range(batch_size)]
        start = time.perf_counter()
        collate_slices([dataset[key] for key in keys])
        elapsed = time.perf_counter() - start
        if index >= warmup:
            timings.append(elapsed)
    return {
        "median_seconds_per_batch": float(np.median(timings)),
        "p90_seconds_per_batch": float(np.percentile(timings, 90)),
        "equality_checks": checked,
    }


def main() -> None:
    """Use configured paths and seeds; never start loader workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--batches", type=int, required=True)
    parser.add_argument("--backend", choices=("legacy", "delta"), required=True)
    parser.add_argument("--crop-first", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify-reconstruction", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            benchmark(
                train_config(),
                args.run,
                data_root(),
                tamper_config()["version"],
                args.batches,
                args.backend,
                args.crop_first,
                args.verify_reconstruction,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
