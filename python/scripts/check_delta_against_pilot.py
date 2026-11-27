"""Compare full-cohort deltas with the original pilot recipes and lossless cache."""

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd

from medtamper.config import data_root, repo_root, tamper_config
from medtamper.data.cache import sha256
from medtamper.delta.format import DeltaError, path
from medtamper.delta.reader import DeltaCache, check_files, read_json


def check() -> dict[str, int]:
    """Check every written pilot recipe and every cached sample, failing on any difference."""
    root, cfg = data_root(), tamper_config()
    pilot = pd.read_csv(path(repo_root(), cfg["pilot"]["csv"]), dtype=str)
    pilot_keys = set(zip(pilot.dataset, pilot.subject_id, strict=True))
    pilot_root = path(root, f"{cfg['out_dir']}/{cfg['version']}/pilot")
    cache_root = path(root, f"derived/cache/{cfg['version']}")
    delta = DeltaCache(path(root, f"derived/delta/{cfg['version']}"))
    index = pd.read_csv(path(pilot_root, "index.csv"), dtype=str, keep_default_na=False)
    rows = index.loc[index.status == "written"].to_dict("records")
    expected = {r["sample_id"] for r in rows}
    actual = {
        sid for sid, r in delta.samples.items() if (r["dataset"], r["subject_id"]) in pilot_keys
    }
    if actual != expected or {(r["dataset"], r["subject_id"]) for r in rows} != pilot_keys:
        raise DeltaError("Delta sample membership differs from pilot index")
    failures = []
    recipes = reconstructions = 0
    for row in rows:
        sid = row["sample_id"]
        try:
            # On-demand loading verifies the sample's files and subject clean hash too.
            sample = delta.sample(sid)
            legacy = path(pilot_root, f"{sid}/recipe.json").read_bytes()
            current = path(delta.root, f"samples/{sid}/recipe.json").read_bytes()
            if legacy != current or sample.meta["recipe_sha256"] != row["recipe_sha256"]:
                raise DeltaError("Recipe bytes or pilot index hash differ")
            recipes += 1
        except (DeltaError, OSError) as exc:
            failures.append(f"{sid}: {exc}")
    if path(cache_root, "manifest.partial.json").exists():
        raise DeltaError("Reference training cache is incomplete")
    cache: dict[str, Any] = read_json(path(cache_root, "manifest.json"))
    if cache.get("schema") != "medtamper.cache/1":
        raise DeltaError("Invalid reference cache schema")
    cached_ids = [r["sample_id"] for r in cache["samples"]]
    expected_cache = {
        r["sample_id"]
        for r in rows
        if r["split"] in ("train", "val")
        and r["family"] != "metadata"
        and r["family"] not in cfg["held_out_families"]
    }
    if len(set(cached_ids)) != len(cached_ids) or set(cached_ids) != expected_cache:
        raise DeltaError("Reference cache membership differs from written train/val pilot samples")
    for row in cache["samples"]:
        sid = row["sample_id"]
        try:
            if sid not in expected:
                raise DeltaError("Reference cache sample is not in pilot index")
            folder = path(cache_root, sid)
            check_files(folder, row["hashes"], {"image.npy", "mask_changed.npy", "meta.json"})
            sample = delta.sample(sid)
            image, mask = sample.reconstruct()
            for name, array in (("image.npy", image), ("mask_changed.npy", mask)):
                reference = np.load(path(folder, name), mmap_mode="r", allow_pickle=False)
                if (
                    reference.shape != array.shape
                    or reference.dtype != array.dtype
                    or reference.tobytes(order="C") != array.tobytes(order="C")
                ):
                    raise DeltaError(f"Array bytes differ: {name}")
            meta = read_json(path(folder, "meta.json"))
            if any(sample.meta[k] != meta[k] for k in ("bbox", "slice_labels", "shape", "spacing")):
                raise DeltaError("Training cache metadata differs")
            if sha256(path(pilot_root, f"{sid}/recipe.json")) != meta["recipe_sha256"]:
                raise DeltaError("Reference cache recipe hash differs from pilot")
            reconstructions += 1
        except (DeltaError, OSError, ValueError, KeyError) as exc:
            failures.append(f"{sid}: {exc}")
    logging.info(
        "Checked %d/%d recipes and %d/%d cached reconstructions; %d differences",
        recipes,
        len(rows),
        reconstructions,
        len(cache["samples"]),
        len(failures),
    )
    for failure in failures:
        logging.error("%s", failure)
    if failures:
        raise DeltaError(f"Pilot comparison failed with {len(failures)} differences")
    return {"recipes": recipes, "reconstructions": reconstructions}


def main() -> int:
    """Exit one on any mismatch, printing verified counts for reviewer acceptance."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        check()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logging.error("Pilot comparison failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
