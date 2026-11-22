"""Deterministic stratified group splits with auditable CSV manifests."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _largest_remainder(n: int, weights: list[float]) -> list[int]:
    """Integer counts summing to ``n``; ties go to earlier weights (train, val, test)."""
    exact = np.array(weights, dtype=float) * n
    counts = np.floor(exact).astype(int)
    order = np.argsort(-(exact - counts), kind="stable")
    counts[order[: n - int(counts.sum())]] += 1
    return [int(c) for c in counts]


def assign_splits(
    groups: pd.DataFrame,
    *,
    id_col: str,
    group_col: str,
    strata_col: str,
    fractions: dict[str, float],
    seed: int,
    force_test: set[str],
) -> pd.DataFrame:
    """Allocate groups within strata; forced groups fill the test quota first.

    Largest-remainder ties prefer train, then val, then test. Each group must have
    one stratum. Sorting group IDs before shuffling removes input-order effects.
    """
    names = ["train", "val", "test"]
    if (
        set(fractions) != set(names)
        or any(not math.isfinite(v) or v < 0 for v in fractions.values())
        or not math.isclose(sum(fractions.values()), 1, abs_tol=1e-9, rel_tol=0)
    ):
        raise ValueError("Invalid split fractions")
    if groups[[id_col, group_col, strata_col]].isna().any().any():
        raise ValueError("IDs, groups and strata must be present")
    if not force_test <= set(groups[id_col]):
        raise ValueError(f"Unknown forced IDs: {sorted(force_test - set(groups[id_col]))}")
    if (groups.groupby(group_col)[strata_col].nunique() > 1).any():
        raise ValueError("A group has multiple strata")
    if (groups.groupby(id_col)[group_col].nunique() > 1).any():
        raise ValueError("An ID belongs to multiple groups")
    unique = groups[[group_col, strata_col]].drop_duplicates().sort_values(group_col)
    forced = set(groups.loc[groups[id_col].isin(force_test), group_col])
    allocation = dict.fromkeys(forced, "test")
    rng = np.random.default_rng(seed)
    train_val = fractions["train"] + fractions["val"]
    for _, stratum in unique.groupby(strata_col, sort=True):
        members = stratum[group_col].to_numpy()
        is_forced = np.isin(members, sorted(forced))
        # Forced groups count toward this stratum's test quota, so overall proportions
        # stay at the configured fractions; only the shortfall is drawn at random.
        target = _largest_remainder(len(members), [fractions[s] for s in names])
        test_left = max(0, target[2] - int(is_forced.sum()))
        pool = rng.permutation(members[~is_forced])
        rest = len(pool) - test_left
        weights = (
            [fractions["train"] / train_val, fractions["val"] / train_val]
            if train_val > 0
            else [1.0, 0.0]
        )
        counts = [*_largest_remainder(rest, weights), test_left]
        start = 0
        for name, count in zip(names, counts, strict=True):
            allocation.update(dict.fromkeys(pool[start : start + count], name))
            start += count
    result = groups.copy()
    result["split"] = result[group_col].map(allocation)
    result.attrs.update(seed=int(seed), fractions=dict(fractions))
    return result


def lidc_splits(series: pd.DataFrame, nodules: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Split patients, stratifying by any cluster supported by at least two readers."""
    supported = set(nodules.loc[nodules.n_readers >= 2, "patient_id"])
    groups = pd.DataFrame({"id": series.patient_id.drop_duplicates().sort_values()})
    groups["group"] = groups.id
    groups["stratum"] = groups.id.isin(supported)
    path = Path(cfg["splits"]["force_test_file"])
    forced = (
        {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
        if path.exists()
        else set()
    )
    return assign_splits(
        groups,
        id_col="id",
        group_col="group",
        strata_col="stratum",
        fractions=cfg["splits"]["fractions"],
        seed=cfg["splits"]["seed"],
        force_test=forced,
    )


def msd_splits(cases: pd.DataFrame, dups: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Keep duplicate connected components together, stratified by maximum tumour size."""
    if cases.case_id.duplicated().any():
        raise ValueError("Repeated case ID")
    parent = {key: key for key in sorted(cases.case_id)}

    def find(key: str) -> str:
        if key not in parent:
            raise ValueError(f"Unknown duplicate case {key}")
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in dups.itertuples():
        a, b = find(row.case_a), find(row.case_b)
        parent[max(a, b)] = min(a, b)
    groups = pd.DataFrame({"id": sorted(parent)})
    groups["group"] = groups.id.map(find)
    volumes = cases.set_index("case_id").whole_tumour_voxels
    groups["volume"] = groups.id.map(volumes)
    maxima = groups.groupby("group").volume.max()
    if not np.isfinite(maxima).all() or (maxima < 0).any():
        raise ValueError("Invalid whole-tumour volume")
    # Equal-valued maxima stay in the same stratum; ties may leave a tertile empty.
    cuts = maxima.quantile([1 / 3, 2 / 3]).to_numpy() if len(maxima) else np.array([0, 0])
    strata = pd.Series(np.searchsorted(cuts, maxima.to_numpy(), side="left"), index=maxima.index)
    groups["stratum"] = groups.group.map(strata)
    return assign_splits(
        groups.drop(columns="volume"),
        id_col="id",
        group_col="group",
        strata_col="stratum",
        fractions=cfg["splits"]["fractions"],
        seed=cfg["splits"]["seed"],
        force_test=set(),
    )


def check_no_leakage(*frames: pd.DataFrame) -> None:
    """Raise if any ID or group spans splits across the supplied manifests."""
    if not frames:
        return
    combined = pd.concat(frames, ignore_index=True)
    if combined[["id", "group", "split"]].isna().any().any():
        raise ValueError("Missing ID, group or split")
    if not combined.split.isin(["train", "val", "test"]).all():
        raise ValueError("Unknown split")
    for column in ("id", "group"):
        if (combined.groupby(column).split.nunique() > 1).any():
            raise ValueError(f"Split leakage in {column}")


def write_split(df: pd.DataFrame, path: Path) -> None:
    """Write sorted IDs and a sibling JSON manifest using assignment attrs."""
    check_no_leakage(df)
    if df.id.duplicated().any():
        raise ValueError("Split manifest IDs must be unique")
    if "seed" not in df.attrs or "fractions" not in df.attrs:
        raise ValueError("Split manifest requires seed and fractions attrs")
    ordered = df[["id", "group", "stratum", "split"]].sort_values("id")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    csv = ordered.to_csv(index=False, lineterminator="\n").encode("utf-8")
    counts = [
        {"split": str(split), "stratum": str(stratum), "count": int(count)}
        for (split, stratum), count in ordered.groupby(["split", "stratum"]).size().items()
    ]
    manifest = {
        "seed": df.attrs["seed"],
        "fractions": df.attrs["fractions"],
        "counts": counts,
        "sha256": hashlib.sha256(csv).hexdigest(),
    }
    path.write_bytes(csv)
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
