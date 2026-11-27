"""Deterministic pilot selection within existing patient/group splits."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from medtamper.data.splits import check_no_leakage
from medtamper.tamper.types import TamperError


def check_pilot(df: pd.DataFrame, lidc_split: pd.DataFrame, msd_split: pd.DataFrame) -> None:
    """Check pilot split membership against both full split manifests."""
    if df[["dataset", "subject_id"]].duplicated().any():
        raise TamperError("Repeated pilot subject")
    if not df.dataset.isin(["lidc", "msd"]).all():
        raise TamperError("Unknown pilot dataset")
    for dataset, reference in (("lidc", lidc_split), ("msd", msd_split)):
        check_no_leakage(reference)
        if reference.id.duplicated().any():
            raise TamperError("Repeated split ID")
        pilot = df[df.dataset == dataset]
        joined = pilot.merge(
            reference,
            left_on="subject_id",
            right_on="id",
            how="left",
            suffixes=("", "_full"),
            validate="one_to_one",
        )
        if joined.split_full.isna().any() or (joined.split != joined.split_full).any():
            raise TamperError("Pilot split differs from full split manifest")
        if dataset == "msd" and joined.group.duplicated().any():
            raise TamperError("Pilot includes multiple cases from a duplicate group")


def select_pilot(
    series: pd.DataFrame,
    nodules: pd.DataFrame,
    lidc_split: pd.DataFrame,
    cases: pd.DataFrame,
    msd_split: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Select fixed counts after eligibility, series choice, and group reduction."""
    for frame in (lidc_split, msd_split):
        check_no_leakage(frame)
        if frame.id.duplicated().any():
            raise TamperError("Repeated split ID")
    supported = nodules.loc[
        (nodules.n_readers >= 2) & nodules.diameter_mm_est.between(4, 30), "series_uid"
    ]
    eligible = series.loc[
        (series.has_gaps.eq(False))
        & (series.n_slices <= cfg["pilot"]["max_slices"])
        & series.series_uid.isin(supported)
    ].copy()
    eligible = eligible.sort_values(
        ["patient_id", "n_slices", "series_uid"], ascending=[True, False, True]
    ).drop_duplicates("patient_id")
    ct = eligible.rename(
        columns={"patient_id": "subject_id", "series_uid": "source_id", "rel_dir": "source_rel"}
    )
    ct = ct.merge(
        lidc_split[["id", "split"]], left_on="subject_id", right_on="id", validate="one_to_one"
    )
    mri = cases.loc[cases.whole_tumour_voxels > 0].merge(
        msd_split[["id", "group", "split"]], left_on="case_id", right_on="id", validate="one_to_one"
    )
    mri = mri.sort_values("case_id").drop_duplicates("group")
    mri = mri.rename(columns={"case_id": "subject_id", "image_rel": "source_rel"})
    mri["source_id"] = mri.subject_id
    rng = np.random.default_rng(cfg["cohort_seed"])
    frames = []
    for name, frame in (("lidc", ct), ("msd", mri)):
        for split in ("train", "val", "test"):
            pool = frame.loc[frame.split == split].sort_values("subject_id")
            count = cfg["pilot"]["counts"][split]
            if len(pool) < count:
                raise TamperError(
                    f"{name}/{split}: need {count} eligible subjects, have {len(pool)}"
                )
            selected = pool.iloc[rng.permutation(len(pool))[:count]].copy()
            selected["dataset"] = name
            frames.append(selected[["dataset", "subject_id", "split", "source_id", "source_rel"]])
    result = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["dataset", "subject_id"])
        .reset_index(drop=True)
    )
    check_pilot(result, lidc_split, msd_split)
    result.attrs.update(seed=cfg["cohort_seed"], counts=cfg["pilot"]["counts"])
    return result


def write_pilot(df: pd.DataFrame, path: Path) -> None:
    """Write a sorted CSV and sibling seed/count/hash audit manifest."""
    if "seed" not in df.attrs or "counts" not in df.attrs:
        raise TamperError("Pilot requires seed and counts attrs")
    raw = (
        df.sort_values(["dataset", "subject_id"]).to_csv(index=False, lineterminator="\n").encode()
    )
    manifest = {
        "seed": df.attrs["seed"],
        "counts": df.attrs["counts"],
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.with_suffix(".json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
