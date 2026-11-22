"""Verify allocation, connected components, and manifest leakage defenses."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from medtamper.config import load_toml, repo_root
from medtamper.data.splits import (
    assign_splits,
    check_no_leakage,
    lidc_splits,
    msd_splits,
    write_split,
)


@pytest.fixture
def settings(tmp_path: Path) -> dict[str, Any]:
    """Use the configured seed and fractions, with all output paths in a temp dir."""
    cfg = load_toml(repo_root() / "configs/data.toml")
    cfg["splits"]["force_test_file"] = tmp_path / "force.txt"
    cfg["splits"]["out_dir"] = tmp_path
    return cfg


def allocate(
    frame: pd.DataFrame, settings: dict[str, Any], forced: set[str] | None = None
) -> pd.DataFrame:
    """Allocate standardized synthetic group rows."""
    return assign_splits(
        frame,
        id_col="id",
        group_col="group",
        strata_col="stratum",
        fractions=settings["splits"]["fractions"],
        seed=settings["splits"]["seed"],
        force_test=forced or set(),
    )


def test_exact_counts_determinism_and_stratification(settings: dict[str, Any]) -> None:
    groups = pd.DataFrame({"id": [f"id{i:03}" for i in range(200)]})
    groups["group"] = groups.id
    groups["stratum"] = [i // 100 for i in range(200)]
    first = allocate(groups, settings)
    second = allocate(groups.iloc[::-1], settings)
    pd.testing.assert_frame_equal(
        first.sort_values("id").reset_index(drop=True),
        second.sort_values("id").reset_index(drop=True),
    )
    for _, frame in first.groupby("stratum"):
        assert frame.split.value_counts().to_dict() == {"train": 70, "val": 15, "test": 15}
    small = groups.iloc[:37]
    counts = allocate(small, settings).split.value_counts()
    for split, fraction in settings["splits"]["fractions"].items():
        assert abs(counts.get(split, 0) - len(small) * fraction) <= 1


def test_group_integrity_and_forced_ids(settings: dict[str, Any]) -> None:
    groups = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "group": ["g1", "g1", "g2", "g3", "g4"],
            "stratum": [0, 0, 1, 1, 1],
        }
    )
    result = allocate(groups, settings, {"b"})
    assert result.loc[result.group == "g1", "split"].tolist() == ["test", "test"]
    check_no_leakage(result)
    with pytest.raises(ValueError, match="Unknown forced"):
        allocate(groups, settings, {"unknown"})
    bad = groups.copy()
    bad.loc[1, "stratum"] = 1
    with pytest.raises(ValueError, match="multiple strata"):
        allocate(bad, settings)


@pytest.mark.parametrize("column", ["id", "group"])
def test_leakage_across_frames(column: str) -> None:
    first = pd.DataFrame({"id": ["a"], "group": ["g1"], "split": ["train"]})
    second = pd.DataFrame({"id": ["b"], "group": ["g2"], "split": ["test"]})
    second.loc[0, column] = first.loc[0, column]
    with pytest.raises(ValueError, match=f"leakage in {column}"):
        check_no_leakage(first, second)


def test_lidc_patient_strata_forced_file(settings: dict[str, Any]) -> None:
    series = pd.DataFrame({"patient_id": ["a", "a", "b", "c"]})
    nodules = pd.DataFrame({"patient_id": ["a", "b"], "n_readers": [2, 1]})
    initial = lidc_splits(series, nodules, settings)
    assert len(initial) == 3 and initial.set_index("id").stratum.to_dict() == {
        "a": True,
        "b": False,
        "c": False,
    }
    path = settings["splits"]["force_test_file"]
    path.write_text("b\n\n", encoding="utf-8")
    assert lidc_splits(series, nodules, settings).set_index("id").loc["b", "split"] == "test"
    path.write_text("unknown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown forced"):
        lidc_splits(series, nodules, settings)


def test_msd_transitive_duplicates_and_tertiles(settings: dict[str, Any]) -> None:
    cases = pd.DataFrame(
        {"case_id": list("abcdefghi"), "whole_tumour_voxels": [1, 2, 100, 10, 20, 30, 40, 50, 60]}
    )
    duplicates = pd.DataFrame({"case_a": ["c", "b"], "case_b": ["b", "a"], "r": [1, 1]})
    result = msd_splits(cases, duplicates, settings).set_index("id")
    assert result.loc[list("abc"), "group"].tolist() == ["a", "a", "a"]
    assert result.loc[list("abc"), "split"].nunique() == 1
    assert result.loc[list("abc"), "stratum"].tolist() == [2, 2, 2]
    check_no_leakage(result.reset_index())
    pd.testing.assert_frame_equal(
        result, msd_splits(cases.iloc[::-1], duplicates.iloc[::-1], settings).set_index("id")
    )
    with pytest.raises(ValueError, match="Unknown duplicate"):
        msd_splits(cases, pd.DataFrame({"case_a": ["a"], "case_b": ["unknown"]}), settings)


def test_msd_tied_tertiles(settings: dict[str, Any]) -> None:
    cases = pd.DataFrame({"case_id": list("abc"), "whole_tumour_voxels": [1, 1, 1]})
    result = msd_splits(cases, pd.DataFrame(columns=["case_a", "case_b"]), settings)
    assert result.stratum.nunique() == 1


def test_manifest_order_counts_and_missing_attrs(settings: dict[str, Any], tmp_path: Path) -> None:
    groups = pd.DataFrame({"id": ["c", "b", "a"], "group": ["c", "b", "a"], "stratum": [0, 0, 0]})
    result = allocate(groups, settings)
    path = tmp_path / "split.csv"
    write_split(result, path)
    assert pd.read_csv(path).id.tolist() == ["a", "b", "c"]
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sum(row["count"] for row in manifest["counts"]) == 3
    result.attrs.clear()
    with pytest.raises(ValueError, match="requires seed"):
        write_split(result, path)


def test_empty_splits(settings: dict[str, Any]) -> None:
    empty = pd.DataFrame(columns=["id", "group", "stratum"])
    result = allocate(empty, settings)
    assert result.empty and "split" in result.columns
    check_no_leakage(result)


def test_forced_groups_fill_test_quota_instead_of_inflating_it(
    settings: dict[str, Any],
) -> None:
    groups = pd.DataFrame({"id": [f"p{i:03}" for i in range(200)]})
    groups["group"] = groups.id
    groups["stratum"] = [i % 2 == 0 for i in range(200)]
    forced = {f"p{i:03}" for i in range(0, 20, 2)}  # 10 forced, within one stratum's quota
    result = allocate(groups, settings, forced)
    counts = result.split.value_counts().to_dict()
    assert counts == {"train": 140, "val": 30, "test": 30}
    assert set(result.loc[result.id.isin(forced), "split"]) == {"test"}
    # Per stratum, forced groups are inside the stratum's 15% test quota.
    for _, part in result.groupby("stratum"):
        assert (part.split == "test").sum() == 15


def test_forced_groups_beyond_quota_all_stay_in_test(settings: dict[str, Any]) -> None:
    groups = pd.DataFrame({"id": [f"q{i:02}" for i in range(20)]})
    groups["group"] = groups.id
    groups["stratum"] = True
    forced = {f"q{i:02}" for i in range(5)}  # quota is 3
    result = allocate(groups, settings, forced)
    assert set(result.loc[result.id.isin(forced), "split"]) == {"test"}
    assert (result.split == "test").sum() == 5
