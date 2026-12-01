"""D-028 validation pixel-threshold rule on hand-built, monotone grid counts."""

from typing import Any

import pandas as pd
import pytest

from medtamper.calibration import CalibrationError
from medtamper.calibration.pixel import dice_curve, select_threshold
from medtamper.config import predict_config

FAMILIES = ("copy_move", "intensity", "lesion_insertion", "noise")


@pytest.fixture
def cfg() -> dict[str, Any]:
    return predict_config()


def table(
    counts: dict[float, tuple[int, int]], grid: list[float], changed: int = 100
) -> pd.DataFrame:
    """One volume per selection family with (predicted, intersection) per grid value.

    ``counts`` lists breakpoints: each grid value uses the counts of the largest
    breakpoint at or below it. A clean volume is added and must be ignored.
    """
    keys = sorted(counts)
    rows = []
    for family in FAMILIES:
        values = [counts[max(k for k in keys if k <= t)] for t in grid]
        rows.append(
            {
                "sample_id": family,
                "family": family,
                "split": "val",
                "changed_voxels": changed,
                "grid_predicted_voxels": [p for p, _ in values],
                "grid_intersection": [i for _, i in values],
            }
        )
    rows.append({**rows[0], "sample_id": "clean", "family": "clean", "changed_voxels": 0})
    return pd.DataFrame(rows)


def test_best_threshold(cfg: dict[str, Any]) -> None:
    grid = cfg["pixel_threshold_grid"]
    # Dice 0.18 below 0.3, 1.0 at 0.3, then falling: the peak is 0.3, not the fixed 0.5.
    frame = table({0.05: (1000, 100), 0.3: (100, 100), 0.35: (100, 60), 0.5: (90, 40)}, grid)
    result = select_threshold(frame, cfg)
    assert result["threshold"] == 0.3
    assert result["mean_dice"] == pytest.approx(1.0)
    assert result["mean_dice_at_fixed"] == pytest.approx(80 / 190)
    assert result["n_volumes"] == 4
    assert result["n_volumes_per_family"] == dict.fromkeys(FAMILIES, 1)
    curve = dice_curve(frame.loc[frame.family != "clean"], grid).mean(axis=0)
    assert result["curve_mean_dice"] == pytest.approx(list(curve))


@pytest.mark.parametrize(("plateau_end", "expected"), [(0.6, 0.5), (0.35, 0.35), (0.95, 0.5)])
def test_plateau_tie_goes_closest_to_fixed(
    cfg: dict[str, Any], plateau_end: float, expected: float
) -> None:
    grid = cfg["pixel_threshold_grid"]
    counts = {0.05: (100, 100)}
    if plateau_end < 0.95:
        counts[round(plateau_end + 0.05, 2)] = (100, 0)
    assert select_threshold(table(counts, grid), cfg)["threshold"] == expected


def test_equidistant_tie_goes_lower(cfg: dict[str, Any]) -> None:
    grid = cfg["pixel_threshold_grid"]
    # Dice 0.8 at both 0.45 (200/250) and 0.55 (160/200); 0.727 at 0.5.
    counts = {0.05: (1000, 100), 0.45: (150, 100), 0.5: (120, 80), 0.55: (100, 80), 0.6: (50, 10)}
    assert select_threshold(table(counts, grid), cfg)["threshold"] == 0.45


def test_rejections(cfg: dict[str, Any]) -> None:
    grid = cfg["pixel_threshold_grid"]
    frame = table({0.05: (100, 50)}, grid)
    with pytest.raises(CalibrationError, match="validation"):
        select_threshold(frame.assign(split="test"), cfg)
    with pytest.raises(CalibrationError, match="noise"):
        select_threshold(frame.loc[frame.family != "noise"], cfg)
    for column, values in (
        ("grid_intersection", [200] * len(grid)),
        ("grid_predicted_voxels", list(range(len(grid)))),
        ("grid_intersection", list(range(len(grid)))),
    ):
        bad = frame.copy()
        bad.at[0, column] = values
        with pytest.raises(CalibrationError, match="Inconsistent"):
            select_threshold(bad, cfg)
    with pytest.raises(CalibrationError, match="grid"):
        select_threshold(frame.assign(grid_intersection=[[0]] * len(frame)), cfg)
