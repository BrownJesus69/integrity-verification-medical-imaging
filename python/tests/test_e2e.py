"""Synthetic smoke-test contracts and hand-made decision violations."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from medtamper.config import repo_root
from medtamper.e2e.checks import compare_parity, decision_checks
from medtamper.e2e.config import E2EError, load_config
from medtamper.e2e.runner import Checks, validate_time, verify_args


@pytest.mark.parametrize(
    "after",
    [
        'version = "../bad"',
        'run_id = "x/y"',
        "calibration_version = true",
        "parity_subjects = false",
        "threads = 0",
        "batch = -1",
        "pixel_threshold = nan",
        "pixel_threshold = 2",
        'now = "2026-11-23"',
        'scenarios = ["unknown"]',
        'consistency_config = "../escape.toml"',
        'consistency_config = "configs/missing.toml"',
        "consistency_config = false",
    ],
)
def test_config_strict(tmp_path: Path, after: str) -> None:
    # Replace the key's whole line, so the test does not depend on the current value.
    key = after.split(" =")[0]
    lines = (repo_root() / "configs/e2e.toml").read_text().splitlines()
    assert sum(line.startswith(key + " =") for line in lines) == 1
    replaced = [after if line.startswith(key + " =") else line for line in lines]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/consistency.toml").write_text(
        (repo_root() / "configs/consistency.toml").read_text()
    )
    (tmp_path / "configs/e2e.toml").write_text("".join(line + "\n" for line in replaced))
    with pytest.raises(E2EError):
        load_config(tmp_path)


def test_config_defaults_unknown_missing(tmp_path: Path) -> None:
    assert load_config()["batch"] == 8
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/consistency.toml").write_text(
        (repo_root() / "configs/consistency.toml").read_text()
    )
    path = tmp_path / "configs/e2e.toml"
    text = 'version="v1"\nrun_id="test"\ncalibration_version="v2"\n'
    path.write_text(text)
    assert load_config(tmp_path)["now"] == "2026-11-23T00:00:00Z"
    path.write_text(text + "unknown=1\n")
    with pytest.raises(E2EError):
        load_config(tmp_path)
    path.write_text('version="v1"\n')
    with pytest.raises(E2EError):
        load_config(tmp_path)


def row(p: Any, f: Any, action: str, label: str, basis: str, code: int) -> dict[str, Any]:
    return {
        "provenance": p,
        "policy": "Compliant",
        "forensic": f,
        "action": action,
        "label": label,
        "basis": basis,
        "exit": code,
    }


def test_invariants_each_violation() -> None:
    missing = row("Missing", "NotRun", "ReviewRequired", "unverified_not_analyzed", "None", 10)
    assert all(decision_checks(missing, "Missing").values())
    assert not decision_checks(missing, "Valid")["provenance"]
    assert not decision_checks({**missing, "action": "Accept"}, "Missing")["missing"]
    mismatch = row(
        {"ContentMismatch": {"mismatches": []}},
        "NotRun",
        "Reject",
        "integrity_violation",
        "Cryptographic",
        30,
    )
    assert all(decision_checks(mismatch, "ContentMismatch").values())
    assert not decision_checks({**mismatch, "basis": "Forensic"}, "ContentMismatch")["mismatch"]
    advisory = row(
        "Valid",
        {"Suspicious": {"score": 0.9, "region_count": 1}},
        "AcceptWithAdvisory",
        "verified_with_forensic_advisory",
        "Cryptographic",
        0,
    )
    assert all(decision_checks(advisory, "Valid").values())
    assert not decision_checks({**advisory, "action": "Reject"}, "Valid")["advisory"]
    assert not decision_checks({**missing, "label": "wrong"}, "Missing")["mirror"]
    assert not decision_checks({**missing, "exit": 0}, "Missing")["exit"]
    counts = Checks()
    counts.record({"a": True, "b": False}, "synthetic")
    assert counts.counts["a"]["passed"] == counts.counts["b"]["failed"] == 1
    assert len(counts.failures) == 1


def test_parity_logic() -> None:
    calibration = {
        "slice_calibration": {"method": "none"},
        "volume": {"k": 3},
        "band": {"t_low": 0.2, "t_high": 0.8},
    }
    analysis = {
        "slice_logits": [0, 0],
        "volume_score": 0.5,
        "model_state": {"Inconclusive": {"score": 0.5}},
        "content": {"sop_instance_uids": ["a", "b"]},
    }
    flags, errors = compare_parity([0, 0], ["a", "b"], analysis, calibration)
    assert all(flags.values()) and errors["logit_max_abs"] == 0
    for changed, key in [
        ({"slice_logits": [0.01, 0]}, "parity_logits"),
        ({"slice_logits": [0]}, "parity_logits"),
        ({"slice_logits": [np.nan, 0]}, "parity_logits"),
        ({"volume_score": 0.51}, "parity_score"),
        ({"model_state": "NotRun"}, "parity_state"),
        ({"content": {"sop_instance_uids": ["b", "a"]}}, "parity_order"),
    ]:
        assert not compare_parity([0, 0], ["a", "b"], {**analysis, **changed}, calibration)[0][key]


def test_manifest_conventions() -> None:
    cfg = load_config()
    sample = {"subject_id": "subject", "sample_id": "lidc/subject/clean"}
    assert "--manifest" not in verify_args(cfg, Path("trust"), sample, "stripped")
    args = verify_args(cfg, Path("trust"), sample, "source_signed")
    assert str(args[-1]).replace("\\", "/").endswith("manifests/source/lidc/subject.json")


def test_time_validity(tmp_path: Path) -> None:
    import json

    (tmp_path / "stores").mkdir()
    (tmp_path / "stores/store.json").write_text(
        json.dumps(
            {
                "keys": [
                    {
                        "revoked": False,
                        "not_before": "2026-01-01T00:00:00Z",
                        "not_after": "2027-01-01T00:00:00Z",
                    }
                ]
            }
        )
    )
    validate_time(tmp_path, "2026-11-23T00:00:00Z")
    with pytest.raises(E2EError):
        validate_time(tmp_path, "2028-01-01T00:00:00Z")
