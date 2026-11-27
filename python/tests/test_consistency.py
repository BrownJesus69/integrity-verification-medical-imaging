"""Consistency CLI contracts and train/val-only study selection."""

import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from medtamper.config import repo_root
from medtamper.consistency import ConsistencyError, check, validate
from medtamper.e2e.checks import consistency_equal


def envelope(digest: str) -> dict[str, Any]:
    return {
        "schema": "medtamper.consistency/1",
        "config_sha256": digest,
        "interpretation": "Heuristic evidence, never proof.",
        "content": {
            "study_uid": "1",
            "series_uid": "2",
            "series_structure_sha256": "a" * 64,
            "n_instances": 4,
        },
        "report": {
            "applicable": True,
            "hard": True,
            "interpretation": "Heuristic evidence, never proof.",
            "findings": [
                {
                    "check": "slice_gap",
                    "severity": "Hard",
                    "positions": [1, 2],
                    "detail": "Gap exceeds configured ratio.",
                }
            ],
        },
    }


def test_wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.toml"
    config.write_text("version = 1\n")
    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    value = envelope(digest)
    calls = []

    def execute(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        assert kwargs == {"capture_output": True, "text": True, "check": False}
        return subprocess.CompletedProcess(args, 0, json.dumps(value), "")

    monkeypatch.setattr(subprocess, "run", execute)
    assert check(tmp_path, config, Path("verify")) == value
    assert calls == [["verify", "check", "--consistency", str(config), str(tmp_path)]]
    value["config_sha256"] = "0" * 64
    with pytest.raises(ConsistencyError, match="hash"):
        check(tmp_path, config, Path("verify"))


@pytest.mark.parametrize("failure", ["exit", "json", "io"])
def test_wrapper_execution_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    config = tmp_path / "config.toml"
    config.write_text("version = 1\n")

    def execute(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if failure == "io":
            raise OSError("unavailable")
        return subprocess.CompletedProcess([], 3 if failure == "exit" else 0, "bad", "invalid")

    monkeypatch.setattr(subprocess, "run", execute)
    with pytest.raises(ConsistencyError):
        check(tmp_path, config, Path("verify"))


@pytest.mark.parametrize(
    "edit",
    [
        lambda v: v.update(schema="medtamper.consistency/0"),
        lambda v: v.update(extra=1),
        lambda v: v.update(interpretation="proof"),
        lambda v: v["content"].update(n_instances=True),
        lambda v: v["content"].update(study_uid=None),
        lambda v: v["content"].update(series_structure_sha256="bad"),
        lambda v: v["report"].update(hard=False),
        lambda v: v["report"].update(applicable=False),
        lambda v: v["report"].update(findings="bad"),
        lambda v: v["report"]["findings"][0].update(positions=[-1]),
        lambda v: v["report"]["findings"][0].update(positions=[4]),
        lambda v: v["report"]["findings"][0].update(positions=[1, 1]),
        lambda v: v["report"]["findings"][0].update(positions=[]),
        lambda v: v["report"]["findings"][0].update(severity="Soft"),
        lambda v: v["report"]["findings"][0].update(check="unknown"),
        lambda v: v["report"]["findings"][0].update(detail=""),
    ],
)
def test_output_validation(edit: Any) -> None:
    value = envelope("b" * 64)
    edit(value)
    with pytest.raises(ConsistencyError):
        validate(value, "b" * 64)


def test_nifti_and_recomputation() -> None:
    value = envelope("b" * 64)
    value["report"].update(applicable=False, findings=[], hard=False)
    value["content"].update(study_uid=None, series_uid=None)
    assert validate(value, "b" * 64) == value
    analysis = {"schema": "medtamper.analysis/2", "consistency": value}
    decision = {"consistency": copy.deepcopy(value)}
    assert consistency_equal(analysis, decision)
    decision["consistency"]["report"]["hard"] = True
    assert not consistency_equal(analysis, decision)
    assert not consistency_equal({**analysis, "schema": "medtamper.analysis/1"}, decision)


def study_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "consistency_study", repo_root() / "python/scripts/consistency_study.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_study_synthetic_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = study_module()
    repository, storage = tmp_path / "repo", tmp_path / "data"
    (repository / "configs/splits").mkdir(parents=True)
    (repository / "configs/data.toml").write_text(
        '[metadata]\nout_dir="derived/metadata"\nversion="v1"\n'
        '[splits]\nout_dir="configs/splits"\nversion="v2"\n'
    )
    pd.DataFrame(
        {"id": ["train-subject", "val-subject", "test-subject"], "split": ["train", "val", "test"]}
    ).to_csv(repository / "configs/splits/lidc_v2.csv", index=False)
    pd.DataFrame({"id": ["msd-train"], "split": ["train"]}).to_csv(
        repository / "configs/splits/msd_v2.csv", index=False
    )
    metadata = storage / "derived/metadata"
    metadata.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "patient_id": f"{split}-subject",
                "series_uid": split,
                "rel_dir": f"raw/lidc/{split}-subject",
            }
            for split in ("train", "val", "test")
        ]
    ).to_parquet(metadata / "lidc_series_v1.parquet")
    pilot = storage / "derived/tampered/v2/pilot"
    pilot.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "dataset": "lidc",
                "subject_id": f"{split}-subject",
                "split": split,
                "sample_id": f"lidc/{split}-subject/{family}",
                "family": family,
                "status": "written",
            }
            for split in ("train", "val", "test")
            for family in ("clean", "slice_delete")
        ]
        + [
            {
                "dataset": "msd",
                "subject_id": "msd-train",
                "split": "train",
                "sample_id": "msd/msd-train/clean",
                "family": "clean",
                "status": "written",
            }
        ]
    ).to_csv(pilot / "index.csv", index=False)
    config = repository / "configs/consistency.toml"
    config.write_text("version=1\n")
    calls = []

    def checked(image: Path, config: Path, binary: Path) -> dict[str, Any]:
        calls.append(image)
        assert "test-subject" not in str(image)
        value = envelope(hashlib.sha256(config.read_bytes()).hexdigest())
        if image.name == "image.nii.gz":
            value["report"].update(applicable=False, hard=False, findings=[])
        elif image.name != "image" or image.parent.name == "clean":
            value["report"].update(hard=False, findings=[])
        return value

    monkeypatch.setattr(module, "check", checked)
    result = module.study(repository, storage, ("train", "val"), Path("verify"), config)
    assert len(calls) == 7
    # MSD samples are NIfTI files and count as not applicable, never as clean passes.
    assert any(path.name == "image.nii.gz" for path in calls)
    assert result["families"]["clean"]["n_not_applicable"] == 1
    assert sum("raw" in path.parts for path in calls) == 2
    assert result["raw_clean"]["hard_fire_rate"] == 0
    assert result["families"]["slice_delete"]["detection_rate"] == 1
    assert result["families"]["slice_delete"]["per_check"]["slice_gap"]["count"] == 2
    assert result["families"]["clean"]["detection_rate"] == 0
    na = {"applicable": False, "findings": [], "hard": False}
    summary = module.rates([na])
    assert summary["n_not_applicable"] == 1
    assert summary["hard_fire_rate"] is None
    for text in ("test", "train,test", "", "train,train", "unknown"):
        with pytest.raises(ConsistencyError):
            module.selected_splits(text)
    assert module.main(["--splits", "test"]) == 1
    with pytest.raises(ConsistencyError):
        module.contained(storage, "../escape")


def test_wrapper_with_real_cli(tmp_path: Path) -> None:
    import sys

    from test_tamper import make_ct

    binary = (
        repo_root()
        / "rust/target/debug"
        / ("medtamper-verify.exe" if sys.platform == "win32" else "medtamper-verify")
    )
    if not binary.is_file():
        pytest.skip("Build the Rust verifier before CLI integration")
    image = tmp_path / "series"
    make_ct(image)
    value = check(image, repo_root() / "configs/consistency.toml", binary)
    assert value["report"]["applicable"]
    assert not value["report"]["hard"]
