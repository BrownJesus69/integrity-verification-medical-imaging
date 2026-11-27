"""Synthetic streaming equivalence, integrity, lifecycle and checkpoint checks."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pydicom
import pytest
from pydicom.uid import generate_uid
from test_tamper import make_ct, make_mri
from test_trust_sim import find_binary

from medtamper.config import (
    ConfigError,
    repo_root,
    tamper_config,
    trust_sim_config,
    trust_sim_full_config,
)
from medtamper.delta.format import SCHEMA, image_digest, training_image
from medtamper.delta.reader import DeltaCache
from medtamper.tamper.io import read_ct, read_mri
from medtamper.tamper.pipeline import _source
from medtamper.tamper.recipes import generate_sample
from medtamper.trust_sim import TrustSimError, stream
from medtamper.trust_sim.runner import Simulation, run_simulation, sha256, write_json


@pytest.fixture
def cohort(tmp_path: Path) -> tuple[Path, DeltaCache, dict[str, Any], Path]:
    """Build tiny pilot outputs and a manifest with excluded splits and a skipped family."""
    cfg = tamper_config()
    cfg["held_out_families"] = ["metadata"]
    pilot = tmp_path / "derived/tampered/v2/pilot"
    cache_root = tmp_path / "derived/delta/v2"
    rows, entries, samples = [], [], []
    for dataset in ("lidc", "msd"):
        for i, split in enumerate(("test", "test", "train", "val")):
            subject_id = f"{dataset}{i}"
            source = tmp_path / "raw" / subject_id
            if dataset == "lidc":
                make_ct(source)
                for file in source.glob("*.dcm"):
                    ds = pydicom.dcmread(file)
                    ds.SeriesInstanceUID = generate_uid(entropy_srcs=[subject_id])
                    ds.save_as(file, enforce_file_format=True)
            else:
                source = source.with_suffix(".nii.gz")
                make_mri(source)
            subject = dict(
                dataset=dataset,
                subject_id=subject_id,
                source_id=subject_id,
                source_rel=source.relative_to(tmp_path).as_posix(),
                split=split,
                label_rel="raw/label.nii.gz",
            )
            vol, ctx = _source(subject, tmp_path)
            entries.append(
                dict(
                    subject_key=f"{dataset}/{subject_id}",
                    source=subject,
                    skipped=[dict(family="noise")],
                )
            )
            for family in ("clean", "metadata"):
                folder = pilot / dataset / subject_id / family
                row = generate_sample(vol, subject, family, cfg, ctx, folder)
                assert row["status"] == "written"
                rows.append(row)
                cache_folder = cache_root / "samples" / row["sample_id"]
                cache_folder.mkdir(parents=True)
                (cache_folder / "recipe.json").write_bytes((folder / "recipe.json").read_bytes())
                reader = read_ct if dataset == "lidc" else read_mri
                image = reader(folder / ("image" if dataset == "lidc" else "image.nii.gz"))
                samples.append({**row, "image_sha256": image_digest(training_image(image))})
    pd.DataFrame(rows).to_csv(pilot / "index.csv", index=False)
    write_json(cache_root / "manifest.json", dict(schema=SCHEMA, subjects=entries, samples=samples))
    return tmp_path, DeltaCache(cache_root), cfg, pilot


def config() -> dict[str, Any]:
    """Keep production settings with a synthetic-data disk threshold."""
    return {**trust_sim_full_config(), "min_free_gb": 0}


def comparable(frame: pd.DataFrame) -> pd.DataFrame:
    """Exclude latency and signature-dependent serialization from independent runs."""
    columns = [
        c for c in frame if c not in ("verify_seconds", "manifest_bytes", "observed_details")
    ]
    return frame[columns].sort_values(["sample_id", "scenario"]).reset_index(drop=True)


def test_equivalence_and_coverage(cohort: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    root, cache, tamper, pilot = cohort
    binary = find_binary()
    before = {p: sha256(p) for p in root.rglob("*") if p.is_file()}
    old, _ = run_simulation(
        trust_sim_config(),
        root,
        pilot,
        binary,
        tamper["version"],
        ["lidc0", "lidc1", "msd0", "msd1"],
    )
    frame, summary = stream.run_streaming(config(), root, cache, binary, tamper)
    pd.testing.assert_frame_equal(comparable(frame), comparable(old))
    expected = {r["sample_id"] for r in cache.samples.values() if r["split"] == "test"}
    assert set(frame.sample_id) == expected
    assert set(frame.family) == {"clean", "metadata"}
    assert frame[frame.family.eq("metadata")].held_out.all()
    assert summary["matches"] == len(frame) == len(expected) * 11
    run = root / "derived/trust_sim/v2"
    assert not (run / "staging").exists() and not (run / "stage").exists()
    assert len(list((run / "parts").glob("*.parquet"))) == 4
    assert all(sha256(p) == h for p, h in before.items())
    with pytest.raises(TrustSimError, match="Finished"):
        stream.run_streaming(config(), root, cache, binary, tamper)

    execute = Simulation.execute
    visited = []

    def interrupt(self: Simulation, rows: pd.DataFrame, workers: int, **kw: Any) -> pd.DataFrame:
        visited.append(rows.iloc[0].subject_id)
        if len(visited) == 2:
            raise TrustSimError("interrupted actual verifier")
        return execute(self, rows, workers, **kw)

    monkeypatch.setattr(Simulation, "execute", interrupt)
    with pytest.raises(TrustSimError, match="interrupted actual verifier"):
        stream.run_streaming(config(), root, cache, binary, tamper, overwrite=True)
    monkeypatch.setattr(Simulation, "execute", execute)
    resumed, _ = stream.run_streaming(config(), root, cache, binary, tamper)
    pd.testing.assert_frame_equal(comparable(frame), comparable(resumed))


@pytest.fixture
def fake_verifier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Replace subprocess work while retaining real regeneration and checkpoints."""
    binary = tmp_path / "verifier"
    binary.write_bytes(b"synthetic verifier identity")
    monkeypatch.setattr(Simulation, "setup_keys", lambda self: (self.run / "tmp").mkdir())
    monkeypatch.setattr(Simulation, "setup_sources", lambda *args: None)

    def execute(self: Simulation, rows: pd.DataFrame, workers: int, **kw: Any) -> pd.DataFrame:
        assert (self.pilot / rows.iloc[0].sample_id / "recipe.json").is_file()
        return pd.DataFrame(
            [
                {
                    **r,
                    "scenario": "stripped",
                    "is_clean": r["family"] == "clean",
                    "expected_provenance": "Missing",
                    "observed_provenance": "Missing",
                    "expected_policy_rule": None,
                    "observed_policy_rule": None,
                    "expected_label": "unverified_not_analyzed",
                    "observed_label": "unverified_not_analyzed",
                    "match": True,
                    "python_mirror_match": True,
                }
                for r in rows.to_dict("records")
            ]
        )

    monkeypatch.setattr(Simulation, "execute", execute)
    return binary


@pytest.mark.parametrize("field", ["recipe_sha256", "image_sha256"])
def test_integrity_before_verifier(
    cohort: Any, fake_verifier: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    root, cache, tamper, _ = cohort
    cache.samples["lidc/lidc0/clean"][field] = "0" * 64
    calls = []
    monkeypatch.setattr(Simulation, "setup_sources", lambda *args: calls.append("source"))
    monkeypatch.setattr(Simulation, "execute", lambda *args, **kw: calls.append("verify"))
    with pytest.raises(TrustSimError, match=r"hash mismatch|digest mismatch"):
        stream.run_streaming(config(), root, cache, fake_verifier, tamper)
    assert calls == []
    assert not (root / "derived/trust_sim/v2/staging").exists()


def test_disk_and_failure_cleanup(
    cohort: Any, fake_verifier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections import namedtuple

    root, cache, tamper, _ = cohort
    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(stream.shutil, "disk_usage", lambda p: usage(1, 1, 0))
    with pytest.raises(TrustSimError, match="free disk"):
        stream.run_streaming({**config(), "min_free_gb": 1}, root, cache, fake_verifier, tamper)
    assert not (root / "derived/trust_sim/v2/staging").exists()

    def fail(*args: Any, **kw: Any) -> None:
        raise TrustSimError("verifier failed")

    monkeypatch.setattr(Simulation, "execute", fail)
    with pytest.raises(TrustSimError, match="verifier failed"):
        stream.run_streaming(config(), root, cache, fake_verifier, tamper, overwrite=True)
    assert not (root / "derived/trust_sim/v2/staging").exists()


def test_resume_and_corruption(
    cohort: Any, fake_verifier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, cache, tamper, _ = cohort
    execute = Simulation.execute
    visited = []

    def interrupted(self: Simulation, rows: pd.DataFrame, workers: int, **kw: Any) -> pd.DataFrame:
        visited.append(rows.iloc[0].subject_id)
        if len(visited) == 2:
            raise TrustSimError("interrupted")
        return execute(self, rows, workers, **kw)

    monkeypatch.setattr(Simulation, "execute", interrupted)
    with pytest.raises(TrustSimError, match="interrupted"):
        stream.run_streaming(config(), root, cache, fake_verifier, tamper)
    run = root / "derived/trust_sim/v2"
    assert list(json.loads((run / "progress.json").read_text())["completed"]) == ["lidc/lidc0"]
    stale = run / "staging/lidc/lidc1/stale"
    stale.parent.mkdir(parents=True)
    stale.write_text("stale")
    visited.clear()

    def track(self: Simulation, rows: pd.DataFrame, workers: int, **kw: Any) -> pd.DataFrame:
        assert not stale.exists()
        visited.append(rows.iloc[0].subject_id)
        return execute(self, rows, workers, **kw)

    monkeypatch.setattr(Simulation, "execute", track)
    resumed, _ = stream.run_streaming(config(), root, cache, fake_verifier, tamper)
    assert visited == ["lidc1", "msd0", "msd1"]
    (run / "summary.json").unlink()
    (run / "parts/lidc__lidc0.parquet").write_bytes(b"corrupt")
    visited.clear()
    repaired, _ = stream.run_streaming(config(), root, cache, fake_verifier, tamper)
    assert visited == ["lidc0"]
    pd.testing.assert_frame_equal(resumed, repaired)
    whole, _ = stream.run_streaming(config(), root, cache, fake_verifier, tamper, overwrite=True)
    pd.testing.assert_frame_equal(resumed, whole)


def test_summary_and_script_exit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    records = []
    for e, o in [("Valid", "Valid"), ("Missing", "Valid"), ("Missing", "Missing")]:
        records.append(
            dict(
                sample_id=str(len(records)),
                scenario="stripped",
                is_clean=True,
                expected_provenance=e,
                observed_provenance=o,
                expected_policy_rule=None,
                observed_policy_rule=None,
                expected_label=e,
                observed_label=o,
                match=e == o,
                python_mirror_match=True,
            )
        )
    frame = pd.DataFrame(records)
    summary = stream.state_summary(frame)
    metrics = {(r["axis"], r["state"]): r for r in summary["per_state"]}
    assert metrics["provenance", "Valid"]["precision"] == 0.5
    assert metrics["provenance", "Valid"]["recall"] == 1
    assert metrics["provenance", "Missing"]["precision"] == 1
    assert metrics["provenance", "Missing"]["recall"] == 0.5
    assert [
        (r["expected"]["provenance"], r["observed"]["provenance"], r["rows"])
        for r in summary["state_confusion"]
    ] == [("Valid", "Valid", 1), ("Missing", "Valid", 1), ("Missing", "Missing", 1)]
    spec = importlib.util.spec_from_file_location(
        "full_script", repo_root() / "python/scripts/simulate_trust_full.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr("sys.argv", ["simulate_trust_full.py"])
    monkeypatch.setattr(module, "data_root", lambda: tmp_path)
    monkeypatch.setattr(module, "DeltaCache", lambda p: None)
    monkeypatch.setattr(module, "run_streaming", lambda *args: (frame, summary))
    monkeypatch.setattr(module, "print_summary", lambda *args: None)
    assert module.main() == 1
    frame["match"] = True
    assert module.main() == 0
    frame.loc[0, "python_mirror_match"] = False
    assert module.main() == 1


@pytest.mark.parametrize(
    "replacement",
    [
        "min_free_gb = -1",
        "min_free_gb = true",
        'split = "train"',
        "verifier_threads = 0",
        'version = "v1"',
        'extra = "unknown"',
    ],
)
def test_strict_config(tmp_path: Path, replacement: str) -> None:
    raw = (repo_root() / "configs/trust_sim_full.toml").read_text()
    key = replacement.split(" = ")[0]
    lines = [line for line in raw.splitlines() if not line.startswith(key + " = ")]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/trust_sim_full.toml").write_text("\n".join([*lines, replacement]))
    with pytest.raises(ConfigError):
        trust_sim_full_config(tmp_path)


@pytest.mark.parametrize(
    "family", ["slice_delete", "slice_duplicate", "slice_reorder", "slice_substitute"]
)
def test_structural_readback(cohort: Any, family: str) -> None:
    """Written structural variants retain the delta builder's in-memory image digest."""
    from medtamper.tamper.recipes import regenerate

    root, cache, tamper, pilot = cohort
    subject = cache.subjects["lidc/lidc0"]["source"]
    vol, ctx = _source(subject, root)
    folder = pilot / "lidc/lidc0" / family
    row = generate_sample(vol, subject, family, tamper, ctx, folder)
    assert row["status"] == "written"
    raw = (folder / "recipe.json").read_bytes()
    recipe = json.loads(raw)
    result = regenerate(recipe, vol)
    row["image_sha256"] = image_digest(training_image(result.volume))
    cached = cache.root / "samples" / row["sample_id"]
    cached.mkdir(parents=True)
    (cached / "recipe.json").write_bytes(raw)
    stage = root / "synthetic-staging"
    stage.mkdir()
    stream.stage_subject(cache, pd.DataFrame([row]), root, stage, tamper["write"]["gzip_level"])
    assert sha256(stage / row["sample_id"] / "recipe.json") == row["recipe_sha256"]


def test_resume_rejects_changed_inputs(cohort: Any, fake_verifier: Path) -> None:
    root, cache, tamper, _ = cohort
    stream.run_streaming(config(), root, cache, fake_verifier, tamper)
    (root / "derived/trust_sim/v2/summary.json").unlink()
    with pytest.raises(TrustSimError, match="inputs differ"):
        stream.run_streaming({**config(), "min_free_gb": 1}, root, cache, fake_verifier, tamper)
