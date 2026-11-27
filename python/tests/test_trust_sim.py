"""Synthetic checks of trust scenarios, strict failures and localization."""

import copy
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.uid import generate_uid
from test_tamper import make_ct, make_mri

from medtamper import trust
from medtamper.config import ConfigError, repo_root, tamper_config, trust_sim_config
from medtamper.tamper.pipeline import generate_cohort
from medtamper.trust_sim import TrustSimError
from medtamper.trust_sim.localization import dicom_truth, metrics, nifti_truth
from medtamper.trust_sim.runner import contained, print_summary, run_simulation, sha256
from medtamper.trust_sim.scenarios import (
    SCENARIOS,
    binding_changed,
    expected,
    forge_manifest,
    truncate_manifest,
)
from medtamper.trust_sim.transcode import transcode
from medtamper.trust_sim.verifier import Observation, Verifier, parse_states


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("clean", [True, False])
@pytest.mark.parametrize("rebound", [False, True])
def test_expectations(scenario: str, clean: bool, rebound: bool) -> None:
    exp = expected(clean, scenario, rebound)
    if rebound and not clean and scenario in ("source_signed", "lossless_derivation"):
        assert exp.provenance == "Replayed"
    elif rebound:
        assert exp == expected(clean, scenario)
    p = trust.ProvenanceState(trust.ProvenanceKind(exp.provenance))
    pol = trust.PolicyState(
        trust.PolicyKind.VIOLATION if exp.policy_rule else trust.PolicyKind.COMPLIANT,
        exp.policy_rule,
    )
    decision = trust.decide(p, pol, trust.ForensicState(trust.ForensicKind.NOT_RUN))
    assert decision.label == exp.label
    assert (
        exp.exit_code
        == {"Accept": 0, "ReviewRequired": 10, "Quarantine": 20, "Reject": 30}[
            decision.action.value
        ]
    )


def test_binding_changed_comes_from_recipe() -> None:
    def recipe(dataset: str, tags: list[str]) -> dict[str, Any]:
        changes = [dict(tag=t, position=0, before="a", after="b") for t in tags]
        return dict(dataset=dataset, effects=dict(meta_changes=changes))

    assert binding_changed(recipe("lidc", ["PatientID", "SeriesInstanceUID"]))
    assert binding_changed(recipe("lidc", ["StudyInstanceUID"]))
    assert not binding_changed(recipe("lidc", ["PatientID", "PixelSpacing"]))
    assert not binding_changed(recipe("lidc", []))
    msd = dict(dataset="msd", effects=dict(meta_changes=[dict(field="qoffset_z")]))
    assert not binding_changed(msd)


@pytest.mark.parametrize("clean", [True, False])
def test_manifest_manipulations(clean: bool) -> None:
    instance = dict(object_ref="case", pixel_sha256="a", metadata_sha256="b", position_index=0)
    raw = json.dumps(
        dict(
            body=dict(
                created_utc="2026-01-01T00:00:00Z", objects=[instance], series_structure_sha256="c"
            ),
            signature_hex="keep",
        )
    ).encode()
    with pytest.raises(json.JSONDecodeError):
        json.loads(truncate_manifest(raw))
    digest = dict(series_structure_sha256="c" if clean else "d", instances=[instance])
    forged = json.loads(forge_manifest(raw, digest, clean))
    assert forged["signature_hex"] == "keep"
    assert forged["body"] != json.loads(raw)["body"]
    assert forged["body"]["objects"] == [instance]


def test_dicom_truth_and_metrics() -> None:
    changed = np.zeros((2, 2, 3), dtype=bool)
    changed[0, 0, 1] = True
    recipe = dict(effects=dict(slice_ops=[], meta_changes=[], affected_positions=[0, 1, 2]))
    truth = dicom_truth(recipe, changed, ["a", "b", "c"], ["a", "b", "c"])
    assert truth == {("b", "Pixel")}
    assert metrics(truth, truth)["localization_exact"]
    scored = metrics(truth, {("b", "Pixel"), ("c", "Pixel")})
    assert scored["pixel_precision"] == 0.5 and scored["pixel_recall"] == 1
    assert not scored["localization_exact"]
    recipe["effects"]["slice_ops"] = [dict(op="delete", source_positions=[1])]
    truth = dicom_truth(recipe, np.zeros((2, 2, 2)), ["a", "c"], ["a", "b", "c"])
    assert truth == {("b", "SeriesStructure")}
    recipe["effects"]["slice_ops"] = [dict(op="duplicate", source_positions=[0], output_position=1)]
    changed[:, :, 1] = True
    truth = dicom_truth(recipe, changed, ["a", "new", "b"], ["a", "b"])
    assert truth == {("new", "SeriesStructure")}
    recipe["effects"] = dict(slice_ops=[], meta_changes=[dict(position=1)])
    truth = dicom_truth(recipe, np.zeros((2, 2, 3)), ["a", "b", "c"], ["a", "b", "c"])
    scored = metrics(truth, truth | {("a", "SeriesStructure")}, metadata_family=True)
    assert scored["localization_exact"]
    assert json.loads(scored["extra_structure"]) == ["a"]


def test_nifti_shape_truth() -> None:
    recipe = dict(effects=dict(meta_changes=[]))
    truth = nifti_truth(recipe, np.zeros((2, 2, 2)), True, "case")
    assert truth == {("case", "Pixel"), ("case", "Metadata")}
    assert metrics(truth, truth, granularity="volume")["localization_granularity"] == "volume"
    assert nifti_truth(recipe, np.zeros((2, 2, 2)), False, "case") == set()


def test_transcode_round_trip(tmp_path: Path) -> None:
    make_ct(tmp_path / "ct")
    first = transcode(tmp_path / "ct", tmp_path / "explicit")
    second = transcode(first, tmp_path / "implicit")
    for original in (tmp_path / "ct").glob("*.dcm"):
        before = pydicom.dcmread(original)
        middle = pydicom.dcmread(first / original.name)
        after = pydicom.dcmread(second / original.name)
        assert before.PixelData == middle.PixelData == after.PixelData
        assert before.file_meta.TransferSyntaxUID != middle.file_meta.TransferSyntaxUID
        assert before.file_meta.TransferSyntaxUID == after.file_meta.TransferSyntaxUID
    make_mri(tmp_path / "case.nii.gz")
    out = transcode(tmp_path / "case.nii.gz", tmp_path / "nifti")
    assert out.name == "case.nii"
    assert out.read_bytes() == gzip.decompress((tmp_path / "case.nii.gz").read_bytes())


@pytest.mark.parametrize(
    "edit",
    [
        "missing",
        "scenario",
        "escape",
        "workers",
        "future",
        "type",
        "date",
        "version",
        "modality",
        "absolute",
    ],
)
def test_config_errors(edit: str, tmp_path: Path) -> None:
    raw = (repo_root() / "configs/trust_sim.toml").read_text()
    replacements = {
        "missing": ('version = "v1"', ""),
        "scenario": ('"source_signed"', '"unknown"'),
        "escape": ('out_dir = "derived/trust_sim"', 'out_dir = "../escape"'),
        "workers": ("workers = 3", "workers = 0"),
        "future": ("2021-01-01T00:00:00Z", "2999-01-01T00:00:00Z"),
        "type": ("workers = 3", "workers = true"),
        "date": ("2021-01-01T00:00:00Z", "2021-01-01"),
        "version": ('version = "v1"', 'version = ".."'),
        "modality": ('msd = "MR"', 'msd = "CT"'),
        "absolute": ('out_dir = "derived/trust_sim"', 'out_dir = "/escape"'),
    }
    a, b = replacements[edit]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/trust_sim.toml").write_text(raw.replace(a, b))
    with pytest.raises(ConfigError):
        trust_sim_config(tmp_path)


def test_verifier_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    verifier = Verifier(Path("verifier"))
    for code, stdout in ((3, ""), (1, ""), (0, "not json"), (0, "{}")):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, code=code, stdout=stdout, **kw: subprocess.CompletedProcess(
                a, code, stdout, "digest failed"
            ),
        )
        with pytest.raises(TrustSimError, match="sample: scenario"):
            verifier.verify([], "sample: scenario")


def test_parse_mismatches() -> None:
    value = dict(
        provenance={"ContentMismatch": {"mismatches": [dict(object_ref="u", component="Pixel")]}},
        policy="Compliant",
        action="Reject",
        basis="Cryptographic",
        label="integrity_violation",
        forensic="NotRun",
    )
    p, pol = parse_states(value)
    assert p.mismatches[0].component == trust.HashComponent.PIXEL
    assert pol.kind == trust.PolicyKind.COMPLIANT


@pytest.mark.parametrize(
    "provenance",
    [
        {"Valid": {}},
        {"ContentMismatch": {}},
        {"Malformed": {}},
        {"UntrustedSigner": {"key_id": 1}},
        {"ContentMismatch": {"mismatches": []}},
    ],
)
def test_parse_rejects_invalid_states(provenance: Any) -> None:
    with pytest.raises((ValueError, KeyError)):
        parse_states(dict(provenance=provenance))


def test_containment(tmp_path: Path) -> None:
    for relative in ("..", ".", "../escape", "a\\b", "C:/x", str(tmp_path / "abs")):
        with pytest.raises(TrustSimError):
            contained(tmp_path, relative)
    nested = contained(tmp_path, "a/b/c")
    assert nested == tmp_path.resolve() / "a" / "b" / "c"
    assert not nested.exists()


def test_containment_under_concurrent_creation(tmp_path: Path) -> None:
    root = tmp_path.resolve()

    def work(i: int) -> list[Path]:
        paths = []
        for family in range(12):
            path = contained(root, f"manifests/samples/p{i % 5}/f{family}")
            path.mkdir(parents=True, exist_ok=True)
            paths.append(path)
        return paths

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = [p for batch in pool.map(work, range(200)) for p in batch]
    assert all(str(p).startswith(str(root)) for p in results)


def test_containment_rejects_link_escape(tmp_path: Path) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        (root / "link").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symbolic links cannot be created here: {exc}")
    with pytest.raises(TrustSimError):
        contained(root, "link/inner")


def find_binary() -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    for profile in ("release", "debug"):
        binary = repo_root() / "rust/target" / profile / f"medtamper-verify{suffix}"
        if binary.is_file():
            return binary
    pytest.skip("Verifier absent: run cargo build --release -p verifier from rust/")


def test_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    binary = find_binary()
    cfg = tamper_config()
    # Keep the synthetic cohort small while exercising every available family.
    for family in ("noise", "intensity", "inpaint", "lesion_insertion"):
        for key in ("radius_mm", "ct_radius_mm", "mri_radius_mm"):
            if key in cfg[family]:
                cfg[family][key] = [1.5, 2.0]
        if "depth_slices" in cfg[family]:
            cfg[family]["depth_slices"] = [1, 2]
        cfg[family]["feather_vox_choices"] = [0, 2]
    cfg["copy_move"].update(side_mm=[2, 4], depth_slices=[1, 2])
    cfg["lesion_insertion"].update(min_lung_voxels=10, min_dist_from_nodule_mm=2)
    subjects = []
    for i in range(2):
        ct = tmp_path / "raw" / f"ct{i}"
        make_ct(ct)
        # The shared helper uses stable UIDs; a replay donor must have different binding.
        for path in ct.glob("*.dcm"):
            ds = pydicom.dcmread(path)
            ds.SeriesInstanceUID = generate_uid(entropy_srcs=["cohort-series", str(i)])
            ds.save_as(path, enforce_file_format=True)
        mri = tmp_path / "raw" / f"mri{i}.nii.gz"
        make_mri(mri)
        subjects.extend(
            [
                dict(
                    dataset="lidc",
                    subject_id=f"ct{i}",
                    source_id=f"ct{i}",
                    split="train",
                    source_rel=ct.relative_to(tmp_path).as_posix(),
                ),
                dict(
                    dataset="msd",
                    subject_id=f"mri{i}",
                    source_id=f"mri{i}",
                    split="train",
                    source_rel=mri.relative_to(tmp_path).as_posix(),
                    label_rel="raw/label.nii.gz",
                ),
            ]
        )
    pilot = tmp_path / "derived/tampered/v1/pilot"
    index = generate_cohort(subjects, cfg, tmp_path, pilot, workers=1)
    sim_cfg = trust_sim_config()
    before = {p: sha256(p) for p in (tmp_path / "raw").rglob("*") if p.is_file()}
    before.update({p: sha256(p) for p in pilot.rglob("*") if p.is_file()})
    frame, summary = run_simulation(sim_cfg, tmp_path, pilot, binary, cfg["version"])
    failures = frame[~frame.match | ~frame.python_mirror_match]
    assert failures.empty, failures.to_dict("records")
    assert len(frame) == len(index[index.status == "written"]) * len(SCENARIOS)
    loc = frame[
        (frame.dataset == "lidc")
        & (frame.scenario == "source_signed")
        & frame.family.isin(
            [
                "noise",
                "intensity",
                "copy_move",
                "slice_reorder",
                "slice_substitute",
                "lesion_insertion",
            ]
        )
    ]
    assert len(loc) > 0 and loc.localization_exact.all()
    run = tmp_path / sim_cfg["out_dir"] / sim_cfg["version"]
    assert summary["matches"] == len(frame)
    assert len((run / "audit.jsonl").read_text().splitlines()) == len(frame)
    for line in (run / "audit.jsonl").read_text().splitlines():
        assert isinstance(json.loads(line), dict)
    assert list((run / "tmp").iterdir()) == []
    pd.testing.assert_frame_equal(pd.read_parquet(run / "trust_states.parquet"), frame)
    for path, digest in before.items():
        assert sha256(path) == digest
    for row in frame[frame.dataset.eq("msd") & frame.scenario.eq("source_signed")].itertuples():
        original = pilot / row.sample_id / "image.nii.gz"
        staged = run / f"stage/msd/{row.subject_id}/{row.family}/{row.subject_id}.nii.gz"
        assert original.samefile(staged)
    with pytest.raises(TrustSimError, match="already exists"):
        run_simulation(sim_cfg, tmp_path, pilot, binary, cfg["version"])
    # An overwrite must stay inside its designated run; test without another simulation.
    bad = copy.deepcopy(sim_cfg)
    bad["out_dir"], bad["version"] = "derived/tampered", "v1"
    with pytest.raises(TrustSimError, match="overlaps"):
        run_simulation(bad, tmp_path, pilot, binary, cfg["version"], overwrite=True)
    bad["out_dir"], bad["version"] = "raw", "v1"
    with pytest.raises(TrustSimError, match="overlaps raw"):
        run_simulation(bad, tmp_path, pilot, binary, cfg["version"], overwrite=True)
    with pytest.raises(TrustSimError, match="Unknown"):
        run_simulation(sim_cfg, tmp_path, pilot, binary, cfg["version"], subjects=["missing"])
    # Force a disagreement at the subprocess boundary to check persistence and reporting.
    original_verify = Verifier.verify

    def disagree(self: Verifier, args: list[str | Path], context: str) -> Observation:
        result = original_verify(self, args, context)
        if context == "lidc/ct0/clean: source_signed":
            result.decision["label"] = "unexpected_label"
        return result

    monkeypatch.setattr(Verifier, "verify", disagree)
    subset, summary = run_simulation(
        sim_cfg, tmp_path, pilot, binary, cfg["version"], subjects=["ct0"], overwrite=True
    )
    assert set(subset.subject_id) == {"ct0"}
    assert (~subset.match).sum() == 1 and (~subset.python_mirror_match).sum() == 1
    assert (run / "summary.json").exists()
    assert (run / "trust_states.csv").exists()
    assert (run / "trust_states.parquet").exists()
    print_summary(subset, summary)
    output = capsys.readouterr().out
    assert "Mismatching rows: 1" in output
    assert '"observed_label": "unexpected_label"' in output
    # Hard-link failure must never result in a copy fallback.
    monkeypatch.setattr(os, "link", lambda *args: (_ for _ in ()).throw(OSError("link denied")))
    with pytest.raises(TrustSimError, match="link denied"):
        run_simulation(
            sim_cfg, tmp_path, pilot, binary, cfg["version"], subjects=["mri0"], overwrite=True
        )
