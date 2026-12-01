"""Synthetic DICOM checks for external voxel truth, cache identity and frozen inference."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydicom
import pytest
import torch
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from medtamper.calibration import pixel
from medtamper.config import calibration_config, predict_config, repo_root, train_config
from medtamper.data.cache import sha256, write_json
from medtamper.data.slabs import input_channels
from medtamper.evaluation.predict import (
    PredictionError,
    load_run,
    predict_sample,
    sample_inputs,
)
from medtamper.external import ctgan
from medtamper.models.localizer import Localizer


def dicom_series(folder: Path, image: np.ndarray, *, reverse: bool = False) -> None:
    """Write tiny Explicit VR LE slices with rewritten external encoding and positions."""
    folder.mkdir(parents=True)
    uid = generate_uid()
    for i in range(len(image)):
        z = len(image) - 1 - i if reverse else i
        file_meta = FileMetaDataset()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(
            str(folder / f"{i + 1}.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128
        )
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = uid
        ds.PatientID = "patient"
        ds.InstanceNumber = (i + 5) % len(image) + 1 if reverse else i + 1
        ds.ImagePositionPatient = [0, 0, float(i if reverse else z) * 2]
        ds.PixelSpacing = [0.7, 0.8]
        ds.SliceThickness = 2
        ds.Rows, ds.Columns = image.shape[-2:]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = 0.5 if reverse else 1
        ds.RescaleIntercept = -100 if reverse else 0
        pixels = (image[z].astype(np.int32) + 100) * 2 if reverse else image[z]
        ds.PixelData = pixels.astype("<i2").tobytes()
        ds.save_as(ds.filename, enforce_file_format=True)


@pytest.fixture
def volumes() -> tuple[np.ndarray, np.ndarray]:
    source = np.broadcast_to(np.arange(12, dtype=np.int16)[:, None, None] * 10, (12, 16, 16)).copy()
    changed = source.copy()
    changed[:3, 4:7, 7:10] += 3
    changed[1:3, 5:7, 8:10] += 17
    changed[2, 6, 9] += 40
    return source, changed


@pytest.fixture
def cache_inputs(tmp_path: Path, volumes: tuple) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "data"
    source, changed = volumes
    src = root / "raw/lidc-idri/dicom/patient/study/series"
    dicom_series(src, source)
    (src / ".complete").touch()
    other = root / "raw/lidc-idri/dicom/patient/study/other-series"
    dicom_series(other, source + 1000)
    (other / ".complete").touch()
    for key, image in (("changed", changed), ("control", source)):
        dicom_series(root / f"raw/ct-gan/extracted/CT_Scans/EXP1_blind/{key}", image, reverse=True)
    cfg = ctgan.config()
    cfg["tolerance"] = {"inplane_voxels": 0, "slices": 0}
    mapping = root / cfg["mapping_csv"]
    mapping.parent.mkdir(parents=True)
    mapping.write_text(
        "experiment,ctgan_id,lidc_patient,method,evidence\n"
        "EXP1_blind,changed,patient,exact_hu_slice_sha256,9/12 slices identical\n"
        "EXP1_blind,control,patient,exact_hu_slice_sha256,12/12 slices identical\n"
    )
    (root / cfg["labels"]["EXP1_blind"]).write_text(
        "type,uuid,slice,x,y\nFM,changed,0,8,5\nTM,control,8,1,1\n"
    )
    (root / cfg["labels"]["EXP2_open"]).write_text("type,uuid,slice,x,y\n")
    return root, cfg


def test_hu_order_and_difference(tmp_path: Path, volumes: tuple) -> None:
    source, changed = volumes
    dicom_series(tmp_path / "external", changed, reverse=True)
    image, _ = ctgan.read_series(tmp_path / "external")
    order, anchors = ctgan.alignment(image, source)
    assert order == list(reversed(range(12))) and len(anchors) == 9
    aligned = image[order]
    np.testing.assert_array_equal(aligned, changed)
    thresholds = ctgan.config()["hu_thresholds"]
    mask, stats = ctgan.difference(aligned, source, thresholds)
    assert mask.dtype == np.uint8 and np.count_nonzero(mask) == 27
    assert stats == [
        {
            "gt_level": 1,
            "hu_threshold": 0,
            "voxels": 27,
            "n_components": 1,
            "components": [{"id": 1, "voxels": 27, "bbox": [[0, 3], [4, 7], [7, 10]]}],
        },
        {
            "gt_level": 2,
            "hu_threshold": 10,
            "voxels": 8,
            "n_components": 1,
            "components": [{"id": 1, "voxels": 8, "bbox": [[1, 3], [5, 7], [8, 10]]}],
        },
        {
            "gt_level": 3,
            "hu_threshold": 50,
            "voxels": 1,
            "n_components": 1,
            "components": [{"id": 1, "voxels": 1, "bbox": [[2, 3], [6, 7], [9, 10]]}],
        },
    ]
    zero, stats = ctgan.difference(source, source, thresholds)
    assert not zero.any()
    assert all(level["voxels"] == level["n_components"] == 0 for level in stats)
    assert ctgan.scan_state("exact_hu_slice_sha256", 0, [dict(type="TM")]) == (
        "untampered_control",
        None,
    )


def test_invalid_hu(tmp_path: Path, volumes: tuple) -> None:
    dicom_series(tmp_path / "series", volumes[0])
    ds = pydicom.dcmread(tmp_path / "series/1.dcm")
    ds.RescaleIntercept = 0.1
    with pytest.raises(ctgan.CTGANError, match="Non-integral"):
        ctgan.hu(ds)
    ds.RescaleIntercept = 40000
    with pytest.raises(ctgan.CTGANError, match="int16"):
        ctgan.hu(ds)


def test_nonmonotone(volumes: tuple) -> None:
    image = volumes[0].copy()
    image[[2, 3]] = image[[3, 2]]
    with pytest.raises(ctgan.CTGANError, match="Non-monotone"):
        ctgan.alignment(image, volumes[0])


@pytest.mark.parametrize(("changed", "kind"), [(0, "FM"), (27, "TM")])
def test_inconsistent(changed: int, kind: str) -> None:
    state, reason = ctgan.scan_state("exact_hu_slice_sha256", changed, [{"type": kind}])
    assert state == "inconsistent" and reason


@pytest.mark.parametrize(
    ("method", "state"), [("hu_correlation", "no_voxel_gt"), ("unresolved", "unmapped")]
)
def test_no_voxel_gt(cache_inputs: tuple, method: str, state: str) -> None:
    root, cfg = cache_inputs
    row = dict(experiment="EXP1_blind", ctgan_id="changed", lidc_patient="patient", method=method)
    entry = ctgan._build(root, root / state, row, [{"type": "FM", "slice": 0, "x": 8, "y": 5}], cfg)
    assert entry["state"] == state and not entry["has_voxel_gt"]
    assert not (root / state / "mask.npy").exists()


def test_cache_convention_resume(cache_inputs: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    root, cfg = cache_inputs
    result = ctgan.prepare(root, cfg)
    assert result["convention"] == "aligned:0"
    assert result["equivalent_conventions"] == ["aligned:0"]
    assert result["hu_thresholds"] == [0, 10, 50] and result["primary_gt_level"] == 1
    chosen = next(r for r in result["convention_evidence"] if r["convention"] == "aligned:0")
    assert chosen["fm_fb_fraction"] == 1
    out = root / cfg["out_dir"] / cfg["version"]
    assert ctgan.verify_cache(out) == result
    meta = json.loads((out / "EXP1_blind/changed/meta.json").read_text())
    assert meta["changed_voxels"] == 27
    assert [level["voxels"] for level in meta["gt_levels"]] == [27, 8, 1]
    report = pd.read_csv(out / "report.csv").set_index("key")
    for level, count in enumerate([27, 8, 1], 1):
        assert report.loc["EXP1_blind/changed", f"level_{level}_voxels"] == count
        assert report.loc["EXP1_blind/changed", f"level_{level}_n_components"] == 1
        assert json.loads(report.loc["EXP1_blind/changed", f"level_{level}_bboxes"]) == [
            meta["gt_levels"][level - 1]["components"][0]["bbox"]
        ]
    with pytest.raises(ctgan.CTGANError, match="Complete"):
        ctgan.prepare(root, cfg)
    (out / "manifest.json").unlink()

    def refuse_build(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Verified scans must be reused")

    monkeypatch.setattr(ctgan, "_build", refuse_build)
    assert ctgan.prepare(root, cfg)["scans"] == result["scans"]
    assert ctgan.prepare(root, cfg, overwrite=True)["scans"] == result["scans"]
    image = out / "EXP1_blind/changed/image.npy"
    with image.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\xff")
    with pytest.raises(ctgan.CTGANError, match="hash mismatch"):
        ctgan.verify_cache(out)


def test_ambiguous_convention() -> None:
    table = [
        {"convention": c, "fm_fb_fraction": 1.0, "tm_tb_agree": 1, "tm_tb_total": 1}
        for c in ctgan.CONVENTIONS
    ]
    with pytest.raises(ctgan.CTGANError, match="Tied"):
        ctgan.select_convention(table, 0.9)
    with pytest.raises(ctgan.CTGANError, match="No convention"):
        ctgan.select_convention([{**r, "fm_fb_fraction": 0.8} for r in table], 0.9)


@pytest.mark.parametrize("equivalent", [True, False])
def test_tied_voxel_maps(equivalent: bool) -> None:
    meta = {
        "shape": [6, 4, 4],
        "instances": list(range(6)),
        "file_to_aligned": list(range(6)),
        "labels": [{"type": "FM", "slice": 0 if equivalent else 3, "x": 1, "y": 1}],
    }
    mask = np.zeros(meta["shape"], dtype=np.uint8)
    mask[0 if equivalent else slice(2, 4), 1, 1] = 1
    meta["evidence"] = ctgan.label_evidence(meta, mask, {"slices": 0, "inplane_voxels": 0})
    table = ctgan.convention_table([meta])
    if equivalent:
        assert ctgan.select_convention(table, 0.9) == "aligned:0"
        chosen = next(row for row in table if row["convention"] == "aligned:0")
        assert set(chosen["equivalent_conventions"]) == {"aligned:0", "filename:0", "instance:0"}
        # Include no-GT scans when deciding equivalence: these now separate the maps.
        other = {**meta, "file_to_aligned": list(reversed(range(6)))}
        other["evidence"] = ctgan.label_evidence(other, None, {"slices": 0, "inplane_voxels": 0})
        with pytest.raises(ctgan.CTGANError, match="Tied"):
            ctgan.select_convention(ctgan.convention_table([meta, other]), 0.9)
    else:
        with pytest.raises(ctgan.CTGANError, match="Tied"):
            ctgan.select_convention(table, 0.9)


def test_graded_strict_thresholds_and_overflow() -> None:
    source = np.zeros((1, 1, 8), dtype=np.int16)
    image = np.array([[[0, 1, 10, 11, -50, -51, 32767, -32768]]], dtype=np.int16)
    source[0, 0, 6:] = [-32768, 32767]
    mask, stats = ctgan.difference(image, source, ctgan.config()["hu_thresholds"])
    np.testing.assert_array_equal(mask, [[[0, 1, 1, 2, 2, 3, 3, 3]]])
    assert [level["voxels"] for level in stats] == [7, 5, 3]


@pytest.mark.parametrize(
    "thresholds",
    ["[1, 10, 50]", "[0, 10, 10]", "[0, 50, 10]", "[0, 10.0, 50]", "[false, 10, 50]", "[]"],
)
def test_invalid_hu_thresholds(tmp_path: Path, thresholds: str) -> None:
    path = tmp_path / "ctgan.toml"
    path.write_text(
        (repo_root() / "configs/ctgan.toml")
        .read_text()
        .replace("hu_thresholds = [0, 10, 50]", f"hu_thresholds = {thresholds}")
    )
    with pytest.raises(ctgan.CTGANError, match="hu_thresholds"):
        ctgan.config(path)


def test_config_strict(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text((repo_root() / "configs/ctgan.toml").read_text() + "\nunexpected = 1\n")
    with pytest.raises(ctgan.CTGANError):
        ctgan.config(path)


def _run(root: Path, modality: str) -> str:
    cfg = train_config()
    torch.manual_seed(cfg["seed"])
    run_id = modality
    cfg.update(run_id=run_id, run_name="fixture", cache_backend="delta")
    cfg["model"] = {"features": [2, 4, 8, 16, 32], "norm": "group"}
    run = dict(pipeline="branch", modality=modality, slab=1)
    cfg["runs"] = {"fixture": run}
    folder = root / "experiments" / run_id
    folder.mkdir(parents=True)
    write_json(folder / "config.json", cfg)
    write_json(folder / "summary.json", {"run_id": run_id})
    model = Localizer(input_channels(run), **cfg["model"])
    checkpoint = root / cfg["checkpoints_dir"] / run_id
    checkpoint.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "config": cfg}, checkpoint / "last.pt")
    return run_id


def test_external_prediction(cache_inputs: tuple) -> None:
    spec = importlib.util.spec_from_file_location(
        "predict_external", repo_root() / "python/scripts/predict_external.py"
    )
    assert spec and spec.loader
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root, external_cfg = cache_inputs
        clean, _ = ctgan.read_series(root / "raw/lidc-idri/dicom/patient/study/series", source=True)
        for scan in ("correlation", "unresolved"):
            dicom_series(root / f"raw/ct-gan/extracted/CT_Scans/EXP1_blind/{scan}", clean)
        with (root / external_cfg["mapping_csv"]).open("a") as stream:
            stream.write(
                "EXP1_blind,correlation,patient,hu_correlation,point labels only\n"
                "EXP1_blind,unresolved,,unresolved,no match\n"
            )
        with (root / external_cfg["labels"]["EXP1_blind"]).open("a") as stream:
            stream.write("FM,correlation,0,8,5\nFM,unresolved,0,8,5\n")
        ctgan.prepare(root, external_cfg)
        run_id = _run(root, "ct")
        cfg = predict_config()
        with pytest.raises(PredictionError, match="calibration"):
            script.predict_external(root, run_id, cfg, external_cfg)
        cal = (
            root
            / f"experiments/calibration/{calibration_config()['version']}/{run_id}/calibration.json"
        )
        cal.parent.mkdir(parents=True)
        write_json(cal, {"run_id": run_id})
        with pytest.raises(PredictionError, match="Missing frozen pixel threshold"):
            script.predict_external(root, run_id, cfg, external_cfg)
        identity = load_run(root, run_id)[2]
        artifact = pixel.artifact_path(root, run_id, cfg, "experiments")
        artifact.parent.mkdir(parents=True)
        write_json(
            artifact,
            {
                "schema": pixel.SCHEMA,
                "run_id": run_id,
                "version": cfg["version"],
                "predict_config_sha256": pixel.config_digest(cfg),
                "checkpoint_sha256": identity["checkpoint_sha256"],
                "run_config_sha256": identity["run_config_sha256"],
                "threshold": 0.3,
            },
        )
        result = script.predict_external(root, run_id, cfg, external_cfg)
        assert result["pixel_threshold"] == 0.3
        assert result["pixel_threshold_sha256"] == sha256(artifact)
        out = root / cfg["output_dir"] / cfg["version"] / "external_ctgan" / run_id
        assert result["schema"] == "medtamper.predictions/1"
        assert result["counts"]["samples"] == 6 and result["counts"]["slices"] == 24
        assert result["primary_gt_level"] == 1 and result["hu_thresholds"] == [0, 10, 50]
        samples = pd.read_parquet(out / "samples.parquet")
        changed = samples.loc[samples.state == "tampered"].sort_values("gt_level")
        assert changed.changed_voxels.tolist() == [27, 8, 1]
        assert changed.gt_components.tolist() == [1, 1, 1]
        assert changed.hu_threshold.tolist() == [0, 10, 50]
        controls = samples.loc[samples.state == "untampered_control"]
        assert set(controls.gt_level) == {1, 2, 3} and (controls.changed_voxels == 0).all()
        slices = pd.read_parquet(out / "slices.parquet")
        assert set(slices.gt_level) == {1}
        assert slices.loc[slices.family == "ctgan"].groupby("sample_id").label.sum().to_dict() == {
            "EXP1_blind/changed": 3,
            "EXP1_blind/control": 0,
        }
        regions = pd.read_parquet(out / "regions.parquet")
        assert set(regions.gt_level) == {1, 2, 3}
        assert len(regions) == 6 * len(cfg["region_thresholds"])
        assert result["counts"]["points"] == 4
        point_table = pd.read_parquet(out / "points.parquet")
        assert set(point_table["state"]) == {
            "tampered",
            "untampered_control",
            "no_voxel_gt",
            "unmapped",
        }
        assert point_table["probability_max"].between(0, 1).all()
        assert (point_table["mask_hit"] == (point_table["probability_max"] >= 0.3)).all()
        expected = {
            "slices": {"z", "label", "logit", "modality"},
            "samples": {"dice", "iou", "hd95_mm", "state", "gt_level", "hu_threshold"},
            "regions": {"threshold", "tp", "n_gt", "fp", "gt_level"},
            "points": {"label_row", "probability_max", "mask_hit", "type", "voxel"},
        }
        for name, columns in expected.items():
            assert columns <= set(pd.read_parquet(out / f"{name}.parquet").columns)
            assert sha256(out / f"{name}.parquet") == result["table_sha256"][name]
        with pytest.raises(PredictionError, match="cannot be rerun"):
            script.predict_external(root, run_id, cfg, external_cfg)
        _run(root, "mri")
        with pytest.raises(PredictionError, match="CT run"):
            script.predict_external(root, "mri", cfg, external_cfg)
        accesses = (out.parent.parent / "external_access.jsonl").read_text().splitlines()
        assert len(accesses) == 4
    finally:
        torch.set_num_threads(previous)


def test_point_box_maximum(volumes: tuple) -> None:
    spec = importlib.util.spec_from_file_location(
        "predict_external_points", repo_root() / "python/scripts/predict_external.py"
    )
    assert spec and spec.loader
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    class PixelModel(torch.nn.Module):
        """Return normalized input directly as logits for an independent box maximum."""

        def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return batch[:, :1], batch[:, 0].mean(dim=(1, 2))

    image = volumes[0]
    meta = {
        "label_voxels": [{"voxel": [3, 4, 5]}, {"voxel": None}],
        "state": "tampered",
        "alignment_verified": True,
    }
    model = PixelModel()
    row = {"sample_id": "x", "dataset": "ctgan", "modality": "ct"}
    run = {"pipeline": "branch", "slab": 1}
    actual = script.point_predictions(
        model,
        image,
        meta,
        row,
        run,
        {"batch_size": 2},
        {"slices": 2, "inplane_voxels": 1},
        "cpu",
        0.4,
    )
    batch = next(sample_inputs(image, row, run, batch_size=len(image)))[1]
    expected = float(batch[1:6, 0, 3:6, 4:7].sigmoid().max())
    assert actual[0]["probability_max"] == expected
    assert actual[0]["mask_hit"] == (expected >= 0.4)
    assert actual[1]["probability_max"] is None and actual[1]["point_reason"]


def test_explicit_modality_and_legacy(volumes: tuple) -> None:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cfg = train_config()
        torch.manual_seed(cfg["seed"])
        run = dict(pipeline="branch", modality="ct", slab=1)
        model = Localizer(1, features=[2, 4, 8, 16, 32], norm="group").eval()
        image = volumes[0]
        mask = np.zeros_like(image, dtype=np.uint8)
        row = dict(
            sample_id="x",
            dataset="lidc",
            subject_id="p",
            split="test",
            family="clean",
            held_out=True,
            slice_labels=[0] * len(image),
            spacing=[1, 1, 2],
        )
        legacy = predict_sample(model, image, mask, row, run, predict_config())
        explicit = predict_sample(
            model, image, mask, {**row, "dataset": "ctgan", "modality": "ct"}, run, predict_config()
        )
        assert [r["logit"] for r in legacy[0]] == [r["logit"] for r in explicit[0]]
        assert explicit[1]["modality"] == legacy[1]["modality"] == "ct"
        mri = np.stack([image.astype(np.float32)] * 4, axis=1)
        old = list(sample_inputs(mri, {"dataset": "msd"}, {"pipeline": "branch", "slab": 1}))
        new = list(
            sample_inputs(
                mri, {"dataset": "msd", "modality": "mri"}, {"pipeline": "branch", "slab": 1}
            )
        )
        assert all(torch.equal(a[1], b[1]) for a, b in zip(old, new, strict=True))
    finally:
        torch.set_num_threads(previous)
