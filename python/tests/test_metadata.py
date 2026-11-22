"""Exercise metadata extraction using small, wholly synthetic inputs."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

from medtamper.config import ConfigError, data_config, repo_root
from medtamper.data.lidc import (
    ANNOTATION_COLUMNS,
    NODULE_COLUMNS,
    annotation_table,
    nodule_table,
    non_nodule_count,
    parse_lidc_xml,
    series_table,
)
from medtamper.data.msd import _fingerprint, case_table, near_duplicates, patient_links


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Resolve the shipped data configuration entirely under a temporary repository."""
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "data.toml").write_bytes((repo_root() / "configs/data.toml").read_bytes())
    (config_dir / "storage.toml").write_text(
        f"[storage]\ndata_root = {(tmp_path / 'artifacts').as_posix()!r}\n", encoding="utf-8"
    )
    monkeypatch.delenv("MEDTAMPER_DATA_ROOT", raising=False)
    return data_config(tmp_path)


def write_series(cfg: dict[str, Any], *, marked: bool = True) -> Path:
    """Write four 8x8 CT slices with an oblique-plane normal along x and a gap."""
    directory = cfg["lidc"]["dicom_root"] / "patient" / "1.2.3" / "1.2.3.4"
    directory.mkdir(parents=True, exist_ok=True)
    for index, position in enumerate((0, 1, 2, 5)):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = f"1.2.3.4.{index + 1}"
        ds = FileDataset(str(directory / f"{index}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.PatientID = "patient"
        ds.StudyInstanceUID = "1.2.3"
        ds.SeriesInstanceUID = "1.2.3.4"
        ds.Modality = "CT"
        ds.ImageOrientationPatient = [0, 1, 0, 0, 0, 1]
        ds.ImagePositionPatient = [position, 0, 100]
        ds.PixelSpacing = [2, 0.5]
        ds.SliceThickness = 1
        ds.Rows = ds.Columns = 8
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope = 1
        ds.RescaleIntercept = -1024
        ds.Manufacturer = "Synthetic"
        ds.PixelData = np.zeros((8, 8), dtype=np.int16).tobytes()
        ds.save_as(ds.filename, enforce_file_format=True)
    if marked:
        (directory / ".complete").write_text("{}", encoding="utf-8")
    return directory


def xml_fixture() -> bytes:
    """Include two polygons, an excluded contour, a point and a non-nodule mark."""

    def roi(z: int, included: bool, points: list[tuple[int, int]]) -> str:
        edges = "".join(
            f"<edgeMap><xCoord>{x}</xCoord><yCoord>{y}</yCoord></edgeMap>" for x, y in points
        )
        return (
            f"<roi><imageZposition>{z}</imageZposition><imageSOP_UID>1.2.3.{z}</imageSOP_UID>"
            f"<inclusion>{str(included).upper()}</inclusion>{edges}</roi>"
        )

    polygon = [(0, 0), (4, 0), (4, 4), (0, 4)]
    return (
        "<LidcReadMessage xmlns='http://www.nih.gov'><ResponseHeader>"
        "<SeriesInstanceUid>1.2.3.4</SeriesInstanceUid><StudyInstanceUID>1.2.3</StudyInstanceUID>"
        "</ResponseHeader><readingSession><unblindedReadNodule><noduleID>large</noduleID>"
        "<characteristics><malignancy>4</malignancy><texture>5</texture></characteristics>"
        + roi(1, True, polygon)
        + roi(3, True, polygon)
        + roi(99, False, [(99, 99)])
        + "</unblindedReadNodule><unblindedReadNodule><noduleID>small</noduleID>"
        + roi(2, True, [(1, 2)])
        + "</unblindedReadNodule><nonNodule><nonNoduleID>n</nonNoduleID></nonNodule>"
        "</readingSession></LidcReadMessage>"
    ).encode()


def write_xml(cfg: dict[str, Any]) -> None:
    """Create a tiny annotation archive and matching listing."""
    path = cfg["lidc"]["xml_zip"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr("tcia/001.xml", xml_fixture())
        archive.writestr("xray.xml", "<IdriReadMessage xmlns='http://www.nih.gov'/>")
        archive.writestr("readme.txt", "synthetic fixture")
    listing = Path(str(cfg["lidc"]["tcia_listing_glob"]).replace("*", "fixture"))
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text(
        json.dumps([{"SeriesInstanceUID": "1.2.3.4", "PatientID": "patient"}]), encoding="utf-8"
    )


def write_msd(cfg: dict[str, Any]) -> None:
    """Create three cases, including identical FLAIR and known label extents."""
    root = cfg["msd"]["root"]
    for folder in ("imagesTr", "labelsTr"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    grid = np.indices((4, 4, 4), dtype=float)
    patterns = [grid[0], grid[0].copy(), grid[1]]
    entries = []
    for index, pattern in enumerate(patterns):
        name = f"BRATS_{index:03d}.nii.gz"
        images = np.stack([pattern, pattern + 1, pattern + 2, pattern + 3], axis=-1)
        labels = np.zeros((4, 4, 4), dtype=np.uint8)
        if index != 2:
            labels[1:3, 0:2, 2:4] = 1
            labels[1, 0, 2] = 2
            labels[2, 1, 3] = 3
        nib.save(
            nib.Nifti1Image(images.astype(np.float32), np.diag([2, 3, 4, 1])),
            root / "imagesTr" / name,
        )
        nib.save(nib.Nifti1Image(labels, np.diag([2, 3, 4, 1])), root / "labelsTr" / name)
        entries.append({"image": f"./imagesTr/{name}", "label": f"./labelsTr/{name}"})
    (root / "dataset.json").write_text(json.dumps({"training": entries}), encoding="utf-8")


def test_data_config_paths_and_environment(
    cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    base = cfg["splits"]["out_dir"].parents[1]
    assert cfg["lidc"]["dicom_root"] == cfg["data_root"] / "raw/lidc-idri/dicom"
    assert cfg["splits"]["force_test_file"] == base / "configs/splits/force_test_lidc.txt"
    monkeypatch.setenv("MEDTAMPER_DATA_ROOT", str(base / "override"))
    assert data_config(base)["msd"]["root"] == base / "override/raw/msd/Task01_BrainTumour"


@pytest.mark.parametrize("change", ["missing", "fractions", "escape", "seed"])
def test_invalid_data_config(cfg: dict[str, Any], change: str) -> None:
    base = cfg["splits"]["out_dir"].parents[1]
    path = base / "configs/data.toml"
    text = path.read_text(encoding="utf-8")
    replacements = {
        "missing": ('xml_zip = "raw/lidc-idri/annotations/LIDC-XML-only.zip"', ""),
        "fractions": ("train = 0.70", "train = 0.80"),
        "escape": ('out_dir = "derived/metadata"', 'out_dir = "../outside"'),
        "seed": ("seed = 20261122", "seed = -1"),
    }
    path.write_text(text.replace(*replacements[change]), encoding="utf-8")
    with pytest.raises(ConfigError):
        data_config(base)


def test_series_gap_projection_hash_and_no_mutation(cfg: dict[str, Any]) -> None:
    folder = write_series(cfg)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    index = cfg["lidc"]["hash_index"]
    index.mkdir(parents=True)
    (index / "1.2.3.4.json").write_text(
        json.dumps(
            {
                "kind": "DicomSeries",
                "series_uid": "1.2.3.4",
                "series_structure_sha256": "a" * 64,
            }
        ),
        encoding="utf-8",
    )
    row = series_table(cfg, workers=2).iloc[0]
    assert row.n_slices == 4 and row.rows == row.cols == 8
    assert (row.z_spacing_min_mm, row.z_spacing_median_mm, row.z_spacing_max_mm) == (1, 1, 3)
    assert row.z_extent_mm == 5 and row.has_gaps
    assert row.pixel_spacing_row_mm == 2 and row.pixel_spacing_col_mm == 0.5
    assert row.series_structure_sha256 == "a" * 64
    assert row.rel_dir == "raw/lidc-idri/dicom/patient/1.2.3/1.2.3.4"
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


def test_series_marker_and_missing_hash(cfg: dict[str, Any]) -> None:
    folder = write_series(cfg, marked=False)
    assert series_table(cfg, 1).empty
    (folder / ".complete").write_text("{}", encoding="utf-8")
    assert pd.isna(series_table(cfg, 1).iloc[0].series_structure_sha256)


def test_xml_and_annotation_table(cfg: dict[str, Any]) -> None:
    raw = xml_fixture()
    annotations = parse_lidc_xml(raw, "fixture.xml")
    assert annotations is not None and len(annotations) == 2
    large, small = annotations
    assert large.has_characteristics and large.characteristics == {"malignancy": 4, "texture": 5}
    assert large.reader_index == 0 and len(large.rois) == 3 and not large.rois[-1].inclusion
    assert not small.has_characteristics and small.rois[0].points == [(1, 2)]
    assert non_nodule_count(raw) == 1
    assert parse_lidc_xml(b"<IdriReadMessage/>", "xray") is None
    write_xml(cfg)
    frame = annotation_table(cfg)
    row = frame.iloc[0]
    assert row.patient_id == "patient" and row.size_class == "ge3mm"
    assert (row.centroid_x_px, row.centroid_y_px, row.centroid_z_mm) == (2, 2, 2)
    assert (row.z_min_mm, row.z_max_mm) == (1, 3)
    assert row.n_rois == 3 and json.loads(row.rois_json)[-1]["points"] == [[99, 99]]
    assert pd.isna(frame.iloc[1].malignancy)
    assert frame.attrs == {"non_nodule_count": 1, "radiograph_count": 1}


@pytest.mark.parametrize(
    "distance,readers,expected", [(2, [0, 1], 1), (20, [0, 1], 2), (2, [0, 0], 1)]
)
def test_nodule_clustering(
    cfg: dict[str, Any], distance: int, readers: list[int], expected: int
) -> None:
    write_xml(cfg)
    frame = annotation_table(cfg).iloc[[0]].copy()
    second = frame.copy()
    second["centroid_x_px"] += distance / 0.5
    second["bbox_x0"] += int(distance / 0.5)
    second["bbox_x1"] += int(distance / 0.5)
    second["nodule_id"] = "other"
    frame = pd.concat([frame, second], ignore_index=True)
    frame["reader_index"] = readers
    series = pd.DataFrame(
        [
            {
                "series_uid": "1.2.3.4",
                "patient_id": "patient",
                "pixel_spacing_row_mm": 2,
                "pixel_spacing_col_mm": 0.5,
            }
        ]
    )
    result = nodule_table(frame, series, cfg)
    assert len(result) == expected
    assert result.iloc[0].n_readers == (len(set(readers)) if expected == 1 else 1)
    assert result.iloc[0].diameter_mm_est == 8
    pd.testing.assert_frame_equal(result, nodule_table(frame.iloc[::-1], series, cfg))


def test_missing_geometry_and_empty_nodules(cfg: dict[str, Any]) -> None:
    empty = nodule_table(
        pd.DataFrame(columns=ANNOTATION_COLUMNS), pd.DataFrame(columns=["series_uid"]), cfg
    )
    assert list(empty.columns) == NODULE_COLUMNS
    write_xml(cfg)
    with pytest.raises(ValueError, match="No series geometry"):
        nodule_table(annotation_table(cfg), pd.DataFrame(columns=["series_uid"]), cfg)


def test_msd_case_metadata_and_duplicates(cfg: dict[str, Any]) -> None:
    write_msd(cfg)
    cases = case_table(cfg, workers=2)
    row = cases.iloc[0]
    assert json.loads(row["shape"]) == [4, 4, 4, 4]
    assert json.loads(row.spacing) == [2, 3, 4, 1]
    assert (row.voxels_label_1, row.voxels_label_2, row.voxels_label_3) == (6, 1, 1)
    assert row.whole_tumour_voxels == 8
    assert json.loads(row.tumour_bbox) == [2, 0, 1, 4, 2, 3]
    assert cases.iloc[2].tumour_bbox == ""
    fingerprint = np.array(row.flair_fingerprint)
    assert len(fingerprint) == 24 * 24 * 16
    assert abs(fingerprint.mean()) < 1e-7 and fingerprint.std() == pytest.approx(1)
    duplicates = near_duplicates(cases, 0.995)
    assert duplicates[["case_a", "case_b"]].values.tolist() == [["BRATS_000", "BRATS_001"]]
    assert duplicates.iloc[0].r == pytest.approx(1)
    assert len(near_duplicates(cases, 1)) == 1


def test_patient_links_reasons(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)

    def pair(r: float) -> tuple[np.ndarray, np.ndarray]:
        u, w = rng.standard_normal((2, 2000))
        u -= u.mean()
        w -= w.mean()
        w -= (w @ u) / (u @ u) * u
        u /= np.linalg.norm(u)
        w /= np.linalg.norm(w)
        return u, r * u + np.sqrt(1 - r * r) * w

    blob = np.zeros((4, 4, 4), dtype=np.uint8)
    blob[:2] = 1
    other = np.zeros_like(blob)
    other[2:] = 1
    spec = [  # (a, b, r, mask_a, mask_b)
        ("BRATS_001", "BRATS_402", 0.999, blob, other),  # near-duplicate needs no corroboration
        ("BRATS_010", "BRATS_013", 0.985, blob, other),  # close case numbers corroborate
        ("BRATS_020", "BRATS_250", 0.985, blob, blob),  # tumour overlap corroborates
        ("BRATS_030", "BRATS_300", 0.985, blob, other),  # uncorroborated: not linked
        ("BRATS_040", "BRATS_041", 0.97, blob, blob),  # below the longitudinal threshold
    ]
    rows = []
    for a, b, r, ma, mb in spec:
        fa, fb = pair(r)
        for case, fingerprint, mask in ((a, fa, ma), (b, fb, mb)):
            nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / f"{case}.nii.gz")
            rows.append(
                {"case_id": case, "label_rel": f"{case}.nii.gz", "flair_fingerprint": fingerprint}
            )
    cfg = {
        "data_root": tmp_path,
        "splits": {
            "msd_near_duplicate_r": 0.995,
            "msd_longitudinal_r": 0.98,
            "msd_longitudinal_max_gap": 10,
            "msd_longitudinal_min_dice": 0.3,
        },
    }
    links = patient_links(pd.DataFrame(rows), cfg).set_index(["case_a", "case_b"])
    assert links.reason.to_dict() == {
        ("BRATS_001", "BRATS_402"): "near_duplicate",
        ("BRATS_010", "BRATS_013"): "longitudinal",
        ("BRATS_020", "BRATS_250"): "longitudinal",
    }
    assert links.loc[("BRATS_010", "BRATS_013"), "case_gap"] == 3
    assert links.loc[("BRATS_020", "BRATS_250"), "dice"] == pytest.approx(1)
    assert links.loc[("BRATS_010", "BRATS_013"), "dice"] == 0
    bad = {**cfg, "splits": {**cfg["splits"], "msd_longitudinal_r": 0.999}}
    with pytest.raises(ValueError, match="longitudinal <= near"):
        patient_links(pd.DataFrame(rows), bad)


def test_pooling_constant_and_invalid_fingerprints() -> None:
    values = np.arange(48 * 48 * 32, dtype=float).reshape(48, 48, 32)
    pooled = values.reshape(24, 2, 24, 2, 16, 2).mean(axis=(1, 3, 5)).ravel()
    expected = (pooled - pooled.mean()) / pooled.std()
    np.testing.assert_allclose(_fingerprint(values), expected, atol=1e-7)
    assert not any(_fingerprint(np.ones((2, 2, 2))))
    cases = pd.DataFrame({"case_id": ["a", "b"], "flair_fingerprint": [[0, 0], [0, 0]]})
    assert near_duplicates(cases, -1).empty
    with pytest.raises(ValueError, match="r_threshold"):
        near_duplicates(cases, 2)


def load_script(name: str) -> ModuleType:
    """Import a command module without executing its main entry point."""
    spec = importlib.util.spec_from_file_location(
        name, repo_root() / "python/scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_synthetic_pipeline_and_manifests(cfg: dict[str, Any]) -> None:
    write_series(cfg)
    write_xml(cfg)
    write_msd(cfg)
    build = load_script("build_metadata")
    summary = build.build(cfg, "all", 1)
    assert summary["row_counts"] == {
        "lidc_series": 1,
        "lidc_annotations": 2,
        "lidc_nodules": 1,
        "msd_cases": 3,
        "msd_near_duplicates": 1,
    }
    schema = pq.read_schema(cfg["metadata"]["out_dir"] / "msd_cases_v1.parquet")
    assert schema.field("flair_fingerprint").type.value_type == pa.float32()
    make = load_script("make_splits")
    counts = make.make(cfg)
    assert counts["count"].sum() == 4
    for dataset in ("lidc", "msd"):
        path = cfg["splits"]["out_dir"] / f"{dataset}_{cfg['splits']['version']}.csv"
        manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert manifest["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest["seed"] == cfg["splits"]["seed"]
    old_counts = copy.deepcopy(summary["row_counts"])
    assert build.build(cfg, "msd", 1)["row_counts"] == old_counts


def test_command_failures_are_nonzero(
    cfg: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Both entry points log tracebacks and fail before any real input can be read."""
    import sys

    for name, message in (
        ("build_metadata", "Metadata build failed"),
        ("make_splits", "Split generation failed"),
    ):
        module = load_script(name)
        monkeypatch.setattr(module, "data_config", lambda: cfg)
        monkeypatch.setattr(sys, "argv", [name])
        assert module.main() == 1
        assert message in caplog.text


def test_single_linkage_chain_and_distinct_reader_count(cfg: dict[str, Any]) -> None:
    write_xml(cfg)
    base = annotation_table(cfg).iloc[[0]].copy()
    rows = []
    for index, x in enumerate((0, 8, 16)):
        row = base.copy()
        row["centroid_x_px"] = x
        row["reader_index"] = index % 2
        row["nodule_id"] = str(index)
        rows.append(row)
    frame = pd.concat(rows, ignore_index=True)
    series = pd.DataFrame(
        [
            {
                "series_uid": "1.2.3.4",
                "patient_id": "patient",
                "pixel_spacing_row_mm": 2,
                "pixel_spacing_col_mm": 0.5,
            }
        ]
    )
    result = nodule_table(frame, series, cfg)
    # Adjacent distances are 4 mm, while the endpoints are 8 mm apart.
    assert len(result) == 1 and result.iloc[0].n_readers == 2
    assert len(result.iloc[0].annotation_ids) == 3


def test_unmatched_patient_stays_null(cfg: dict[str, Any]) -> None:
    write_xml(cfg)
    listing = Path(str(cfg["lidc"]["tcia_listing_glob"]).replace("*", "fixture"))
    listing.unlink()
    assert annotation_table(cfg).patient_id.isna().all()
