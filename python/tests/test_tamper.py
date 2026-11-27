"""Synthetic-only checks for exact I/O, masks, recipes, cohorts and replay."""

import copy
import gzip
import json
import re
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
    generate_uid,
)
from scipy import ndimage as ndi
from skimage.draw import polygon

from medtamper.config import ConfigError, repo_root, tamper_config
from medtamper.tamper import families
from medtamper.tamper.cohort import check_pilot, select_pilot, write_pilot
from medtamper.tamper.families import REGISTRY, box_corners, changed_mask
from medtamper.tamper.io import encode_region, read_ct, read_mri, write_volume
from medtamper.tamper.pipeline import generate_cohort, verify_cohort
from medtamper.tamper.recipes import (
    digest,
    file_hashes,
    generate_sample,
    regenerate,
    resample_matches,
    sample_seed,
    verify_sample,
)
from medtamper.tamper.regions import anatomy
from medtamper.tamper.types import Skip, TamperError, Volume


@pytest.fixture
def cfg() -> dict[str, Any]:
    result = tamper_config()
    for family in ("noise", "intensity", "inpaint", "lesion_insertion"):
        table = result[family]
        for key in ("radius_mm", "ct_radius_mm", "mri_radius_mm"):
            if key in table:
                table[key] = [1.5, 2.0]
        if "depth_slices" in table:
            table["depth_slices"] = [1, 2]
        table["feather_vox_choices"] = [0, 2]
    result["copy_move"].update(side_mm=[2, 4], depth_slices=[1, 2])
    result["lesion_insertion"].update(min_lung_voxels=10, min_dist_from_nodule_mm=2)
    result["pilot"]["counts"] = dict(train=2, val=1, test=1)
    return result


def make_ct(
    path: Path,
    syntax: str = ImplicitVRLittleEndian,
    signed: bool = True,
    bits: int = 16,
    oblique: bool = False,
) -> Volume:
    path.mkdir(parents=True)
    x, y, z = np.indices((32, 32, 16))
    hu = np.full((32, 32, 16), -1024, dtype=np.int16)
    if signed:
        hu[0, 0, :] = -1100
    hu[1:31, 1:31, :] = (x + 2 * y + z)[1:31, 1:31, :]
    hu[7:25, 7:25, 3:13] = (-800 + x + y + z)[7:25, 7:25, 3:13]
    stored = (hu + 1024).astype(np.int16 if signed else np.uint16)
    study = generate_uid(entropy_srcs=["synthetic-study"])
    series = generate_uid(entropy_srcs=["synthetic-series"])
    for i in range(16):
        uid = generate_uid(entropy_srcs=["synthetic-slice", str(i)])
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = syntax
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = uid
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, uid
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
        ds.PatientID = "SYNTHETIC"
        ds.Modality = "CT"
        ds.InstanceNumber = 100 - i
        ds.ImageOrientationPatient = [0, 1, 0, 0, 0, 1] if oblique else [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [i * 1.5, 0, 0] if oblique else [0, 0, i * 1.5]
        ds.SliceLocation = i * 1.5
        ds.PixelSpacing = [1, 1]
        ds.SliceThickness = 1.5
        ds.Rows = ds.Columns = 32
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, bits, bits - 1
        ds.PixelRepresentation = int(signed)
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.add_new((0x0011, 0x0010), "LO", "SYNTHETIC PRIVATE")
        ds.PixelData = stored[:, :, i].T.tobytes()
        ds.save_as(path / f"{15 - i:04d}.dcm", enforce_file_format=True)
    return read_ct(path)


def make_mri(path: Path) -> tuple[Volume, np.ndarray]:
    x, y, z = np.indices((32, 32, 16))
    base = (x + 2 * y + 3 * z + 10).astype(np.float32)
    base[(x < 1) | (x > 30) | (y < 1) | (y > 30) | (z < 1) | (z > 14)] = 0
    data = np.stack([base * c for c in (1, 2, 3, 4)], axis=3).astype(np.float32)
    affine = np.diag([1.0, 1.0, 1.5, 1.0])
    affine[:3, 3] = [3, -2, 7]
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, 1)
    img.set_sform(affine, 1)
    nib.save(img, path)
    label = np.zeros(base.shape, dtype=np.uint8)
    label[10:13, 10:13, 6:9] = 1
    nib.save(nib.Nifti1Image(label, affine), path.with_name("label.nii.gz"))
    return read_mri(path), label


@pytest.fixture(params=["lidc", "msd"])
def source(
    request: pytest.FixtureRequest, tmp_path: Path
) -> tuple[Volume, dict[str, Any], dict[str, Any]]:
    if request.param == "lidc":
        vol = make_ct(tmp_path / "ct")
        annotation = dict(
            source_name="reader.xml",
            reader_index=0,
            nodule_id="n1",
            rois_json=json.dumps(
                [
                    dict(
                        z_mm=10.5,
                        sop_uid=str(vol.datasets[7].SOPInstanceUID),
                        inclusion=True,
                        points=[[10, 10], [12, 10], [12, 12], [10, 12]],
                    )
                ]
            ),
        )
        nodule = dict(
            n_readers=3,
            diameter_mm_est=6,
            nodule_index=1,
            annotation_ids=[json.dumps(["reader.xml", 0, "n1"])],
            centroid_x_px=11,
            centroid_y_px=11,
            centroid_z_mm=10.5,
        )
        return (
            vol,
            dict(nodules=[nodule], annotations=[annotation]),
            dict(
                dataset="lidc",
                subject_id="ct1",
                source_id=str(vol.datasets[0].SeriesInstanceUID),
                source_rel="ct",
                split="test",
            ),
        )
    vol, label = make_mri(tmp_path / "mri.nii.gz")
    return (
        vol,
        dict(label=label),
        dict(
            dataset="msd",
            subject_id="mri1",
            source_id="mri1",
            source_rel="mri.nii.gz",
            label_rel="label.nii.gz",
            split="test",
        ),
    )


@pytest.mark.parametrize("syntax", [ImplicitVRLittleEndian, ExplicitVRLittleEndian])
@pytest.mark.parametrize(("signed", "bits"), [(True, 16), (True, 12), (False, 12)])
def test_ct_clean_roundtrip(tmp_path: Path, syntax: str, signed: bool, bits: int) -> None:
    vol = make_ct(tmp_path / "input", syntax, signed, bits, oblique=True)
    assert [float(d.ImagePositionPatient[0]) for d in vol.datasets] == [i * 1.5 for i in range(16)]
    np.testing.assert_equal(vol.stored[3], vol.data[:, :, 3].T)
    write_volume(vol, tmp_path / "out", 6)
    out = read_ct(tmp_path / "out/image")
    np.testing.assert_array_equal(vol.stored, out.stored)
    for a, b in zip(vol.datasets, out.datasets, strict=True):
        assert a.PixelData == b.PixelData
        for elem in a:
            assert elem == b[elem.tag]
        for elem in a.file_meta:
            assert elem == b.file_meta[elem.tag]
    np.testing.assert_equal(out.affine[:3, 0], [0, 1, 0])
    np.testing.assert_equal(out.affine[:3, 2], [1.5, 0, 0])


def test_ct_refuses_bad_sources(tmp_path: Path) -> None:
    make_ct(tmp_path / "ct", signed=False, bits=12)
    path = tmp_path / "ct/0000.dcm"
    ds = pydicom.dcmread(path)
    data = np.frombuffer(ds.PixelData, dtype=np.uint16).copy()
    data[0] |= 0x8000
    ds.PixelData = data.tobytes()
    ds.save_as(path, enforce_file_format=True)
    with pytest.raises(TamperError, match="round-trip"):
        read_ct(tmp_path / "ct")
    ds.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
    from pydicom.encaps import encapsulate

    ds.PixelData = encapsulate([b"synthetic"])
    ds.save_as(path, enforce_file_format=True)
    with pytest.raises(TamperError, match="uncompressed"):
        read_ct(tmp_path / "ct")


def test_mri_roundtrip(tmp_path: Path) -> None:
    vol, _ = make_mri(tmp_path / "source.nii.gz")
    write_volume(vol, tmp_path / "a", 6)
    write_volume(vol, tmp_path / "b", 6)
    raw = (tmp_path / "a/image.nii.gz").read_bytes()
    assert raw == (tmp_path / "b/image.nii.gz").read_bytes()
    assert raw[4:8] == b"\0" * 4
    assert gzip.decompress(raw)
    out = read_mri(tmp_path / "a/image.nii.gz")
    assert out.data.tobytes() == vol.data.tobytes()
    fields = (  # noqa: SIM905
        "dim datatype bitpix pixdim qform_code sform_code quatern_b quatern_c quatern_d "
        "qoffset_x qoffset_y qoffset_z srow_x srow_y srow_z"
    ).split()
    for key in fields:
        np.testing.assert_array_equal(out.image.header[key], vol.image.header[key])
    scaled = nib.Nifti1Image(vol.data, vol.affine)
    scaled.header.set_slope_inter(2, 1)
    nib.save(scaled, tmp_path / "scaled.nii.gz")
    with pytest.raises(TamperError, match="unscaled"):
        read_mri(tmp_path / "scaled.nii.gz")
    nib.save(nib.Nifti1Image(vol.data.astype(np.float64), vol.affine), tmp_path / "double.nii.gz")
    with pytest.raises(TamperError, match="float32"):
        read_mri(tmp_path / "double.nii.gz")


@pytest.mark.parametrize("signed", [False, True])
def test_encode_region(signed: bool) -> None:
    src = np.arange(12, dtype=np.int16 if signed else np.uint16).reshape(3, 4)
    weight = np.zeros(src.shape)
    weight[1] = 1
    hu = np.full(src.shape, 1e9)
    hu[1, 0] = -1e9
    out, count = encode_region(src, hu, weight, 1, -1024, 12, int(signed))
    assert count == 4
    assert out[weight == 0].tobytes() == src[weight == 0].tobytes()
    assert out.min() >= (-2048 if signed else 0)
    assert out.max() == (2047 if signed else 4095)


@pytest.mark.parametrize("family", list(REGISTRY))
def test_family_and_recipe(source: tuple, cfg: dict[str, Any], tmp_path: Path, family: str) -> None:
    vol, ctx, subject = source
    ctx["sample_id"] = f"{subject['dataset']}/{subject['subject_id']}/{family}"
    seed = sample_seed(cfg["seed"], subject["dataset"], subject["subject_id"], family)
    sampler, apply = REGISTRY[family]
    params = sampler(np.random.default_rng(seed), vol, ctx, cfg[family])
    assert not isinstance(params, Skip), params
    assert json.loads(json.dumps(params)) == params
    before = vol.data.tobytes()
    result = apply(vol, params, ctx)
    assert before == vol.data.tobytes()
    assert result.mask_changed.shape == result.mask_region.shape == result.volume.data.shape[:3]
    assert result.mask_changed.dtype == result.mask_region.dtype == np.uint8
    assert not np.any(result.mask_changed & ~result.mask_region)
    if family == "slice_delete":
        positions = params["positions"]
        assert result.volume.data.shape[2] == vol.data.shape[2] - len(positions)
        assert not result.mask_region.any()
        assert result.slice_ops == [
            dict(
                op="delete", source_positions=positions, gap_after_output_position=positions[0] - 1
            )
        ]
        if vol.ct:
            keep = [i for i in range(len(vol.datasets)) if i not in positions]
            for j, i in enumerate(keep):
                assert result.volume.datasets[j] == vol.datasets[i]
        assert not result.mask_changed.any()
    elif family == "slice_duplicate":
        i = params["i"]
        assert result.volume.data.shape[2] == vol.data.shape[2] + 1
        assert result.mask_region[:, :, i + 1].all()
        np.testing.assert_equal(result.volume.data[:, :, i + 1], vol.data[:, :, i])
        assert result.slice_ops[0]["output_position"] == i + 1
        if vol.ct:
            a, b = result.volume.datasets[i : i + 2]
            assert a.ImagePositionPatient == b.ImagePositionPatient
            assert a.SOPInstanceUID != b.SOPInstanceUID == b.file_meta.MediaStorageSOPInstanceUID
    else:
        np.testing.assert_equal(result.mask_changed, changed_mask(result.volume.data, vol.data))
        outside = ~result.mask_region.astype(bool)
        assert result.volume.data[outside].tobytes() == vol.data[outside].tobytes()
    if family == "metadata":
        assert (
            result.meta_changes and not result.mask_changed.any() and not result.mask_region.any()
        )
    row = generate_sample(vol, subject, family, cfg, ctx, tmp_path / "sample")
    assert row["status"] == "written"
    recipe = json.loads((tmp_path / "sample/recipe.json").read_text())
    assert recipe["effects"]["n_changed_voxels"] == int(result.mask_changed.sum())
    replay = regenerate(recipe, vol)
    assert replay.volume.data.tobytes() == result.volume.data.tobytes()
    np.testing.assert_array_equal(replay.mask_region, result.mask_region)
    np.testing.assert_array_equal(replay.mask_changed, result.mask_changed)
    assert verify_sample(recipe, vol, tmp_path / "cache", 6) == []
    assert not list((tmp_path / "cache").iterdir())
    written_mask = nib.load(tmp_path / "sample/mask_region.nii.gz")
    np.testing.assert_array_equal(np.asanyarray(written_mask.dataobj), result.mask_region)


def test_insertion_placement(source: tuple, cfg: dict[str, Any]) -> None:
    vol, ctx, _subject = source
    family = "lesion_insertion"
    params = REGISTRY[family][0](np.random.default_rng(cfg["seed"]), vol, ctx, cfg[family])
    assert not isinstance(params, Skip), params
    result = REGISTRY[family][1](vol, params, {"sample_id": "placement"})
    mask = result.mask_region.astype(bool)
    if vol.ct:
        assert anatomy(vol, lung=True, minimum=10)[mask].all()
        center = np.asarray(params["center"])
        for n in ctx["nodules"]:
            p = np.array(
                [n["centroid_x_px"], n["centroid_y_px"], n["centroid_z_mm"] / vol.spacing[2]]
            )
            assert (
                np.linalg.norm((center - p) * vol.spacing) >= cfg[family]["min_dist_from_nodule_mm"]
            )
    else:
        assert anatomy(vol)[mask].all()
        distance = ndi.distance_transform_edt(~ndi.binary_dilation(ctx["label"] > 0))
        assert np.all(distance[mask] >= cfg[family]["min_tumour_distance_vox"])
    bad = copy.deepcopy(cfg[family])
    bad["ct_radius_mm"] = bad["mri_radius_mm"] = [100, 100]
    skipped = REGISTRY[family][0](np.random.default_rng(cfg["seed"]), vol, ctx, bad)
    assert isinstance(skipped, Skip) and skipped.reason


def test_annotation_removal_exact(tmp_path: Path, cfg: dict[str, Any]) -> None:
    vol = make_ct(tmp_path / "ct")
    sop = str(vol.datasets[7].SOPInstanceUID)
    rois = [
        dict(z_mm=10.5, sop_uid=sop, inclusion=True, points=[[7, 7], [14, 7], [14, 14], [7, 14]]),
        dict(
            z_mm=10.5, sop_uid=sop, inclusion=False, points=[[10, 10], [11, 10], [11, 11], [10, 11]]
        ),
    ]
    ctx = dict(
        nodules=[
            dict(
                n_readers=4,
                diameter_mm_est=8,
                nodule_index=0,
                annotation_ids=[json.dumps(["a", 1, "n"])],
            )
        ],
        annotations=[
            dict(source_name="a", reader_index=1, nodule_id="n", rois_json=json.dumps(rois))
        ],
        sample_id="annotation",
    )
    sampler, apply = REGISTRY["lesion_removal"]
    params = sampler(np.random.default_rng(cfg["seed"]), vol, ctx, cfg["lesion_removal"])
    assert not isinstance(params, Skip)
    result = apply(vol, params, ctx)
    expected = np.zeros(vol.data.shape, dtype=bool)
    for roi in rois:
        points = np.array(roi["points"])
        x, y = polygon(points[:, 0], points[:, 1], shape=expected.shape[:2])
        expected[x, y, 7] = roi["inclusion"]
    expected[:, :, 7] = ndi.binary_dilation(expected[:, :, 7], iterations=2)
    np.testing.assert_equal(result.mask_region, expected)
    # An unknown SOP may use the nearest z only within half the slice spacing.
    rois[0].update(sop_uid="unknown", z_mm=1000)
    ctx["annotations"][0]["rois_json"] = json.dumps(rois)
    skipped = sampler(np.random.default_rng(cfg["seed"]), vol, ctx, cfg["lesion_removal"])
    assert isinstance(skipped, Skip) and "Unmatched" in skipped.reason


def test_lung_touching_first_and_last_slice_is_kept(tmp_path: Path) -> None:
    """Chest CT lungs often reach the scan's z ends; only in-plane edges mark outside air."""
    vol = make_ct(tmp_path / "ct")
    stored = vol.data.copy()
    stored[7:25, 7:25, :] = 1024 - 800  # lung-like HU through every slice
    lungs = Volume(stored, vol.affine, vol.spacing, datasets=vol.datasets)
    mask = anatomy(lungs, lung=True, minimum=10)
    assert mask[7:25, 7:25, :].all() and mask.sum() == 18 * 18 * 16


def test_small_runner_up_air_pocket_is_not_lung(tmp_path: Path) -> None:
    """A small enclosed air pocket (e.g. patient-table gap) must not join merged lungs."""
    vol = make_ct(tmp_path / "ct")
    stored = vol.data.copy()
    stored[7:25, 7:25, :] = 1024 - 800  # merged lungs: 18*18*16 voxels
    stored[3:5, 3:5, 2:6] = 0  # enclosed -1024 HU pocket: 16 voxels (~3% of lungs)
    pocket = Volume(stored, vol.affine, vol.spacing, datasets=vol.datasets)
    mask = anatomy(pocket, lung=True, minimum=10)
    assert mask[7:25, 7:25, :].all() and not mask[3:5, 3:5, 2:6].any()


def test_slice_pairs_skip_identical_background(tmp_path: Path, cfg: dict[str, Any]) -> None:
    """Swapping identical empty slices would label an unchanged volume as tampered."""
    vol, _label = make_mri(tmp_path / "mri.nii.gz")
    data = vol.data.copy()
    data[:, :, :8] = 0  # first half of the stack is empty background
    vol = Volume(data, vol.affine, vol.spacing, image=vol.image)
    for family in ("slice_reorder", "slice_substitute"):
        for seed in range(20):
            params = REGISTRY[family][0](np.random.default_rng(seed), vol, {}, cfg[family])
            assert not isinstance(params, Skip)
            assert params["i"] >= 8 and params["j"] >= 8
            result = REGISTRY[family][1](vol, params, {"sample_id": "pair"})
            assert result.mask_changed.any()


def test_unchanged_output_is_skipped(tmp_path: Path, cfg: dict[str, Any]) -> None:
    vol, label = make_mri(tmp_path / "mri.nii.gz")
    flat = Volume(np.ones_like(vol.data), vol.affine, vol.spacing, image=vol.image)
    subject = dict(
        dataset="msd", subject_id="flat", source_id="flat", source_rel="m", split="train"
    )
    cfg["noise"]["sigma_factor"] = [0.5, 0.5]  # robust std of a constant region is 0
    row = generate_sample(flat, subject, "noise", cfg, {"label": label}, tmp_path / "noise")
    assert row["status"] == "skipped" and "changed no voxel" in row["skip_reason"]
    assert not (tmp_path / "noise").exists()


def test_tiny_roi_points_are_kept(tmp_path: Path, cfg: dict[str, Any]) -> None:
    """Readers trace small nodule sections with 1-2 points; they must not skip the sample."""
    vol = make_ct(tmp_path / "ct")
    rois = [
        dict(
            z_mm=10.5,
            sop_uid=str(vol.datasets[7].SOPInstanceUID),
            inclusion=True,
            points=[[7, 7], [14, 7], [14, 14], [7, 14]],
        ),
        dict(
            z_mm=12.0, sop_uid=str(vol.datasets[8].SOPInstanceUID), inclusion=True, points=[[9, 9]]
        ),
    ]
    ctx = dict(
        nodules=[
            dict(n_readers=2, diameter_mm_est=8, nodule_index=0, annotation_ids=['["a", 0, "n"]'])
        ],
        annotations=[
            dict(source_name="a", reader_index=0, nodule_id="n", rois_json=json.dumps(rois))
        ],
        sample_id="tiny",
    )
    params = REGISTRY["lesion_removal"][0](
        np.random.default_rng(1), vol, ctx, dict(cfg["lesion_removal"], dilate_px=0)
    )
    assert not isinstance(params, Skip)
    region = REGISTRY["lesion_removal"][1](vol, params, ctx).mask_region
    assert region[9, 9, 8] and region[:, :, 8].sum() == 1


def test_resample_matches_detects_param_drift(
    source: tuple, cfg: dict[str, Any], tmp_path: Path
) -> None:
    vol, ctx, subject = source
    row = generate_sample(vol, subject, "noise", cfg, ctx, tmp_path / "noise")
    assert row["status"] == "written"
    recipe = json.loads((tmp_path / "noise" / "recipe.json").read_text(encoding="utf-8"))
    assert resample_matches(recipe, vol, ctx, cfg)
    drifted = copy.deepcopy(recipe)
    drifted["params"]["noise_seed"] += 1
    assert not resample_matches(drifted, vol, ctx, cfg)


def test_nan_diff() -> None:
    a = np.array([[[[np.nan, 2.0]]]], dtype=np.float32)
    assert not changed_mask(a, a.copy()).any()
    b = a.copy()
    b[0, 0, 0, 0] = 1
    assert changed_mask(a, b).all()


def test_seeds(cfg: dict[str, Any]) -> None:
    values = {
        sample_seed(cfg["seed"], d, s, f)
        for d in ("lidc", "msd")
        for s in ("a", "b")
        for f in REGISTRY
    }
    assert len(values) == 4 * len(REGISTRY)


def cohort_tables() -> tuple[pd.DataFrame, ...]:
    series, nodules, lidc, cases, msd = [], [], [], [], []
    for split in ("train", "val", "test"):
        for i in range(4):
            patient = f"{split}-p{i}"
            lidc.append(dict(id=patient, group=patient, stratum="yes", split=split))
            for suffix, count in (("a", 20), ("b", 30), ("c", 30)):
                uid = f"{patient}-{suffix}"
                series.append(
                    dict(
                        patient_id=patient,
                        series_uid=uid,
                        n_slices=count,
                        has_gaps=False,
                        rel_dir=f"ct/{uid}",
                    )
                )
                nodules.append(dict(series_uid=uid, n_readers=2, diameter_mm_est=8))
            case = f"{split}-m{i}"
            cases.append(dict(case_id=case, image_rel=f"mri/{case}.nii.gz", whole_tumour_voxels=10))
            msd.append(dict(id=case, group=f"{split}-g{i // 2}", stratum="yes", split=split))
    return tuple(pd.DataFrame(rows) for rows in (series, nodules, lidc, cases, msd))


def test_cohort(cfg: dict[str, Any], tmp_path: Path) -> None:
    tables = cohort_tables()
    a = select_pilot(*tables, cfg)
    b = select_pilot(*(frame.iloc[::-1] for frame in tables), cfg)
    pd.testing.assert_frame_equal(a, b)
    assert not a[["dataset", "subject_id"]].duplicated().any()
    for dataset in ("lidc", "msd"):
        assert a[a.dataset == dataset].groupby("split").size().to_dict() == cfg["pilot"]["counts"]
    assert a[a.dataset == "lidc"].source_id.str.endswith("-b").all()
    assert a[a.dataset == "msd"].subject_id.str.endswith(("m0", "m2")).all()
    write_pilot(a, tmp_path / "pilot.csv")
    manifest = json.loads((tmp_path / "pilot.json").read_text())
    assert manifest["sha256"] == digest((tmp_path / "pilot.csv").read_bytes())
    bad = a.copy()
    bad.loc[0, "split"] = "val" if bad.loc[0, "split"] != "val" else "test"
    with pytest.raises(TamperError, match="differs"):
        check_pilot(bad, tables[2], tables[4])
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["pilot"]["counts"]["test"] = 100
    with pytest.raises(TamperError, match="eligible"):
        select_pilot(*tables, bad_cfg)


@pytest.mark.parametrize(
    "edit",
    [
        "missing",
        "reversed",
        "nan",
        "path",
        "held",
        "seed",
        "gzip",
        "counts",
        "missing_family",
        "version",
    ],
)
def test_config_errors(edit: str, tmp_path: Path) -> None:
    raw = (repo_root() / "configs/tamper.toml").read_text()
    replacements = {
        "missing": ("seed = 2026112202", ""),
        "reversed": ("side_mm = [10, 30]", "side_mm = [30, 10]"),
        "nan": ("sigma_factor = [0.3, 1.0]", "sigma_factor = [nan, 1.0]"),
        "path": ('out_dir = "derived/tampered"', 'out_dir = "../escape"'),
        "held": ('["inpaint", "lesion_removal"]', '["unknown"]'),
        "seed": ("seed = 2026112202", "seed = -1"),
        "gzip": ("gzip_level = 6", "gzip_level = 10"),
        "counts": ("train = 20", "train = -1"),
        "missing_family": ("[clean]", "[other]"),
        "version": (re.search(r'^version = "[^"]*"$', raw, re.M).group(0), 'version = ".."'),
    }
    a, b = replacements[edit]
    assert raw.count(a) == 1, f"Edit target not found once in tamper.toml: {a!r}"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/tamper.toml").write_text(raw.replace(a, b))
    with pytest.raises(ConfigError):
        tamper_config(tmp_path)


def test_parallel_determinism_and_verification(tmp_path: Path, cfg: dict[str, Any]) -> None:
    cfg["lesion_insertion"]["min_lung_voxels"] = 1000000
    make_ct(tmp_path / "ct")
    make_mri(tmp_path / "mri.nii.gz")
    subjects = [
        dict(dataset="lidc", subject_id="ct", split="train", source_id="ct", source_rel="ct"),
        dict(
            dataset="msd",
            subject_id="mri",
            split="test",
            source_id="mri",
            source_rel="mri.nii.gz",
            label_rel="label.nii.gz",
        ),
    ]
    first = tmp_path / "run1/v1/pilot"
    second = tmp_path / "run2/v1/pilot"
    a = generate_cohort(subjects, cfg, tmp_path, first, workers=1)
    b = generate_cohort(subjects[::-1], cfg, tmp_path, second, workers=2)
    pd.testing.assert_frame_equal(a, b)
    hashes_a, hashes_b = file_hashes(first), file_hashes(second)
    hashes_a.pop("index.json")
    hashes_b.pop("index.json")
    assert hashes_a == hashes_b
    for recipe_path in first.rglob("recipe.json"):
        relative = recipe_path.relative_to(first)
        assert recipe_path.read_bytes() == (second / relative).read_bytes()
    held = a[a.held_out]
    assert set(held.family) == {"inpaint", "lesion_removal"} and set(held.split) == {"test"}
    skipped = a[a.status == "skipped"]
    assert len(skipped) and skipped.skip_reason.str.len().gt(0).all()
    assert verify_cohort(subjects, cfg, tmp_path, first, tmp_path / "cache") == []
    target = first / "lidc/ct/clean/image/0000.dcm"
    target.write_bytes(target.read_bytes() + b"altered")
    failures = verify_cohort(subjects, cfg, tmp_path, first, tmp_path / "cache")
    assert "lidc/ct/clean/image/0000.dcm" in failures
    assert not list((tmp_path / "cache").iterdir())
    with pytest.raises(TamperError, match="already exists"):
        generate_cohort(subjects, cfg, tmp_path, first, workers=1)
    generate_cohort(subjects, cfg, tmp_path, first, workers=1, overwrite=True)
    assert verify_cohort(subjects, cfg, tmp_path, first, tmp_path / "cache") == []


@pytest.mark.parametrize("sub", ["spacing", "position", "orientation", "identity"])
def test_metadata_subkinds(source: tuple, sub: str, tmp_path: Path) -> None:
    vol, _ctx, _subject = source
    if sub == "identity" and not vol.ct:
        return
    params = dict(sub_kind=sub, factor=1.2, translation=-17.5, patient_id="PSEUDO-12345678")
    result = REGISTRY["metadata"][1](vol, params, {"sample_id": "metadata/subkind"})
    assert result.meta_changes and not result.mask_region.any() and not result.mask_changed.any()
    if vol.ct:
        by_sop = {str(d.SOPInstanceUID): i for i, d in enumerate(vol.datasets)}
        for i, ds in enumerate(result.volume.datasets):
            old = vol.datasets[by_sop[str(ds.SOPInstanceUID)]]
            np.testing.assert_array_equal(
                result.volume.data[:, :, i], vol.data[:, :, by_sop[str(ds.SOPInstanceUID)]]
            )
            for tag in ("PixelSpacing", "SliceThickness", "ImagePositionPatient", "SliceLocation"):
                values = getattr(ds, tag)
                for value in (
                    values if isinstance(values, list | pydicom.multival.MultiValue) else [values]
                ):
                    assert len(str(value)) <= 16, (tag, str(value))
            if sub == "spacing":
                np.testing.assert_allclose(ds.PixelSpacing, np.array(old.PixelSpacing) * 1.2)
                assert float(ds.SliceThickness) == pytest.approx(float(old.SliceThickness) * 1.2)
            elif sub == "position":
                assert float(ds.ImagePositionPatient[2]) == pytest.approx(
                    float(old.ImagePositionPatient[2]) - 17.5
                )
                assert float(ds.SliceLocation) == pytest.approx(float(old.SliceLocation) - 17.5)
            elif sub == "orientation":
                np.testing.assert_equal(
                    ds.ImageOrientationPatient[:3], -np.array(old.ImageOrientationPatient[:3])
                )
            else:
                assert ds.PatientID == "PSEUDO-12345678"
                assert ds.StudyInstanceUID != old.StudyInstanceUID
                assert ds.SeriesInstanceUID != old.SeriesInstanceUID
        write_volume(result.volume, tmp_path / "metadata", 6)
        actual = read_ct(tmp_path / "metadata/image")
        np.testing.assert_equal(actual.data, result.volume.data)
        np.testing.assert_equal(actual.affine, result.volume.affine)
    else:
        assert result.volume.data.tobytes() == vol.data.tobytes()
        write_volume(result.volume, tmp_path / "metadata", 6)
        actual = read_mri(tmp_path / "metadata/image.nii.gz")
        for name in ("qform", "sform"):
            before = getattr(vol.image.header, f"get_{name}")()
            after = getattr(actual.image.header, f"get_{name}")()
            expected = before.copy()
            if sub == "spacing":
                expected[:3, :3] *= 1.2
            elif sub == "position":
                expected[2, 3] -= 17.5
            else:
                expected[0, :] *= -1
            np.testing.assert_allclose(after, expected, rtol=1e-6, atol=1e-6)
        if sub == "spacing":
            np.testing.assert_allclose(
                actual.image.header["pixdim"][1:4], np.array(vol.spacing) * 1.2
            )


def test_mri_removal_limit_and_exact_mask(tmp_path: Path, cfg: dict[str, Any]) -> None:
    vol, label = make_mri(tmp_path / "mri.nii.gz")
    sampler, apply = REGISTRY["lesion_removal"]
    config = cfg["lesion_removal"]
    params = sampler(np.random.default_rng(cfg["seed"]), vol, {"label": label}, config)
    assert not isinstance(params, Skip)
    result = apply(vol, params, {})
    expected = ndi.binary_dilation(label > 0, iterations=config["dilate_vox"])
    np.testing.assert_equal(result.mask_region, expected)
    limit = {**config, "max_region_voxels": 1}
    skipped = sampler(np.random.default_rng(cfg["seed"]), vol, {"label": label}, limit)
    assert isinstance(skipped, Skip) and "max_region_voxels" in skipped.reason


@pytest.mark.parametrize("sub", ["intra_slice", "cross_slice"])
def test_copy_move_stored_and_channels(source: tuple, sub: str) -> None:
    vol, _ctx, _subject = source
    params = dict(
        source=[2, 2, 2],
        target=[20, 20, 2 if sub == "intra_slice" else 10],
        size=[3, 3, 2],
        sub_kind=sub,
    )
    if vol.ct:
        # Different rescale transforms do not change stored-value copy semantics.
        for z in range(len(vol.datasets)):
            vol.datasets[z].RescaleSlope = 1 + z / 10
    result = REGISTRY["copy_move"][1](vol, params, {})
    z = params["target"][2]
    np.testing.assert_equal(result.volume.data[20:23, 20:23, z : z + 2], vol.data[2:5, 2:5, 2:4])


def test_box_corners_matches_brute_force() -> None:
    rng = np.random.default_rng(7)
    mask = rng.random((9, 8, 7)) < 0.85
    size = [2, 3, 2]
    valid = box_corners(mask, size)
    expected = np.array(
        [
            [[mask[x : x + 2, y : y + 3, z : z + 2].all() for z in range(6)] for y in range(6)]
            for x in range(8)
        ]
    )
    np.testing.assert_equal(valid, expected)


def test_copy_patches_found_in_small_anatomy(monkeypatch: pytest.MonkeyPatch) -> None:
    # Anatomy covers ~0.4% of the field of view, so uniform rejection over the whole
    # volume would almost never place both patches inside it within five attempts.
    shape = (120, 120, 40)
    mask = np.zeros(shape, dtype=bool)
    mask[50:62, 50:62, 10:24] = True
    vol = Volume(np.zeros((*shape, 1), np.float32), np.eye(4), (1.0, 1.0, 1.0))
    monkeypatch.setattr(families, "anatomy", lambda _vol: mask)
    cfg = {"side_mm": [3, 3], "depth_slices": [2, 2], "max_attempts": 5}
    seen = set()
    for seed in range(30):
        params = families._copy_params(np.random.default_rng(seed), vol, cfg)
        assert not isinstance(params, Skip)
        source, target, size = params["source"], params["target"], params["size"]
        for corner in (source, target):
            assert mask[tuple(slice(a, a + k) for a, k in zip(corner, size, strict=True))].all()
        assert any(abs(a - b) >= k for a, b, k in zip(source, target, size, strict=True))
        if params["sub_kind"] == "intra_slice":
            assert source[2] == target[2]
        else:
            assert abs(source[2] - target[2]) >= size[2]
        seen.add(params["sub_kind"])
    assert seen == {"intra_slice", "cross_slice"}


def test_slice_reorder_and_substitute_headers(source: tuple) -> None:
    vol, _ctx, _subject = source
    for family in ("slice_reorder", "slice_substitute"):
        result = REGISTRY[family][1](vol, {"i": 3, "j": 5}, {})
        np.testing.assert_equal(result.volume.data[:, :, 3], vol.data[:, :, 5])
        np.testing.assert_equal(
            result.volume.data[:, :, 5], vol.data[:, :, 3 if family == "slice_reorder" else 5]
        )
        if vol.ct:
            assert result.volume.datasets == vol.datasets
        assert result.slice_ops == [
            {"op": family.removeprefix("slice_"), "source_positions": [3, 5]}
        ]


def test_failed_sample_is_indexed(source: tuple, cfg: dict[str, Any], tmp_path: Path) -> None:
    vol, ctx, subject = source
    cfg["copy_move"]["side_mm"] = [1000, 1000]
    row = generate_sample(vol, subject, "copy_move", cfg, ctx, tmp_path / "skipped")
    assert row["status"] == "skipped" and row["skip_reason"]
    assert not (tmp_path / "skipped").exists()


def test_cli_synthetic_workflow(
    tmp_path: Path,
    cfg: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import importlib.util
    import sys

    from medtamper.config import repo_root

    def load_script(name: str) -> Any:
        spec = importlib.util.spec_from_file_location(
            name, repo_root() / "python/scripts" / f"{name}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    selector = load_script("make_pilot_cohort")
    maker = load_script("make_tampered")
    metadata = tmp_path / "metadata"
    splits = tmp_path / "splits"
    metadata.mkdir()
    splits.mkdir()
    data = dict(
        metadata=dict(out_dir=metadata, version="v1"), splits=dict(out_dir=splits, version="v1")
    )
    series, nodules, lidc, cases, msd = cohort_tables()
    for name, table in (("lidc_series", series), ("lidc_nodules", nodules), ("msd_cases", cases)):
        table.to_parquet(metadata / f"{name}_v1.parquet")
    for name, table in (("lidc", lidc), ("msd", msd)):
        table.to_csv(splits / f"{name}_v1.csv", index=False)
    monkeypatch.setattr(selector, "repo_root", lambda: tmp_path)
    selected = selector.make(data, cfg)
    assert len(selected) == 8
    pilot_csv = tmp_path / cfg["pilot"]["csv"]
    assert pilot_csv.is_file() and pilot_csv.with_suffix(".json").is_file()
    # Replace the synthetic manifest with one actual tiny synthetic image case.
    make_mri(tmp_path / "mri.nii.gz")
    pilot = pd.DataFrame(
        [
            dict(
                dataset="msd",
                subject_id="mri1",
                split="test",
                source_id="mri1",
                source_rel="mri.nii.gz",
            )
        ]
    )
    pilot.to_csv(pilot_csv, index=False)
    pd.DataFrame([dict(case_id="mri1", label_rel="label.nii.gz")]).to_parquet(
        metadata / "msd_cases_v1.parquet"
    )
    pd.DataFrame(columns=["series_uid"]).to_parquet(metadata / "lidc_annotations_v1.parquet")
    pd.DataFrame([dict(id="mri1", group="g", stratum="yes", split="test")]).to_csv(
        splits / "msd_v1.csv", index=False
    )
    monkeypatch.setattr(maker, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(maker, "data_root", lambda: tmp_path)
    monkeypatch.setattr(maker, "data_dir", lambda kind: tmp_path / kind)
    monkeypatch.setattr(maker, "data_config", lambda: data)
    monkeypatch.setattr(maker, "tamper_config", lambda: cfg)
    monkeypatch.setattr(
        sys, "argv", ["make_tampered", "--cohort", "pilot", "--workers", "1", "--subject", "mri1"]
    )
    assert maker.main() == 0
    monkeypatch.setattr(sys, "argv", ["make_tampered", "--cohort", "pilot", "--verify"])
    assert maker.main() == 0
    output = tmp_path / cfg["out_dir"] / cfg["version"] / "pilot/msd/mri1"
    (output / "clean/mask_changed.nii.gz").unlink()
    (output / "noise/recipe.json").unlink()
    assert maker.main() == 1
    assert "clean/mask_changed.nii.gz" in caplog.text
    assert "noise/verification" in caplog.text


def test_annotation_union_choice_and_fallback(tmp_path: Path, cfg: dict[str, Any]) -> None:
    vol = make_ct(tmp_path / "ct")
    annotations = []
    ids = []
    expected = np.zeros(vol.data.shape, dtype=bool)
    for reader, (z, offset) in enumerate(((5, 0), (8, 5))):
        points = [[4 + offset, 6], [7 + offset, 6], [7 + offset, 9], [4 + offset, 9]]
        roi = dict(
            z_mm=float(vol.datasets[z].ImagePositionPatient[2]),
            sop_uid="unknown",
            inclusion=True,
            points=points,
        )
        annotations.append(
            dict(
                source_name="readers.xml",
                reader_index=reader,
                nodule_id=str(reader),
                rois_json=json.dumps([roi]),
            )
        )
        ids.append(json.dumps(["readers.xml", reader, str(reader)]))
        x, y = polygon(np.array(points)[:, 0], np.array(points)[:, 1], shape=expected.shape[:2])
        expected[x, y, z] = True
        expected[:, :, z] = ndi.binary_dilation(expected[:, :, z], iterations=2)
    preferred = dict(n_readers=4, diameter_mm_est=8, nodule_index=2, annotation_ids=ids)
    competitors = [
        dict(n_readers=3, diameter_mm_est=20, nodule_index=0, annotation_ids=[]),
        dict(n_readers=4, diameter_mm_est=6, nodule_index=0, annotation_ids=[]),
        dict(n_readers=4, diameter_mm_est=8, nodule_index=3, annotation_ids=[]),
    ]
    ctx = dict(nodules=[*competitors, preferred], annotations=annotations)
    params = REGISTRY["lesion_removal"][0](
        np.random.default_rng(cfg["seed"]), vol, ctx, cfg["lesion_removal"]
    )
    assert not isinstance(params, Skip)
    result = REGISTRY["lesion_removal"][1](vol, params, {})
    np.testing.assert_equal(result.mask_region, expected)


def test_replay_rejects_changed_source(source: tuple, cfg: dict[str, Any], tmp_path: Path) -> None:
    vol, ctx, subject = source
    generate_sample(vol, subject, "clean", cfg, ctx, tmp_path / "sample")
    recipe = json.loads((tmp_path / "sample/recipe.json").read_text())
    vol.data.flat[0] += 1
    with pytest.raises(TamperError, match="Source voxel hash"):
        regenerate(recipe, vol)


def test_mri_unsupported_header_and_ignored_scaling(tmp_path: Path) -> None:
    vol, _ = make_mri(tmp_path / "mri.nii.gz")
    nib.save(nib.Nifti2Image(vol.data, vol.affine), tmp_path / "v2.nii.gz")
    with pytest.raises(TamperError, match="NIfTI-1"):
        read_mri(tmp_path / "v2.nii.gz")
    image = nib.Nifti1Image(vol.data, vol.affine)
    raw = bytearray(image.to_bytes())
    import struct

    struct.pack_into("<ff", raw, 112, 0, 2)
    (tmp_path / "ignored.nii.gz").write_bytes(gzip.compress(bytes(raw), mtime=0))
    with pytest.raises(TamperError, match="unscaled"):
        read_mri(tmp_path / "ignored.nii.gz")
