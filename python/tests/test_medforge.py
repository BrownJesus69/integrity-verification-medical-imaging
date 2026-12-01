"""MedForge brain-MRI index, verified loading and naive 2D inference on synthetic files."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from medtamper.calibration import pixel
from medtamper.config import ConfigError, repo_root
from medtamper.data.cache import sha256
from medtamper.data.slabs import normalization_stats, normalize
from medtamper.external import medforge
from medtamper.models.localizer import Localizer

REVISION = "7bbf54f870584b37d6594593da76b2fc78fe4c5b"
NAIVE_2D = {"pipeline": "naive", "modality": "both", "slab": 1}


def _image(path: Path, size: tuple[int, int], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels, "RGB").save(path, format="JPEG")


def _mask(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    mask[5:15, 6:20] = 255
    Image.fromarray(mask, "L").save(path, format="PNG")


def _raw(root: Path, *, orphan: bool = False, mask_size: tuple[int, int] = (36, 40)) -> Path:
    raw = root / "raw/medforge90k"
    size = (36, 40)
    items = []
    for i, disease in enumerate(("normal", "glioma")):
        path = f"real/brain-mri/{disease}/r{i}.jpg"
        _image(raw / path, size, i)
        items.append(
            {
                "key": path,
                "image_path": path,
                "dataset": "brain-mri",
                "type": "real",
                "disease": disease,
                "model": "real",
                "explain_path": "x",
            }
        )
    for i, (operation, source) in enumerate(
        (("edit", "real/brain-mri/normal/r0.jpg"), ("remove", "real/brain-mri/glioma/r1.jpg"))
    ):
        if orphan and i == 1:
            source = "real/brain-mri/glioma/absent.jpg"
        path = f"deepfake/editor{i}/brain-mri-{operation}/f{i}.jpeg"
        mask = f"deepfake/editor{i}/gt/bbox_mask/f{i}_bbox_mask.png"
        _image(raw / path, size, 10 + i)
        _mask(raw / mask, mask_size)
        items.append(
            {
                "key": path,
                "image_path": path,
                "real_image_path": source,
                "mask_path": mask,
                "dataset": "brain-mri",
                "type": operation,
                "disease": "glioma",
                "model": f"editor{i}",
                "explain_path": "x",
            }
        )
    items.append(
        {
            "key": "real/chest-xray/x.jpg",
            "image_path": "real/chest-xray/x.jpg",
            "dataset": "chest-xray",
            "type": "real",
            "model": "real",
        }
    )
    (raw / "dataset_mapping.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    (raw / "REVISION.txt").write_text(f"medforge sha {REVISION}\n", encoding="utf-8")
    return raw


def _cfg(raw: Path) -> dict[str, Any]:
    return {
        "version": "v1",
        "raw_dir": "raw/medforge90k",
        "revision": REVISION,
        "mapping": "dataset_mapping.json",
        "mapping_sha256": sha256(raw / "dataset_mapping.json"),
        "dataset": "brain-mri",
        "out_dir": "derived/external/medforge",
        "expected_real": 2,
        "expected_fake": 2,
    }


def test_shipped_config() -> None:
    cfg = medforge.config()
    assert cfg["dataset"] == "brain-mri"
    assert (cfg["expected_real"], cfg["expected_fake"]) == (9998, 20088)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('revision = "7bbf', 'revision = "zzzz'),
        ('raw_dir = "raw/medforge90k"', 'raw_dir = "../raw"'),
        ("expected_fake = 20088", "expected_fake = 0"),
        ('dataset = "brain-mri"', 'dataset = "brain-mri"\nextra = 1'),
    ],
)
def test_invalid_config(tmp_path: Path, old: str, new: str) -> None:
    text = (repo_root() / "configs/medforge.toml").read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "medforge.toml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ConfigError):
        medforge.config(path)


def test_index_build_verify_and_refusals(tmp_path: Path) -> None:
    raw = _raw(tmp_path)
    cfg = _cfg(raw)
    manifest = medforge.build_index(tmp_path, cfg)
    assert manifest["counts"] == {"fake": 2, "real": 2}
    assert manifest["editors"] == ["editor0", "editor1"]
    loaded, index = medforge.verify_index(tmp_path, cfg)
    assert loaded == manifest
    assert list(index.columns) == list(medforge.COLUMNS)
    assert set(index.loc[index.kind == "fake", "source"]) <= set(index.sample_id)
    assert (
        index.loc[index.kind == "real", "source"] == index.loc[index.kind == "real", "sample_id"]
    ).all()
    assert (index.width == 36).all() and (index.height == 40).all()
    with pytest.raises(medforge.MedForgeError, match="already exists"):
        medforge.build_index(tmp_path, cfg)
    folder = tmp_path / "derived/external/medforge/v1"
    pd.read_parquet(folder / "index.parquet").iloc[:1].to_parquet(folder / "index.parquet")
    with pytest.raises(medforge.MedForgeError, match="index hash mismatch"):
        medforge.verify_index(tmp_path, cfg)
    with pytest.raises(medforge.MedForgeError, match="different configuration"):
        medforge.verify_index(tmp_path, {**cfg, "expected_real": 3})


@pytest.mark.parametrize("failure", ["orphan", "count", "mask_size", "revision", "mapping"])
def test_index_failures(tmp_path: Path, failure: str) -> None:
    raw = _raw(
        tmp_path,
        orphan=failure == "orphan",
        mask_size=(30, 40) if failure == "mask_size" else (36, 40),
    )
    cfg = _cfg(raw)
    message = {
        "orphan": "not indexed reals",
        "count": "Unexpected MedForge counts",
        "mask_size": "masks differ from image size",
        "revision": "pinned revision",
        "mapping": "mapping hash mismatch",
    }[failure]
    if failure == "count":
        cfg["expected_fake"] = 3
    elif failure == "revision":
        (raw / "REVISION.txt").write_text("medforge sha 0000\n", encoding="utf-8")
    elif failure == "mapping":
        cfg["mapping_sha256"] = "0" * 64
    with pytest.raises(medforge.MedForgeError, match=message):
        medforge.build_index(tmp_path, cfg)
    assert not (tmp_path / "derived/external/medforge/v1").exists()


def test_verified_loading(tmp_path: Path) -> None:
    raw = _raw(tmp_path)
    path = raw / "real/brain-mri/normal/r0.jpg"
    digest = sha256(path)
    image = medforge.load_image(path, digest)
    assert image.shape == (40, 36) and image.dtype == np.float32
    mask_path = raw / "deepfake/editor0/gt/bbox_mask/f0_bbox_mask.png"
    box = medforge.load_box(mask_path, sha256(mask_path), (40, 36))
    assert box.sum() == 10 * 14
    with pytest.raises(medforge.MedForgeError, match="differs from image"):
        medforge.load_box(mask_path, sha256(mask_path), (36, 40))
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(medforge.MedForgeError, match="changed since indexing"):
        medforge.load_image(path, digest)


def _model() -> Localizer:
    torch.manual_seed(0)
    return Localizer(1, features=[2, 2, 2, 2, 2], norm="group").eval()


def test_predict_image_pads_and_crops() -> None:
    rng = np.random.default_rng(3)
    image = rng.uniform(0, 255, size=(40, 36)).astype(np.float32)
    model = _model()
    logit, probability = medforge.predict_image(model, image, NAIVE_2D)
    assert probability.shape == (40, 36) and np.isfinite(logit)
    stats = normalization_stats(image[None, None], "mri", "naive")
    padded = np.pad(image, ((0, 8), (0, 12)), mode="edge")[None, None]
    data = torch.from_numpy(normalize(padded, "mri", "naive", stats).astype(np.float32))
    with torch.inference_mode():
        pixel, score = model(data)
    np.testing.assert_array_equal(probability, pixel.sigmoid().numpy()[0, 0, :40, :36])
    assert logit == float(score.item())
    for run in ({**NAIVE_2D, "slab": 5}, {"pipeline": "branch", "modality": "mri", "slab": 1}):
        with pytest.raises(medforge.MedForgeError, match="naive 2D"):
            medforge.predict_image(model, image, run)


def test_image_metrics() -> None:
    probability = np.zeros((4, 4), dtype=np.float32)
    probability[0, 0:2] = 0.9
    probability[3, 3] = 0.95
    box = np.zeros((4, 4), dtype=bool)
    box[0, 0:3] = True
    result = medforge.image_metrics(probability, box, 0.5)
    assert result["predicted_pixels"] == 3
    assert result["intersection"] == 2 and result["box_pixels"] == 3
    assert result["box_iou"] == 2 / 4
    assert result["peak_in_box"] is False
    real = medforge.image_metrics(probability, None, 0.5)
    assert real["box_iou"] is None and real["peak_in_box"] is None


@pytest.fixture
def driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "predict_external", repo_root() / "python/scripts/predict_external.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_predict_medforge_end_to_end(
    tmp_path: Path, driver: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _raw(tmp_path)
    cfg = _cfg(raw)
    medforge.build_index(tmp_path, cfg)
    resolved = {
        "run_name": "naive_2d",
        "runs": {"naive_2d": NAIVE_2D},
        "checkpoints_dir": "checkpoints",
    }
    identity = {"run_id": "run-a", "run_config_sha256": "c", "checkpoint_sha256": "k"}
    model = _model()
    monkeypatch.setattr(driver, "load_run", lambda *args, **kwargs: (model, resolved, identity))
    predict = {
        "output_dir": "experiments/predictions",
        "version": "v1",
        "pixel_threshold": 0.5,
        "pixel_threshold_grid": [0.3, 0.5],
    }
    with pytest.raises(driver.PredictionError, match="Missing calibration"):
        driver.predict_medforge(tmp_path, "run-a", predict, cfg)
    version = driver.calibration_config()["version"]
    calibration = tmp_path / f"experiments/calibration/{version}/run-a/calibration.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text("{}", encoding="utf-8")
    with pytest.raises(driver.PredictionError, match="Missing frozen pixel threshold"):
        driver.predict_medforge(tmp_path, "run-a", predict, cfg)
    artifact = pixel.artifact_path(tmp_path, "run-a", predict, "experiments")
    artifact.parent.mkdir(parents=True)
    artifact.write_text(
        json.dumps(
            {
                "schema": pixel.SCHEMA,
                "run_id": "run-a",
                "version": "v1",
                "predict_config_sha256": pixel.config_digest(predict),
                "checkpoint_sha256": "k",
                "run_config_sha256": "c",
                "threshold": 0.3,
            }
        ),
        encoding="utf-8",
    )
    result = driver.predict_medforge(tmp_path, "run-a", predict, cfg)
    assert result["pixel_threshold"] == 0.3
    assert result["counts"] == {"images": 4}
    output = tmp_path / "experiments/predictions/v1/external_medforge/run-a"
    table = pd.read_parquet(output / "images.parquet")
    assert sha256(output / "images.parquet") == result["table_sha256"]["images"]
    assert table.label.tolist() == [1, 1, 0, 0]
    assert table.loc[table.kind == "fake", "box_iou"].notna().all()
    assert table.loc[table.kind == "real", "box_iou"].isna().all()
    with pytest.raises(driver.PredictionError, match="cannot be rerun"):
        driver.predict_medforge(tmp_path, "run-a", predict, cfg)
    access = (tmp_path / "experiments/predictions/v1/external_access.jsonl").read_text()
    assert json.loads(access.splitlines()[-1])["dataset"] == "medforge"
    branch = {**resolved, "runs": {"naive_2d": {**NAIVE_2D, "slab": 5}}}
    monkeypatch.setattr(driver, "load_run", lambda *args, **kwargs: (model, branch, identity))
    with pytest.raises(driver.PredictionError, match="naive 2D"):
        driver.predict_medforge(tmp_path, "run-b", predict, cfg)
