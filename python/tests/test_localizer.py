"""Synthetic CPU checks for lossless caches, statistical localizers and pilot training."""

import copy
import importlib.util
import json
import pickle
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from test_tamper import make_ct, make_mri

from medtamper.config import ConfigError, repo_root, tamper_config, train_config
from medtamper.data.cache import (
    FILES,
    PARTIAL,
    LocalizerError,
    build_cache,
    load_cache,
    safe_path,
    sha256,
    slice_labels,
)
from medtamper.data.slabs import (
    SlabDataset,
    SliceSampler,
    collate_slices,
    crop_bounds,
    extract_slab,
    input_channels,
    normalize,
)
from medtamper.evaluation.metrics import auroc, dice, validation_metrics
from medtamper.models import Localizer, parameter_count
from medtamper.tamper.io import read_ct, read_mri
from medtamper.tamper.pipeline import generate_cohort
from medtamper.tamper.regions import anatomy
from medtamper.train import localizer_loss, train_localizer


@pytest.fixture(autouse=True)
def cpu_threads() -> Any:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_train_config() -> None:
    cfg = train_config()
    assert len(cfg["runs"]) == 12
    assert cfg["allow_tf32"] is False
    assert cfg["model"]["features"] == [16, 32, 64, 128, 256]


def test_config_defaults_preserve_existing_runs(tmp_path: Path) -> None:
    raw = (repo_root() / "configs/train.toml").read_text().split("[runs.ct_3_windows]")[0]
    original = tomllib.loads(raw)
    expected_runs = {
        "ct_2d": ("branch", "ct", 1),
        "ct_3": ("branch", "ct", 3),
        "ct_5": ("branch", "ct", 5),
        "mri_2d": ("branch", "mri", 1),
        "mri_3": ("branch", "mri", 3),
        "mri_5": ("branch", "mri", 5),
        "naive_2d": ("naive", "both", 1),
        "naive_5": ("naive", "both", 5),
    }
    assert original["runs"] == {
        name: dict(pipeline=pipeline, modality=modality, slab=slab)
        for name, (pipeline, modality, slab) in expected_runs.items()
    }
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/train.toml").write_text(raw)
    expected = copy.deepcopy(original)
    for run in expected["runs"].values():
        run.update(ct_input="hu1000", pos_weight=1.0)
    assert train_config(tmp_path) == expected
    resolved = train_config()
    for name in expected_runs:
        assert resolved["runs"][name] == expected["runs"][name]


@pytest.mark.parametrize(
    ("name", "setting"),
    [
        ("mri_3", 'ct_input = "hu1000"'),
        ("naive_5", 'ct_input = "windows"'),
        ("ct_3", 'ct_input = "unknown"'),
        ("ct_3", "pos_weight = 0.5"),
        ("ct_3", "pos_weight = true"),
        ("ct_3", "pos_weight = nan"),
        ("ct_3", "pos_weight = inf"),
        ("ct_3", 'pos_weight = "10"'),
        ("ct_3", "unknown = 1"),
    ],
)
def test_run_options_invalid(name: str, setting: str, tmp_path: Path) -> None:
    raw = (repo_root() / "configs/train.toml").read_text()
    header = f"[runs.{name}]\n"
    target = header + raw.split(header)[1].split("\n\n")[0]
    assert raw.count(target) == 1
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/train.toml").write_text(raw.replace(target, target + "\n" + setting))
    with pytest.raises(ConfigError):
        train_config(tmp_path)


def test_run_options_valid_for_all_runs(tmp_path: Path) -> None:
    raw = (repo_root() / "configs/train.toml").read_text()
    for name in ("ct_3", "mri_3", "naive_5"):
        header = f"[runs.{name}]\n"
        assert raw.count(header) == 1
        raw = raw.replace(header, header + "pos_weight = 4\n")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/train.toml").write_text(raw)
    cfg = train_config(tmp_path)
    assert all(cfg["runs"][name]["pos_weight"] == 4.0 for name in ("ct_3", "mri_3", "naive_5"))


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ('pipeline = "branch"', 'pipeline = "unknown"'),
        ('modality = "both"', 'modality = "ct"'),
        ("slab = 1", "slab = 2"),
        ('cache_dir = "derived/cache"', 'cache_dir = "../escape"'),
        ("lr = 0.001", "lr = -0.001"),
        ("lr = 0.001", "lr = nan"),
        ("num_workers = 0", "num_workers = true"),
        ('norm = "batch"', 'norm = "other"'),
        ("ct_crop = 256", "ct_crop = 255"),
        ("p_positive = 0.5", "p_positive = 1.5"),
        ("seed = 2026112301", "other_seed = 2026112301"),
    ],
)
def test_config_invalid(before: str, after: str, tmp_path: Path) -> None:
    raw = (repo_root() / "configs/train.toml").read_text()
    # Scope repeated run settings to one complete table so edits are unambiguous.
    if before.startswith("pipeline") or before.startswith("slab"):
        header = "[runs.ct_2d]\n"
        section = raw.split(header)[1].split("\n\n")[0]
        before, after = header + section, header + section.replace(before, after)
    elif before.startswith("modality"):
        header = "[runs.naive_2d]\n"
        section = raw.split(header)[1].split("\n\n")[0]
        before, after = header + section, header + section.replace(before, after)
    assert raw.count(before) == 1, f"Edit target must occur once: {before!r}"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/train.toml").write_text(raw.replace(before, after))
    with pytest.raises(ConfigError):
        train_config(tmp_path)


@pytest.mark.parametrize("family", ["noise", "slice_duplicate", "clean"])
def test_targets(family: str) -> None:
    mask = np.zeros((5, 4, 4), dtype=np.uint8)
    if family != "clean":
        mask[2, 1, 1] = 1
    np.testing.assert_array_equal(slice_labels(mask, family, {}), mask.any(axis=(1, 2)))
    if family == "clean":
        mask[0, 0, 0] = 1
        with pytest.raises(LocalizerError, match="Clean"):
            slice_labels(mask, family, {})


@pytest.mark.parametrize(("gap", "expected"), [(-1, [0]), (0, [0, 1]), (2, [2, 3]), (4, [4])])
def test_deletion_targets(gap: int, expected: list[int]) -> None:
    mask = np.zeros((5, 4, 4), dtype=np.uint8)
    recipe = {"effects": {"slice_ops": [{"op": "delete", "gap_after_output_position": gap}]}}
    assert np.flatnonzero(slice_labels(mask, "slice_delete", recipe)).tolist() == expected


def test_preprocessing(tmp_path: Path) -> None:
    ct = np.array([[[-2000, -1024, 0, 3071, 4000]]], dtype=np.int16)
    np.testing.assert_allclose(
        normalize(ct, "ct", "branch")[0, 0, 0], [-1.024, -1.024, 0, 3.071, 3.071]
    )
    vol, _ = make_mri(tmp_path / "mri.nii.gz")
    image = vol.data.transpose(2, 3, 1, 0)
    brain = anatomy(vol).transpose(2, 1, 0)
    normalized = normalize(image, "mri", "branch")
    assert np.all(normalized.transpose(0, 2, 3, 1)[~brain] == 0)
    inside = normalized.transpose(0, 2, 3, 1)[brain]
    np.testing.assert_allclose(inside.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(inside.std(axis=0), 1, atol=1e-5)
    low, high = np.percentile(image[:, 0], [1, 99])
    np.testing.assert_allclose(
        normalize(image, "mri", "naive")[:, 0],
        np.clip((image[:, 0] - low) / (high - low), 0, 1),
        atol=1e-7,
    )
    naive_ct = normalize(ct, "ct", "naive")
    low, high = np.percentile(ct, [1, 99])
    np.testing.assert_allclose(naive_ct[:, 0], np.clip((ct - low) / (high - low), 0, 1), atol=1e-7)
    assert np.isfinite(normalize(np.ones((2, 4, 4, 4), np.float32), "mri", "branch")).all()
    assert np.all(normalize(np.ones((2, 4, 4), np.int16), "ct", "naive") == 0)


def test_ct_windows_hand_values() -> None:
    hu = np.array([[[-2000, -1000, -160, 0, 240, 400, 1050, 3000]]], dtype=np.int16)
    actual = normalize(hu, "ct", "branch", ct_input="windows")
    expected = np.array(
        [
            [0, 0, 0.6, 5 / 7, 31 / 35, 1, 1, 1],
            [0, 0, 0, 0.4, 1, 1, 1, 1],
            [0, 0, 29 / 150, 0.3, 0.46, 17 / 30, 1, 1],
        ],
        dtype=np.float32,
    )
    assert actual.dtype == np.float32 and actual.shape == (1, 3, 1, 8)
    np.testing.assert_allclose(actual[0, :, 0], expected, rtol=1e-6)


def test_ct_residual_constant_impulse_and_corner() -> None:
    # A baseline beyond the HU clip verifies that residuals use unclipped HU.
    hu = np.full((1, 5, 5), 4000, dtype=np.int16)
    baseline = normalize(hu, "ct", "branch", ct_input="hu1000_residual")
    assert baseline.dtype == np.float32 and baseline.shape == (1, 2, 5, 5)
    np.testing.assert_array_equal(baseline[:, 1], 0)
    hu[0, 2, 2] += 800
    expected = np.zeros((5, 5), dtype=np.float32)
    expected[1:4, 1:4] = -1
    expected[2, 2] = 8
    actual = normalize(hu, "ct", "branch", ct_input="hu1000_residual")
    np.testing.assert_array_equal(actual[0, 1], expected)
    np.testing.assert_array_equal(actual[:, :1], normalize(hu, "ct", "branch"))
    hu.fill(4000)
    hu[0, 0, 0] += 800
    expected.fill(0)
    expected[:2, :2] = [[5, -2], [-2, -1]]
    np.testing.assert_array_equal(
        normalize(hu, "ct", "branch", ct_input="hu1000_residual")[0, 1], expected
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_ct_residual_clipping_and_slice_isolation(sign: int) -> None:
    hu = np.zeros((3, 5, 5), dtype=np.int16)
    hu[1, 2, 2] = sign * 16000
    actual = normalize(hu, "ct", "branch", ct_input="hu1000_residual")
    expected = np.zeros((3, 5, 5), dtype=np.float32)
    expected[1, 1:4, 1:4] = -sign * 10
    expected[1, 2, 2] = sign * 10
    np.testing.assert_array_equal(actual[:, 1], expected)
    selected = normalize(
        hu, "ct", "branch", indices=np.array([2, 1, 0, 1]), ct_input="hu1000_residual"
    )
    np.testing.assert_array_equal(selected, actual[[2, 1, 0, 1]])


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize(
    ("pipeline", "modality", "ct_input", "channels"),
    [
        ("branch", "ct", "hu1000", 1),
        ("branch", "ct", "windows", 3),
        ("branch", "ct", "hu1000_residual", 2),
        ("branch", "mri", "hu1000", 4),
        ("naive", "both", "hu1000", 1),
    ],
)
def test_representation_channels_and_dataset(
    synthetic_cache: tuple,
    k: int,
    pipeline: str,
    modality: str,
    ct_input: str,
    channels: int,
) -> None:
    _, root, manifest = synthetic_cache
    run = dict(pipeline=pipeline, modality=modality, slab=k, ct_input=ct_input, pos_weight=1.0)
    assert input_channels(run) == channels * k
    dataset = SlabDataset(root, manifest["samples"], run, "val", 16)
    for index in range(len(dataset)):
        item = dataset[index]
        row_index, z = dataset.slices[index]
        row = dataset.samples[row_index]
        raw = np.load(root / row["sample_id"] / "image.npy", mmap_mode="r")
        actual_modality = "ct" if row["dataset"] == "lidc" else "mri"
        expected = extract_slab(normalize(raw, actual_modality, pipeline, ct_input=ct_input), z, k)
        assert item["image"].shape == (channels * k, *raw.shape[-2:])
        np.testing.assert_array_equal(item["image"].numpy(), expected)


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("channels", [1, 4])
def test_slabs(k: int, channels: int) -> None:
    image = np.arange(4 * channels, dtype=np.float32).reshape(4, channels, 1, 1)
    for z in (0, 2, 3):
        slab = extract_slab(image, z, k)
        expected = np.concatenate(
            [image[np.clip(i, 0, 3), :, 0, 0] for i in range(z - k // 2, z + k // 2 + 1)]
        )
        assert slab.shape == (channels * k, 1, 1)
        np.testing.assert_equal(slab[:, 0, 0], expected)


def test_crops_and_collation() -> None:
    cfg = train_config()
    rng = np.random.default_rng(cfg["seed"])
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[4, 5] = mask[55, 54] = 1
    chosen_pixels = set()
    for _ in range(1000):
        y, x, chosen = crop_bounds(mask, [2, 60, 2, 60], 16, rng)
        assert chosen is not None
        assert y <= chosen[0] < y + 16 and x <= chosen[1] < x + 16
        assert 2 <= y <= 44 and 2 <= x <= 44
        chosen_pixels.add(chosen)
    assert len(chosen_pixels) == 2
    clean = np.zeros_like(mask)
    draws = [crop_bounds(clean, [2, 60, 2, 60], 16, rng) for _ in range(1000)]
    assert min(d[0] for d in draws) == 2 and max(d[0] for d in draws) == 44
    batch = collate_slices(
        [
            {
                "image": torch.ones(1, n, n),
                "pixel": torch.zeros(1, n, n),
                "label": torch.tensor(0.0),
            }
            for n in (16, 32)
        ]
    )
    assert batch["image"].shape == (2, 1, 32, 32)
    assert batch["valid"].sum() == 16**2 + 32**2


@pytest.mark.parametrize("channels", [1, 3, 5, 4, 12, 20])
def test_model_channels(channels: int) -> None:
    model = Localizer(channels, features=[2, 4, 8, 16, 32], norm="group")
    pixel, score = model(torch.zeros(2, channels, 32, 32))
    assert pixel.shape == (2, 1, 32, 32) and score.shape == (2,)
    (pixel.mean() + score.mean()).backward()
    assert model.encoders[0][0].weight.grad is not None


def test_parameter_budget_and_full_sizes() -> None:
    for channels in (1, 4):
        base = parameter_count(Localizer(channels))
        for k in (3, 5):
            assert 0.9 <= parameter_count(Localizer(channels * k)) / base <= 1.1
    model = Localizer(1).eval()
    with torch.inference_mode():
        for n in (240, 256, 512):
            pixel, score = model(torch.zeros(1, 1, n, n))
            assert pixel.shape == (1, 1, n, n) and score.shape == (1,)


def test_rank_auroc_and_dice() -> None:
    rng = np.random.default_rng(train_config()["seed"])
    for _ in range(30):
        labels = rng.integers(0, 2, 50)
        scores = rng.integers(0, 5, 50)
        positive, negative = scores[labels == 1], scores[labels == 0]
        brute = np.mean((positive[:, None] > negative) + 0.5 * (positive[:, None] == negative))
        assert auroc(labels, scores)["value"] == pytest.approx(brute)
    for labels in (np.array([]), np.zeros(4), np.ones(4)):
        result = auroc(labels, np.zeros_like(labels))
        assert result["value"] is None and result["reason"]
    assert dice(np.zeros(4), np.zeros(4)) == 1
    assert dice(np.ones(4), np.zeros(4)) == 0
    assert dice([1, 1, 0], [0, 1, 1]) == 0.5


def test_per_family_metrics() -> None:
    rows = [
        dict(
            sample_id="clean", family="clean", label=0, score=0.1, changed_pixels=0, pixel_dice=None
        ),
        dict(
            sample_id="noise", family="noise", label=1, score=0.9, changed_pixels=1, pixel_dice=0.5
        ),
        dict(
            sample_id="noise", family="noise", label=0, score=0.2, changed_pixels=0, pixel_dice=None
        ),
        dict(
            sample_id="delete",
            family="slice_delete",
            label=1,
            score=0.8,
            changed_pixels=0,
            pixel_dice=None,
        ),
    ]
    result = validation_metrics(pd.DataFrame(rows))
    assert result["overall"]["volume_auroc"]["value"] == 1
    assert result["per_family"]["noise"]["pixel_dice"]["value"] == 0.5
    assert result["per_family"]["slice_delete"]["pixel_dice"]["value"] is None
    assert result["per_family"]["clean"]["volume_auroc"]["value"] is None


@pytest.fixture(scope="module")
def synthetic_cache(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("localizer-data")
    make_ct(root / "ct")
    make_mri(root / "mri.nii.gz")
    cfg = tamper_config()
    cfg["copy_move"].update(side_mm=[2, 4], depth_slices=[1, 2])
    for family in ("noise", "intensity", "inpaint", "lesion_insertion"):
        for key in ("radius_mm", "ct_radius_mm", "mri_radius_mm"):
            if key in cfg[family]:
                cfg[family][key] = [1.5, 2.0]
        if "depth_slices" in cfg[family]:
            cfg[family]["depth_slices"] = [1, 2]
    subjects = [
        dict(
            dataset=dataset,
            subject_id=f"{dataset}-{split}",
            split=split,
            source_id=dataset,
            source_rel="ct" if dataset == "lidc" else "mri.nii.gz",
            label_rel="label.nii.gz",
        )
        for dataset in ("lidc", "msd")
        for split in ("train", "val")
    ]
    source = root / "tampered/v1/pilot"
    generate_cohort(subjects, cfg, root, source, workers=1)
    # Keep four representative families for short end-to-end runs.
    index = pd.read_csv(source / "index.csv", keep_default_na=False)
    index = index[index.family.isin(["clean", "noise", "slice_delete", "slice_duplicate"])]
    # This test row has no files: any test-split sample read must therefore fail.
    test_row = index.iloc[0].to_dict()
    test_row.update(sample_id="msd/unread-test/clean", subject_id="unread-test", split="test")
    index = pd.concat([index, pd.DataFrame([test_row])], ignore_index=True)
    index.to_csv(source / "index.csv", index=False)
    before = {p.relative_to(source).as_posix(): sha256(p) for p in source.rglob("*") if p.is_file()}
    destination = root / "cache/v1"
    manifest = build_cache(source, destination)
    after = {p.relative_to(source).as_posix(): sha256(p) for p in source.rglob("*") if p.is_file()}
    assert before == after
    return source, destination, manifest


def test_cache_roundtrip_and_identity(synthetic_cache: tuple) -> None:
    source, cache, manifest = synthetic_cache
    loaded, digest = load_cache(cache)
    assert loaded == manifest and digest == sha256(cache / "manifest.json")
    assert all(r["split"] in ("train", "val") for r in loaded["samples"])
    for row in loaded["samples"]:
        folder = cache / row["sample_id"]
        assert set(row["hashes"]) == set(FILES)
        assert all(sha256(folder / n) == h for n, h in row["hashes"].items())
        image = np.load(folder / "image.npy", mmap_mode="r")
        assert isinstance(image, np.memmap)
        if row["dataset"] == "lidc":
            original = read_ct(source / row["sample_id"] / "image").values().transpose(2, 1, 0)
            assert image.dtype == np.int16
        else:
            original = read_mri(source / row["sample_id"] / "image.nii.gz").data.transpose(
                2, 3, 1, 0
            )
            assert image.dtype == np.float32
        np.testing.assert_array_equal(image, original)
        assert row["shape"] == list(image.shape)


def test_cache_idempotence_rebuild(synthetic_cache: tuple) -> None:
    source, cache, manifest = synthetic_cache
    before = {p: p.stat().st_mtime_ns for p in cache.rglob("*") if p.name in FILES}
    assert build_cache(source, cache) == manifest
    assert before == {p: p.stat().st_mtime_ns for p in before}
    assert build_cache(source, cache, rebuild=True) == manifest


@pytest.mark.parametrize("split", ["test", "val"])
def test_cache_forbidden_entries(synthetic_cache: tuple, tmp_path: Path, split: str) -> None:
    _, cache, manifest = synthetic_cache
    bad = copy.deepcopy(manifest)
    if split == "test":
        bad["samples"][0]["split"] = "test"
    else:
        bad["samples"][0]["family"] = "inpaint"
    (tmp_path / "manifest.json").write_text(json.dumps(bad))
    with pytest.raises(LocalizerError, match=r"train/val|Held-out"):
        load_cache(tmp_path)
    assert load_cache(cache)[0] == manifest


def test_cache_rejects_heldout_source(synthetic_cache: tuple, tmp_path: Path) -> None:
    source, _, _ = synthetic_cache
    altered = tmp_path / "source"
    altered.mkdir()
    index = pd.read_csv(source / "index.csv", keep_default_na=False)
    row = index.iloc[0].to_dict()
    row.update(family="inpaint", held_out=True, split="train")
    pd.DataFrame([row]).to_csv(altered / "index.csv", index=False)
    with pytest.raises(LocalizerError, match="Held-out"):
        build_cache(altered, tmp_path / "destination")


def test_corrupted_cache_and_containment(synthetic_cache: tuple, tmp_path: Path) -> None:
    source, cache, manifest = synthetic_cache
    corrupt = tmp_path / "corrupt"
    shutil.copytree(cache, corrupt)
    sample = corrupt / manifest["samples"][0]["sample_id"] / "image.npy"
    sample.write_bytes(sample.read_bytes() + b"changed")
    with pytest.raises(LocalizerError, match="hash mismatch"):
        load_cache(corrupt)
    build_cache(source, corrupt)
    assert load_cache(corrupt)[0] == manifest
    for relative in ("../escape", "/escape", "a\\b", "a/../b", "a//b"):
        with pytest.raises(LocalizerError):
            safe_path(tmp_path, relative)
    # Roots and targets that do not exist yet resolve lexically, without a //?/ prefix.
    missing_root = tmp_path / "not" / "yet"
    assert safe_path(missing_root, "x/y") == tmp_path.resolve() / "not" / "yet" / "x" / "y"
    assert not missing_root.exists()
    with pytest.raises(LocalizerError, match="outside"):
        build_cache(source, repo_root() / "cache")
    with pytest.raises(LocalizerError, match="disjoint"):
        build_cache(source, source / "cache")


def test_safe_path_under_concurrent_creation(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    root = tmp_path.resolve()

    def work(i: int) -> list[Path]:
        paths = []
        for family in range(12):
            path = safe_path(root, f"lidc/S{i % 5}/f{family}")
            path.mkdir(parents=True, exist_ok=True)
            paths.append(path)
        return paths

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = [p for batch in pool.map(work, range(200)) for p in batch]
    assert all(str(p).startswith(str(root)) for p in results)


def test_cache_workers_and_subject(synthetic_cache: tuple, tmp_path: Path) -> None:
    source, _, manifest = synthetic_cache
    selected = manifest["samples"][0]["subject_id"]
    result = build_cache(source, tmp_path / "cache", workers=2, subject=selected)
    assert result["samples"] == [r for r in manifest["samples"] if r["subject_id"] == selected]
    # A second subject-filtered build adds its subject and keeps the first one.
    other = next(r["subject_id"] for r in manifest["samples"] if r["subject_id"] != selected)
    both = build_cache(source, tmp_path / "cache", subject=other)
    assert both["samples"] == [
        r for r in manifest["samples"] if r["subject_id"] in (selected, other)
    ]
    assert load_cache(tmp_path / "cache")[0] == both


def test_interrupted_cache_build_resumes(
    synthetic_cache: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medtamper.data import cache as cache_module

    source, _, manifest = synthetic_cache
    destination = tmp_path / "cache"
    real = cache_module._build_sample
    calls: list[str] = []
    armed = [True]

    def crash_on_third(args: tuple) -> dict[str, Any]:
        calls.append(args[2]["sample_id"])
        if armed[0] and len(calls) == 3:
            armed[0] = False
            raise LocalizerError("simulated crash")
        return real(args)

    monkeypatch.setattr(cache_module, "_build_sample", crash_on_third)
    with pytest.raises(LocalizerError, match="simulated crash"):
        build_cache(source, destination)
    kept = json.loads((destination / PARTIAL).read_text())["samples"]
    assert [r["sample_id"] for r in kept] == calls[:2]
    assert not (destination / "manifest.json").exists()
    with pytest.raises(LocalizerError, match="incomplete"):
        load_cache(destination)
    # A partial entry whose files changed is rebuilt, not trusted.
    image = destination / calls[0] / "image.npy"
    image.write_bytes(image.read_bytes() + b"changed")
    calls.clear()
    assert build_cache(source, destination) == manifest
    assert len(calls) == len(manifest["samples"]) - 1
    assert not (destination / PARTIAL).exists()
    assert load_cache(destination)[0] == manifest


def test_cache_worker_failure_keeps_progress(synthetic_cache: tuple, tmp_path: Path) -> None:
    source, _, manifest = synthetic_cache
    altered = tmp_path / "source"
    shutil.copytree(source, altered)
    broken = manifest["samples"][-1]["sample_id"]
    recipe = altered / broken / "recipe.json"
    recipe.write_text(recipe.read_text() + " ")
    destination = tmp_path / "cache"
    with pytest.raises(LocalizerError, match=r"1 cache samples failed.*recipe hash"):
        build_cache(altered, destination, workers=2)
    kept = json.loads((destination / PARTIAL).read_text())["samples"]
    assert kept == [r for r in manifest["samples"] if r["sample_id"] != broken]
    with pytest.raises(LocalizerError, match="incomplete"):
        load_cache(destination)


def test_spawned_dataset_workers(synthetic_cache: tuple) -> None:
    _, root, manifest = synthetic_cache
    cfg = train_config()
    dataset = SlabDataset(root, manifest["samples"], cfg["runs"]["naive_5"], "train", 16)

    def batches(workers: int) -> list[dict[str, torch.Tensor]]:
        return list(
            torch.utils.data.DataLoader(
                dataset,
                sampler=SliceSampler(dataset, 4, 0.5, cfg["seed"]),
                batch_size=2,
                num_workers=workers,
                collate_fn=collate_slices,
                generator=torch.Generator().manual_seed(cfg["seed"]),
                **({"multiprocessing_context": "spawn"} if workers else {}),
            )
        )

    serial, spawned = batches(0), batches(2)
    for first, second in zip(serial, spawned, strict=True):
        for key in first:
            torch.testing.assert_close(first[key], second[key])


@pytest.mark.parametrize("change", ["slope", "intercept", "range"])
def test_cache_requires_lossless_ct(
    synthetic_cache: tuple,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    from medtamper.data import cache as cache_module

    source, _, manifest = synthetic_cache
    vol = make_ct(tmp_path / "ct")
    if change == "slope":
        vol.datasets[0].RescaleSlope = 2
    elif change == "intercept":
        vol.datasets[0].RescaleIntercept = -1024.5
    else:
        vol.datasets[0].RescaleIntercept = 40000
    monkeypatch.setattr(cache_module, "read_ct", lambda _path: vol)
    selected = next(r["subject_id"] for r in manifest["samples"] if r["dataset"] == "lidc")
    with pytest.raises(LocalizerError, match=r"Lossless|int16"):
        build_cache(source, tmp_path / "cache", subject=selected)


def test_synthetic_cli_workflow(
    synthetic_cache: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _, manifest = synthetic_cache

    def script(name: str) -> Any:
        spec = importlib.util.spec_from_file_location(
            name, repo_root() / "python/scripts" / f"{name}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    cfg = train_config()
    cfg["cache_backend"] = "legacy"  # the synthetic fixture is a legacy cache
    cfg["model"] = dict(features=[2, 4, 8, 16, 32], norm="group")
    cfg["optim"]["batch_size"] = 2
    cfg["cache_dir"] = "cli-cache"
    builder = script("build_cache")
    trainer = script("train_localizer")
    for module in (builder, trainer):
        monkeypatch.setattr(module, "train_config", lambda: cfg)
        monkeypatch.setattr(module, "tamper_config", lambda: dict(out_dir="tampered", version="v1"))
        monkeypatch.setattr(module, "data_root", lambda: source.parents[2])
    selected = manifest["samples"][0]["subject_id"]
    monkeypatch.setattr(sys, "argv", ["build_cache", "--workers", "1", "--subject", selected])
    assert builder.main() == 0
    monkeypatch.setattr(sys, "argv", ["build_cache", "--workers", "1", "--rebuild"])
    assert builder.main() == 0
    monkeypatch.setattr(
        sys, "argv", ["train_localizer", "--run", "mri_3", "--iterations", "1", "--device", "cpu"]
    )
    assert trainer.main() == 0


def test_sampler_dataset_determinism(synthetic_cache: tuple) -> None:
    _, root, manifest = synthetic_cache
    cfg = train_config()
    run = cfg["runs"]["ct_3"]
    dataset = SlabDataset(root, manifest["samples"], run, "train", 16)
    dataset = pickle.loads(pickle.dumps(dataset))
    a = list(SliceSampler(dataset, 10000, 0.65, cfg["seed"]))
    b = list(SliceSampler(dataset, 10000, 0.65, cfg["seed"]))
    assert a == b
    assert np.mean([dataset.labels[index] for index, _ in a]) == pytest.approx(0.65, abs=0.02)
    for key in a[:20]:
        first, second = dataset[key], dataset[key]
        torch.testing.assert_close(first["image"], second["image"])
        assert first["image"].shape == (3, 16, 16)
    for pipeline in ("branch", "naive"):
        for modality in ("ct", "mri"):
            run = dict(pipeline=pipeline, modality=modality, slab=5)
            validation = SlabDataset(root, manifest["samples"], run, "val", 16)
            families = set()
            for i in range(len(validation)):
                item = validation[i]
                row_index, z = validation.slices[i]
                row = validation.samples[row_index]
                raw = np.load(root / row["sample_id"] / "image.npy", mmap_mode="r")
                expected = extract_slab(normalize(raw, modality, pipeline), z, 5)
                np.testing.assert_allclose(item["image"].numpy(), expected)
                families.add(item["family"])
            assert {"clean", "noise"} <= families


def test_loss_fp32_and_padding() -> None:
    cfg = train_config()["loss"]
    pixel = torch.zeros(2, 1, 16, 16, requires_grad=True)
    score = torch.zeros(2, requires_grad=True)
    batch = {
        "pixel": torch.zeros_like(pixel),
        "valid": torch.ones_like(pixel),
        "label": torch.zeros(2),
    }
    loss, values = localizer_loss(pixel, score, batch, cfg)
    assert loss.dtype == torch.float32 and np.isfinite(list(values.values())).all()
    padded = {
        "pixel": torch.nn.functional.pad(batch["pixel"], (0, 16, 0, 16)),
        "valid": torch.nn.functional.pad(batch["valid"], (0, 16, 0, 16)),
        "label": batch["label"],
    }
    padded_loss, _ = localizer_loss(torch.zeros(2, 1, 32, 32), score, padded, cfg)
    torch.testing.assert_close(loss, padded_loss)
    loss.backward()
    assert pixel.grad is not None and score.grad is not None


def _previous_localizer_loss(
    pixel_logits: torch.Tensor,
    slice_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reference formula before optional positive pixel weighting."""
    from torch.nn import functional as F

    pixel_logits, slice_logits = pixel_logits.float(), slice_logits.float()
    target, valid = batch["pixel"].float(), batch["valid"].float()
    bce = (F.binary_cross_entropy_with_logits(pixel_logits, target, reduction="none") * valid).sum()
    bce = bce / valid.sum()
    probability = pixel_logits.sigmoid() * valid
    target = target * valid
    soft_dice = 1 - (2 * (probability * target).sum() + cfg["epsilon"]) / (
        probability.sum() + target.sum() + cfg["epsilon"]
    )
    slice_bce = F.binary_cross_entropy_with_logits(slice_logits, batch["label"].float())
    loss = cfg["pixel_bce"] * bce + cfg["pixel_dice"] * soft_dice + cfg["slice_weight"] * slice_bce
    return loss, {
        "loss": float(loss.detach()),
        "pixel_bce": float(bce.detach()),
        "pixel_dice": float(soft_dice.detach()),
        "slice_bce": float(slice_bce.detach()),
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pixel_weight_one_bit_identical(dtype: torch.dtype) -> None:
    cfg = train_config()["loss"]
    pixel = torch.linspace(-8, 8, 128).reshape(2, 1, 8, 8).to(dtype).requires_grad_()
    score = torch.tensor([-1.25, 2.5], dtype=dtype, requires_grad=True)
    batch = {
        "pixel": (torch.arange(128).reshape(2, 1, 8, 8) % 3 == 0).to(dtype),
        "valid": (torch.arange(128).reshape(2, 1, 8, 8) % 5 != 0).to(dtype),
        "label": torch.tensor([0, 1], dtype=dtype),
    }
    previous, previous_values = _previous_localizer_loss(pixel, score, batch, cfg)
    loss, values = localizer_loss(pixel, score, batch, cfg, pos_weight=1.0)
    assert torch.equal(loss, previous) and values == previous_values
    assert torch.equal(localizer_loss(pixel, score, batch, cfg)[0], previous)
    previous_grad = torch.autograd.grad(previous, (pixel, score))
    actual_grad = torch.autograd.grad(loss, (pixel, score))
    assert all(torch.equal(a, b) for a, b in zip(previous_grad, actual_grad, strict=True))


def test_positive_pixel_weight() -> None:
    cfg = train_config()["loss"]
    pixel = torch.zeros(1, 1, 2, 2, requires_grad=True)
    score = torch.zeros(1)
    batch = {
        "pixel": torch.tensor([[[[1.0, 1.0], [1.0, 0.0]]]]),
        "valid": torch.tensor([[[[1.0, 1.0], [0.0, 1.0]]]]),
        "label": torch.ones(1),
    }
    baseline, base_values = localizer_loss(pixel, score, batch, cfg)
    weighted, values = localizer_loss(pixel, score, batch, cfg, pos_weight=10.0)
    assert weighted > baseline
    assert values["pixel_bce"] == pytest.approx(np.log(2) * (2 * 10 + 1) / 3)
    assert values["pixel_dice"] == base_values["pixel_dice"]
    assert values["slice_bce"] == base_values["slice_bce"]
    weighted.backward()
    assert pixel.grad is not None and pixel.grad[0, 0, 1, 0] == 0


@pytest.mark.parametrize("run_name", ["ct_2d", "naive_5", "ct_3_residual_posw"])
def test_cpu_training(synthetic_cache: tuple, tmp_path: Path, run_name: str) -> None:
    _, cache, manifest = synthetic_cache
    cfg = train_config()
    cfg["cache_backend"] = "legacy"  # the synthetic fixture is a legacy cache
    cfg["model"] = dict(features=[2, 4, 8, 16, 32], norm="group")
    cfg["optim"].update(batch_size=2)
    cfg["sampling"]["ct_crop"] = 16
    cfg["log"]["every"] = 1
    summary = train_localizer(cfg, run_name, cache, tmp_path, iterations=2)
    assert {
        "params",
        "peak_allocated_gib",
        "peak_reserved_gib",
        "vram_ok",
        "wall_time_seconds",
        "val_metrics",
        "software_versions",
        "git_commit",
        "git_dirty",
        "cache_manifest_sha256",
    } <= summary.keys()
    # A commit is only a full code identity together with a clean-tree flag.
    assert summary["git_commit"] is None or isinstance(summary["git_dirty"], bool)
    output = tmp_path / cfg["experiments_dir"] / summary["run_id"]
    code_state = json.loads((output / "code_state.json").read_text())
    expected_files = {
        "code_state.json",
        "config.json",
        "metrics.jsonl",
        "summary.json",
        "val_predictions.parquet",
    }
    if code_state["git_dirty"] is True:
        expected_files.add("code_snapshot")
    assert {p.name for p in output.iterdir()} == expected_files
    log = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert len(log) == 2 and all(np.isfinite(row["loss"]) for row in log)
    assert summary["peak_reserved_gib"] is None and summary["vram_ok"] is None
    predictions = pd.read_parquet(output / "val_predictions.parquet")
    allowed = {r["sample_id"] for r in manifest["samples"] if r["split"] == "val"}
    assert set(predictions.sample_id) <= allowed
    assert predictions.score.between(0, 1).all()
    assert np.isfinite(predictions.logit).all()
    np.testing.assert_allclose(
        torch.from_numpy(predictions.logit.to_numpy(copy=True)).sigmoid().numpy(),
        predictions.score.to_numpy(),
        rtol=1e-6,
        atol=1e-7,
    )
    checkpoint = torch.load(
        tmp_path / cfg["checkpoints_dir"] / summary["run_id"] / "last.pt",
        weights_only=False,
    )
    assert checkpoint["iteration"] == 2
    assert checkpoint["config"]["cache_manifest_sha256"] == sha256(cache / "manifest.json")
    assert checkpoint["config"]["runs"][run_name] == cfg["runs"][run_name]
    assert json.loads((output / "config.json").read_text())["runs"] == cfg["runs"]
    # A second directory with the same seed must reproduce the loss trace exactly.
    again = train_localizer(cfg, run_name, cache, tmp_path / "repeat", iterations=2)
    repeat = tmp_path / "repeat" / cfg["experiments_dir"] / again["run_id"]
    assert (output / "metrics.jsonl").read_bytes() == (repeat / "metrics.jsonl").read_bytes()


def test_cuda_unavailable(
    synthetic_cache: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(LocalizerError, match="unavailable"):
        train_localizer(train_config(), "ct_2d", synthetic_cache[1], tmp_path, device="cuda")


def test_cuda_smoke(synthetic_cache: tuple, tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is absent; peak VRAM and autocast require a CUDA device")
    cfg = train_config()
    cfg["cache_backend"] = "legacy"  # the synthetic fixture is a legacy cache
    cfg["optim"]["batch_size"] = 2
    summary = train_localizer(
        cfg, "ct_2d", synthetic_cache[1], tmp_path, iterations=1, device="cuda"
    )
    assert summary["peak_allocated_gib"] > 0
    assert summary["peak_reserved_gib"] >= summary["peak_allocated_gib"]
    assert summary["vram_ok"] == (summary["peak_reserved_gib"] < 10)
