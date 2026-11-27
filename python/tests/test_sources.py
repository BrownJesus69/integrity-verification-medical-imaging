"""Synthetic lossless source, crop-window and learning-curve regression checks."""

import copy
import importlib.util
import json
import random
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from test_tamper import cfg as tamper_fixture
from test_tamper import make_ct, make_mri

from medtamper.config import ConfigError, repo_root, train_config
from medtamper.data.cache import LocalizerError, build_cache, load_cache, sha256
from medtamper.data.slabs import SlabDataset, SliceSampler, collate_slices
from medtamper.data.sources import DeltaSource, LegacySource, load_delta_cache
from medtamper.delta.build import build_delta_cache
from medtamper.delta.format import encode
from medtamper.delta.reader import DeltaSample
from medtamper.tamper.pipeline import generate_cohort
from medtamper.train import loop


@pytest.fixture(autouse=True)
def cpu_threads() -> Any:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def caches(tmp_path_factory: pytest.TempPathFactory) -> tuple:
    root = tmp_path_factory.mktemp("sources")
    make_ct(root / "ct")
    make_mri(root / "mri.nii.gz")
    cfg = tamper_fixture.__wrapped__()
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
    source, legacy, delta = root / "tampered/v2/pilot", root / "legacy/v2", root / "delta/v2"
    generate_cohort(subjects, cfg, root, source, workers=1)
    # Include all eligible families in both independently built layouts.
    build_cache(source, legacy)
    build_delta_cache(subjects, cfg, root, delta, workers=1)
    return root, legacy, delta


def test_selected_manifest_and_integrity(caches: tuple, tmp_path: Path) -> None:
    _, legacy, delta = caches
    expected, _ = load_cache(legacy)
    actual, identity = load_delta_cache(delta)
    assert actual == [
        {k: v for k, v in row.items() if k != "hashes"} for row in expected["samples"]
    ]
    assert identity == sha256(delta / "manifest.json")
    # A manifest-only clone lets excluded rows point at entirely absent files.
    manifest = json.loads((delta / "manifest.json").read_text())
    for row in manifest["samples"]:
        if row["family"] == "metadata":
            assert row["sample_id"] not in {r["sample_id"] for r in actual}
    clone = tmp_path / "clone"
    shutil.copytree(delta, clone)
    manifest_path = clone / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    base = copy.deepcopy(manifest["samples"][0])
    for family, split in (("clean", "test"), ("inpaint", "val"), ("metadata", "val")):
        row = {
            **base,
            "subject_id": "absent",
            "family": family,
            "split": split,
            "sample_id": f"{base['dataset']}/absent/{family}",
        }
        manifest["samples"].append(row)
    subject = {**manifest["subjects"][0], "subject_key": f"{base['dataset']}/absent"}
    manifest["subjects"].append(subject)
    manifest_path.write_text(json.dumps(manifest))
    assert load_delta_cache(clone)[0] == actual
    selected = actual[0]["sample_id"]
    (clone / "samples" / selected / "delta.npz").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        load_delta_cache(clone)


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("representation", ["hu1000", "windows", "hu1000_residual", "mri", "naive"])
def test_backend_items_and_batches(caches: tuple, k: int, representation: str) -> None:
    _, legacy, delta = caches
    manifest, _ = load_cache(legacy)
    rows, _ = load_delta_cache(delta)
    run = dict(
        pipeline="naive" if representation == "naive" else "branch",
        modality="mri"
        if representation == "mri"
        else ("both" if representation == "naive" else "ct"),
        slab=k,
        ct_input=representation if representation not in ("mri", "naive") else "hu1000",
    )
    seed = train_config()["seed"]
    for split in ("train", "val"):
        reference = SlabDataset(legacy, manifest["samples"], run, split, 16, crop_first=False)
        candidate = SlabDataset(delta, rows, run, split, 16, cache_backend="delta")
        old_crop = SlabDataset(legacy, manifest["samples"], run, split, 16)
        if split == "train":
            keys = list(SliceSampler(reference, 24, 0.5, seed))
        else:
            keys = list(range(len(reference)))
        for start in range(0, len(keys), 4):
            selected = keys[start : start + 4]
            expected = collate_slices([reference[key] for key in selected])
            for dataset in (candidate, old_crop):
                actual = collate_slices([dataset[key] for key in selected])
                assert all(torch.equal(actual[key], expected[key]) for key in expected)


@pytest.mark.parametrize("mri", [False, True])
def test_window_partial_overrides(mri: bool) -> None:
    seed = train_config()["seed"]
    rng = np.random.default_rng(seed)
    shape = (6, 4, 19, 23) if mri else (6, 19, 23)
    clean = rng.integers(-2000, 5000, shape).astype(np.float32 if mri else np.int16)
    mapping_recipe = {
        "effects": {
            "slice_ops": [{"op": "duplicate", "source_positions": [2], "output_position": 3}]
        }
    }
    image = clean[[0, 1, 2, 2, 3, 4, 5]].copy()
    image[1:5, ..., 3:15, 4:17] += 3
    mask = np.zeros((7, 19, 23), dtype=np.uint8)
    mask[1:5, 3:15, 4:17] = 1
    sample = DeltaSample(
        clean,
        encode(clean, image, mask, mapping_recipe),
        {"shape": list(image.shape), "split": "train"},
    )
    indices = np.array([6, 2, 1, 2, 0, -1])
    for y0, y1, x0, x1 in (
        (0, 19, 0, 23),
        (5, 11, 7, 12),
        (0, 8, 0, 9),
        (12, 19, 14, 23),
        (0, 2, 0, 2),
        (4, 4, 3, 7),
    ):
        for is_mask, full in ((False, image), (True, mask)):
            actual = sample.window(indices, y0, y1, x0, x1, mask=is_mask)
            expected = full[indices, ..., y0:y1, x0:x1]
            assert actual.tobytes() == expected.tobytes()
    for indices in (np.array([7]), np.array([1.5]), np.array([[1]])):
        with pytest.raises(IndexError):
            sample.window(indices, 0, 1, 0, 1)


@pytest.mark.parametrize("backend", ["legacy", "delta"])
@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("ct_input", ["hu1000", "windows", "hu1000_residual"])
def test_all_crop_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, k: int, ct_input: str
) -> None:
    from medtamper.data import slabs

    rng = np.random.default_rng(train_config()["seed"])
    clean = rng.integers(-32000, 32000, (7, 41, 43), dtype=np.int16)
    image = clean.copy()
    image[1:6, 5:35, 4:36] += 1
    mask = np.zeros(image.shape, dtype=np.uint8)
    mask[1:6, 5:35, 4:36] = 1
    sample = DeltaSample(
        clean,
        encode(clean, image, mask, {"effects": {"slice_ops": []}}),
        {"shape": list(image.shape), "split": "train"},
    )
    folder = tmp_path / "lidc/subject/noise"
    folder.mkdir(parents=True)
    np.save(folder / "image.npy", image)
    np.save(folder / "mask_changed.npy", mask)
    monkeypatch.setattr(DeltaSource, "open", lambda *_: DeltaSource(sample))
    source = LegacySource(folder) if backend == "legacy" else DeltaSource(sample)
    calls = []
    original = source.window

    def tracked(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(*args, **kwargs)

    source.window = tracked
    if backend == "delta":
        monkeypatch.setattr(DeltaSource, "open", lambda *_: source)
    else:
        monkeypatch.setattr(slabs, "LegacySource", lambda *_: source)
    rows = [
        dict(
            sample_id="lidc/subject/noise",
            dataset="lidc",
            subject_id="subject",
            split="train",
            family="noise",
            bbox=[0, 41, 0, 43],
            slice_labels=mask.any(axis=(1, 2)).tolist(),
        )
    ]
    run = dict(pipeline="branch", modality="ct", slab=k, ct_input=ct_input)
    fast = SlabDataset(tmp_path, rows, run, "train", 16, cache_backend=backend)
    slow = SlabDataset(tmp_path, rows, run, "train", 16, cache_backend=backend, crop_first=False)
    origins = [(y, x) for y in (0, 12, 25) for x in (0, 13, 27)]
    origins += list(zip(rng.integers(0, 26, 12), rng.integers(0, 28, 12), strict=True))
    for y, x in origins:
        monkeypatch.setattr(slabs, "crop_bounds", lambda *_, y=y, x=x: (y, x, None))
        for z in (0, 3, 6):
            actual, expected = fast[(z, train_config()["seed"])], slow[(z, train_config()["seed"])]
            assert torch.equal(actual["image"], expected["image"])
            assert torch.equal(actual["pixel"], expected["pixel"])
    assert calls and all(call[2] - call[1] <= 18 and call[4] - call[3] <= 18 for call in calls)


def test_fixed_subset(caches: tuple) -> None:
    rows, _ = load_delta_cache(caches[2])
    seed = train_config()["seed"] + 1
    a = loop.learning_curve_subset(rows, 1, seed)
    assert a == loop.learning_curve_subset(rows, 1, seed)
    assert all(row["split"] == "val" for row in a)
    assert not {r["subject_id"] for r in a} & {
        r["subject_id"] for r in rows if r["split"] == "train"
    }
    with pytest.raises(LocalizerError, match="Insufficient"):
        loop.learning_curve_subset(rows, 2, seed)


def test_delta_training_curve_rng(
    caches: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = train_config()
    cfg["cache_backend"] = "delta"
    cfg["model"] = dict(features=[2, 4, 8, 16, 32], norm="group")
    cfg["optim"].update(batch_size=2, iterations=2)
    cfg["sampling"]["ct_crop"] = 16
    cfg["log"]["every"] = 1
    original = loop._validate
    batches = []
    getitem = SlabDataset.__getitem__

    def tracked(self: SlabDataset, key: Any) -> Any:
        item = getitem(self, key)
        if self.split == "train":
            batches.append((key, item["image"].clone(), item["pixel"].clone()))
        return item

    def consuming(*args: Any, **kwargs: Any) -> Any:
        random.random()
        np.random.random()
        torch.rand(3)
        return original(*args, **kwargs)

    monkeypatch.setattr(SlabDataset, "__getitem__", tracked)
    monkeypatch.setattr(loop, "_validate", consuming)
    baseline = loop.train_localizer(cfg, "ct_2d", caches[2], tmp_path / "baseline")
    baseline_batches = batches.copy()
    batches.clear()
    cfg["learning_curve"] = dict(
        eval_at=[1, 2],
        subjects_per_modality=1,
        seed=cfg["seed"] + 1,
    )
    curve = loop.train_localizer(cfg, "ct_2d", caches[2], tmp_path / "curve")
    assert len(batches) == len(baseline_batches) == 4
    for first, second in zip(baseline_batches, batches, strict=True):
        assert first[0] == second[0]
        assert torch.equal(first[1], second[1]) and torch.equal(first[2], second[2])
    base_output = tmp_path / "baseline" / cfg["experiments_dir"] / baseline["run_id"]
    output = tmp_path / "curve" / cfg["experiments_dir"] / curve["run_id"]
    assert not (base_output / "learning_curve.jsonl").exists()
    assert (base_output / "metrics.jsonl").read_bytes() == (output / "metrics.jsonl").read_bytes()
    log = [json.loads(line) for line in (output / "learning_curve.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in log] == [1, 2]
    assert all(np.isfinite(r["metrics"]["loss"]) and r["wall_time_seconds"] > 0 for r in log)
    checkpoints = []
    for directory, summary in (("baseline", baseline), ("curve", curve)):
        checkpoints.append(
            torch.load(
                tmp_path / directory / cfg["checkpoints_dir"] / summary["run_id"] / "last.pt",
                weights_only=False,
            )
        )
    assert all(
        torch.equal(value, checkpoints[1]["model"][key])
        for key, value in checkpoints[0]["model"].items()
    )
    assert curve["cache_backend"] == "delta"
    assert curve["cache_manifest_sha256"] == sha256(caches[2] / "manifest.json")


@pytest.mark.parametrize(
    "table",
    [
        "eval_at = [2, 1]\nsubjects_per_modality = 1\nseed = 4",
        "eval_at = [1, 1]\nsubjects_per_modality = 1\nseed = 4",
        "eval_at = [0]\nsubjects_per_modality = 1\nseed = 4",
        "eval_at = [1]\nsubjects_per_modality = 0\nseed = 4",
        "eval_at = [1]\nsubjects_per_modality = 1\nseed = 2026112301",
    ],
)
def test_curve_config_invalid(tmp_path: Path, table: str) -> None:
    (tmp_path / "configs").mkdir()
    raw = (repo_root() / "configs/train.toml").read_text()
    (tmp_path / "configs/train.toml").write_text(raw + "\n[learning_curve]\n" + table)
    with pytest.raises(ConfigError):
        train_config(tmp_path)


def test_benchmark_synthetic(caches: tuple) -> None:
    cfg = train_config()
    cfg.update(cache_dir="legacy", delta_dir="delta")
    cfg["optim"]["batch_size"] = 2
    cfg["sampling"]["ct_crop"] = 16
    spec = importlib.util.spec_from_file_location(
        "bench_loader", repo_root() / "python/scripts/bench_loader.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for backend in ("legacy", "delta"):
        for crop_first in (False, True):
            result = module.benchmark(
                cfg,
                "ct_2d",
                caches[0],
                "v2",
                2,
                backend,
                crop_first,
                verify_reconstruction=backend == "delta",
            )
            assert result["equality_checks"] > 0 and result["median_seconds_per_batch"] > 0


def test_no_reconstruction_and_clean_hash_once(
    caches: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medtamper.data import sources
    from medtamper.delta.reader import LazyArray

    calls = []
    check_files = sources.check_files

    def tracked(folder: Path, hashes: dict, names: set) -> None:
        if names == {"clean.npy"}:
            calls.append(folder)
        check_files(folder, hashes, names)

    monkeypatch.setattr(sources, "check_files", tracked)
    monkeypatch.setattr(LazyArray, "__array__", lambda *_: pytest.fail("Full reconstruction"))
    monkeypatch.setattr(DeltaSample, "reconstruct", lambda *_: pytest.fail("Full reconstruction"))
    rows, _ = load_delta_cache(caches[2])
    assert (
        len(calls) == len(set(calls)) == len({(row["dataset"], row["subject_id"]) for row in rows})
    )


def test_subset_permutation_retains_families() -> None:
    rows = [
        dict(dataset=dataset, subject_id=f"{split}-{i}", split=split, family=family)
        for dataset in ("lidc", "msd")
        for split in ("train", "val")
        for i in range(7)
        for family in ("clean", "noise", "slice_delete")
    ]
    seed = train_config()["seed"] + 1
    subset = loop.learning_curve_subset(rows, 3, seed)
    reversed_subset = loop.learning_curve_subset(list(reversed(rows)), 3, seed)
    assert {tuple(sorted(row.items())) for row in subset} == {
        tuple(sorted(row.items())) for row in reversed_subset
    }
    assert len(subset) == 18 and all(row["split"] == "val" for row in subset)
    for dataset in ("lidc", "msd"):
        assert len({r["subject_id"] for r in subset if r["dataset"] == dataset}) == 3


@pytest.mark.parametrize("training", [False, True])
def test_curve_failure_restores_rng_and_mode(
    training: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = torch.nn.Linear(1, 1)
    model.train(training)
    generator = torch.Generator().manual_seed(train_config()["seed"])
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state, loader_state = torch.get_rng_state(), generator.get_state()

    def fail(*args: Any, **kwargs: Any) -> Any:
        model.eval()
        random.random()
        np.random.random()
        torch.rand(3)
        torch.rand(3, generator=generator)
        raise LocalizerError("evaluation failed")

    monkeypatch.setattr(loop, "_validate", fail)
    with pytest.raises(LocalizerError, match="evaluation failed"):
        loop._curve_evaluate(model, None, torch.device("cpu"), 0, generator, {}, 1.0)
    assert random.getstate() == python_state
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == numpy_state[0]
    np.testing.assert_array_equal(actual_numpy[1], numpy_state[1])
    assert actual_numpy[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert torch.equal(generator.get_state(), loader_state)
    assert model.training == training


def test_config_backend_defaults_and_curve(tmp_path: Path) -> None:
    raw = (repo_root() / "configs/train.toml").read_text()
    (tmp_path / "configs").mkdir()
    target = tmp_path / "configs/train.toml"
    target.write_text(
        re.sub(r'^cache_backend = "\w+"\n', "", raw, flags=re.MULTILINE).replace(
            'delta_dir = "derived/delta"\n', ""
        )
    )
    defaults = train_config(tmp_path)
    assert defaults["cache_backend"] == "legacy" and defaults["delta_dir"] == "derived/delta"
    target.write_text(
        re.sub(r'^cache_backend = "\w+"', 'cache_backend = "delta"', raw, flags=re.MULTILINE)
        + "\n[learning_curve]\neval_at = [1, 2]\nsubjects_per_modality = 1\nseed = 4\n"
    )
    resolved = train_config(tmp_path)
    assert resolved["cache_backend"] == "delta" and resolved["learning_curve"]["eval_at"] == [1, 2]
    for before, after in (
        ('cache_backend = "delta"', 'cache_backend = "unknown"'),
        ('delta_dir = "derived/delta"', 'delta_dir = "../escape"'),
    ):
        target.write_text(raw.replace(before, after))
        with pytest.raises(ConfigError):
            train_config(tmp_path)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("fortran", [False, True])
def test_sparse_payload_mapping(tmp_path: Path, compressed: bool, fortran: bool) -> None:
    from medtamper.data.sources import _delta_arrays

    values = np.arange(120, dtype=np.int16).reshape(3, 5, 8)
    if fortran:
        values = np.asfortranarray(values)
    arrays = dict(
        override_values=values,
        mask_bits=np.array([3, 7, 255], dtype=np.uint8),
        index_map=np.array([2, 1, 0], dtype=np.int32),
    )
    file = tmp_path / "delta.npz"
    writer = np.savez_compressed if compressed else np.savez
    writer(file, **arrays)
    actual = _delta_arrays(file)
    assert set(actual) == set(arrays)
    for name in arrays:
        assert actual[name].tobytes() == arrays[name].tobytes()
    assert isinstance(actual["override_values"], np.memmap) == (not compressed)
    assert isinstance(actual["mask_bits"], np.memmap) == (not compressed)
    assert not actual["override_values"].flags.writeable if not compressed else True


def test_configured_delta_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = train_config()
    cfg["cache_backend"] = "delta"
    requested = tmp_path / cfg["cache_dir"] / "v2"
    expected = tmp_path / cfg["delta_dir"] / "v2"

    def selected(root: Path) -> Any:
        assert root == expected
        raise LocalizerError("selected configured delta")

    monkeypatch.setattr(loop, "load_delta_cache", selected)
    with pytest.raises(LocalizerError, match="selected configured delta"):
        loop.train_localizer(cfg, "ct_2d", requested, tmp_path)
