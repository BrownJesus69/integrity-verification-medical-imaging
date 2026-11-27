"""Synthetic parity, sparse indexing, integrity and resumability checks."""

import copy
import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import test_tamper as synthetic

from medtamper.config import repo_root
from medtamper.data.cache import _build_sample, sha256
from medtamper.delta import DeltaCache, DeltaError, build
from medtamper.delta.format import (
    encode,
    index_map,
    read_slices,
    training_image,
    validate,
)
from medtamper.tamper.families import REGISTRY
from medtamper.tamper.pipeline import prepare_subjects
from medtamper.tamper.recipes import (
    array_digest,
    canonical,
    digest,
    generate_sample,
    make_sample,
    sample_seed,
    software_versions,
    write_result,
)
from medtamper.tamper.types import Skip


@pytest.fixture
def cfg() -> dict[str, Any]:
    return synthetic.cfg.__wrapped__()


@pytest.fixture(params=["lidc", "msd"])
def source(request: pytest.FixtureRequest, tmp_path: Path) -> tuple:
    return synthetic.source.__wrapped__(request, tmp_path)


def legacy_recipe(
    vol: Any, subject: dict, family: str, cfg: dict, ctx: dict, folder: Path
) -> bytes:
    """Independent pre-refactor recipe construction, including the original file hashes."""
    dataset, subject_id = subject["dataset"], subject["subject_id"]
    sid = f"{dataset}/{subject_id}/{family}"
    seed = sample_seed(cfg["seed"], dataset, subject_id, family)
    context = {**ctx, "sample_id": sid}
    params = REGISTRY[family][0](np.random.default_rng(seed), vol, context, cfg[family])
    assert not isinstance(params, Skip)
    result = REGISTRY[family][1](vol, params, context)
    recipe = dict(
        schema="medtamper.recipe/0.1",
        sample_id=sid,
        dataset=dataset,
        subject_id=subject_id,
        source={
            "series_uid" if dataset == "lidc" else "case_id": subject["source_id"],
            "rel_path": subject["source_rel"],
            "input_sha256": array_digest(vol),
        },
        split=subject["split"],
        family=family,
        sub_kind=params.get("sub_kind"),
        held_out=family in cfg["held_out_families"],
        seed=seed,
        params=params,
        effects={
            "n_region_voxels": int(result.mask_region.sum()),
            "n_changed_voxels": int(result.mask_changed.sum()),
            "n_clipped": result.n_clipped,
            "affected_positions": result.affected_positions,
            "slice_ops": result.slice_ops,
            "meta_changes": result.meta_changes,
        },
        software=software_versions(),
        config_sha256=digest(canonical(cfg)),
    )
    recipe["outputs"] = write_result(result, folder, cfg["write"]["gzip_level"])
    return (json.dumps(recipe, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


@pytest.mark.parametrize("family", list(REGISTRY))
def test_family_parity(source: tuple, cfg: dict, family: str, tmp_path: Path) -> None:
    vol, ctx, subject = source
    row, recipe, result = make_sample(vol, subject, family, cfg, ctx)
    assert row["status"] == "written", row["skip_reason"]
    assert recipe is not None and result is not None
    clean = training_image(vol)
    meta = build.write_sample(clean, result, row, recipe, tmp_path / "delta", 6)
    written = generate_sample(vol, subject, family, cfg, ctx, tmp_path / "legacy")
    reference = legacy_recipe(vol, subject, family, cfg, ctx, tmp_path / "reference")
    assert (tmp_path / "delta/recipe.json").read_bytes() == reference
    assert (tmp_path / "legacy/recipe.json").read_bytes() == reference
    assert meta["recipe_sha256"] == written["recipe_sha256"]
    with np.load(tmp_path / "delta/delta.npz", allow_pickle=False) as archive:
        delta = {name: archive[name] for name in archive.files}
    from medtamper.delta.reader import DeltaSample

    sample = DeltaSample(clean, delta, meta)
    image, mask = sample.reconstruct()
    assert image.tobytes() == training_image(result.volume).tobytes()
    assert mask.tobytes() == result.mask_changed.transpose(2, 1, 0).tobytes()
    rng = np.random.default_rng(cfg["seed"])
    indices = np.r_[0, len(image) - 1, 0, rng.integers(0, len(image), 20)]
    for lazy, full in ((sample.image, image), (sample.mask, mask)):
        assert len(lazy) == len(full) and lazy.shape == full.shape and lazy.dtype == full.dtype
        np.testing.assert_array_equal(lazy[indices], full[indices])
        np.testing.assert_array_equal(lazy[np.array([], dtype=int)], full[:0])
        np.testing.assert_array_equal(lazy[-1], full[-1])
        np.testing.assert_array_equal(lazy[0], full[0])
        np.testing.assert_array_equal(lazy[::-1], full[::-1])
        with pytest.raises(IndexError):
            lazy[len(full)]
        with pytest.raises(IndexError):
            lazy[np.array([2**64 - 1], dtype=np.uint64)]
    if family.startswith("slice_") or family in ("clean", "metadata"):
        assert not delta["override_values"].size
    if family not in cfg["held_out_families"] and family != "metadata":
        # _build_sample reads the serialized legacy volume, independently checking layout,
        # output geometry, anatomy and deletion-gap targets against the delta metadata.
        cache_row = {**written, "split": "train"}
        recipe_path = tmp_path / "legacy/recipe.json"
        legacy = json.loads(recipe_path.read_text())
        legacy["split"] = "train"
        recipe_path.write_text(json.dumps(legacy))
        cache_row["recipe_sha256"] = sha256(recipe_path)
        parent = tmp_path / "tampered"
        target = parent / written["sample_id"]
        target.parent.mkdir(parents=True)
        (tmp_path / "legacy").rename(target)
        reference_meta = _build_sample((parent, tmp_path / "cache", cache_row))
        for key in ("bbox", "slice_labels", "shape", "spacing"):
            assert meta[key] == reference_meta[key]
        np.testing.assert_array_equal(
            image, np.load(tmp_path / "cache" / written["sample_id"] / "image.npy")
        )


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ({"op": "delete", "source_positions": [2, 3]}, [0, 1, 4, 5]),
        ({"op": "duplicate", "source_positions": [2], "output_position": 3}, [0, 1, 2, 2, 3, 4, 5]),
        ({"op": "reorder", "source_positions": [1, 4]}, [0, 4, 2, 3, 1, 5]),
        ({"op": "substitute", "source_positions": [1, 4]}, [0, 4, 2, 3, 4, 5]),
    ],
)
def test_hand_derived_maps(op: dict, expected: list[int]) -> None:
    actual = index_map(6, {"effects": {"slice_ops": [op]}})
    assert actual.dtype == np.int32 and actual.tolist() == expected


def test_non_byte_aligned_masks_and_signed_zero() -> None:
    clean = np.zeros((5, 4, 7, 9), dtype=np.float32)
    image = clean.copy()
    image[1, 2, 2, 3] = -0.0
    image[3, 1, 4, 5] = 1.25
    mask = np.zeros((5, 7, 9), dtype=np.uint8)
    mask[1:4, 2:5, 3:6] = 1
    recipe = {"effects": {"slice_ops": []}}
    delta = encode(clean, image, mask, recipe)
    assert delta["mask_shape"].tolist() == [3, 3, 3]
    indices = np.array([4, 3, 1, 2, 1, 0])
    assert read_slices(clean, delta, indices, mask=False).tobytes() == image[indices].tobytes()
    np.testing.assert_array_equal(read_slices(clean, delta, indices, mask=True), mask[indices])


@pytest.mark.parametrize("corrupt", ["delta.npz", "recipe.json", "meta.json", "clean.npy"])
def test_integrity_and_resume(
    source: tuple, cfg: dict, tmp_path: Path, corrupt: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, subject = source
    # LIDC annotations exercise the direct constructor in the family test. The disk
    # builder needs the same attached annotations as prepare_subjects supplies.
    subject = {**subject, **{k: v for k, v in source[1].items() if k != "label"}}
    output = tmp_path / "derived/delta/v2"
    manifest = build.build_delta_cache([subject], cfg, tmp_path, output)
    sid = f"{subject['dataset']}/{subject['subject_id']}/noise"
    sample = DeltaCache(output).sample(sid)
    expected = sample.reconstruct()
    assert sample.split == "test"
    del sample
    times = {
        r["sample_id"]: (output / "samples" / r["sample_id"] / "delta.npz").stat().st_mtime_ns
        for r in manifest["samples"]
    }
    clean_file = output / "subjects" / subject["dataset"] / subject["subject_id"] / "clean.npy"
    corrupt_file = clean_file if corrupt == "clean.npy" else output / "samples" / sid / corrupt
    corrupt_file.write_bytes(b"corrupt")
    with pytest.raises(DeltaError, match="hash mismatch"):
        DeltaCache(output).sample(sid)
    calls = []
    original = build.make_sample

    def tracked(*args: Any) -> Any:
        calls.append(args[2])
        return original(*args)

    monkeypatch.setattr(build, "make_sample", tracked)
    build.build_delta_cache([subject], cfg, tmp_path, output)
    assert calls == ([f for f in REGISTRY] if corrupt == "clean.npy" else ["noise"])
    for array, reference in zip(
        DeltaCache(output).sample(sid).reconstruct(), expected, strict=True
    ):
        np.testing.assert_array_equal(array, reference)
    if corrupt != "clean.npy":
        for other, timestamp in times.items():
            if other != sid:
                assert (output / "samples" / other / "delta.npz").stat().st_mtime_ns == timestamp
    calls.clear()
    monkeypatch.setattr(build, "_source", lambda *_: pytest.fail("Verified resume read source"))
    build.build_delta_cache([subject], cfg, tmp_path, output)
    assert not calls
    (output / "manifest.partial.json").write_text((output / "manifest.json").read_text())
    with pytest.raises(DeltaError, match="incomplete"):
        DeltaCache(output)
    build.build_delta_cache([subject], cfg, tmp_path, output)
    assert not (output / "manifest.partial.json").exists()


def test_subject_failure_is_not_published(
    source: tuple, cfg: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = source[2]
    original = build.write_sample

    def fail(*args: Any) -> Any:
        if args[2]["family"] == "noise":
            raise DeltaError("injected verification failure")
        return original(*args)

    monkeypatch.setattr(build, "write_sample", fail)
    output = tmp_path / "delta"
    with pytest.raises(DeltaError, match="injected"):
        build.build_delta_cache([subject], cfg, tmp_path, output)
    partial = json.loads((output / "manifest.partial.json").read_text())
    assert not partial["samples"] and not partial["subjects"]
    assert not (output / "samples").exists()
    monkeypatch.setattr(build, "write_sample", original)
    build.build_delta_cache([subject], cfg, tmp_path, output)
    DeltaCache(output).sample(f"{subject['dataset']}/{subject['subject_id']}/clean").reconstruct()


def load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        name, repo_root() / "python/scripts" / f"{name}.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_and_acceptance(
    tmp_path: Path, cfg: dict, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    script, checker = load_script("build_delta_cache"), load_script("check_delta_against_pilot")
    synthetic.make_mri(tmp_path / "mri.nii.gz")
    metadata, splits = tmp_path / "metadata", tmp_path / "splits"
    metadata.mkdir()
    splits.mkdir()
    pd.DataFrame(columns=["series_uid"]).to_parquet(metadata / "lidc_nodules_v1.parquet")
    pd.DataFrame(columns=["series_uid"]).to_parquet(metadata / "lidc_annotations_v1.parquet")
    pd.DataFrame(
        [dict(case_id="mri1", image_rel="mri.nii.gz", label_rel="label.nii.gz")]
    ).to_parquet(metadata / "msd_cases_v1.parquet")
    pd.DataFrame([dict(id="mri1", group="mri1", stratum="1", split="train")]).to_csv(
        splits / "msd_v2.csv", index=False
    )
    subject = dict(
        dataset="msd", subject_id="mri1", source_id="mri1", source_rel="mri.nii.gz", split="train"
    )
    pilot_csv = tmp_path / cfg["pilot"]["csv"]
    pilot_csv.parent.mkdir(parents=True)
    pd.DataFrame([subject]).to_csv(pilot_csv, index=False)
    ids = tmp_path / "ids.txt"
    ids.write_text("mri1\n")
    data = {
        "metadata": {"out_dir": metadata, "version": "v1"},
        "splits": {"out_dir": splits, "version": "v2"},
    }
    for module in (script, checker):
        monkeypatch.setattr(module, "repo_root", lambda: tmp_path)
        monkeypatch.setattr(module, "data_root", lambda: tmp_path)
        monkeypatch.setattr(module, "tamper_config", lambda: cfg)
    monkeypatch.setattr(script, "data_config", lambda: data)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_delta_cache",
            "--dataset",
            "msd",
            "--split",
            "train",
            "--subjects",
            str(ids),
            "--limit",
            "1",
        ],
    )
    with caplog.at_level(logging.INFO):
        assert script.main() == 0
    assert "bytes" in caplog.text and "seconds" in caplog.text
    root = tmp_path / "derived/delta" / cfg["version"]
    cache = DeltaCache(root)
    assert len(cache.samples) == 10
    subjects = prepare_subjects(pd.DataFrame([subject]), metadata, "v1", split="train")
    from medtamper.tamper.pipeline import generate_cohort

    pilot = tmp_path / cfg["out_dir"] / cfg["version"] / "pilot"
    index = generate_cohort(subjects, cfg, tmp_path, pilot, workers=1)
    metas = []
    for row in index.to_dict("records"):
        if row["status"] == "written" and row["family"] != "metadata":
            metas.append(_build_sample((pilot, tmp_path / "derived/cache" / cfg["version"], row)))
    training = tmp_path / "derived/cache" / cfg["version"]
    (training / "manifest.json").write_text(
        json.dumps({"schema": "medtamper.cache/1", "samples": metas})
    )
    monkeypatch.setattr(sys, "argv", ["check_delta_against_pilot"])
    assert checker.main() == 0
    assert checker.check() == {"recipes": 10, "reconstructions": 9}
    recipe_file = root / "samples/msd/mri1/noise/recipe.json"
    recipe_file.write_bytes(b"different")
    assert checker.main() == 1


def test_layout_guards(source: tuple) -> None:
    vol = copy.deepcopy(source[0])
    if vol.ct:
        vol.datasets[0].RescaleSlope = 2
        with pytest.raises(DeltaError, match="slope"):
            training_image(vol)
    else:
        vol.data[0, 0, 0, 0] = np.nan
        with pytest.raises(DeltaError, match="finite"):
            training_image(vol)


def test_full_subject_preparation(tmp_path: Path) -> None:
    pd.DataFrame(columns=["series_uid"]).to_parquet(tmp_path / "lidc_nodules_v1.parquet")
    pd.DataFrame(columns=["series_uid"]).to_parquet(tmp_path / "lidc_annotations_v1.parquet")
    pd.DataFrame(
        [dict(case_id="mri", image_rel="mri.nii.gz", label_rel="label.nii.gz")]
    ).to_parquet(tmp_path / "msd_cases_v1.parquet")
    pd.DataFrame(
        [
            dict(patient_id="ct", series_uid="b", n_slices=20, has_gaps=False, rel_dir="b"),
            dict(patient_id="ct", series_uid="a", n_slices=20, has_gaps=False, rel_dir="a"),
            dict(patient_id="ct", series_uid="c", n_slices=30, has_gaps=True, rel_dir="c"),
            dict(patient_id="ct_gap", series_uid="d", n_slices=10, has_gaps=True, rel_dir="d"),
        ]
    ).to_parquet(tmp_path / "lidc_series_v1.parquet")
    selection = pd.DataFrame(
        [
            dict(dataset="lidc", id="ct", split="train"),
            dict(dataset="lidc", id="ct_gap", split="test"),
            dict(dataset="msd", id="mri", split="val"),
        ]
    )
    subjects = prepare_subjects(selection, tmp_path, "v1")
    assert [s["source_id"] for s in subjects] == ["a", "d", "mri"]
    assert subjects[2]["label_rel"] == "label.nii.gz"
    assert len(prepare_subjects(selection, tmp_path, "v1", split="val")) == 1
    explicit = pd.DataFrame(
        [dict(dataset="lidc", subject_id="ct", split="train", source_id="b", source_rel="b")]
    )
    assert prepare_subjects(explicit, tmp_path, "v1")[0]["source_id"] == "b"


def test_worker_count_and_incremental_selection(tmp_path: Path, cfg: dict) -> None:
    synthetic.make_mri(tmp_path / "mri.nii.gz")
    subjects = [
        dict(
            dataset="msd",
            subject_id=sid,
            source_id=sid,
            source_rel="mri.nii.gz",
            label_rel="label.nii.gz",
            split=split,
        )
        for sid, split in (("mri1", "train"), ("mri2", "val"))
    ]
    parallel = build.build_delta_cache(subjects, cfg, tmp_path, tmp_path / "parallel", workers=2)
    build.build_delta_cache(subjects[:1], cfg, tmp_path, tmp_path / "serial")
    serial = build.build_delta_cache(subjects[1:], cfg, tmp_path, tmp_path / "serial")
    assert parallel == serial
    assert len(DeltaCache(tmp_path / "serial").subjects) == 2


def test_failed_subject_does_not_block_others(
    tmp_path: Path, cfg: dict, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    synthetic.make_mri(tmp_path / "mri.nii.gz")
    subjects = [
        dict(
            dataset="msd",
            subject_id=sid,
            source_id=sid,
            source_rel="mri.nii.gz",
            label_rel="label.nii.gz",
            split="train",
        )
        for sid in ("mri1", "mri2", "mri3")
    ]
    original = build._source

    def source(subject: dict, root: Path) -> Any:
        if subject["subject_id"] == "mri1":
            raise MemoryError("injected allocation failure")
        return original(subject, root)

    monkeypatch.setattr(build, "_source", source)
    output = tmp_path / "delta"
    with caplog.at_level(logging.ERROR), pytest.raises(DeltaError, match="1 subject") as info:
        build.build_delta_cache(subjects, cfg, tmp_path, output)
    assert "msd/mri1" in str(info.value) and "injected allocation failure" in str(info.value)
    assert any("Failed msd/mri1" in r.getMessage() for r in caplog.records)
    partial = json.loads((output / "manifest.partial.json").read_text())
    assert [s["subject_key"] for s in partial["subjects"]] == ["msd/mri2", "msd/mri3"]
    monkeypatch.setattr(build, "_source", original)
    manifest = build.build_delta_cache(subjects, cfg, tmp_path, output)
    assert [s["subject_key"] for s in manifest["subjects"]] == ["msd/mri1", "msd/mri2", "msd/mri3"]
    assert not (output / "manifest.partial.json").exists()


def test_lazy_reads_only_requested_slices() -> None:
    from medtamper.delta.reader import DeltaSample

    clean = np.zeros((10, 7, 9), dtype=np.int16)
    recipe = {"effects": {"slice_ops": []}}
    delta = encode(clean, clean.copy(), np.zeros(clean.shape, dtype=np.uint8), recipe)
    calls = []

    class TrackedClean:
        shape = clean.shape
        ndim = clean.ndim
        dtype = clean.dtype

        def __len__(self) -> int:
            return len(clean)

        def __getitem__(self, index: Any) -> Any:
            calls.append(index.tolist())
            return clean[index]

    sample = DeltaSample(TrackedClean(), delta, {"shape": list(clean.shape), "split": "test"})
    np.testing.assert_array_equal(sample.image[[9, 0, 9]], clean[[9, 0, 9]])
    np.testing.assert_array_equal(sample.mask[[9, 0, 9]], np.zeros((3, 7, 9), dtype=np.uint8))
    assert calls == [[9, 0, 9]]


def test_invalid_delta_and_reconstruction_digest() -> None:
    from medtamper.delta.reader import DeltaSample

    clean = np.zeros((5, 7, 9), dtype=np.int16)
    recipe = {"effects": {"slice_ops": []}}
    delta = encode(clean, clean, np.zeros(clean.shape, dtype=np.uint8), recipe)
    for key, value in (
        ("index_map", np.array([-1], dtype=np.int32)),
        ("mask_box", np.array([0, 6, 0, 7, 0, 9], dtype=np.int64)),
        ("override_values", np.array([], dtype=np.float32)),
    ):
        with pytest.raises(DeltaError):
            validate(clean, {**delta, key: value})
    sample = DeltaSample(
        clean,
        delta,
        {
            "shape": list(clean.shape),
            "split": "test",
            "image_sha256": "wrong",
            "mask_sha256": "wrong",
        },
    )
    with pytest.raises(DeltaError, match="hash mismatch"):
        sample.reconstruct()
    with pytest.raises(DeltaError, match="Unknown slice operation"):
        index_map(5, {"effects": {"slice_ops": [{"op": "unknown", "source_positions": []}]}})


def test_skips_are_explicit_and_resume(
    source: tuple, cfg: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg["copy_move"]["side_mm"] = [1000, 1000]
    row, recipe, result = make_sample(*source[:1], source[2], "copy_move", cfg, source[1])
    assert row["status"] == "skipped" and row["skip_reason"]
    assert recipe is None and result is None
    manifest = build.build_delta_cache([source[2]], cfg, tmp_path, tmp_path / "delta")
    skipped = manifest["subjects"][0]["skipped"]
    assert any(r["family"] == "copy_move" and r["skip_reason"] for r in skipped)
    monkeypatch.setattr(build, "_source", lambda *_: pytest.fail("Resume reread skipped subject"))
    assert build.build_delta_cache([source[2]], cfg, tmp_path, tmp_path / "delta") == manifest


def test_storage_sizes(source: tuple, cfg: dict, tmp_path: Path) -> None:
    subject = {**source[2], **{k: v for k, v in source[1].items() if k != "label"}}
    output = tmp_path / "delta"
    manifest = build.build_delta_cache([subject], cfg, tmp_path, output)
    clean_bytes = (
        (output / "subjects" / subject["dataset"] / subject["subject_id"] / "clean.npy")
        .stat()
        .st_size
    )
    print(f"\n{subject['dataset']} clean.npy: {clean_bytes} bytes")
    sizes = []
    for row in manifest["samples"]:
        folder = output / "samples" / row["sample_id"]
        size = (folder / "delta.npz").stat().st_size
        total = sum(file.stat().st_size for file in folder.iterdir())
        sizes.append((size, total))
        print(f"{subject['dataset']} {row['family']}: delta.npz={size}, sample files={total} bytes")
    assert all(size < clean_bytes for size, _ in sizes)
    print(
        f"{subject['dataset']} mean delta.npz={sum(s[0] for s in sizes) / len(sizes):.1f}, "
        f"mean sample files={sum(s[1] for s in sizes) / len(sizes):.1f} bytes"
    )
