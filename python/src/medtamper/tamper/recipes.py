"""Canonical recipes, sample seeds, atomic sample writing, and replay checks.

The configuration digest hashes sorted, compact JSON of parsed TOML, UTF-8
encoded (no trailing newline). Thus comments and TOML key order have no effect.
Recipe output hashes exclude recipe.json to avoid a self-referential digest.
"""

import hashlib
import importlib.metadata
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from medtamper.tamper.families import REGISTRY
from medtamper.tamper.io import write_mask, write_volume
from medtamper.tamper.types import FamilyResult, Skip, TamperError, Volume

_MAY_LEAVE_VOXELS_UNCHANGED = frozenset({"clean", "metadata", "slice_delete"})


def canonical(value: Any) -> bytes:
    """Canonical configuration representation with finite JSON numbers only."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(raw: bytes) -> str:
    """SHA256 of bytes."""
    return hashlib.sha256(raw).hexdigest()


def array_digest(vol: Volume) -> str:
    """Hash source stored CT bytes in z,y,x order, or MRI voxel bytes in C order."""
    return digest((vol.stored if vol.ct else vol.data).tobytes(order="C"))


def sample_seed(seed: int, dataset: str, subject_id: str, family: str) -> int:
    """Stable independent seed, insensitive to scheduling and traversal order."""
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{dataset}:{subject_id}:{family}".encode()).digest()[:8], "big"
    )


def software_versions() -> dict[str, str]:
    """Versions recorded in recipes and the cohort manifest."""
    return {
        key: importlib.metadata.version(package)
        for key, package in (
            ("medtamper", "medtamper"),
            ("numpy", "numpy"),
            ("scipy", "scipy"),
            ("skimage", "scikit-image"),
            ("pydicom", "pydicom"),
            ("nibabel", "nibabel"),
        )
    }


def file_hashes(path: Path) -> dict[str, str]:
    """Hash all output files with portable relative paths, excluding the recipe."""

    def hash_file(file: Path) -> str:
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    return {
        p.relative_to(path).as_posix(): hash_file(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and p != path / "recipe.json"
    }


def write_result(result: FamilyResult, path: Path, level: int) -> dict[str, str]:
    """Serialize data and masks through the shared writers and return byte hashes."""
    write_volume(result.volume, path, level)
    for name in ("mask_region", "mask_changed"):
        write_mask(getattr(result, name), result.volume.affine, path / f"{name}.nii.gz", level)
    return file_hashes(path)


def regenerate(recipe: dict[str, Any], source: Volume) -> FamilyResult:
    """Reproduce arrays solely from saved parameters after source validation."""
    if recipe["schema"] != "medtamper.recipe/0.1":
        raise TamperError("Unsupported recipe schema")
    if array_digest(source) != recipe["source"]["input_sha256"]:
        raise TamperError("Source voxel hash differs from recipe")
    if recipe["family"] not in REGISTRY:
        raise TamperError("Unregistered recipe family")
    return REGISTRY[recipe["family"]][1](
        source, recipe["params"], {"sample_id": recipe["sample_id"]}
    )


def make_sample(
    vol: Volume,
    subject: dict[str, Any],
    family: str,
    cfg: dict[str, Any],
    ctx: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None, FamilyResult | None]:
    """Construct a sample without I/O; output file hashes are supplied by its writer."""
    dataset, subject_id = subject["dataset"], subject["subject_id"]
    sample_id = f"{dataset}/{subject_id}/{family}"
    seed = sample_seed(cfg["seed"], dataset, subject_id, family)
    context = {**ctx, "sample_id": sample_id}
    sampler, apply = REGISTRY[family]
    params = sampler(np.random.default_rng(seed), vol, context, cfg[family])
    row = dict(
        sample_id=sample_id,
        dataset=dataset,
        subject_id=subject_id,
        split=subject["split"],
        family=family,
        sub_kind=None,
        held_out=family in cfg["held_out_families"],
        status="skipped",
        skip_reason="",
        n_region_voxels=0,
        n_changed_voxels=0,
        recipe_sha256="",
    )
    if isinstance(params, Skip):
        row["skip_reason"] = params.reason
        return row, None, None
    result = apply(vol, params, context)
    if family not in _MAY_LEAVE_VOXELS_UNCHANGED and not result.mask_changed.any():
        # A sample labelled tampered whose voxels are all unchanged would corrupt labels.
        row["skip_reason"] = "Sampled parameters changed no voxel"
        return row, None, None
    row.update(
        sub_kind=params.get("sub_kind"),
        n_region_voxels=int(result.mask_region.sum()),
        n_changed_voxels=int(result.mask_changed.sum()),
        status="written",
    )
    recipe = dict(
        schema="medtamper.recipe/0.1",
        sample_id=sample_id,
        dataset=dataset,
        subject_id=subject_id,
        source={
            "series_uid" if dataset == "lidc" else "case_id": subject["source_id"],
            "rel_path": subject["source_rel"],
            "input_sha256": array_digest(vol),
        },
        split=subject["split"],
        family=family,
        sub_kind=row["sub_kind"],
        held_out=row["held_out"],
        seed=seed,
        params=params,
        effects={
            "n_region_voxels": row["n_region_voxels"],
            "n_changed_voxels": row["n_changed_voxels"],
            "n_clipped": result.n_clipped,
            "affected_positions": result.affected_positions,
            "slice_ops": result.slice_ops,
            "meta_changes": result.meta_changes,
        },
        software=software_versions(),
        config_sha256=digest(canonical(cfg)),
    )
    return row, recipe, result


def generate_sample(
    vol: Volume,
    subject: dict[str, Any],
    family: str,
    cfg: dict[str, Any],
    ctx: dict[str, Any],
    destination: Path,
) -> dict[str, Any]:
    """Sample once, persist a recipe atomically, or return an explicit skipped row."""
    row, recipe, result = make_sample(vol, subject, family, cfg, ctx)
    if recipe is None or result is None:
        return row
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{family}-", dir=destination.parent))
    try:
        recipe["outputs"] = write_result(result, temp, cfg["write"]["gzip_level"])
        raw = (json.dumps(recipe, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        (temp / "recipe.json").write_bytes(raw)
        temp.rename(destination)
        row["recipe_sha256"] = digest(raw)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return row


def resample_matches(
    recipe: dict[str, Any], source: Volume, ctx: dict[str, Any], cfg: dict[str, Any]
) -> bool:
    """Re-derive the seed and parameters from config alone and compare with the recipe."""
    dataset, subject_id, family = recipe["dataset"], recipe["subject_id"], recipe["family"]
    seed = sample_seed(cfg["seed"], dataset, subject_id, family)
    if seed != recipe["seed"]:
        return False
    params = REGISTRY[family][0](
        np.random.default_rng(seed), source, {**ctx, "sample_id": recipe["sample_id"]}, cfg[family]
    )
    return not isinstance(params, Skip) and canonical(params) == canonical(recipe["params"])


def verify_sample(recipe: dict[str, Any], source: Volume, cache: Path, level: int) -> list[str]:
    """Replay into cache, compare every file digest, and always remove temporary output."""
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="verify-", dir=cache) as temp:
        actual = write_result(regenerate(recipe, source), Path(temp), level)
    expected = recipe["outputs"]
    return [
        f"{recipe['sample_id']}/{name}"
        for name in sorted(set(actual) | set(expected))
        if actual.get(name) != expected.get(name)
    ]
