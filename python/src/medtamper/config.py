"""Resolve repository configuration and external artifact locations."""

import math
import os
import tomllib
from datetime import UTC
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

DataKind = Literal["raw", "derived", "experiments", "checkpoints", "logs", "cache"]
_KINDS = ("raw", "derived", "experiments", "checkpoints", "logs", "cache")


class ConfigError(RuntimeError):
    """Configuration is missing, unreadable, or invalid."""


def repo_root(start: Path | None = None) -> Path:
    """Walk upward from this module (or a test location) to storage configuration."""
    origin = (start if start is not None else Path(__file__)).resolve()
    if origin.is_file():
        origin = origin.parent
    for candidate in (origin, *origin.parents):
        if (candidate / "configs" / "storage.toml").is_file():
            return candidate
    raise ConfigError(f"No configs/storage.toml found above {origin}")


def load_toml(path: str | Path) -> dict[str, Any]:
    """Load TOML and preserve the underlying failure as a configuration error."""
    try:
        with Path(path).open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Cannot load configuration {path}: {exc}") from exc


def _storage(root: Path | None) -> dict[str, Any]:
    base = root if root is not None else repo_root()
    for name in ("storage.local.toml", "storage.toml"):
        path = base / "configs" / name
        if path.is_file():
            storage = load_toml(path).get("storage")
            if not isinstance(storage, dict):
                raise ConfigError(f"Missing [storage] table in {path}")
            return storage
    raise ConfigError(f"No storage configuration found in {base / 'configs'}")


def data_root(root: Path | None = None) -> Path:
    """Resolve environment override, then local config, then default config."""
    override = os.environ.get("MEDTAMPER_DATA_ROOT")
    if override:
        return Path(override)
    configured = _storage(root).get("data_root")
    if not isinstance(configured, str) or not configured.strip():
        raise ConfigError("storage.data_root must be a nonempty path string")
    return Path(configured)


def data_dir(kind: DataKind, root: Path | None = None) -> Path:
    """Return a configured artifact subdirectory without creating it."""
    if kind not in _KINDS:
        raise ConfigError(f"Unknown data directory kind: {kind}")
    storage = _storage(root)
    subdirs = storage.get("subdirs", {})
    if not isinstance(subdirs, dict):
        raise ConfigError("storage.subdirs must be a table")
    subdir = subdirs.get(kind, kind)
    if not isinstance(subdir, str) or not subdir.strip():
        raise ConfigError(f"storage.subdirs.{kind} must be a nonempty relative path")
    relative = Path(subdir)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ConfigError(f"storage.subdirs.{kind} must stay within data_root")
    return data_root(root) / relative


def data_config(root: Path | None = None) -> dict[str, Any]:
    """Load validated metadata settings, resolving paths without creating directories.

    ``root`` selects a repository root, including its storage configuration.
    """
    base = (root if root is not None else repo_root()).resolve()
    cfg = load_toml(base / "configs" / "data.toml")
    required = {
        "lidc": ("dicom_root", "xml_zip", "tcia_listing_glob", "hash_index"),
        "msd": ("root",),
        "metadata": ("out_dir", "version"),
        "nodules": ("cluster_distance_mm",),
        "splits": (
            "version",
            "seed",
            "fractions",
            "out_dir",
            "force_test_file",
            "msd_near_duplicate_r",
            "msd_longitudinal_r",
            "msd_longitudinal_max_gap",
            "msd_longitudinal_min_dice",
        ),
    }
    for section, keys in required.items():
        if not isinstance(cfg.get(section), dict):
            raise ConfigError(f"Missing [{section}] table")
        for key in keys:
            if key not in cfg[section]:
                raise ConfigError(f"Missing {section}.{key}")
    fractions = cfg["splits"]["fractions"]
    if (
        not isinstance(fractions, dict)
        or set(fractions) != {"train", "val", "test"}
        or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
            for v in fractions.values()
        )
        or not math.isclose(sum(fractions.values()), 1.0, rel_tol=0, abs_tol=1e-9)
    ):
        raise ConfigError("splits.fractions must contain train/val/test and sum to 1")
    for section in ("metadata", "splits"):
        if not isinstance(cfg[section]["version"], str) or not cfg[section]["version"]:
            raise ConfigError(f"{section}.version must be a nonempty string")
        if Path(cfg[section]["version"]).name != cfg[section]["version"]:
            raise ConfigError(f"{section}.version must be a filename component")
    if not isinstance(cfg["splits"]["seed"], int) or cfg["splits"]["seed"] < 0:
        raise ConfigError("splits.seed must be a nonnegative integer")
    for section, key, lower, upper in (
        ("nodules", "cluster_distance_mm", 0, math.inf),
        ("splits", "msd_near_duplicate_r", -1, 1),
        ("splits", "msd_longitudinal_r", -1, 1),
        ("splits", "msd_longitudinal_max_gap", 0, math.inf),
        ("splits", "msd_longitudinal_min_dice", 0, 1),
    ):
        value = cfg[section][key]
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not lower <= value <= upper
        ):
            raise ConfigError(f"Invalid {section}.{key}")
    splits = cfg["splits"]
    if not isinstance(splits["msd_longitudinal_max_gap"], int):
        raise ConfigError("splits.msd_longitudinal_max_gap must be an integer")
    if splits["msd_longitudinal_r"] > splits["msd_near_duplicate_r"]:
        raise ConfigError("MSD link thresholds must satisfy longitudinal <= near")
    artifact_root = data_root(base).resolve()
    for section, keys in {
        "lidc": required["lidc"],
        "msd": ("root",),
        "metadata": ("out_dir",),
        "splits": ("out_dir", "force_test_file"),
    }.items():
        anchor = base if section == "splits" else artifact_root
        for key in keys:
            value = cfg[section][key]
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{section}.{key} must be a nonempty relative path")
            relative = Path(value)
            if relative.is_absolute() or relative.drive or ".." in relative.parts:
                raise ConfigError(f"{section}.{key} must stay within its root")
            cfg[section][key] = anchor / relative
    cfg["data_root"] = artifact_root
    return cfg


def predict_config(root: Path | None = None) -> dict[str, Any]:
    """Load strictly validated split prediction and volumetric metric settings."""
    import re

    from medtamper.tamper.families import REGISTRY

    cfg = load_toml((root if root is not None else repo_root()) / "configs" / "predict.toml")
    keys = {
        "version",
        "output_dir",
        "batch_size",
        "pixel_threshold",
        "pixel_threshold_grid",
        "pixel_threshold_families",
        "region_thresholds",
        "region_min_voxels",
        "region_families",
        "hd95_families",
    }
    if set(cfg) != keys:
        raise ConfigError("Unexpected or missing prediction keys")
    if not isinstance(cfg["version"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["version"]):
        raise ConfigError("Unsafe prediction version")
    value = cfg["output_dir"]
    if (
        not isinstance(value, str)
        or not value
        or Path(value).is_absolute()
        or Path(value).drive
        or any(p in ("", ".", "..") for p in value.split("/"))
        or any(c in value for c in '\\:<>"|?*')
    ):
        raise ConfigError("output_dir must be a safe relative path")
    for key in ("batch_size", "region_min_voxels"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ConfigError(f"{key} must be an integer >= 1")
    levels = cfg["region_thresholds"]
    if (
        not isinstance(levels, list)
        or not levels
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 < v < 1 for v in levels)
        or any(a >= b for a, b in pairwise(levels))
    ):
        raise ConfigError("region_thresholds must be strictly increasing in (0, 1)")
    value = cfg["pixel_threshold"]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
        raise ConfigError("pixel_threshold must be finite in (0, 1)")
    grid = cfg["pixel_threshold_grid"]
    if (
        not isinstance(grid, list)
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 < v < 1 for v in grid)
        or any(a >= b for a, b in pairwise(grid))
        or value not in grid
    ):
        raise ConfigError(
            "pixel_threshold_grid must be strictly increasing in (0, 1) and contain pixel_threshold"
        )
    for key in ("region_families", "hd95_families", "pixel_threshold_families"):
        values = cfg[key]
        if (
            not isinstance(values, list)
            or any(not isinstance(v, str) or v not in REGISTRY for v in values)
            or len(set(values)) != len(values)
        ):
            raise ConfigError(f"{key} must contain unique known families")
    if not cfg["pixel_threshold_families"]:
        raise ConfigError("pixel_threshold_families must not be empty")
    return cfg


def calibration_config(root: Path | None = None) -> dict[str, Any]:
    """Load strict, deterministic validation calibration settings."""
    import re

    base = root if root is not None else repo_root()
    cfg = load_toml(base / "configs" / "calibration.toml")
    keys = {
        "version",
        "methods",
        "primary",
        "temperature_bounds",
        "platt_slope_bounds",
        "platt_intercept_bounds",
        "aggregator",
        "k",
        "report_k",
        "fpr_max",
        "fnr_max",
        "ece_bins",
    }
    if set(cfg) != keys:
        raise ConfigError("Unexpected or missing calibration keys")
    if not isinstance(cfg["version"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["version"]):
        raise ConfigError("Unsafe calibration version")
    methods = cfg["methods"]
    if (
        not isinstance(methods, list)
        or not methods
        or any(m not in ("none", "temperature", "platt", "isotonic") for m in methods)
        or len(set(methods)) != len(methods)
        or cfg["primary"] not in methods
    ):
        raise ConfigError("Invalid calibration methods or primary")
    for key, positive in (
        ("temperature_bounds", True),
        ("platt_slope_bounds", True),
        ("platt_intercept_bounds", False),
    ):
        bounds = cfg[key]
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
            or not bounds[0] < bounds[1]
            or (positive and not bounds[0] > 0)
        ):
            raise ConfigError(f"Invalid {key}")
    for key, minimum in (("k", 1), ("ece_bins", 2)):
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ConfigError(f"Invalid {key}")
    report_k = cfg["report_k"]
    if (
        cfg["aggregator"] != "topk_mean"
        or not isinstance(report_k, list)
        or any(type(k) is not int or k < 1 for k in report_k)
        or len(set(report_k)) != len(report_k)
        or not {1, cfg["k"]} <= set(report_k)
    ):
        raise ConfigError("Require unique report_k including 1 and primary k, and topk_mean")
    for key in ("fpr_max", "fnr_max"):
        if (
            type(cfg[key]) not in (int, float)
            or not math.isfinite(cfg[key])
            or not 0 < cfg[key] < 1
        ):
            raise ConfigError(f"Invalid {key}")
    return cfg


def trust_sim_config(root: Path | None = None) -> dict[str, Any]:
    """Load strict trust simulation settings without creating any artifacts."""
    import re
    from datetime import datetime

    from medtamper.trust_sim.scenarios import SCENARIOS

    base = (root if root is not None else repo_root()).resolve()
    cfg = load_toml(base / "configs" / "trust_sim.toml")
    required = {
        "version",
        "out_dir",
        "verifier",
        "workers",
        "not_before",
        "expired_not_after",
        "modality",
        "scenarios",
    }
    if set(cfg) != required:
        raise ConfigError(f"Trust simulation keys must be {sorted(required)}")
    for key in ("version", "out_dir", "verifier"):
        value = cfg[key]
        if (
            not isinstance(value, str)
            or not value.strip()
            or Path(value).is_absolute()
            or Path(value).drive
            or any(part in ("", ".", "..") for part in value.split("/"))
            or any(c in value for c in '\\:<>"|?*')
            or (key == "version" and "/" in value)
        ):
            raise ConfigError(f"{key} must be a safe relative path")
    if type(cfg["workers"]) is not int or cfg["workers"] < 1:
        raise ConfigError("workers must be an integer >= 1")
    if cfg["modality"] != {"lidc": "CT", "msd": "MR"}:
        raise ConfigError("modality must map lidc to CT and msd to MR")
    if cfg["scenarios"] != list(SCENARIOS):
        raise ConfigError("scenarios must contain all eleven names in table order")
    dates = {}
    for key in ("not_before", "expired_not_after"):
        value = cfg[key]
        if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})", value
        ):
            raise ConfigError(f"{key} must be an RFC 3339 timestamp")
        try:
            dates[key] = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ConfigError(f"Invalid {key}: {value}") from exc
    if not dates["not_before"] <= dates["expired_not_after"] < datetime.now(UTC):
        raise ConfigError("Require not_before <= expired_not_after < now")
    return cfg


def trust_sim_full_config(root: Path | None = None) -> dict[str, Any]:
    """Load strict trust simulation settings without creating any artifacts."""
    import re
    from datetime import datetime

    from medtamper.trust_sim.scenarios import SCENARIOS

    base = (root if root is not None else repo_root()).resolve()
    cfg = load_toml(base / "configs" / "trust_sim_full.toml")
    required = {
        "version",
        "out_dir",
        "verifier",
        "verifier_threads",
        "not_before",
        "expired_not_after",
        "modality",
        "scenarios",
        "split",
        "min_free_gb",
    }
    if set(cfg) != required:
        raise ConfigError(f"Trust simulation keys must be {sorted(required)}")
    for key in ("version", "out_dir", "verifier"):
        value = cfg[key]
        if (
            not isinstance(value, str)
            or not value.strip()
            or Path(value).is_absolute()
            or Path(value).drive
            or any(part in ("", ".", "..") for part in value.split("/"))
            or any(c in value for c in '\\:<>"|?*')
            or (key == "version" and "/" in value)
        ):
            raise ConfigError(f"{key} must be a safe relative path")
    if type(cfg["verifier_threads"]) is not int or cfg["verifier_threads"] < 1:
        raise ConfigError("verifier_threads must be an integer >= 1")
    if cfg["modality"] != {"lidc": "CT", "msd": "MR"}:
        raise ConfigError("modality must map lidc to CT and msd to MR")
    if cfg["scenarios"] != list(SCENARIOS):
        raise ConfigError("scenarios must contain all eleven names in table order")
    if cfg["version"] != "v2" or cfg["split"] != "test":
        raise ConfigError("Full trust simulation requires version v2 and test split")
    if (
        type(cfg["min_free_gb"]) not in (int, float)
        or not math.isfinite(cfg["min_free_gb"])
        or cfg["min_free_gb"] < 0
    ):
        raise ConfigError("min_free_gb must be finite and nonnegative")
    dates = {}
    for key in ("not_before", "expired_not_after"):
        value = cfg[key]
        if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})", value
        ):
            raise ConfigError(f"{key} must be an RFC 3339 timestamp")
        try:
            dates[key] = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ConfigError(f"Invalid {key}: {value}") from exc
    if not dates["not_before"] <= dates["expired_not_after"] < datetime.now(UTC):
        raise ConfigError("Require not_before <= expired_not_after < now")
    return cfg


def tamper_config(root: Path | None = None) -> dict[str, Any]:
    """Load tampering settings, validating required keys and safe relative paths."""
    from medtamper.tamper.families import REGISTRY

    base = root if root is not None else repo_root()
    cfg = load_toml(base / "configs" / "tamper.toml")
    required = {
        "pilot": ("counts", "csv", "max_slices"),
        "write": ("gzip_level",),
        "clean": (),
        "copy_move": ("side_mm", "depth_slices", "max_attempts"),
        "noise": (
            "radius_mm",
            "depth_slices",
            "sigma_factor",
            "feather_vox_choices",
            "max_attempts",
        ),
        "intensity": (
            "radius_mm",
            "depth_slices",
            "ct_shift",
            "mri_shift",
            "contrast_low",
            "contrast_high",
            "feather_vox_choices",
            "max_attempts",
        ),
        "lesion_insertion": (
            "ct_radius_mm",
            "mri_radius_mm",
            "target_hu",
            "texture_std_hu",
            "min_dist_from_nodule_mm",
            "min_tumour_distance_vox",
            "min_lung_voxels",
            "feather_vox_choices",
            "max_attempts",
        ),
        "inpaint": (
            "ct_radius_mm",
            "mri_radius_mm",
            "depth_slices",
            "feather_vox_choices",
            "max_attempts",
        ),
        "lesion_removal": ("dilate_px", "dilate_vox", "max_region_voxels"),
        "slice_delete": ("k", "margin"),
        "slice_duplicate": (),
        "slice_reorder": ("distance",),
        "slice_substitute": ("distance",),
        "metadata": ("spacing_low", "spacing_high", "translation_mm"),
    }
    for key in ("version", "seed", "cohort_seed", "out_dir", "held_out_families"):
        if key not in cfg:
            raise ConfigError(f"Missing {key}")
    version = cfg["version"]
    if (
        not isinstance(version, str)
        or not version
        or version in (".", "..")
        or any(c in version for c in '/\\:<>"|?*')
    ):
        raise ConfigError("version must be a filename component")
    for key in ("seed", "cohort_seed"):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ConfigError(f"{key} must be a nonnegative integer")
    held = cfg["held_out_families"]
    if not isinstance(held, list) or any(not isinstance(x, str) or x not in REGISTRY for x in held):
        raise ConfigError("held_out_families must be registered families")
    if not {"inpaint", "lesion_removal"} <= set(held):
        raise ConfigError("Inpainting families must be held out")
    for section, keys in required.items():
        table = cfg.get(section)
        if not isinstance(table, dict) or any(key not in table for key in keys):
            raise ConfigError(f"Missing table or keys in {section}")
        if section in REGISTRY:
            for key, value in table.items():
                integer_keys = {
                    "max_attempts",
                    "min_lung_voxels",
                    "min_tumour_distance_vox",
                    "dilate_px",
                    "dilate_vox",
                    "max_region_voxels",
                    "margin",
                }
                scalar_keys = integer_keys | {"min_dist_from_nodule_mm"}
                if key in scalar_keys:
                    if (
                        type(value) not in (int, float)
                        or not math.isfinite(value)
                        or value < 0
                        or (key in integer_keys and type(value) is not int)
                    ):
                        raise ConfigError(f"Invalid scalar {section}.{key}")
                elif not isinstance(value, list):
                    raise ConfigError(f"{section}.{key} must be a range or choices list")
                if isinstance(value, list):
                    if (
                        not value
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
                        or (
                            key != "feather_vox_choices"
                            and (len(value) != 2 or value[0] > value[1])
                        )
                    ):
                        raise ConfigError(f"Invalid range {section}.{key}")
                    if key != "target_hu" and any(v < 0 for v in value):
                        raise ConfigError(f"Negative range {section}.{key}")
                    if key in ("depth_slices", "k", "distance", "feather_vox_choices") and any(
                        type(v) is not int for v in value
                    ):
                        raise ConfigError(f"{section}.{key} must contain integers")
                    if key != "feather_vox_choices" and key != "target_hu" and value[0] <= 0:
                        raise ConfigError(f"{section}.{key} must be positive")
                elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ConfigError(f"Invalid {section}.{key}")
            if "max_attempts" in table and (
                type(table["max_attempts"]) is not int or table["max_attempts"] <= 0
            ):
                raise ConfigError(f"{section}.max_attempts must be a positive integer")
    if cfg["slice_delete"]["margin"] < 5:
        raise ConfigError("slice_delete.margin must protect at least five end slices")
    counts = cfg["pilot"]["counts"]
    if (
        not isinstance(counts, dict)
        or set(counts) != {"train", "val", "test"}
        or any(type(v) is not int or v < 0 for v in counts.values())
    ):
        raise ConfigError("pilot.counts must contain nonnegative train/val/test integers")
    for table, key, lo, hi in (("pilot", "max_slices", 1, math.inf), ("write", "gzip_level", 1, 9)):
        value = cfg[table][key]
        if type(value) is not int or not lo <= value <= hi:
            raise ConfigError(f"Invalid {table}.{key}")
    for value in (cfg["out_dir"], cfg["pilot"]["csv"]):
        if (
            not isinstance(value, str)
            or not value.strip()
            or Path(value).is_absolute()
            or Path(value).drive
            or ".." in Path(value).parts
            or "\\" in value
            or ":" in value
        ):
            raise ConfigError("Tamper paths must be safe relative paths")
    return cfg


def train_config(root: Path | None = None) -> dict[str, Any]:
    """Load strict localizer settings; paths remain relative to the external data root."""
    import re

    base = root if root is not None else repo_root()
    cfg = load_toml(base / "configs" / "train.toml")
    cfg.setdefault("cache_backend", "legacy")
    cfg.setdefault("delta_dir", "derived/delta")
    sections = {
        "model": {"features", "norm"},
        "loss": {"pixel_bce", "pixel_dice", "slice_weight", "epsilon"},
        "optim": {"lr", "weight_decay", "iterations", "batch_size"},
        "sampling": {"p_positive", "ct_crop"},
        "log": {"every"},
    }
    globals_ = {
        "seed",
        "cache_dir",
        "cache_backend",
        "delta_dir",
        "experiments_dir",
        "checkpoints_dir",
        "allow_tf32",
        "num_workers",
    }
    if set(cfg) - {"learning_curve", "matrix"} != globals_ | set(sections) | {"runs"}:
        raise ConfigError("Unexpected or missing training keys")
    for name, keys in sections.items():
        if not isinstance(cfg[name], dict) or set(cfg[name]) != keys:
            raise ConfigError(f"Invalid [{name}] keys")
    if cfg["cache_backend"] not in ("legacy", "delta"):
        raise ConfigError("cache_backend must be legacy or delta")
    for name in ("cache_dir", "delta_dir", "experiments_dir", "checkpoints_dir"):
        value = cfg[name]
        if (
            not isinstance(value, str)
            or not value
            or any(p in ("", ".", "..") for p in value.split("/"))
            or any(c in value for c in '\\:<>"|?*')
            or Path(value).is_absolute()
            or Path(value).drive
        ):
            raise ConfigError(f"Unsafe {name}")
    if type(cfg["allow_tf32"]) is not bool:
        raise ConfigError("allow_tf32 must be boolean")
    integers = [
        (cfg, "seed", 0),
        (cfg, "num_workers", 0),
        (cfg["optim"], "iterations", 1),
        (cfg["optim"], "batch_size", 1),
        (cfg["sampling"], "ct_crop", 16),
        (cfg["log"], "every", 1),
    ]
    for table, key, minimum in integers:
        if type(table[key]) is not int or table[key] < minimum:
            raise ConfigError(f"{key} must be an integer >= {minimum}")
    if cfg["seed"] >= 2**32 or cfg["sampling"]["ct_crop"] % 16:
        raise ConfigError("Require seed < 2**32 and ct_crop divisible by 16")
    if "learning_curve" in cfg:
        curve = cfg["learning_curve"]
        if not isinstance(curve, dict) or set(curve) != {
            "eval_at",
            "subjects_per_modality",
            "seed",
        }:
            raise ConfigError("Invalid learning_curve keys")
        steps = curve["eval_at"]
        if (
            not isinstance(steps, list)
            or not steps
            or any(type(v) is not int or not 1 <= v <= cfg["optim"]["iterations"] for v in steps)
            or steps != sorted(set(steps))
            or type(curve["subjects_per_modality"]) is not int
            or curve["subjects_per_modality"] < 1
            or type(curve["seed"]) is not int
            or not 0 <= curve["seed"] < 2**32
            or curve["seed"] == cfg["seed"]
        ):
            raise ConfigError("Invalid learning_curve settings")
    features = cfg["model"]["features"]
    if (
        not isinstance(features, list)
        or len(features) != 5
        or any(type(v) is not int or v < 1 for v in features)
        or cfg["model"]["norm"] not in ("batch", "group")
    ):
        raise ConfigError("Require five positive features and batch/group norm")
    for table, key, lower, upper, exclusive in (
        ("optim", "lr", 0, math.inf, True),
        ("optim", "weight_decay", 0, math.inf, False),
        ("loss", "epsilon", 0, 1, True),
        ("loss", "pixel_bce", 0, math.inf, False),
        ("loss", "pixel_dice", 0, math.inf, False),
        ("loss", "slice_weight", 0, math.inf, False),
        ("sampling", "p_positive", 0, 1, False),
    ):
        value = cfg[table][key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not lower <= value <= upper
            or (exclusive and value == lower)
        ):
            raise ConfigError(f"Invalid {table}.{key}")
    if not any(cfg["loss"][k] > 0 for k in ("pixel_bce", "pixel_dice", "slice_weight")):
        raise ConfigError("At least one loss weight must be positive")
    if not isinstance(cfg["runs"], dict) or not cfg["runs"]:
        raise ConfigError("Require nonempty runs")
    for name, run in cfg["runs"].items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ConfigError("Unsafe run name")
        required = {"pipeline", "modality", "slab"}
        if (
            not isinstance(run, dict)
            or not required <= set(run)
            or not set(run) <= required | {"ct_input", "pos_weight"}
        ):
            raise ConfigError(f"Invalid run {name}")
        if (
            type(run["slab"]) is not int
            or run["slab"] not in (1, 3, 5)
            or (run["pipeline"], run["modality"])
            not in (("branch", "ct"), ("branch", "mri"), ("naive", "both"))
        ):
            raise ConfigError(f"Inconsistent run {name}")
        if "ct_input" in run and (
            (run["pipeline"], run["modality"]) != ("branch", "ct")
            or run["ct_input"] not in ("hu1000", "windows", "hu1000_residual")
        ):
            raise ConfigError(f"Invalid ct_input for run {name}")
        weight = run.get("pos_weight", 1.0)
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 1:
            raise ConfigError(f"Invalid pos_weight for run {name}")
        run.setdefault("ct_input", "hu1000")
        run["pos_weight"] = float(weight)
    if "matrix" in cfg:
        _validate_matrix(cfg)
    return cfg


def _validate_matrix(cfg: dict[str, Any]) -> None:
    """Validate matrix jobs and modality budgets against the resolved training settings."""
    matrix = cfg["matrix"]
    if not isinstance(matrix, dict) or set(matrix) != {"runs", "seeds", "iterations"}:
        raise ConfigError("matrix keys must be runs, seeds and iterations")
    runs = matrix["runs"]
    if (
        not isinstance(runs, list)
        or not runs
        or any(not isinstance(name, str) or name not in cfg["runs"] for name in runs)
        or len(set(runs)) != len(runs)
    ):
        raise ConfigError("matrix.runs must contain nonempty unique existing run names")
    seeds = matrix["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ConfigError("matrix.seeds must contain unique integers in [0, 2**32)")
    if cfg.get("learning_curve", {}).get("seed") in seeds:
        raise ConfigError("matrix.seeds must not include learning_curve.seed")
    budgets = matrix["iterations"]
    modalities = {cfg["runs"][name]["modality"] for name in runs}
    if not isinstance(budgets, dict) or set(budgets) != modalities:
        raise ConfigError(
            "matrix.iterations must contain exactly the modalities used by matrix.runs"
        )
    for modality, budget in budgets.items():
        if type(budget) is not int or budget < 1:
            raise ConfigError(f"matrix.iterations.{modality} must be an integer >= 1")


_TRUST_KEYS = {
    "observations",
    "observations_sha256",
    "detector_methods",
    "fpr_max",
    "missing_scenario",
    "post_sign_scenario",
    "signed_after_tamper_scenario",
}


def _trust_evaluation(table: Any) -> dict[str, Any]:
    """Validate the optional E2/E6 trust-evaluation table."""
    if not isinstance(table, dict) or set(table) != _TRUST_KEYS:
        raise ConfigError("Unexpected or missing [trust] evaluation keys")
    path = table["observations"]
    if (
        not isinstance(path, str)
        or not path
        or any(p in ("", ".", "..") for p in path.split("/"))
        or any(c in path for c in '\\:<>"|?*')
        or Path(path).is_absolute()
        or Path(path).drive
    ):
        raise ConfigError("Unsafe [trust] observations path")
    digest = table["observations_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ConfigError("[trust] observations_sha256 must be 64 lowercase hex digits")
    methods = table["detector_methods"]
    if (
        not isinstance(methods, list)
        or not methods
        or len(set(methods)) != len(methods)
        or not set(methods) <= {"youden", "fpr"}
    ):
        raise ConfigError("[trust] detector_methods must be distinct values of youden, fpr")
    if type(table["fpr_max"]) not in (int, float) or not 0 < table["fpr_max"] < 1:
        raise ConfigError("[trust] fpr_max must be in (0, 1)")
    scenarios = [
        table[k] for k in ("missing_scenario", "post_sign_scenario", "signed_after_tamper_scenario")
    ]
    if any(not isinstance(s, str) or not s for s in scenarios) or len(set(scenarios)) != 3:
        raise ConfigError("[trust] scenario names must be distinct non-empty strings")
    return table


def evaluate_config(root: Path | None = None) -> dict[str, Any]:
    """Load strict evaluation settings; require frozen membership when a matrix exists.

    Configuration inspection is allowed before the training matrix is frozen. The
    evaluation driver separately requires a matrix with at least three seeds.
    """
    base = root if root is not None else repo_root()
    cfg = load_toml(base / "configs" / "evaluate.toml")
    keys = {
        "version",
        "split",
        "output_dir",
        "seed",
        "resamples",
        "confidence",
        "fp_per_scan",
        "coverages",
        "ece_bins",
        "removal_strata_voxels",
        "comparisons",
    }
    if set(cfg) - {"trust"} != keys:
        raise ConfigError("Unexpected or missing evaluation keys")
    if "trust" in cfg:
        cfg["trust"] = _trust_evaluation(cfg["trust"])
    for key in ("version", "output_dir"):
        value = cfg[key]
        if (
            not isinstance(value, str)
            or not value
            or any(p in ("", ".", "..") for p in value.split("/"))
            or any(c in value for c in '\\:<>"|?*')
            or Path(value).is_absolute()
            or Path(value).drive
            or (key == "version" and "/" in value)
        ):
            raise ConfigError(f"Unsafe evaluation {key}")
    if cfg["split"] not in ("val", "test"):
        raise ConfigError("Evaluation split must be val or test")
    for key, minimum in (("seed", 0), ("resamples", 1), ("ece_bins", 2)):
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ConfigError(f"Evaluation {key} must be an integer >= {minimum}")
    if type(cfg["confidence"]) not in (int, float) or not 0 < cfg["confidence"] < 1:
        raise ConfigError("Evaluation confidence must be in (0, 1)")
    for key in ("fp_per_scan", "coverages", "removal_strata_voxels"):
        values = cfg[key]
        if (
            not isinstance(values, list)
            or not values
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
            or any(a >= b for a, b in pairwise(values))
        ):
            raise ConfigError(f"Evaluation {key} must be finite and strictly increasing")
        if key == "removal_strata_voxels":
            if len(values) < 2 or values[0] != 0 or any(type(v) is not int for v in values):
                raise ConfigError("Removal strata must be integer edges starting at zero")
        elif any(v <= 0 or (key == "coverages" and v > 1) for v in values):
            raise ConfigError(f"Invalid evaluation {key}")
    training = train_config(base)
    comparisons = cfg["comparisons"]
    if not isinstance(comparisons, list) or not comparisons:
        raise ConfigError("Require evaluation comparisons")
    for row in comparisons:
        if not isinstance(row, dict) or set(row) != {"experiment", "a", "b", "modality"}:
            raise ConfigError("Invalid comparison keys")
        if row["experiment"] not in ("E3", "E4") or row["modality"] not in ("ct", "mri"):
            raise ConfigError("Invalid comparison experiment or modality")
        for side in ("a", "b"):
            name = row[side]
            if (
                not isinstance(name, str)
                or name not in training["runs"]
                or ("matrix" in training and name not in training["matrix"]["runs"])
            ):
                raise ConfigError(f"Unknown or non-matrix comparison run: {name}")
            modality = training["runs"][name]["modality"]
            if modality not in ("both", row["modality"]):
                raise ConfigError(f"Comparison modality mismatch: {name}")
        if training["runs"][row["b"]]["modality"] != row["modality"]:
            raise ConfigError("Comparison b must be a matching modality branch")
    return cfg
