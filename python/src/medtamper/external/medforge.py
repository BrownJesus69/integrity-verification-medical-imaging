"""MedForge-90K brain-MRI external set: verified index, image loading and naive 2D inference.

MedForge is 2D, lossy JPEG and multi-source. It is used for external evaluation only and
never for training. Only the single-channel naive 2D model can ingest it. Box masks mark
the edited region; they are not lesion outlines.
"""

import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from medtamper.config import ConfigError, load_toml, repo_root
from medtamper.data.cache import external_directory, safe_path, sha256, write_json
from medtamper.data.slabs import normalization_stats, normalize

SCHEMA = "medtamper.external-medforge/1"
KEYS = {
    "version",
    "raw_dir",
    "revision",
    "mapping",
    "mapping_sha256",
    "dataset",
    "out_dir",
    "expected_real",
    "expected_fake",
}
OPERATIONS = ("edit", "remove")
COLUMNS = (
    "sample_id",
    "kind",
    "label",
    "source",
    "editor",
    "operation",
    "disease",
    "image_path",
    "image_sha256",
    "mask_path",
    "mask_sha256",
    "width",
    "height",
)


class MedForgeError(RuntimeError):
    """MedForge configuration, integrity or inference failure."""


def _relative(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or any(p in ("", ".", "..") for p in value.split("/"))
        or any(c in value for c in '\\:<>"|?*')
        or Path(value).is_absolute()
    ):
        raise ConfigError(f"Unsafe MedForge {name}")
    return value


def _hex(value: Any, length: int, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ConfigError(f"MedForge {name} must be {length} lowercase hex digits")
    return value


def config(path: Path | None = None) -> dict[str, Any]:
    """Load configs/medforge.toml with strict keys."""
    cfg = load_toml(path if path is not None else repo_root() / "configs" / "medforge.toml")
    if set(cfg) != KEYS:
        raise ConfigError("Unexpected or missing MedForge keys")
    for key in ("raw_dir", "mapping", "out_dir"):
        _relative(cfg[key], key)
    if not isinstance(cfg["version"], str) or not cfg["version"] or "/" in cfg["version"]:
        raise ConfigError("Unsafe MedForge version")
    _hex(cfg["revision"], 40, "revision")
    _hex(cfg["mapping_sha256"], 64, "mapping_sha256")
    if not isinstance(cfg["dataset"], str) or not cfg["dataset"]:
        raise ConfigError("MedForge dataset must be a non-empty string")
    for key in ("expected_real", "expected_fake"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ConfigError(f"MedForge {key} must be a positive integer")
    return cfg


def digest(value: Any) -> str:
    """Stable SHA-256 of a JSON-compatible value."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def index_rows(mapping: dict[str, Any], dataset: str) -> pd.DataFrame:
    """Select one modality's real and forged images; every forgery must name a real source."""
    items = mapping.get("items")
    if not isinstance(items, list):
        raise MedForgeError("Mapping has no item list")
    rows = []
    for item in items:
        if not isinstance(item, dict) or item.get("dataset") != dataset:
            continue
        key, path = item.get("key"), item.get("image_path")
        if not isinstance(key, str) or key != path:
            raise MedForgeError(f"Mapping key differs from image path: {key}")
        source = item.get("real_image_path")
        if source is None:
            if not path.startswith("real/") or item.get("mask_path"):
                raise MedForgeError(f"Real image outside real/ or with a mask: {path}")
            rows.append(
                {
                    "sample_id": path,
                    "kind": "real",
                    "label": 0,
                    "source": path,
                    "editor": None,
                    "operation": None,
                    "disease": item.get("disease"),
                    "image_path": path,
                    "mask_path": None,
                }
            )
            continue
        operation, mask = item.get("type"), item.get("mask_path")
        if operation not in OPERATIONS or not isinstance(mask, str) or not mask:
            raise MedForgeError(f"Forgery lacks a known operation or mask: {path}")
        if not path.startswith("deepfake/") or not isinstance(item.get("model"), str):
            raise MedForgeError(f"Forgery outside deepfake/ or without editor: {path}")
        rows.append(
            {
                "sample_id": path,
                "kind": "fake",
                "label": 1,
                "source": source,
                "editor": item["model"],
                "operation": operation,
                "disease": item.get("disease"),
                "image_path": path,
                "mask_path": mask,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise MedForgeError(f"No {dataset} items in mapping")
    if frame.sample_id.duplicated().any():
        raise MedForgeError("Duplicate MedForge sample ids")
    reals = set(frame.loc[frame.kind == "real", "sample_id"])
    orphans = sorted(set(frame.loc[frame.kind == "fake", "source"]) - reals)
    if orphans:
        raise MedForgeError(f"{len(orphans)} forgery sources are not indexed reals: {orphans[:3]}")
    for column in ("image_path", "mask_path", "source"):
        for value in frame[column].dropna():
            _relative(value, column)
    return frame.sort_values("sample_id", kind="stable").reset_index(drop=True)


def _open(path: Path, expected: str | None = None) -> Image.Image:
    data = path.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise MedForgeError(f"File changed since indexing: {path.name}")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (OSError, ValueError) as exc:
        raise MedForgeError(f"Cannot decode {path.name}: {exc}") from exc
    return image


def build_index(root: Path, cfg: dict[str, Any], *, overwrite: bool = False) -> dict[str, Any]:
    """Hash every used file and record geometry; refuse unpinned or incomplete sources."""
    raw = safe_path(root, cfg["raw_dir"])
    revision = raw / "REVISION.txt"
    if not revision.is_file() or cfg["revision"] not in revision.read_text(encoding="utf-8"):
        raise MedForgeError("MedForge revision file missing or not the pinned revision")
    mapping_path = safe_path(raw, cfg["mapping"])
    if sha256(mapping_path) != cfg["mapping_sha256"]:
        raise MedForgeError("MedForge mapping hash mismatch")
    frame = index_rows(json.loads(mapping_path.read_text(encoding="utf-8")), cfg["dataset"])
    counts = frame.kind.value_counts().to_dict()
    if (counts.get("real", 0), counts.get("fake", 0)) != (
        cfg["expected_real"],
        cfg["expected_fake"],
    ):
        raise MedForgeError(f"Unexpected MedForge counts: {counts}")
    output = external_directory(safe_path(root, f"{cfg['out_dir']}/{cfg['version']}"))
    if output.exists() and not overwrite:
        raise MedForgeError(f"MedForge index already exists: {output}")
    missing = [
        p for p in [*frame.image_path, *frame.mask_path.dropna()] if not safe_path(raw, p).is_file()
    ]
    if missing:
        raise MedForgeError(f"{len(missing)} MedForge files missing: {missing[:3]}")
    image_sha, mask_sha, widths, heights, mismatched = [], [], [], [], []
    for row in frame.itertuples(index=False):
        image_file = safe_path(raw, row.image_path)
        image_sha.append(sha256(image_file))
        with Image.open(image_file) as image:
            size = image.size
        widths.append(size[0])
        heights.append(size[1])
        if not isinstance(row.mask_path, str):
            mask_sha.append(None)
            continue
        mask_file = safe_path(raw, row.mask_path)
        mask_sha.append(sha256(mask_file))
        with Image.open(mask_file) as mask:
            if mask.size != size:
                mismatched.append(row.sample_id)
    if mismatched:
        raise MedForgeError(f"{len(mismatched)} masks differ from image size: {mismatched[:3]}")
    frame["image_sha256"], frame["mask_sha256"] = image_sha, mask_sha
    frame["width"], frame["height"] = widths, heights
    frame = frame[list(COLUMNS)]
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".medforge-", dir=output.parent))
    try:
        frame.to_parquet(staging / "index.parquet", index=False)
        manifest = {
            "schema": SCHEMA,
            "config_sha256": digest(cfg),
            "revision": cfg["revision"],
            "mapping_sha256": cfg["mapping_sha256"],
            "dataset": cfg["dataset"],
            "counts": {k: int(v) for k, v in sorted(counts.items())},
            "editors": sorted(frame.editor.dropna().unique().tolist()),
            "index_sha256": sha256(staging / "index.parquet"),
        }
        write_json(staging / "manifest.json", manifest)
        if output.exists():
            shutil.rmtree(output)
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


def verify_index(root: Path, cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Load the index only when its manifest, configuration and table hash all agree."""
    folder = safe_path(root, f"{cfg['out_dir']}/{cfg['version']}")
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MedForgeError(f"Cannot read MedForge index manifest: {exc}") from exc
    if manifest.get("schema") != SCHEMA or manifest.get("config_sha256") != digest(cfg):
        raise MedForgeError("MedForge index was built with a different configuration")
    if sha256(folder / "index.parquet") != manifest.get("index_sha256"):
        raise MedForgeError("MedForge index hash mismatch")
    return manifest, pd.read_parquet(folder / "index.parquet")


def load_image(path: Path, expected_sha256: str) -> np.ndarray:
    """Decode one verified image to float32 grayscale (y, x)."""
    return np.asarray(_open(path, expected_sha256).convert("L"), dtype=np.float32)


def load_box(path: Path, expected_sha256: str, shape: tuple[int, int]) -> np.ndarray:
    """Decode one verified box mask to boolean (y, x); a mask must be non-empty."""
    mask = np.asarray(_open(path, expected_sha256).convert("L")) > 0
    if mask.shape != shape:
        raise MedForgeError(f"Mask shape {mask.shape} differs from image {shape}")
    if not mask.any():
        raise MedForgeError(f"Empty box mask: {path.name}")
    return mask


def predict_image(
    model: torch.nn.Module,
    image: np.ndarray,
    run: dict[str, Any],
    device: str | torch.device = "cpu",
) -> tuple[float, np.ndarray]:
    """Return the raw slice logit and the pixel probability map of the naive 2D model.

    Normalization uses the unpadded image's own percentiles, as the naive pipeline does per
    volume. The image is edge-padded to multiples of sixteen and the output cropped back.
    """
    if (run.get("pipeline"), run.get("modality"), run.get("slab")) != ("naive", "both", 1):
        raise MedForgeError("MedForge accepts only the single-channel naive 2D model")
    if image.ndim != 2 or not np.isfinite(image).all():
        raise MedForgeError("Require a finite 2D grayscale image")
    height, width = image.shape
    volume = image[None, None]
    stats = normalization_stats(volume, "mri", "naive")
    padded = np.pad(image, ((0, -height % 16), (0, -width % 16)), mode="edge")[None, None]
    data = normalize(padded, "mri", "naive", stats)
    batch = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)).to(device)
    with torch.inference_mode():
        pixel, score = model(batch)
    if pixel.shape != (1, 1, *padded.shape[-2:]) or score.shape != (1,):
        raise MedForgeError("Unexpected model output shape")
    if not torch.isfinite(pixel).all() or not torch.isfinite(score).all():
        raise MedForgeError("Nonfinite model output")
    probability = pixel.float().sigmoid().cpu().numpy()[0, 0, :height, :width]
    return float(score.float().cpu().item()), probability


def image_metrics(
    probability: np.ndarray, box: np.ndarray | None, threshold: float
) -> dict[str, Any]:
    """Pixel summaries; forgeries add box overlap and whether the peak lies in the box."""
    predicted = probability >= threshold
    peak = np.unravel_index(int(np.argmax(probability)), probability.shape)
    result: dict[str, Any] = {
        "predicted_pixels": int(predicted.sum()),
        "peak_probability": float(probability[peak]),
        "box_pixels": None,
        "intersection": None,
        "box_iou": None,
        "peak_in_box": None,
    }
    if box is not None:
        if box.shape != probability.shape:
            raise MedForgeError("Box and probability shapes differ")
        intersection = int((predicted & box).sum())
        union = int((predicted | box).sum())
        result.update(
            {
                "box_pixels": int(box.sum()),
                "intersection": intersection,
                "box_iou": intersection / union,
                "peak_in_box": bool(box[peak]),
            }
        )
    return result
