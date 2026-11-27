"""Volume normalization, centre-slice targets, seeded crops and sampling."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

from medtamper.data.cache import LocalizerError, safe_path
from medtamper.data.sources import DeltaSource, LegacySource
from medtamper.tamper.regions import largest
from medtamper.tamper.types import Array


def input_channels(run: dict[str, Any]) -> int:
    """Return per-slice representation channels times the slice-major slab depth."""
    channels = 1
    if run["pipeline"] == "branch":
        if run["modality"] == "mri":
            channels = 4
        elif run["modality"] == "ct":
            channels = {"hu1000": 1, "windows": 3, "hu1000_residual": 2}[
                run.get("ct_input", "hu1000")
            ]
    return channels * run["slab"]


def normalization_stats(image: Array, modality: str, pipeline: str) -> dict[str, Any]:
    """Compute statistics from the input alone, with a packed exact brain mask."""
    if pipeline == "naive":
        values = image if modality == "ct" else image[:, 0]
        low, high = np.percentile(values, [1, 99])
        return {"low": float(low), "range": float(high - low)}
    if pipeline != "branch" or modality not in ("ct", "mri"):
        raise LocalizerError("Unknown preprocessing pipeline/modality")
    if modality == "ct":
        return {}
    brain = largest(image[:, 0].transpose(2, 1, 0) > 0).transpose(2, 1, 0)
    if not brain.any():
        raise LocalizerError("Empty MRI brain")
    values = image.transpose(0, 2, 3, 1)[brain].astype(np.float64)
    return {
        "mean": values.mean(axis=0).astype(np.float32),
        "std": values.std(axis=0).astype(np.float32),
        "brain": np.packbits(brain, axis=2),
        "width": image.shape[-1],
    }


def normalize(
    image: Array,
    modality: str,
    pipeline: str,
    stats: dict[str, Any] | None = None,
    indices: Array | None = None,
    ct_input: str = "hu1000",
) -> Array:
    """Normalize full volumes or selected slabs in z,c,y,x order for every family."""
    stats = normalization_stats(image, modality, pipeline) if stats is None else stats
    data = image if indices is None else image[indices]
    if pipeline == "naive":
        values = data[:, None] if modality == "ct" else data[:, :1]
        scale = stats["range"] if stats["range"] > 0 else 1.0
        return np.clip((values.astype(np.float32) - stats["low"]) / scale, 0, 1)
    if modality == "ct":
        hu = data.astype(np.float32)
        if ct_input == "windows":
            # Fixed clinical windows in channel order: lung, soft tissue, bone (HU).
            windows = ((-1000, 400), (-160, 240), (-450, 1050))
            return np.stack([np.clip((hu - lo) / (hi - lo), 0, 1) for lo, hi in windows], axis=1)
        scaled = np.clip(hu[:, None], -1024, 3071) / 1000
        if ct_input == "hu1000":
            return scaled
        if ct_input != "hu1000_residual":
            raise LocalizerError(f"Unknown CT input representation: {ct_input}")
        padded = np.pad(hu, ((0, 0), (1, 1), (1, 1)), mode="edge")
        neighbours = np.zeros_like(hu)
        for y in range(3):
            for x in range(3):
                if (y, x) != (1, 1):
                    neighbours += padded[:, y : y + hu.shape[1], x : x + hu.shape[2]]
        residual = hu - neighbours / 8
        return np.concatenate((scaled, np.clip(residual[:, None] / 100, -10, 10)), axis=1)
    brain = stats["brain"] if indices is None else stats["brain"][indices]
    brain = np.unpackbits(brain, axis=2, count=stats["width"]).astype(bool)
    std = np.where(stats["std"] > 0, stats["std"], 1)
    result = (data.astype(np.float32) - stats["mean"][None, :, None, None]) / std[
        None, :, None, None
    ]
    return np.where(brain[:, None], result, 0).astype(np.float32)


def slab_indices(z: int, depth: int, k: int) -> Array:
    """Adjacent indices with replicated volume boundaries."""
    if k not in (1, 3, 5) or not 0 <= z < depth:
        raise LocalizerError("Invalid slab or centre slice")
    return np.clip(np.arange(z - k // 2, z + k // 2 + 1), 0, depth - 1)


def extract_slab(image: Array, z: int, k: int) -> Array:
    """Stack normalized z,c,y,x slices in slice-major channel order."""
    selected = image[slab_indices(z, len(image), k)]
    return selected.reshape(-1, *image.shape[-2:])


def crop_bounds(
    mask: Array,
    bbox: list[int],
    size: int,
    rng: np.random.Generator,
) -> tuple[int, int, tuple[int, int] | None]:
    """Uniform body-box crop, constrained to a uniformly chosen changed pixel if any.

    If the body box is smaller than the crop, extend its feasible origin interval
    to cover the box while remaining inside the image. Small synthetic images use
    the complete field of view; the collator supplies any needed padding.
    """
    h, w = mask.shape
    sizes = (min(size, h), min(size, w))
    points = np.argwhere(mask)
    chosen = tuple(map(int, points[rng.integers(len(points))])) if len(points) else None
    origins = []
    for axis, (n, length, low, high) in enumerate(
        zip((h, w), sizes, (bbox[0], bbox[2]), (bbox[1], bbox[3]), strict=True)
    ):
        start = max(0, min(low, high - length))
        stop = min(n - length, max(low, high - length))
        if chosen is not None:
            pixel = chosen[axis]
            start, stop = max(start, pixel - length + 1), min(stop, pixel)
            if start > stop:
                # A recipe region may lie outside the body's bounding box.
                start, stop = max(0, pixel - length + 1), min(n - length, pixel)
        origins.append(int(rng.integers(start, stop + 1)))
    return origins[0], origins[1], chosen


class SlabDataset(Dataset):
    """Picklable mmap-backed slices; random crop seeds travel with sampler indices."""

    def __init__(
        self,
        root: Path,
        samples: list[dict[str, Any]],
        run: dict[str, Any],
        split: str,
        ct_crop: int,
        *,
        cache_backend: str = "legacy",
        crop_first: bool = True,
    ) -> None:
        if split not in ("train", "val"):
            raise LocalizerError("Dataset only permits train/val")
        if cache_backend not in ("legacy", "delta"):
            raise LocalizerError("Unknown cache backend")
        self.cache_backend, self.crop_first = cache_backend, crop_first
        self.root, self.run, self.split, self.ct_crop = root, run, split, ct_crop
        self.samples = [
            r
            for r in samples
            if r["split"] == split
            and (run["modality"] == "both" or (r["dataset"] == "lidc") == (run["modality"] == "ct"))
        ]
        if any(r["family"] in ("inpaint", "lesion_removal", "metadata") for r in self.samples):
            raise LocalizerError("Forbidden dataset family")
        self.slices = [
            (i, z) for i, r in enumerate(self.samples) for z in range(len(r["slice_labels"]))
        ]
        self.labels = np.array([self.samples[i]["slice_labels"][z] for i, z in self.slices])
        self.positive = np.array(
            [
                j
                for j, (i, z) in enumerate(self.slices)
                if self.samples[i]["family"] != "clean" and self.samples[i]["slice_labels"][z]
            ],
            dtype=np.int64,
        )
        self.negative = np.flatnonzero(self.labels == 0)
        self._stats: dict[int, dict[str, Any]] = {}
        if not self.slices:
            raise LocalizerError(f"No {split} slices for run")

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, key: int | tuple[int, int]) -> dict[str, Any]:
        if isinstance(key, tuple):
            index, seed = key
        else:
            if self.split == "train":
                raise LocalizerError("Training requires seeded sampler indices")
            index, seed = key, None
        sample_index, z = self.slices[index]
        row = self.samples[sample_index]
        source = (
            DeltaSource.open(self.root, row["sample_id"])
            if self.cache_backend == "delta"
            else LegacySource(safe_path(self.root, row["sample_id"]))
        )
        image, mask = source.image, source.mask
        modality = "ct" if row["dataset"] == "lidc" else "mri"
        if sample_index not in self._stats:
            self._stats[sample_index] = (
                {}
                if modality == "ct" and self.run["pipeline"] == "branch"
                else normalization_stats(np.asarray(image), modality, self.run["pipeline"])
            )
        indices = slab_indices(z, len(image), self.run["slab"])
        cropping = self.split == "train" and modality == "ct"
        target = (
            np.asarray(mask[z])
            if cropping and self.crop_first
            else np.array(mask[z], dtype=np.float32)
        )
        if cropping:
            y, x, _ = crop_bounds(target, row["bbox"], self.ct_crop, np.random.default_rng(seed))
        ct_input = self.run.get("ct_input", "hu1000")
        if cropping and self.crop_first:
            h = int(ct_input == "hu1000_residual" and self.run["pipeline"] == "branch")
            y0, x0 = max(0, y - h), max(0, x - h)
            y1 = min(image.shape[-2], y + self.ct_crop + h)
            x1 = min(image.shape[-1], x + self.ct_crop + h)
            raw = source.window(indices, y0, y1, x0, x1)
            data = normalize(
                raw, modality, self.run["pipeline"], self._stats[sample_index], ct_input=ct_input
            )
            # Only true image edges can affect retained residual pixels after halo removal.
            data = data[..., y - y0 : y - y0 + self.ct_crop, x - x0 : x - x0 + self.ct_crop]
        else:
            data = normalize(
                image,
                modality,
                self.run["pipeline"],
                self._stats[sample_index],
                indices,
                ct_input=ct_input,
            )
            if cropping:
                data = data[..., y : y + self.ct_crop, x : x + self.ct_crop]
        data = data.reshape(-1, *data.shape[-2:])
        if cropping:
            target = target[y : y + self.ct_crop, x : x + self.ct_crop]
        if self.split == "val" and any(n % 16 for n in target.shape):
            raise LocalizerError("Validation dimensions must be divisible by 16")
        pixels = np.array(target[None], dtype=np.float32)
        data = (
            np.ascontiguousarray(data, dtype=np.float32)
            if cropping and self.crop_first
            else np.array(data, dtype=np.float32)
        )
        return {
            "image": torch.from_numpy(data),
            "pixel": torch.from_numpy(pixels),
            "label": torch.tensor(float(row["slice_labels"][z])),
            "sample_id": row["sample_id"],
            "family": row["family"],
            "z": z,
        }


class SliceSampler(Sampler):
    """Independent Bernoulli class draws, uniform within class, reproducible per seed."""

    def __init__(self, dataset: SlabDataset, count: int, p_positive: float, seed: int) -> None:
        self.positive, self.negative = dataset.positive, dataset.negative
        self.count, self.p_positive, self.seed = count, p_positive, seed
        if count < 1 or not 0 <= p_positive <= 1:
            raise LocalizerError("Invalid sampling settings")
        if (p_positive > 0 and not len(self.positive)) or (
            p_positive < 1 and not len(self.negative)
        ):
            raise LocalizerError("Requested sampling class is empty")

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[tuple[int, int]]:
        rng = np.random.default_rng(self.seed)
        for _ in range(self.count):
            pool = self.positive if rng.random() < self.p_positive else self.negative
            yield int(rng.choice(pool)), int(rng.integers(0, 2**63))


def collate_slices(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad mixed spatial sizes to multiples of sixteen and mask padding from losses."""
    height = ((max(i["image"].shape[-2] for i in items) + 15) // 16) * 16
    width = ((max(i["image"].shape[-1] for i in items) + 15) // 16) * 16
    images, pixels, valid = [], [], []
    for item in items:
        h, w = item["pixel"].shape[-2:]
        padding = (0, width - w, 0, height - h)
        if h == height and w == width:
            images.append(item["image"])
            pixels.append(item["pixel"])
            valid.append(torch.ones_like(item["pixel"]))
        else:
            images.append(F.pad(item["image"], padding))
            pixels.append(F.pad(item["pixel"], padding))
            valid.append(F.pad(torch.ones_like(item["pixel"]), padding))
    return {
        "image": torch.stack(images),
        "pixel": torch.stack(pixels),
        "valid": torch.stack(valid),
        "label": torch.stack([i["label"] for i in items]),
    }
