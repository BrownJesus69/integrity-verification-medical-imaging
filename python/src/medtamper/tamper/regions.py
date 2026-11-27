"""Anatomy masks, ellipsoids, and complete-region placement in voxel order."""

from typing import Any

import numpy as np
from scipy import ndimage as ndi

from medtamper.tamper.types import Array, Skip, Volume


def largest(
    mask: Array,
    count: int = 1,
    minimum: int = 1,
    interior: bool = False,
    relative: float = 0.0,
) -> Array:
    """Select largest connected components, optionally excluding in-plane border contacts.

    Only the x/y faces count as border: lungs in a chest CT routinely extend to the
    first or last acquired slice, while outside air always reaches the in-plane edge.
    """
    labels, _ = ndi.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if interior:
        border = np.unique(
            np.concatenate(
                [
                    labels[0].ravel(),
                    labels[-1].ravel(),
                    labels[:, 0].ravel(),
                    labels[:, -1].ravel(),
                ]
            )
        )
        sizes[border] = 0
    ids = [
        int(i)
        for i in np.argsort(-sizes, kind="stable")[:count]
        if sizes[i] >= max(minimum, relative * sizes.max())
    ]
    return np.isin(labels, ids)


def anatomy(vol: Volume, lung: bool = False, minimum: int = 1000) -> Array:
    """CT filled body/interior lungs or largest positive-FLAIR MRI brain."""
    values = vol.values()
    if not vol.ct:
        return largest(values[..., 0] > 0)
    body = largest(values > -500)
    for z in range(body.shape[2]):
        body[:, :, z] = ndi.binary_fill_holes(body[:, :, z])
    # Two lungs are comparable in size; when they merge into one component, the
    # runner-up is typically the air gap between the patient and the table (a few
    # percent of the lung volume), which must not count as lung.
    return largest((values < -400) & body, 2, minimum, True, relative=0.25) if lung else body


def ellipsoid(shape: tuple[int, ...], params: dict[str, Any]) -> Array:
    """Return interior smoothstep weights, with hard support when feather is zero."""
    center = params["center"]
    radii = params["radii"]
    bounds = tuple(
        slice(max(0, int(np.floor(c - r))), min(n, int(np.ceil(c + r)) + 1))
        for c, r, n in zip(center, radii, shape[:3], strict=True)
    )
    grid = np.ogrid[bounds]
    distance = np.sqrt(sum(((g - c) / r) ** 2 for g, c, r in zip(grid, center, radii, strict=True)))
    feather = params["feather_vox"]
    result = np.zeros(shape[:3], dtype=np.float32)
    if feather == 0:
        result[bounds] = distance <= 1
    else:
        t = np.clip((1 - distance) * min(radii) / feather, 0, 1)
        result[bounds] = t * t * (3 - 2 * t)
    return result


def place(
    rng: np.random.Generator,
    mask: Array,
    radii: list[float],
    feather: int,
    attempts: int,
) -> dict[str, Any] | Skip:
    """Sample inside radius-eroded anatomy and verify the entire discrete support."""
    padded = np.pad(mask, 1)
    eroded = (
        ndi.distance_transform_edt(padded, sampling=1 / np.asarray(radii))[1:-1, 1:-1, 1:-1] >= 1
    )
    candidates = np.flatnonzero(eroded)
    if not len(candidates):
        return Skip("No center inside radius-eroded anatomy")
    for _ in range(attempts):
        center = list(map(int, np.unravel_index(rng.choice(candidates), mask.shape)))
        params = {"center": center, "radii": radii, "feather_vox": feather}
        support = ellipsoid(mask.shape, params) > 0
        # Reject truncated ellipsoids even if the candidate center lies within anatomy.
        if any(
            c - r < 0 or c + r > n - 1 for c, r, n in zip(center, radii, mask.shape, strict=True)
        ):
            continue
        if np.all(mask[support]):
            return params
    return Skip("Region placement exhausted max_attempts")


def robust_std(values: Array) -> Array:
    """Robust standard deviation from median absolute deviation, per channel."""
    median = np.nanmedian(values, axis=0)
    return 1.4826 * np.nanmedian(np.abs(values - median), axis=0)
