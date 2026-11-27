"""Typed volumes and results used by deterministic transformations.

Masks and working views use (x=column, y=row, z=sorted position). CT ``stored``
uses (z,y,x). CT affine columns are IOP[:3]*column spacing, IOP[3:]*row
spacing, and their cross product*median projected slice spacing. Its origin
is the first output IPP; duplicate positions retain separate mask indices.
"""

from dataclasses import dataclass, field
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray
from pydicom.dataset import Dataset

Array = NDArray[Any]


class TamperError(RuntimeError):
    """Invalid source representation or inconsistent transformation."""


@dataclass(frozen=True)
class Skip:
    """An explicitly recorded inability to construct a requested sample."""

    reason: str


@dataclass
class Volume:
    """Integer CT or float32 multichannel MRI with an (x,y,z[,c]) working view."""

    data: Array
    affine: Array
    spacing: tuple[float, float, float]
    datasets: list[Dataset] = field(default_factory=list)
    image: nib.Nifti1Image | None = None

    @property
    def ct(self) -> bool:
        """Whether this volume contains DICOM slices."""
        return bool(self.datasets)

    @property
    def stored(self) -> Array:
        """CT stored integers in (z,y,x) order."""
        if not self.ct:
            raise TamperError("MRI has no stored CT representation")
        return self.data.transpose(2, 1, 0)

    def values(self) -> Array:
        """Return CT HU (float64) or MRI voxels."""
        if not self.ct:
            return self.data
        slope = np.array([float(d.RescaleSlope) for d in self.datasets])
        intercept = np.array([float(d.RescaleIntercept) for d in self.datasets])
        return self.data.astype(np.float64) * slope + intercept


@dataclass
class FamilyResult:
    """Output volume, exact index-aligned masks, and auditable effects."""

    volume: Volume
    mask_region: Array
    mask_changed: Array
    n_clipped: int = 0
    affected_positions: list[int] = field(default_factory=list)
    slice_ops: list[dict[str, Any]] = field(default_factory=list)
    meta_changes: list[dict[str, Any]] = field(default_factory=list)
