"""Recipe-only localization targets and component-wise set comparisons."""

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom

from medtamper.trust import ContentMismatch

COMPONENTS = ("Pixel", "Metadata", "SeriesStructure")
LOCALIZATION_COLUMNS = (
    "localization_granularity",
    "localization_exact",
    "localization_expected",
    "localization_observed",
    "extra_structure",
    *(
        f"{component.lower()}_{metric}"
        for component in COMPONENTS
        for metric in ("precision", "recall", "exact")
    ),
)


def dicom_truth(
    recipe: dict[str, Any], changed: np.ndarray, output_uids: list[str], source_uids: list[str]
) -> set[tuple[str, str]]:
    """Map changed-mask output positions and recipe operations to instance identities."""
    effects = recipe["effects"]
    truth: set[tuple[str, str]] = set()
    inserted = set()
    for op in effects["slice_ops"]:
        if op["op"] == "delete":
            truth.update((source_uids[i], "SeriesStructure") for i in op["source_positions"])
        elif op["op"] == "duplicate":
            i = op["output_position"]
            inserted.add(i)
            truth.add((output_uids[i], "SeriesStructure"))
    for i in range(changed.shape[2]):
        if i not in inserted and changed[:, :, i].any():
            truth.add((output_uids[i], "Pixel"))
    truth.update((output_uids[m["position"]], "Metadata") for m in effects["meta_changes"])
    return truth


def nifti_truth(
    recipe: dict[str, Any], changed: np.ndarray, shape_changed: bool, case_id: str
) -> set[tuple[str, str]]:
    """A NIfTI volume has only whole-volume component localization."""
    truth = set()
    if changed.any() or shape_changed:
        truth.add((case_id, "Pixel"))
    if recipe["effects"]["meta_changes"] or shape_changed:
        truth.add((case_id, "Metadata"))
    return truth


def metrics(
    truth: set[tuple[str, str]],
    observed: set[tuple[str, str]],
    metadata_family: bool = False,
    granularity: str = "instance",
) -> dict[str, Any]:
    """Use vacuous precision/recall 1 for empty denominators; retain exact sets."""
    extra = {(uid, comp) for uid, comp in observed - truth if comp == "SeriesStructure"}
    if not metadata_family:
        extra = set()
    assessed = observed - extra
    result: dict[str, Any] = {
        "localization_granularity": granularity,
        "localization_exact": truth == assessed,
        "localization_expected": json.dumps(sorted(truth)),
        "localization_observed": json.dumps(sorted(observed)),
        "extra_structure": json.dumps(sorted(uid for uid, _ in extra)),
    }
    for component in COMPONENTS:
        target = {uid for uid, comp in truth if comp == component}
        actual = {uid for uid, comp in assessed if comp == component}
        prefix = component.lower()
        result.update(
            {
                f"{prefix}_precision": len(target & actual) / len(actual) if actual else 1.0,
                f"{prefix}_recall": len(target & actual) / len(target) if target else 1.0,
                f"{prefix}_exact": target == actual,
            }
        )
    return result


def localize(
    recipe: dict[str, Any], sample: Path, source: Path, mismatches: tuple[ContentMismatch, ...]
) -> dict[str, Any]:
    """Read only headers/mask ground truth, never derive targets from verifier hashes."""
    changed = np.asanyarray(nib.load(sample / "mask_changed.nii.gz").dataobj)
    if recipe["dataset"] == "lidc":
        output = [
            pydicom.dcmread(p, stop_before_pixels=True)
            for p in sorted((sample / "image").glob("*.dcm"))
        ]
        original = [
            pydicom.dcmread(p, stop_before_pixels=True) for p in sorted(source.glob("*.dcm"))
        ]
        normal = np.cross(
            original[0].ImageOrientationPatient[:3], original[0].ImageOrientationPatient[3:]
        )
        original.sort(key=lambda ds: float(np.dot(ds.ImagePositionPatient, normal)))
        truth = dicom_truth(
            recipe,
            changed,
            [str(d.SOPInstanceUID) for d in output],
            [str(d.SOPInstanceUID) for d in original],
        )
        granularity = "instance"
    else:
        shape_changed = nib.load(source).shape != nib.load(sample / "image.nii.gz").shape
        truth = nifti_truth(recipe, changed, shape_changed, recipe["source"]["case_id"])
        granularity = "volume"
    observed = {(m.object_ref, m.component.value) for m in mismatches}
    return metrics(truth, observed, recipe["family"] == "metadata", granularity)
