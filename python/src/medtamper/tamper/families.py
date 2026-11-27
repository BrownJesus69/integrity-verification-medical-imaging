"""Controlled transformations: randomness lives only in parameter sampling."""

import copy
import functools
import json
from collections.abc import Callable
from typing import Any

import nibabel as nib
import numpy as np
from pydicom.uid import generate_uid
from pydicom.valuerep import DSfloat
from scipy import ndimage as ndi
from skimage.draw import polygon
from skimage.restoration import inpaint_biharmonic

from medtamper.tamper.io import ct_affine, encode_region
from medtamper.tamper.regions import anatomy, ellipsoid, place, robust_std
from medtamper.tamper.types import Array, FamilyResult, Skip, TamperError, Volume

Context = dict[str, Any]


def _uniform(rng: np.random.Generator, limits: list[float]) -> float:
    return float(rng.uniform(*limits))


def _integer(rng: np.random.Generator, limits: list[int]) -> int:
    return int(rng.integers(limits[0], limits[1] + 1))


def _encode_mask(mask: Array) -> list[list[int]]:
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    cuts = np.flatnonzero(np.diff(indices) != 1) + 1
    return [[int(a[0]), int(a[-1]) + 1] for a in np.split(indices, cuts)]


def _decode_mask(shape: tuple[int, ...], runs: list[list[int]]) -> Array:
    mask = np.zeros(shape[:3], dtype=bool)
    for start, stop in runs:
        mask.ravel()[start:stop] = True
    return mask


def _removal_region(vol: Volume, ctx: Context, cfg: Context) -> Array | Skip:
    if not vol.ct:
        label = ctx.get("label")
        if label is None or not np.any(label > 0):
            return Skip("No whole-tumour label")
        if np.count_nonzero(label) > cfg["max_region_voxels"]:
            return Skip("Whole-tumour voxel count exceeds max_region_voxels")
        return (
            ndi.binary_dilation(label > 0, iterations=cfg["dilate_vox"])
            if cfg["dilate_vox"]
            else label > 0
        )
    nodules = ctx.get("nodules", [])
    if not nodules:
        return Skip("No nodule clusters")
    chosen = sorted(
        nodules, key=lambda n: (-n["n_readers"], -n["diameter_mm_est"], n["nodule_index"])
    )[0]
    ids = {tuple(json.loads(a)) for a in chosen["annotation_ids"]}
    annotations = [
        a
        for a in ctx.get("annotations", [])
        if (a["source_name"], a["reader_index"], a["nodule_id"]) in ids
    ]
    found = {(a["source_name"], a["reader_index"], a["nodule_id"]) for a in annotations}
    if found != ids or not ids:
        return Skip("Missing cluster reader annotations")
    result = np.zeros(vol.data.shape[:3], dtype=bool)
    sops = {str(d.SOPInstanceUID): i for i, d in enumerate(vol.datasets)}
    zs = np.array([float(d.ImagePositionPatient[2]) for d in vol.datasets])
    for annotation in annotations:
        inclusion = np.zeros_like(result)
        exclusion = np.zeros_like(result)
        rois = json.loads(annotation["rois_json"])
        for roi in rois:
            z = sops.get(roi["sop_uid"])
            if z is None:
                z = int(np.argmin(np.abs(zs - roi["z_mm"])))
                if abs(zs[z] - roi["z_mm"]) > 0.5 * vol.spacing[2]:
                    return Skip("Unmatched annotation SOP UID and z position")
            points = np.asarray(roi["points"], dtype=float)
            if points.ndim != 2 or points.shape[0] < 1 or points.shape[1] != 2:
                return Skip("Invalid annotation polygon")
            target = inclusion if roi["inclusion"] else exclusion
            # Readers trace tiny nodule sections with 1-2 edge points: mark those
            # pixels directly instead of discarding the whole annotation.
            px = np.clip(np.rint(points[:, 0]).astype(int), 0, result.shape[0] - 1)
            py = np.clip(np.rint(points[:, 1]).astype(int), 0, result.shape[1] - 1)
            target[px, py, z] = True
            if points.shape[0] >= 3:
                x, y = polygon(points[:, 0], points[:, 1], shape=result.shape[:2])
                target[x, y, z] = True
        result |= inclusion & ~exclusion
    for z in range(result.shape[2]):
        if cfg["dilate_px"]:
            result[:, :, z] = ndi.binary_dilation(result[:, :, z], iterations=cfg["dilate_px"])
    return result if result.any() else Skip("Empty annotation region")


def box_corners(mask: Array, size: list[int]) -> Array:
    """Corners p whose box mask[p : p + size] lies entirely inside the mask (exact)."""
    if mask.size >= 2**31:
        raise TamperError("Volume too large for a 32-bit summed-volume table")
    table = np.zeros(tuple(n + 1 for n in mask.shape), dtype=np.int32)
    table[1:, 1:, 1:] = mask.cumsum(0, dtype=np.int32).cumsum(1).cumsum(2)
    a, b, c = size
    count = (
        table[a:, b:, c:]
        - table[:-a, b:, c:]
        - table[a:, :-b, c:]
        - table[a:, b:, :-c]
        + table[:-a, :-b, c:]
        + table[:-a, b:, :-c]
        + table[a:, :-b, :-c]
        - table[:-a, :-b, :-c]
    )
    return count == a * b * c


def _copy_params(rng: np.random.Generator, vol: Volume, cfg: Context) -> Context | Skip:
    mask = anatomy(vol)
    sides = [max(1, round(_uniform(rng, cfg["side_mm"]) / s)) for s in vol.spacing[:2]]
    size = [*sides, _integer(rng, cfg["depth_slices"])]
    sub = str(rng.choice(["intra_slice", "cross_slice"]))
    if any(k > n for k, n in zip(size, mask.shape, strict=True)):
        return Skip("Copy patch exceeds volume dimensions")
    # Sample only among corners whose whole patch lies in anatomy, so small anatomy
    # inside a large field of view does not exhaust uniform rejection sampling.
    valid = box_corners(mask, size)
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return Skip("No copy patch fits inside anatomy")
    for _ in range(cfg["max_attempts"]):
        source = [int(i) for i in np.unravel_index(rng.choice(candidates), valid.shape)]
        x, y, z = source
        if sub == "intra_slice":
            plane = valid[:, :, z].copy()
            plane[max(0, x - size[0] + 1) : x + size[0], max(0, y - size[1] + 1) : y + size[1]] = 0
            targets = np.flatnonzero(plane)
            if not len(targets):
                continue
            tx, ty = np.unravel_index(rng.choice(targets), plane.shape)
            target = [int(tx), int(ty), z]
        else:
            allowed = valid.copy()
            allowed[:, :, max(0, z - size[2] + 1) : z + size[2]] = False
            targets = np.flatnonzero(allowed)
            if not len(targets):
                continue
            target = [int(i) for i in np.unravel_index(rng.choice(targets), valid.shape)]
        return {"source": source, "target": target, "size": size, "sub_kind": sub}
    return Skip("No non-overlapping copy patches inside anatomy")


def sample_params(
    rng: np.random.Generator,
    vol: Volume,
    ctx: Context,
    fcfg: Context,
    *,
    family: str,
) -> Context | Skip:
    """Draw concrete JSON parameters; failures always have an explicit reason."""
    if family == "clean":
        return {}
    if family == "copy_move":
        return _copy_params(rng, vol, fcfg)
    nz = vol.data.shape[2]
    if family.startswith("slice_"):
        if family == "slice_delete":
            k = _integer(rng, fcfg["k"])
            margin = fcfg["margin"]
            if nz - 2 * margin < k:
                return Skip("Too few slices for deletion with protected margins")
            i = int(rng.integers(margin, nz - margin - k + 1))
            return {"positions": list(range(i, i + k))}
        if family == "slice_duplicate":
            return {"i": int(rng.integers(nz))}
        # Only slices that contain anatomy and differ in content: swapping or copying
        # identical (e.g. empty background) slices would label an unchanged volume.
        has_anatomy = np.any(anatomy(vol), axis=(0, 1))
        pairs = [
            (i, j)
            for i in range(nz)
            for j in range(nz)
            if fcfg["distance"][0] <= abs(i - j) <= fcfg["distance"][1]
            and has_anatomy[i]
            and has_anatomy[j]
            and not np.array_equal(vol.data[:, :, i], vol.data[:, :, j])
        ]
        if not pairs:
            return Skip("No differing anatomical slice pair at the configured distance")
        i, j = pairs[int(rng.integers(len(pairs)))]
        return {"i": i, "j": j}
    if family == "metadata":
        kinds = ["spacing", "position", "orientation"] + (["identity"] if vol.ct else [])
        sub = str(rng.choice(kinds))
        params: Context = {"sub_kind": sub}
        if sub == "spacing":
            params["factor"] = _uniform(rng, fcfg[str(rng.choice(["spacing_low", "spacing_high"]))])
        elif sub == "position":
            params["translation"] = float(rng.choice([-1, 1])) * _uniform(
                rng, fcfg["translation_mm"]
            )
        elif sub == "identity":
            params["patient_id"] = f"PSEUDO-{int(rng.integers(2**32)):08x}"
        return params
    if family == "lesion_removal":
        mask = _removal_region(vol, ctx, fcfg)
        return mask if isinstance(mask, Skip) else {"region_runs": _encode_mask(mask)}
    mask = anatomy(vol)
    prefix = "ct" if vol.ct else "mri"
    if family in ("lesion_insertion", "inpaint"):
        radius = fcfg[f"{prefix}_radius_mm"]
    else:
        radius = fcfg["radius_mm"]
    radii = [_uniform(rng, radius) / s for s in vol.spacing]
    if family != "lesion_insertion":
        radii[2] = float(_integer(rng, fcfg["depth_slices"]))
    if family == "lesion_insertion":
        if vol.ct:
            mask = anatomy(vol, lung=True, minimum=fcfg["min_lung_voxels"])
            # Restrict eligible centers before radius erosion for a conservative margin.
            # Only the bounding box of each exclusion ball is evaluated (memory-bounded).
            z_mm = np.array([float(d.ImagePositionPatient[2]) for d in vol.datasets])
            limit = float(fcfg["min_dist_from_nodule_mm"])
            for nodule in ctx.get("nodules", []):
                cx, cy = float(nodule["centroid_x_px"]), float(nodule["centroid_y_px"])
                bx = slice(
                    max(0, int(np.floor(cx - limit / vol.spacing[0]))),
                    min(mask.shape[0], int(np.ceil(cx + limit / vol.spacing[0])) + 1),
                )
                by = slice(
                    max(0, int(np.floor(cy - limit / vol.spacing[1]))),
                    min(mask.shape[1], int(np.ceil(cy + limit / vol.spacing[1])) + 1),
                )
                zs = np.flatnonzero(np.abs(z_mm - float(nodule["centroid_z_mm"])) < limit)
                if bx.start >= bx.stop or by.start >= by.stop or not len(zs):
                    continue
                gx = (np.arange(bx.start, bx.stop) - cx) * vol.spacing[0]
                gy = (np.arange(by.start, by.stop) - cy) * vol.spacing[1]
                gz = z_mm[zs] - float(nodule["centroid_z_mm"])
                distance = gx[:, None, None] ** 2 + gy[None, :, None] ** 2 + gz[None, None, :] ** 2
                sub = mask[bx, by][:, :, zs]
                sub &= distance >= limit**2
                mask[bx.start : bx.stop, by.start : by.stop, zs] = sub
        else:
            label = ctx.get("label")
            if label is None or not np.any(label > 0):
                return Skip("No tumour tissue for case-specific insertion texture")
            tumour = ndi.binary_dilation(label > 0)
            mask &= ndi.distance_transform_edt(~tumour) >= fcfg["min_tumour_distance_vox"]
    params = place(
        rng, mask, radii, int(rng.choice(fcfg["feather_vox_choices"])), fcfg["max_attempts"]
    )
    if isinstance(params, Skip):
        return params
    weights = ellipsoid(mask.shape, params)
    values = vol.values()
    selected = values[weights > 0]
    if not np.isfinite(selected).all():
        return Skip("Nonfinite intensities in sampled region")
    if family in ("noise", "lesion_insertion"):
        params["noise_seed"] = int(rng.integers(0, 2**63))
    if family == "noise":
        params["sigma"] = np.asarray(
            _uniform(rng, fcfg["sigma_factor"]) * robust_std(selected)
        ).tolist()
    elif family == "intensity":
        sub = str(rng.choice(["shift", "contrast"]))
        params["sub_kind"] = sub
        if sub == "shift":
            magnitude = _uniform(rng, fcfg[f"{prefix}_shift"])
            scale = 1 if vol.ct else robust_std(values[anatomy(vol)])
            params["shift"] = np.asarray(float(rng.choice([-1, 1])) * magnitude * scale).tolist()
        else:
            params["scale"] = _uniform(
                rng, fcfg[str(rng.choice(["contrast_low", "contrast_high"]))]
            )
            params["mean"] = np.mean(selected, axis=0).tolist()
    elif family == "lesion_insertion":
        if vol.ct:
            params["target"] = _uniform(rng, fcfg["target_hu"])
            params["texture_std"] = _uniform(rng, fcfg["texture_std_hu"])
        else:
            tissue = values[ctx["label"] > 0]
            if not np.isfinite(tissue).all():
                return Skip("Nonfinite tumour tissue")
            params["target"] = np.median(tissue, axis=0).tolist()
            params["texture_std"] = (0.5 * np.std(tissue, axis=0)).tolist()
    return params


def changed_mask(out: Array, source: Array) -> Array:
    """NaN-safe numeric diff collapsed across MRI channels."""
    equal = (out == source) | (np.isnan(out) & np.isnan(source))
    changed = ~equal
    return np.any(changed, axis=3) if out.ndim == 4 else changed


def _inpaint(values: Array, region: Array) -> Array:
    new = values.astype(np.float64, copy=True)
    for z in np.flatnonzero(np.any(region, axis=(0, 1))):
        mask = np.ascontiguousarray(region[:, :, z])
        if values.ndim == 3:
            new[:, :, z] = inpaint_biharmonic(np.ascontiguousarray(values[:, :, z]), mask)
        else:
            for c in range(values.shape[3]):
                new[:, :, z, c] = inpaint_biharmonic(np.ascontiguousarray(values[:, :, z, c]), mask)
    return new


_DS_TAGS = (
    "PixelSpacing",
    "SliceThickness",
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "SliceLocation",
)


def _uid(ctx: Context, purpose: str, index: int) -> str:
    return generate_uid(entropy_srcs=[ctx["sample_id"], purpose, str(index)])


def _metadata(vol: Volume, params: Context, ctx: Context) -> list[Context]:
    changes: list[Context] = []
    sub = params["sub_kind"]
    if vol.ct:
        for i, ds in enumerate(vol.datasets):
            edits: Context = {}
            if sub == "spacing":
                edits = {
                    "PixelSpacing": [float(v) * params["factor"] for v in ds.PixelSpacing],
                    "SliceThickness": float(ds.SliceThickness) * params["factor"],
                }
            elif sub == "position":
                ipp = list(map(float, ds.ImagePositionPatient))
                ipp[2] += params["translation"]
                edits["ImagePositionPatient"] = ipp
                if "SliceLocation" in ds:
                    edits["SliceLocation"] = float(ds.SliceLocation) + params["translation"]
            elif sub == "orientation":
                edits["ImageOrientationPatient"] = [
                    -float(v) for v in ds.ImageOrientationPatient[:3]
                ] + list(map(float, ds.ImageOrientationPatient[3:]))
            elif sub == "identity":
                edits = {
                    "PatientID": params["patient_id"],
                    "StudyInstanceUID": _uid(ctx, "study", 0),
                    "SeriesInstanceUID": _uid(ctx, "series", 0),
                }
            for tag, value in edits.items():
                if tag in _DS_TAGS:
                    # Decimal String values must stay within 16 characters.
                    value = (
                        [DSfloat(v, auto_format=True) for v in value]
                        if isinstance(value, list)
                        else DSfloat(value, auto_format=True)
                    )
                    value_json: Any = (
                        [float(v) for v in value] if isinstance(value, list) else float(value)
                    )
                else:
                    value_json = value
                before = getattr(ds, tag, None)
                before = (
                    list(before)
                    if tag in ("PixelSpacing", "ImagePositionPatient", "ImageOrientationPatient")
                    else str(before)
                    if before is not None
                    else None
                )
                setattr(ds, tag, value)
                changes.append({"position": i, "tag": tag, "before": before, "after": value_json})
        vol.affine, vol.spacing = ct_affine(vol.datasets)
    else:
        if vol.image is None:
            raise TamperError("Missing MRI header")
        header = vol.image.header.copy()
        before = {
            k: header[k].tolist()
            for k in (
                "pixdim",
                "quatern_b",
                "quatern_c",
                "quatern_d",
                "qoffset_x",
                "qoffset_y",
                "qoffset_z",
                "srow_x",
                "srow_y",
                "srow_z",
            )
        }
        transform = np.eye(4)
        if sub == "spacing":
            transform[:3, :3] *= params["factor"]
        elif sub == "position":
            transform[2, 3] = params["translation"]
        elif sub == "orientation":
            transform[0, 0] = -1
        for name in ("qform", "sform"):
            original, code = getattr(header, f"get_{name}")(coded=True)
            original = vol.affine if original is None else original
            updated = original.copy()
            if sub == "spacing":
                updated[:3, :3] *= params["factor"]
            else:
                updated = transform @ updated
            getattr(header, f"set_{name}")(updated, code=int(code))
        affine = vol.affine.copy()
        if sub == "spacing":
            affine[:3, :3] *= params["factor"]
        else:
            affine = transform @ affine
        vol.affine = affine
        vol.spacing = tuple(map(float, nib.affines.voxel_sizes(affine)))
        vol.image = nib.Nifti1Image(vol.data, affine, header=header)
        for key, old in before.items():
            new = vol.image.header[key].tolist()
            if old != new:
                changes.append({"field": key, "before": old, "after": new})
    return changes


def apply(vol: Volume, params: Context, ctx: Context, *, family: str) -> FamilyResult:
    """Apply parameters without sampling, returning exact masks in output geometry.

    Inserted positions have no source voxel: their changed mask is the full new
    slice. Deletions compare retained positions to their source indices and have
    empty masks. MRI deletion compresses the z index while retaining its affine.
    """
    out = Volume(
        vol.data.copy(),
        vol.affine.copy(),
        vol.spacing,
        datasets=copy.deepcopy(vol.datasets),
        image=vol.image,
    )
    region = np.zeros(vol.data.shape[:3], dtype=bool)
    baseline = vol.data
    ops: list[Context] = []
    meta: list[Context] = []
    clipped = 0
    if family == "metadata":
        meta = _metadata(out, params, ctx)
        if vol.ct:
            normal = np.cross(
                out.datasets[0].ImageOrientationPatient[:3],
                out.datasets[0].ImageOrientationPatient[3:],
            )
            order = sorted(
                range(len(out.datasets)),
                key=lambda i: float(np.dot(out.datasets[i].ImagePositionPatient, normal)),
            )
            out.datasets = [out.datasets[i] for i in order]
            out.data = np.take(out.data, order, axis=2)
            baseline = np.take(vol.data, order, axis=2)
            positions = {old: new for new, old in enumerate(order)}
            for change in meta:
                change["position"] = positions[change["position"]]
            out.affine, out.spacing = ct_affine(out.datasets)
    elif family.startswith("slice_"):
        if family == "slice_delete":
            deleted = params["positions"]
            keep = [i for i in range(vol.data.shape[2]) if i not in deleted]
            out.data = np.take(vol.data, keep, axis=2)
            baseline = out.data
            if vol.ct:
                out.datasets = [out.datasets[i] for i in keep]
            region = np.zeros(out.data.shape[:3], dtype=bool)
            ops = [
                {
                    "op": "delete",
                    "source_positions": deleted,
                    "gap_after_output_position": deleted[0] - 1,
                }
            ]
        elif family == "slice_duplicate":
            i = params["i"]
            indices = list(range(vol.data.shape[2]))
            indices.insert(i + 1, i)
            out.data = np.take(vol.data, indices, axis=2)
            baseline = out.data
            region = np.zeros(out.data.shape[:3], dtype=bool)
            region[:, :, i + 1] = True
            if vol.ct:
                inserted = copy.deepcopy(out.datasets[i])
                inserted.SOPInstanceUID = _uid(ctx, "duplicate", i)
                inserted.file_meta.MediaStorageSOPInstanceUID = inserted.SOPInstanceUID
                inserted.InstanceNumber = int(inserted.InstanceNumber) + 1
                out.datasets.insert(i + 1, inserted)
            ops = [{"op": "duplicate", "source_positions": [i], "output_position": i + 1}]
        else:
            i, j = params["i"], params["j"]
            out.data[:, :, i] = vol.data[:, :, j]
            region[:, :, i] = True
            if family == "slice_reorder":
                out.data[:, :, j] = vol.data[:, :, i]
                region[:, :, j] = True
            ops = [{"op": family.removeprefix("slice_"), "source_positions": [i, j]}]
        if vol.ct:
            out.affine, out.spacing = ct_affine(out.datasets)
    elif family != "clean":
        values = vol.values()
        if family == "copy_move":

            def patch(key: str) -> tuple[slice, ...]:
                return tuple(
                    slice(a, a + k) for a, k in zip(params[key], params["size"], strict=True)
                )

            region[patch("target")] = True
            new = values.copy()
            if vol.ct:
                # Convert the copied stored integers using the target slice transform.
                copied = vol.data[patch("source")]
                target_z = patch("target")[2]
                slope = np.array([float(d.RescaleSlope) for d in vol.datasets[target_z]])
                intercept = np.array([float(d.RescaleIntercept) for d in vol.datasets[target_z]])
                new[patch("target")] = copied * slope + intercept
            else:
                new[patch("target")] = values[patch("source")]
            weights = region.astype(float)
        elif family == "lesion_removal":
            region = _decode_mask(vol.data.shape, params["region_runs"])
            weights = region.astype(float)
            new = _inpaint(values, region)
        else:
            weights = ellipsoid(vol.data.shape, params)
            region = weights > 0
            selected = values[region]
            w = weights[region].astype(np.float64)
            if not vol.ct:
                w = w[:, None]
            if family == "inpaint":
                filled = _inpaint(values, region)
                replacement = (1 - w) * selected + w * filled[region]
            elif family == "noise":
                noise = np.random.default_rng(params["noise_seed"]).normal(size=selected.shape)
                replacement = selected + w * noise * np.asarray(params["sigma"])
            elif family == "intensity":
                if params["sub_kind"] == "shift":
                    replacement = selected + w * np.asarray(params["shift"])
                else:
                    mean = np.asarray(params["mean"])
                    replacement = selected + w * ((selected - mean) * (params["scale"] - 1))
            elif family == "lesion_insertion":
                noise = np.random.default_rng(params["noise_seed"]).normal(size=selected.shape)
                texture = np.asarray(params["target"]) + noise * np.asarray(params["texture_std"])
                replacement = (1 - w) * selected + w * texture
            else:
                raise TamperError(f"Unknown family: {family}")
            new = values.astype(np.float64, copy=True)
            new[region] = replacement
        if vol.ct:
            for z, ds in enumerate(vol.datasets):
                out.data[:, :, z], n = encode_region(
                    vol.data[:, :, z],
                    new[:, :, z],
                    weights[:, :, z],
                    float(ds.RescaleSlope),
                    float(ds.RescaleIntercept),
                    int(ds.BitsStored),
                    int(ds.PixelRepresentation),
                )
                clipped += n
        else:
            out.data = np.where(region[..., None], new.astype(np.float32), vol.data)
    changed = changed_mask(out.data, baseline)
    if family == "slice_duplicate":
        changed[:, :, params["i"] + 1] = True
    if np.any(changed & ~region):
        raise TamperError("Changed voxel outside declared region")
    affected = list(map(int, np.flatnonzero(np.any(region, axis=(0, 1)))))
    if family == "metadata":
        affected = list(range(out.data.shape[2]))
    return FamilyResult(
        out, region.astype(np.uint8), changed.astype(np.uint8), clipped, affected, ops, meta
    )


FamilySampler = Callable[[np.random.Generator, Volume, Context, Context], Context | Skip]
FamilyApply = Callable[[Volume, Context, Context], FamilyResult]
_NAMES = (
    "clean",
    "copy_move",
    "noise",
    "intensity",
    "lesion_insertion",
    "inpaint",
    "lesion_removal",
    "slice_delete",
    "slice_duplicate",
    "slice_reorder",
    "slice_substitute",
    "metadata",
)
REGISTRY: dict[str, tuple[FamilySampler, FamilyApply]] = {
    name: (functools.partial(sample_params, family=name), functools.partial(apply, family=name))
    for name in _NAMES
}
