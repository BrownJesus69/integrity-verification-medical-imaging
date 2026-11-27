"""Read CT-GAN DICOM data and establish exact, source-aligned voxel ground truth."""

import csv
import hashlib
import json
import logging
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from scipy import ndimage

from medtamper.config import load_toml, repo_root
from medtamper.data.cache import external_directory, safe_path, sha256, write_json
from medtamper.evaluation.lesion import components

SCHEMA = "medtamper.external.ctgan/1"
CONVENTIONS = [
    f"{order}:{base}" for order in ("filename", "instance", "aligned") for base in (0, 1)
]
STATES = {"tampered", "untampered_control", "inconsistent", "no_voxel_gt", "unmapped"}


class CTGANError(RuntimeError):
    """Invalid external data, ambiguous correspondence, or changed cache artifacts."""


def config(path: Path | None = None) -> dict[str, Any]:
    """Load strict CT-GAN settings without changing the shared configuration module."""
    path = path or repo_root() / "configs/ctgan.toml"
    cfg = load_toml(path)
    if set(cfg) != {
        "version",
        "out_dir",
        "mapping_csv",
        "min_label_agreement",
        "labels",
        "tolerance",
        "hu_thresholds",
    }:
        raise CTGANError("Unexpected or missing CT-GAN configuration keys")
    if cfg["version"] != "v1" or cfg["out_dir"] != "derived/external/ctgan":
        raise CTGANError("Unsupported CT-GAN version or output directory")
    if not isinstance(cfg["labels"], dict) or set(cfg["labels"]) != {"EXP1_blind", "EXP2_open"}:
        raise CTGANError("Require both experiment label CSV paths")
    for value in [cfg["mapping_csv"], *cfg["labels"].values()]:
        safe_path(path.parent, value)
    if not isinstance(cfg["tolerance"], dict) or set(cfg["tolerance"]) != {
        "inplane_voxels",
        "slices",
    }:
        raise CTGANError("Invalid label tolerance keys")
    if any(type(v) is not int or v < 0 for v in cfg["tolerance"].values()):
        raise CTGANError("Label tolerances must be nonnegative integers")
    minimum = cfg["min_label_agreement"]
    if type(minimum) not in (float, int) or not 0.9 <= minimum <= 1:
        raise CTGANError("min_label_agreement must be in [0.9, 1]")
    thresholds = cfg["hu_thresholds"]
    if (
        not isinstance(thresholds, list)
        or not 1 <= len(thresholds) <= 255
        or any(type(t) is not int for t in thresholds)
        or thresholds[0] != 0
        or any(a >= b for a, b in pairwise(thresholds))
    ):
        raise CTGANError("hu_thresholds must be increasing integers starting at 0 (1..255 levels)")
    return cfg


def digest(value: Any) -> str:
    """Hash canonical configuration content for resumable artifact identity."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def stored_hu(ds: pydicom.Dataset) -> np.ndarray:
    """Apply the mapping and cache readers' shared float64 stored-value HU conversion."""
    slope = float(ds.get("RescaleSlope", 1))
    intercept = float(ds.get("RescaleIntercept", 0))
    return ds.pixel_array.astype(np.float64) * slope + intercept


def hu(ds: pydicom.Dataset) -> np.ndarray:
    """Convert HU to int16, rejecting rounding or overflow when establishing voxel truth."""
    values = stored_hu(ds)
    if not np.isfinite(values).all() or not np.equal(values, np.rint(values)).all():
        raise CTGANError("Non-integral or nonfinite HU")
    if values.min() < -32768 or values.max() > 32767:
        raise CTGANError("HU outside int16 range")
    return values.astype(np.int16)


def read_series(folder: Path, *, source: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """Read numeric CT-GAN order or source physical z order, retaining index evidence."""
    files = list(folder.glob("*.dcm"))
    if not files:
        raise CTGANError(f"No DICOM slices: {folder}")
    if not source:
        files.sort(key=lambda p: int(p.stem))
    headers = [pydicom.dcmread(p, stop_before_pixels=True) for p in files]
    if source:
        order = sorted(range(len(files)), key=lambda i: float(headers[i].ImagePositionPatient[2]))
        files, headers = [files[i] for i in order], [headers[i] for i in order]
    shape = (len(files), int(headers[0].Rows), int(headers[0].Columns))
    image = np.empty(shape, dtype=np.int16)
    for i, file in enumerate(files):
        image[i] = hu(pydicom.dcmread(file))
    zs = np.array([float(h.ImagePositionPatient[2]) for h in headers])
    spacing = [
        float(np.median(np.abs(np.diff(zs)))) if len(zs) > 1 else float(headers[0].SliceThickness),
        *map(float, headers[0].PixelSpacing),
    ]
    if any(not np.isfinite(v) or v <= 0 for v in spacing):
        raise CTGANError("Invalid spacing")
    if source and (np.diff(zs) <= 0).any():
        raise CTGANError("Source slices do not have unique physical z positions")
    return image, {
        "files": [p.name for p in files],
        "instances": [int(h.InstanceNumber) for h in headers],
        "spacing": spacing,
        "series_uid": str(headers[0].SeriesInstanceUID),
    }


def slice_hashes(image: np.ndarray) -> list[str]:
    """Match mapping-script SHA256 fingerprints of little-endian int32 HU slices."""
    return [hashlib.sha256(s.astype("<i4").tobytes()).hexdigest() for s in image]


def alignment(image: np.ndarray, source: np.ndarray) -> tuple[list[int], list[list[int]]]:
    """Infer unchanged/reversed order from unique exact anchors, rejecting crossings.

    Equal slice counts and a complete monotone bijection imply identity or reversal;
    every changed slice therefore inherits its index from neighbouring exact anchors.
    """
    if image.shape != source.shape:
        raise CTGANError("Source and external volume shapes differ")
    positions: dict[str, list[int]] = {}
    for j, key in enumerate(slice_hashes(source)):
        positions.setdefault(key, []).append(j)
    anchors = [
        [i, positions[k][0]]
        for i, k in enumerate(slice_hashes(image))
        if k in positions and len(positions[k]) == 1
    ]
    if len(anchors) < 2:
        raise CTGANError("At least two unique identical slices are required")
    delta = np.diff([a[1] for a in anchors])
    if not ((delta > 0).all() or (delta < 0).all()):
        raise CTGANError("Non-monotone identical-slice correspondence")
    order = list(range(len(image)))
    if (delta < 0).all():
        order.reverse()
    if any(order[i] != j for i, j in anchors):
        raise CTGANError("Anchors do not imply a complete monotone slice bijection")
    return order, anchors


def difference(
    image: np.ndarray, source: np.ndarray, thresholds: list[int]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Return graded strict HU differences and per-level 26-connected z,y,x boxes.

    Subtract in int32 so opposing int16 extremes cannot wrap. Level one is exact
    difference; higher levels are nested, pre-specified sensitivity analyses.
    """
    if image.shape != source.shape:
        raise CTGANError("Cannot compare different shapes")
    absolute = np.abs(image.astype(np.int32) - source.astype(np.int32))
    mask = np.zeros(image.shape, dtype=np.uint8)
    levels = []
    for level, threshold in enumerate(thresholds, 1):
        eligible = absolute > threshold
        mask += eligible
        labeled, count = components(eligible)
        sizes = np.bincount(labeled.ravel(), minlength=count + 1)
        stats = [
            {"id": i, "voxels": int(sizes[i]), "bbox": [[s.start, s.stop] for s in box]}
            for i, box in enumerate(ndimage.find_objects(labeled), 1)
        ]
        levels.append(
            {
                "gt_level": level,
                "hu_threshold": threshold,
                "voxels": int(eligible.sum()),
                "n_components": count,
                "components": stats,
            }
        )
    return mask, levels


def scan_state(
    method: str, changed: int | None, labels: list[dict[str, Any]]
) -> tuple[str, str | None]:
    """Distinguish unavailable provenance, empty controls, and inconsistent labels."""
    if method == "unresolved":
        return "unmapped", "No accepted source mapping; point labels only"
    if method == "hu_correlation":
        return "no_voxel_gt", "Correlation mapping is not exact voxel ground truth"
    if method != "exact_hu_slice_sha256" or changed is None:
        raise CTGANError(f"Unsupported mapping method: {method}")
    positive = any(row["type"] in ("FM", "FB") for row in labels)
    if not changed and positive:
        return "inconsistent", "Empty difference mask with FM/FB labels"
    if changed and not positive:
        return "inconsistent", "Nonempty difference mask with only TM/TB labels"
    return ("tampered" if changed else "untampered_control"), None


def voxel(label: dict[str, Any], meta: dict[str, Any], convention: str) -> list[int] | None:
    """Map slice ordinal and column/row coordinates into aligned z,y,x indices."""
    order, base = convention.split(":")
    index = int(label["slice"]) - int(base)
    n = meta["shape"][0]
    if not 0 <= index < n:
        return None
    if order == "aligned":
        z = index
    else:
        file_index = index
        if order == "instance":
            ranked = sorted(range(n), key=lambda i: meta["instances"][i])
            file_index = ranked[index]
        z = meta["file_to_aligned"][file_index]
    result = [z, int(label["y"]), int(label["x"])]
    return result if all(0 <= v < s for v, s in zip(result, meta["shape"], strict=True)) else None


def tolerance_box(
    point: list[int], shape: tuple[int, ...], tolerance: dict[str, int]
) -> tuple[slice, ...]:
    """Clip the inclusive tolerance box around one aligned voxel to array bounds."""
    radii = [tolerance["slices"], tolerance["inplane_voxels"], tolerance["inplane_voxels"]]
    return tuple(
        slice(max(0, p - r), min(s, p + r + 1)) for p, r, s in zip(point, radii, shape, strict=True)
    )


def label_evidence(
    meta: dict[str, Any], mask: np.ndarray | None, tolerance: dict[str, int]
) -> dict[str, Any]:
    """Measure every candidate on exact voxels, retaining per-label evidence."""
    result = {}
    for convention in CONVENTIONS:
        rows = []
        for label in meta["labels"]:
            point = voxel(label, meta, convention)
            agreement = None
            near = None
            if mask is not None:
                near = (
                    bool(mask[tolerance_box(point, mask.shape, tolerance)].any())
                    if point
                    else False
                )
                inside = bool(mask[tuple(point)]) if point else False
                agreement = (
                    (near if label["type"] in ("FM", "FB") else not inside) if point else False
                )
            rows.append({**label, "voxel": point, "agreement": agreement, "near_difference": near})
        result[convention] = rows
    return result


def convention_table(metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate positive agreement and untouched-point exclusion for every convention."""
    groups: dict[tuple[Any, ...], list[str]] = {}
    signatures = {}
    for convention in CONVENTIONS:
        # Include every scan and row, even those without voxel GT. Equal agreement
        # alone cannot establish that two interpretations identify the same voxel.
        signature = tuple(
            tuple(
                tuple(row["voxel"]) if row["voxel"] is not None else None
                for row in meta["evidence"][convention]
            )
            for meta in metas
        )
        signatures[convention] = signature
        groups.setdefault(signature, []).append(convention)
    table = []
    for convention in CONVENTIONS:
        counts = Counter()
        for meta in metas:
            for row in meta["evidence"][convention]:
                if row["agreement"] is None:
                    continue
                group = "fm_fb" if row["type"] in ("FM", "FB") else "tm_tb"
                counts[group + "_total"] += 1
                counts[group + "_agree"] += int(row["agreement"])
        table.append(
            {
                "convention": convention,
                "equivalent_conventions": groups[signatures[convention]],
                **{
                    k: counts[k]
                    for k in ("fm_fb_total", "fm_fb_agree", "tm_tb_total", "tm_tb_agree")
                },
                "fm_fb_fraction": counts["fm_fb_agree"] / counts["fm_fb_total"]
                if counts["fm_fb_total"]
                else 0.0,
            }
        )
    return table


def select_convention(table: list[dict[str, Any]], minimum: float) -> str:
    """Select one best voxel-map group, preferring aligned order and then base zero."""
    eligible = [
        r for r in table if r["fm_fb_fraction"] >= minimum and r["tm_tb_agree"] == r["tm_tb_total"]
    ]
    if not eligible:
        raise CTGANError("No convention meets FM/FB agreement and TM/TB exclusion requirements")
    best = max(r["fm_fb_fraction"] for r in eligible)
    winners = [r for r in eligible if r["fm_fb_fraction"] == best]
    groups = {tuple(sorted(r.get("equivalent_conventions", [r["convention"]]))) for r in winners}
    if len(groups) != 1:
        raise CTGANError("Tied label conventions; refusing to guess")
    priority = {"aligned": 0, "filename": 1, "instance": 2}
    return min(
        (str(r["convention"]) for r in winners),
        key=lambda c: (priority[c.split(":")[0]], int(c.split(":")[1])),
    )


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _verified(folder: Path, entry: dict[str, Any]) -> None:
    expected = {"image.npy", "meta.json"}
    if entry["has_voxel_gt"]:
        expected.add("mask.npy")
    if set(entry["hashes"]) != expected:
        raise CTGANError(f"Incomplete cache hashes: {folder}")
    for name, checksum in entry["hashes"].items():
        path = safe_path(folder, name)
        if not path.is_file() or sha256(path) != checksum:
            raise CTGANError(f"Cache hash mismatch: {path}")


def verify_cache(folder: Path) -> dict[str, Any]:
    """Verify the complete manifest and every scan artifact before external access."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["schema"] != SCHEMA or not manifest.get("convention"):
        raise CTGANError("Invalid external cache manifest")
    for entry in manifest["scans"]:
        _verified(safe_path(folder, entry["key"]), entry)
    if sha256(folder / "report.csv") != manifest["report_sha256"]:
        raise CTGANError("Cache report hash mismatch")
    return manifest


def _source(root: Path, patient: str, image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    candidates = sorted((root / "raw/lidc-idri/dicom" / patient).glob("*/*/.complete"))
    target = set(slice_hashes(image))
    best, best_meta, score, tied = None, None, 0, False
    for marker in candidates:
        if len(list(marker.parent.glob("*.dcm"))) != len(image):
            continue
        source, meta = read_series(marker.parent, source=True)
        if source.shape != image.shape:
            continue
        matches = len(target & set(slice_hashes(source)))
        if matches > score:
            best, best_meta, score, tied = source, meta, matches, False
        elif matches == score and matches:
            tied = True
    if best is None or best_meta is None or tied:
        raise CTGANError(f"No unique exact source series for {patient}")
    return best, best_meta


def _save_array(path: Path, array: np.ndarray) -> None:
    with (path.parent / (path.name + ".tmp")).open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    (path.parent / (path.name + ".tmp")).replace(path)


def analyze_scan(
    root: Path, row: dict[str, str], labels: list[dict[str, Any]], cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Analyze one scan without writing; unavailable alignment remains an explicit state."""
    key = f"{row['experiment']}/{row['ctgan_id']}"
    image, headers = read_series(safe_path(root, f"raw/ct-gan/extracted/CT_Scans/{key}"))
    meta = {
        **headers,
        "shape": list(image.shape),
        "labels": labels,
        "source_patient": row["lidc_patient"] or None,
        "source_series_uid": None,
        "mapping": row,
        "file_to_aligned": list(range(len(image))),
        "alignment_verified": False,
        "spacing_verified": False,
        "anchors": [],
        "differing_slices": None,
        "changed_voxels": None,
        "components": [],
        "gt_levels": None,
    }
    mask = None
    if row["method"] == "exact_hu_slice_sha256":
        source, src_meta = _source(root, row["lidc_patient"], image)
        order, anchors = alignment(image, source)
        aligned = np.empty_like(image)
        for i, j in enumerate(order):
            aligned[j] = image[i]
        del image
        image = aligned
        mask, levels = difference(image, source, cfg["hu_thresholds"])
        del source
        meta.update(
            source_series_uid=src_meta["series_uid"],
            spacing=src_meta["spacing"],
            file_to_aligned=order,
            anchors=anchors,
            alignment_verified=True,
            spacing_verified=True,
            components=levels[0]["components"],
            gt_levels=levels,
            changed_voxels=levels[0]["voxels"],
            differing_slices=np.flatnonzero(mask.any(axis=(1, 2))).tolist(),
        )
    state, reason = scan_state(row["method"], meta["changed_voxels"], labels)
    meta.update(
        state=state,
        exclusion_reason=reason,
        eligible_metrics=state in ("tampered", "untampered_control"),
    )
    meta["evidence"] = label_evidence(meta, mask, cfg["tolerance"])
    return image, mask, meta


def _build(
    root: Path, folder: Path, row: dict[str, str], labels: list[dict[str, Any]], cfg: dict[str, Any]
) -> dict[str, Any]:
    image, mask, meta = analyze_scan(root, row, labels, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    _save_array(folder / "image.npy", image)
    hashes = {"image.npy": sha256(folder / "image.npy")}
    if mask is not None:
        _save_array(folder / "mask.npy", mask)
        hashes["mask.npy"] = sha256(folder / "mask.npy")
    meta["array_sha256"] = hashes
    write_json(folder / "meta.json", meta)
    return {
        "key": f"{row['experiment']}/{row['ctgan_id']}",
        "state": meta["state"],
        "has_voxel_gt": mask is not None,
        "hashes": {**hashes, "meta.json": sha256(folder / "meta.json")},
    }


def prepare(root: Path, cfg: dict[str, Any], *, overwrite: bool = False) -> dict[str, Any]:
    """Prepare one scan at a time; publish a complete manifest only after label agreement."""
    out = external_directory(safe_path(root, f"{cfg['out_dir']}/{cfg['version']}"))
    complete = out / "manifest.json"
    if complete.exists():
        if not overwrite:
            raise CTGANError("Complete external manifest exists; use --overwrite")
        complete.unlink()
    out.mkdir(parents=True, exist_ok=True)
    inputs = {cfg["mapping_csv"]: sha256(safe_path(root, cfg["mapping_csv"]))}
    inputs.update({p: sha256(safe_path(root, p)) for p in cfg["labels"].values()})
    identity = {"config_sha256": digest(cfg), "input_sha256": inputs}
    progress_path = out / "progress.json"
    progress = (
        json.loads(progress_path.read_text())
        if progress_path.exists()
        else {**identity, "scans": []}
    )
    if any(progress[k] != v for k, v in identity.items()):
        raise CTGANError("Resume config or input CSV identity differs")
    labels_by_key: dict[str, list[dict[str, Any]]] = {}
    for experiment, path in cfg["labels"].items():
        for i, label in enumerate(_csv(safe_path(root, path))):
            if label["type"] not in ("FM", "FB", "TM", "TB"):
                raise CTGANError("Unknown point label type")
            converted = {**label, "label_row": i, **{k: int(label[k]) for k in ("slice", "x", "y")}}
            labels_by_key.setdefault(f"{experiment}/{label['uuid']}", []).append(converted)
    existing = {r["key"]: r for r in progress["scans"]}
    metas, entries = [], []
    mapping = _csv(safe_path(root, cfg["mapping_csv"]))
    keys = [f"{r['experiment']}/{r['ctgan_id']}" for r in mapping]
    if len(set(keys)) != len(keys) or set(labels_by_key) - set(keys):
        raise CTGANError("Duplicate mapping or labels without scan mapping")
    for row, key in zip(mapping, keys, strict=True):
        folder = safe_path(out, key)
        entry = existing.get(key)
        if entry is not None:
            _verified(folder, entry)
        else:
            logging.info("Preparing %s (%s)", key, row["method"])
            entry = _build(root, folder, row, labels_by_key.get(key, []), cfg)
            progress["scans"].append(entry)
            write_json(progress_path, progress)
        entries.append(entry)
        metas.append(json.loads((folder / "meta.json").read_text()))
    table = convention_table(metas)
    report = [
        {
            "key": e["key"],
            "state": m["state"],
            "reason": m["exclusion_reason"],
            "changed_voxels": m["changed_voxels"],
            "components": len(m["components"]),
            **{
                f"level_{level}_{name}": (
                    m["gt_levels"][level - 1][name]
                    if name != "bboxes"
                    else json.dumps([c["bbox"] for c in m["gt_levels"][level - 1]["components"]])
                )
                if m["gt_levels"] is not None
                else None
                for level in range(1, len(cfg["hu_thresholds"]) + 1)
                for name in ("voxels", "n_components", "bboxes")
            },
            "differing_slices": len(m["differing_slices"])
            if m["differing_slices"] is not None
            else None,
        }
        for e, m in zip(entries, metas, strict=True)
    ]
    with (out / "report.csv.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    (out / "report.csv.tmp").replace(out / "report.csv")
    summary = {
        "schema": SCHEMA,
        **identity,
        "convention_evidence": table,
        "state_counts": dict(Counter(m["state"] for m in metas)),
        "report": report,
        "tolerance": cfg["tolerance"],
        "hu_thresholds": cfg["hu_thresholds"],
        "primary_gt_level": 1,
        "scans": entries,
    }
    # Retain the full evidence even when the binding ambiguity rule prevents publication.
    write_json(out / "label_agreement.json", summary)
    chosen = select_convention(table, cfg["min_label_agreement"])
    for entry, meta in zip(entries, metas, strict=True):
        meta["label_voxels"] = meta["evidence"][chosen]
        folder = safe_path(out, entry["key"])
        write_json(folder / "meta.json", meta)
        entry["hashes"]["meta.json"] = sha256(folder / "meta.json")
    progress["scans"] = entries
    write_json(progress_path, progress)
    equivalents = next(r["equivalent_conventions"] for r in table if r["convention"] == chosen)
    summary.update(
        convention=chosen,
        equivalent_conventions=equivalents,
        report_sha256=sha256(out / "report.csv"),
    )
    write_json(complete, summary)
    return summary
