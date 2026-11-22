"""Read completed CT series and preserve LIDC reader contours without modifying inputs."""

import glob
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pydicom
from scipy.cluster.hierarchy import fclusterdata

SERIES_COLUMNS = [
    "patient_id",
    "study_uid",
    "series_uid",
    "n_slices",
    "rows",
    "cols",
    "pixel_spacing_row_mm",
    "pixel_spacing_col_mm",
    "slice_thickness_mm",
    "z_spacing_median_mm",
    "z_spacing_min_mm",
    "z_spacing_max_mm",
    "z_extent_mm",
    "has_gaps",
    "manufacturer",
    "model",
    "kvp",
    "convolution_kernel",
    "transfer_syntax",
    "bits_stored",
    "pixel_representation",
    "rescale_slope",
    "rescale_intercept",
    "series_structure_sha256",
    "rel_dir",
]
ANNOTATION_COLUMNS = [
    "series_uid",
    "study_uid",
    "patient_id",
    "reader_index",
    "nodule_id",
    "size_class",
    "n_rois",
    "z_min_mm",
    "z_max_mm",
    "centroid_x_px",
    "centroid_y_px",
    "centroid_z_mm",
    "bbox_x0",
    "bbox_y0",
    "bbox_x1",
    "bbox_y1",
    "malignancy",
    "source_name",
    "rois_json",
]
NODULE_COLUMNS = [
    "series_uid",
    "patient_id",
    "nodule_index",
    "n_readers",
    "annotation_ids",
    "centroid_x_px",
    "centroid_y_px",
    "centroid_z_mm",
    "bbox",
    "z_min_mm",
    "z_max_mm",
    "diameter_mm_est",
    "malignancy_median",
]


@dataclass
class Roi:
    """One contour, with exact pixel coordinates and its inclusion flag."""

    z_mm: float
    sop_uid: str
    inclusion: bool
    points: list[tuple[int, int]]


@dataclass
class Annotation:
    """One reader's nodule, retaining the source XML member."""

    series_uid: str
    study_uid: str
    reader_index: int
    nodule_id: str
    has_characteristics: bool
    characteristics: dict[str, int]
    rois: list[Roi]
    source_name: str


def _xml_root(xml_bytes: bytes) -> ET.Element:
    root = ET.fromstring(xml_bytes)
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    return root


def non_nodule_count(xml_bytes: bytes) -> int:
    """Count non-nodule marks in CT reads; radiograph reads contribute zero."""
    root = _xml_root(xml_bytes)
    return len(root.findall(".//nonNodule")) if root.tag == "LidcReadMessage" else 0


def _text(element: ET.Element, path: str) -> str:
    value = element.findtext(path)
    if value is None or not value.strip():
        raise ValueError(f"Missing XML field {path}")
    return value.strip()


def parse_lidc_xml(xml_bytes: bytes, source_name: str) -> list[Annotation] | None:
    """Parse CT reader annotations; return None for chest-radiograph reads."""
    root = _xml_root(xml_bytes)
    if root.tag == "IdriReadMessage":
        return None
    if root.tag != "LidcReadMessage":
        raise ValueError(f"Unknown XML root {root.tag} in {source_name}")
    series_uid = _text(root, "ResponseHeader/SeriesInstanceUid")
    study_uid = _text(root, "ResponseHeader/StudyInstanceUID")
    annotations = []
    for reader, session in enumerate(root.findall("readingSession")):
        for nodule in session.findall("unblindedReadNodule"):
            characteristics = nodule.find("characteristics")
            scores = (
                {child.tag: int(child.text) for child in characteristics if child.text is not None}
                if characteristics is not None
                else {}
            )
            rois = []
            for roi in nodule.findall("roi"):
                inclusion = _text(roi, "inclusion").upper()
                if inclusion not in {"TRUE", "FALSE"}:
                    raise ValueError(f"Invalid inclusion {inclusion} in {source_name}")
                rois.append(
                    Roi(
                        float(_text(roi, "imageZposition")),
                        _text(roi, "imageSOP_UID"),
                        inclusion == "TRUE",
                        [
                            (int(_text(p, "xCoord")), int(_text(p, "yCoord")))
                            for p in roi.findall("edgeMap")
                        ],
                    )
                )
            annotations.append(
                Annotation(
                    series_uid,
                    study_uid,
                    reader,
                    _text(nodule, "noduleID"),
                    characteristics is not None,
                    scores,
                    rois,
                    source_name,
                )
            )
    return annotations


def _series_row(args: tuple[Path, Path, Path]) -> dict[str, Any] | None:
    folder, root, hash_index = args
    files = sorted(folder.glob("*.dcm"))
    if not files:
        raise ValueError(f"Completed series has no DICOM slices: {folder}")
    headers = [pydicom.dcmread(path, stop_before_pixels=True) for path in files]
    first = headers[0]
    if first.Modality != "CT":
        return None
    orientation = np.asarray(first.ImageOrientationPatient, dtype=float)
    normal = np.cross(orientation[:3], orientation[3:])
    norm = np.linalg.norm(normal)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(f"Invalid image orientation: {folder}")
    normal /= norm
    for header in headers:
        if str(header.SeriesInstanceUID) != str(first.SeriesInstanceUID):
            raise ValueError(f"Mixed series in {folder}")
        if not np.allclose(header.ImageOrientationPatient, orientation, atol=1e-6):
            raise ValueError(f"Inconsistent image orientations in {folder}")
    positions = np.sort([np.dot(h.ImagePositionPatient, normal) for h in headers])
    spacing = np.diff(positions)
    median = float(np.median(spacing)) if len(spacing) else None
    maximum = float(spacing.max()) if len(spacing) else None
    uid = str(first.SeriesInstanceUID)
    index_file = hash_index / f"{uid}.json"
    digest = None
    if index_file.exists():
        index = json.loads(index_file.read_text(encoding="utf-8"))
        if index.get("kind") != "DicomSeries" or index.get("series_uid") != uid:
            raise ValueError(f"Hash index identity mismatch: {index_file}")
        digest = index["series_structure_sha256"]

    def optional(name: str) -> str | None:
        return str(getattr(first, name)) if hasattr(first, name) else None

    def number(name: str) -> float | None:
        return float(getattr(first, name)) if hasattr(first, name) else None

    return dict(
        zip(
            SERIES_COLUMNS,
            [
                str(first.PatientID),
                str(first.StudyInstanceUID),
                uid,
                len(headers),
                int(first.Rows),
                int(first.Columns),
                float(first.PixelSpacing[0]),
                float(first.PixelSpacing[1]),
                number("SliceThickness"),
                median,
                float(spacing.min()) if len(spacing) else None,
                maximum,
                float(positions[-1] - positions[0]),
                bool(maximum > 1.5 * median) if median is not None else False,
                optional("Manufacturer"),
                optional("ManufacturerModelName"),
                number("KVP"),
                optional("ConvolutionKernel"),
                str(first.file_meta.TransferSyntaxUID),
                int(first.BitsStored),
                int(first.PixelRepresentation),
                number("RescaleSlope"),
                number("RescaleIntercept"),
                digest,
                folder.relative_to(root).as_posix(),
            ],
            strict=True,
        )
    )


def series_table(cfg: dict[str, Any], workers: int) -> pd.DataFrame:
    """Read headers of marked CT series using one process task per series."""
    if workers < 1:
        raise ValueError("workers must be positive")
    root = Path(cfg["lidc"]["dicom_root"])
    if not root.is_dir():
        raise FileNotFoundError(root)
    args = [
        (p.parent, Path(cfg["data_root"]), Path(cfg["lidc"]["hash_index"]))
        for p in sorted(root.glob("*/*/*/.complete"))
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for row in pool.map(_series_row, args) if row is not None]
    return (
        pd.DataFrame(rows, columns=SERIES_COLUMNS).sort_values("series_uid").reset_index(drop=True)
    )


def _patient_lookup(cfg: dict[str, Any]) -> dict[str, str]:
    lookup: dict[str, str] = {}

    def add(uid: str, patient: str) -> None:
        if uid in lookup and lookup[uid] != patient:
            raise ValueError(f"Conflicting patient IDs for {uid}")
        lookup[uid] = patient

    for name in sorted(glob.glob(str(cfg["lidc"]["tcia_listing_glob"]))):
        for row in json.loads(Path(name).read_text(encoding="utf-8")):
            add(str(row["SeriesInstanceUID"]), str(row["PatientID"]))
    root = Path(cfg["lidc"]["dicom_root"])
    for marker in sorted(root.glob("*/*/*/.complete")):
        add(marker.parent.name, marker.parent.parent.parent.name)
    return lookup


def annotation_table(cfg: dict[str, Any]) -> pd.DataFrame:
    """Stream XML members and tabulate included contours, retaining all ROI points.

    Unknown patients remain null. Non-nodule and radiograph counts are in attrs.
    """
    patients = _patient_lookup(cfg)
    rows = []
    non_nodules = radiographs = 0
    with ZipFile(cfg["lidc"]["xml_zip"]) as archive:
        for name in sorted(archive.namelist()):
            if not name.lower().endswith(".xml"):
                continue
            with archive.open(name) as stream:
                raw = stream.read()
            annotations = parse_lidc_xml(raw, name)
            if annotations is None:
                radiographs += 1
                continue
            non_nodules += non_nodule_count(raw)
            for a in annotations:
                included = [r for r in a.rois if r.inclusion and r.points]
                if not included:
                    raise ValueError(f"Nodule has no included points: {name}/{a.nodule_id}")
                points = np.asarray([p for r in included for p in r.points])
                zs = [r.z_mm for r in included]
                rows.append(
                    [
                        a.series_uid,
                        a.study_uid,
                        patients.get(a.series_uid),
                        a.reader_index,
                        a.nodule_id,
                        "ge3mm" if a.has_characteristics else "lt3mm",
                        len(a.rois),
                        min(zs),
                        max(zs),
                        float(points[:, 0].mean()),
                        float(points[:, 1].mean()),
                        float(np.mean(zs)),
                        int(points[:, 0].min()),
                        int(points[:, 1].min()),
                        int(points[:, 0].max()),
                        int(points[:, 1].max()),
                        a.characteristics.get("malignancy"),
                        name,
                        json.dumps([asdict(r) for r in a.rois], separators=(",", ":")),
                    ]
                )
    table = pd.DataFrame(rows, columns=ANNOTATION_COLUMNS)
    table["malignancy"] = pd.array(table["malignancy"], dtype="Int64")
    table.attrs.update(non_nodule_count=non_nodules, radiograph_count=radiographs)
    return table


def nodule_table(
    annotations: pd.DataFrame,
    series: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Cluster large-nodule annotations by physical centroid using single linkage.

    Annotation IDs encode [source_name, reader_index, nodule_id] as JSON strings.
    Bounding boxes use inclusive pixel extrema, ordered x0,y0,x1,y1.
    """
    rows = []
    geometry = series.set_index("series_uid")
    if not geometry.index.is_unique:
        raise ValueError("Repeated series UID")
    large = annotations.loc[annotations.size_class == "ge3mm"]
    for uid, group in large.groupby("series_uid", sort=True):
        if uid not in geometry.index:
            raise ValueError(f"No series geometry for annotated series {uid}")
        group = group.sort_values(["source_name", "reader_index", "nodule_id"]).reset_index(
            drop=True
        )
        sx = float(geometry.loc[uid, "pixel_spacing_col_mm"])
        sy = float(geometry.loc[uid, "pixel_spacing_row_mm"])
        if not np.isfinite([sx, sy]).all() or min(sx, sy) <= 0:
            raise ValueError(f"Invalid pixel spacing for {uid}")
        coords = group[["centroid_x_px", "centroid_y_px", "centroid_z_mm"]].to_numpy(float)
        labels = (
            fclusterdata(
                coords * [sx, sy, 1],
                cfg["nodules"]["cluster_distance_mm"],
                criterion="distance",
                method="single",
            )
            if len(group) > 1
            else np.ones(1, dtype=int)
        )
        clusters = []
        for label in sorted(set(labels)):
            subset = group.loc[labels == label]
            centre = subset[["centroid_x_px", "centroid_y_px", "centroid_z_mm"]].mean()
            malignancy = subset.malignancy.dropna()
            clusters.append(
                {
                    "series_uid": uid,
                    "patient_id": geometry.loc[uid, "patient_id"],
                    "n_readers": subset.reader_index.nunique(),
                    "annotation_ids": [
                        json.dumps([r.source_name, int(r.reader_index), r.nodule_id])
                        for r in subset.itertuples()
                    ],
                    **centre.to_dict(),
                    "bbox": [
                        int(subset.bbox_x0.min()),
                        int(subset.bbox_y0.min()),
                        int(subset.bbox_x1.max()),
                        int(subset.bbox_y1.max()),
                    ],
                    "z_min_mm": subset.z_min_mm.min(),
                    "z_max_mm": subset.z_max_mm.max(),
                    "diameter_mm_est": float(
                        max(
                            ((subset.bbox_x1 - subset.bbox_x0) * sx).max(),
                            ((subset.bbox_y1 - subset.bbox_y0) * sy).max(),
                        )
                    ),
                    "malignancy_median": float(malignancy.median()) if len(malignancy) else None,
                }
            )
        clusters.sort(key=lambda r: (r["centroid_z_mm"], r["centroid_y_px"], r["centroid_x_px"]))
        for index, row in enumerate(clusters):
            row["nodule_index"] = index
            rows.append(row)
    return pd.DataFrame(rows, columns=NODULE_COLUMNS)
