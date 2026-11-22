"""Map CT-GAN tampered scans back to their LIDC-IDRI source series (risk R-003).

CT-GAN rewrote UIDs, slice positions, slice thickness and the stored-value encoding, so
header and canonical-hash matching fail. Two content methods are used instead:

1. Candidates: LIDC series with the same slice count and pixel spacing.
2. Exact evidence: SHA-256 of each slice's HU array (stored value x slope + intercept,
   int32 little-endian). Any identical full slice is a unique fingerprint; the
   candidate with the most identical slices is the source.
3. Fallback for scans with no identical slice: Pearson correlation of 8x-downsampled
   HU volumes against each candidate; accepted only if r >= --min-r and the margin to
   the runner-up is >= --min-margin.

Outputs (under <data_root>/derived/hash_index/): ``ctgan_to_lidc_final.csv`` and
``force_test_lidc.txt``. Copy the latter to ``configs/splits/`` to apply it.
"""

import argparse
import csv
import glob
import hashlib
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pydicom

from medtamper.config import data_dir

log = logging.getLogger("map_ctgan_to_lidc")


def _files(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "*.dcm")))


def _hu(ds: pydicom.Dataset) -> np.ndarray:
    slope = float(ds.get("RescaleSlope", 1))
    intercept = float(ds.get("RescaleIntercept", 0))
    return ds.pixel_array.astype(np.float64) * slope + intercept


def _key(d: str) -> tuple[str, tuple[int, tuple[float, ...]], str]:
    f = _files(d)
    ds = pydicom.dcmread(f[0], stop_before_pixels=True)
    return d, (len(f), tuple(round(float(x), 4) for x in ds.PixelSpacing)), str(ds.PatientID)


def _slice_hashes(d: str) -> tuple[str, set[str]]:
    out = set()
    for f in _files(d):
        hu = np.rint(_hu(pydicom.dcmread(f))).astype("<i4")
        out.add(hashlib.sha256(hu.tobytes()).hexdigest())
    return d, out


def _small_volume(d: str) -> np.ndarray:
    rows = []
    for f in _files(d):
        ds = pydicom.dcmread(f)
        rows.append((float(ds.ImagePositionPatient[2]), _hu(ds)[::8, ::8]))
    rows.sort(key=lambda t: t[0])
    return np.stack([a for _, a in rows]).ravel()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-r", type=float, default=0.999)
    ap.add_argument("--min-margin", type=float, default=0.05)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    raw, out_dir = data_dir("raw"), data_dir("derived") / "hash_index"
    out_dir.mkdir(parents=True, exist_ok=True)
    lidc = [str(p.parent) for p in (raw / "lidc-idri" / "dicom").glob("*/*/*/.complete")]
    ctgan = sorted(
        str(p) for p in (raw / "ct-gan" / "extracted" / "CT_Scans").glob("*/*") if p.is_dir()
    )
    with ProcessPoolExecutor(args.workers) as ex:
        lidc_keys = list(ex.map(_key, lidc, chunksize=8))
        ctgan_keys = list(ex.map(_key, ctgan, chunksize=4))
    by_key: dict = {}
    for d, k, pid in lidc_keys:
        by_key.setdefault(k, []).append((d, pid))
    cands = {c: by_key.get(k, []) for c, k, _ in ctgan_keys}
    need = sorted({d for v in cands.values() for d, _ in v} | set(cands))
    with ProcessPoolExecutor(args.workers) as ex:
        hashes = dict(ex.map(_slice_hashes, need, chunksize=1))

    rows = []
    for c in ctgan:
        scored = sorted(((len(hashes[c] & hashes[d]), d, pid) for d, pid in cands[c]), reverse=True)
        exp, scan = Path(c).parent.name, Path(c).name
        if scored and scored[0][0] > 0:
            n, _, pid = scored[0]
            rows.append(
                [exp, scan, pid, "exact_hu_slice_sha256", f"{n}/{len(hashes[c])} slices identical"]
            )
            continue
        if cands[c]:
            v = _small_volume(c)
            rs = sorted(
                ((float(np.corrcoef(v, _small_volume(d))[0, 1]), pid) for d, pid in cands[c]),
                reverse=True,
            )
            margin = rs[0][0] - (rs[1][0] if len(rs) > 1 else -1.0)
            if rs[0][0] >= args.min_r and margin >= args.min_margin:
                rows.append(
                    [
                        exp,
                        scan,
                        rs[0][1],
                        "hu_correlation",
                        f"r={rs[0][0]:.4f}; runner-up margin {margin:.3f}",
                    ]
                )
                continue
        rows.append(
            [exp, scan, "", "unresolved", f"{len(cands[c])} geometry candidates, no accepted match"]
        )

    with open(out_dir / "ctgan_to_lidc_final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "ctgan_id", "lidc_patient", "method", "evidence"])
        w.writerows(rows)
    patients = sorted({r[2] for r in rows if r[2]})
    (out_dir / "force_test_lidc.txt").write_text("\n".join(patients) + "\n", encoding="utf-8")
    methods: dict[str, int] = {}
    for r in rows:
        methods[r[3]] = methods.get(r[3], 0) + 1
    log.info("scans=%d methods=%s patients=%d", len(rows), methods, len(patients))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
