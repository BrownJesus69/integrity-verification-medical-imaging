"""Download LIDC-IDRI CT series from the public TCIA NBIA REST API (v1).

The v1 endpoints serve public collections without authentication. Each series
is fetched as a zip, extracted to a staging directory, checked against the
image count TCIA reports, and only then moved to its final location and marked
complete. Re-running the script skips completed series, so it is resumable.

Layout::

    <data_root>/raw/lidc-idri/
        metadata/series_ct_<date>.json     snapshot of the series listing used
        dicom/<PatientID>/<StudyUID>/<SeriesUID>/*.dcm
        dicom/.../<SeriesUID>/.complete    JSON marker (count, zip sha256, time)
    <data_root>/logs/acquisition/lidc_idri.jsonl

Usage::

    # pilot: first 30 patients by ID
    python python/scripts/acquire/download_lidc_idri.py --patients 30
    # full collection (~128 GB)
    python python/scripts/acquire/download_lidc_idri.py --all --workers 4
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from _common import append_ledger, data_root, log, safe_extract_zip, sha256_file, utc_now

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "LIDC-IDRI"
USER_AGENT = "medtamper-acquire/0.1 (research dataset download)"


def _get(url: str, timeout: int = 300) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def list_ct_series() -> list[dict]:
    q = urllib.parse.urlencode({"Collection": COLLECTION, "Modality": "CT", "format": "json"})
    return json.loads(_get(f"{API}/getSeries?{q}"))


def download_series(
    series: dict, root: Path, tmp_root: Path, ledger: Path, retries: int = 4
) -> str:
    uid = series["SeriesInstanceUID"]
    final = root / "dicom" / series["PatientID"] / series["StudyInstanceUID"] / uid
    marker = final / ".complete"
    if marker.is_file():
        return "skipped"

    expected = int(series["ImageCount"])
    zip_path = tmp_root / f"{uid}.zip"
    stage = tmp_root / f"{uid}.stage"
    url = f"{API}/getImage?{urllib.parse.urlencode({'SeriesInstanceUID': uid})}"

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            shutil.rmtree(stage, ignore_errors=True)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=600) as resp, zip_path.open("wb") as fh:
                shutil.copyfileobj(resp, fh, length=1 << 20)
            zip_sha = sha256_file(zip_path)
            files = safe_extract_zip(zip_path, stage)
            dcm = [p for p in files if p.suffix.lower() == ".dcm"]
            if len(dcm) != expected:
                raise RuntimeError(f"image count mismatch: got {len(dcm)}, TCIA reports {expected}")
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                shutil.rmtree(final)
            shutil.move(str(stage), str(final))
            rec = {
                "collection": COLLECTION,
                "patient_id": series["PatientID"],
                "study_uid": series["StudyInstanceUID"],
                "series_uid": uid,
                "image_count": len(dcm),
                "zip_sha256": zip_sha,
                "zip_bytes": zip_path.stat().st_size,
                "tcia_file_size": series.get("FileSize"),
                "license": series.get("LicenseName"),
                "downloaded_utc": utc_now(),
            }
            marker.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            append_ledger(ledger, rec)
            zip_path.unlink(missing_ok=True)
            return "downloaded"
        except Exception as exc:  # retried, then surfaced to the caller
            last_err = exc
            log(f"{series['PatientID']} {uid}: attempt {attempt} failed: {exc}")
            time.sleep(min(60, 5 * attempt))
    zip_path.unlink(missing_ok=True)
    shutil.rmtree(stage, ignore_errors=True)
    raise RuntimeError(f"{uid} failed after {retries} attempts: {last_err}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--patients", type=int, help="download the first N patients (sorted by PatientID)"
    )
    g.add_argument("--all", action="store_true", help="download every CT series in the collection")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = data_root() / "raw" / "lidc-idri"
    tmp_root = data_root() / "cache" / "lidc-idri-staging"
    ledger = data_root() / "logs" / "acquisition" / "lidc_idri.jsonl"
    for p in (root / "metadata", tmp_root):
        p.mkdir(parents=True, exist_ok=True)

    series = list_ct_series()
    snap = root / "metadata" / f"series_ct_{utc_now()[:10]}.json"
    snap.write_text(json.dumps(series, indent=1), encoding="utf-8")
    series.sort(key=lambda s: (s["PatientID"], s["SeriesInstanceUID"]))
    if args.patients:
        keep = sorted({s["PatientID"] for s in series})[: args.patients]
        series = [s for s in series if s["PatientID"] in set(keep)]
    total_gb = sum(int(s.get("FileSize") or 0) for s in series) / 1e9
    n_patients = len({s["PatientID"] for s in series})
    log(f"{len(series)} CT series from {n_patients} patients (~{total_gb:.1f} GB)")

    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_series, s, root, tmp_root, ledger): s for s in series}
        for i, fut in enumerate(as_completed(futs), 1):
            s = futs[fut]
            try:
                counts[fut.result()] += 1
            except Exception as exc:
                counts["failed"] += 1
                log(f"FAILED {s['PatientID']} {s['SeriesInstanceUID']}: {exc}")
            if i % 10 == 0 or i == len(series):
                log(f"progress {i}/{len(series)} {counts}")
    log(f"done {counts}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
