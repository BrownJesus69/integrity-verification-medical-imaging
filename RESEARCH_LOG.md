# Research log

## 2026-11-22: Project initialization and data acquisition

**Decisions:** D-001 to D-010 recorded. Default sources were chosen under the instruction to download everything obtainable: LIDC-IDRI directly via the TCIA API, MSD Task01 for MRI, MedForge-90K as the external set. CT-GAN and BraTS 2021 are left as manual downloads because they need accounts. Cloud uploads and paper drafting are on hold until instructed.

**Access verification (live probes):**
- TCIA NBIA v1 `getPatient` / `getSeries` / `getImage` work without authentication for LIDC-IDRI. CT listing: 1,018 series, 1,010 patients, 243,958 images, total `FileSize` 128.4 GB. Every series reports license CC BY 3.0.
- MSD tarball URL returns HTTP 200 (S3, Last-Modified 2020-08-14).
- MedForge-90K: not gated, license C-UDA, commit `7bbf54f8…`, ~6.27 GB across ~100k files. Brain MRI, chest X-ray and fundus, all 2D JPEG.
- CT-GAN Kaggle metadata: 11.98 GB, AGPL-3.0. Anonymous download returns 404, so an account is needed.
- BraTS 2021 is not in the NBIA collection list. TCIA serves it through an IBM Aspera package (142 GB); the challenge page requires Synapse + form.
- medicaldecathlon.com failed TLS (certificate mismatch). The MSD license will be read from the tarball's `dataset.json`.

**Acquisition:**
- Pilot download of LIDC-IDRI-0001 (1 series): 133/133 images, zip sha256 `ff2f1f83…`, ~10 s. The full collection download then started with 4 workers, at about 10 series per 45 s.
- LIDC annotation files fetched (XML zip 9.03 MB, documentation, VOI schema, nodule counts, diagnosis sheet), with `SHA256SUMS`.
- MSD Task01 and MedForge-90K downloads started in the background.

**Engineering:** Git initialized; directory structure, storage config, `.gitignore`, stdlib-only acquisition scripts. Rust/Python scaffold implementation was handed off with a precise spec, to be reviewed before commit.

## 2026-11-22 (cont.): Verification, scaffold review, dataset findings

- **MSD Task01 complete.** Tar size matches Content-Length (7,608,266,240 B), sha256 `d4239113…`. Member paths are safe; extracted without `._*` AppleDouble files. `dataset.json`: license **CC-BY-SA 4.0**, release 2.0 (2018-05-04), 484 labelled training + 266 unlabelled test cases. R-013 closed.
- **LIDC header inventory (first 101 series):** transfer syntaxes are only Explicit VR Little Endian (84) and Implicit VR Little Endian (17), so there is no compressed pixel data so far (R-006 likely low). Bits (16,16,signed)=95 and (16,12,unsigned)=6, so canonical pixel hashing must handle both representations. `PatientIdentityRemoved=YES` in all 101.
- **MedForge-90K finding:** the Hub repo at the pinned commit is incomplete versus its card (no `real/`, 4 of 10 editors, no SFT/test JSON). Throughput on Windows is ~2 files/s, so the full-repo download was stopped and restarted on the brain-MRI subset only (the only part used, R-005).
- **Scaffold review:** the delegated implementation compiled only after the dependency and linker issues were fixed (the sandbox had no network and the host lacks MSVC). Changes made during review: added clap/anyhow/assert_cmd/hex via `cargo add` and centralized them in workspace deps; removed unused `thiserror` from `trust-policy`; moved the CLI test into the `verifier` package (a binary is only addressable by `cargo_bin` from its own package); added the cross-crate contract test `manifest_to_decision.rs`; anchored `/data/` in `.gitignore` (it had been hiding `medtamper/data`).
- **Test status:** Rust 22/22 pass (WSL; fmt + clippy `-D warnings` clean). Python 19/19 pass; ruff check and format clean.
- **Toolchain:** VS 2022 Build Tools 17.14 (VC workload) installed on instruction (R-015 closed). Native Windows run: Rust fmt/clippy clean, 22/22 tests pass.
- **MedForge download correction:** passing several patterns to one `hf download --include` made the CLI treat the extra values as file names, so only `flux.1-dev` was fetched while the command still reported success. The download was switched to `snapshot_download(allow_patterns=[...])`. Expected brain-MRI forgery images on the Hub: 8,104.
- **LIDC-IDRI download complete:** 1,018/1,018 CT series, 0 failures, 1,018 ledger entries. Full header inventory: Implicit VR LE 746, Explicit VR LE 272 (no compressed syntaxes, so R-006 is mitigated); (16,16,signed) 731, (16,12,unsigned) 287; `PatientIdentityRemoved=YES` in all 1,018.
- **CT-GAN acquired and verified** (project lead downloaded; 22,768 files, 11.98 GB, CRCs OK). UIDs are re-anonymized, so the LIDC mapping needs image matching (R-003).
- **BraTS 2023 GLI metadata:** the mapping sheet shows 1,133 subjects, 118 with two timepoints, and 285 cases linked to BraTS2017 (overlap with MSD, R-004). The large training zip is being re-fetched via the Synapse CLI (only syn51514132 is needed).
- **Phase 1 dependency decisions:** dicom-rs core sub-crates (`dicom-object/-core/-dictionary-std` 0.10.1) instead of the umbrella crate, which avoids JPEG/EXR codecs. `ed25519-dalek` pinned to the mature 2.2.x line rather than 3.0.0; keys are seeded by `getrandom`. The dicom-rs API was verified on real LIDC files (explicit and implicit VR): raw PixelData length 524,288 = 512×512×2.

## 2026-11-22 (cont.): Phase 1 integrity layer implemented and validated

- Implementation was delegated with a full specification (canonical pixel/metadata/series hashing, Ed25519 manifests, trust store, ordered provenance evaluation, `keygen|hash|sign|verify|trust-store` CLI) and then reviewed line by line.
- **Review fixes:**
  - (1) The manifest `canon` and declared `modality` were not checked against the content. A manifest from another canonicalization would have been reported as an *integrity violation*, a false tampering claim. It is now `Malformed`.
  - (2) Order comparison used absolute `position_index`. On real LIDC data, deleting one slice produced 119 mismatches. It now flags only objects outside the longest run of preserved relative order. Regression tests were added for deletion, insertion and moving a slice.
- **Tests:** 58 pass (plus 1 real-data test run on demand); fmt and clippy `-D warnings` clean on native MSVC.
- **Real-data validation (LIDC-IDRI-0001, 133 slices, on a copy, release build):** sign 1.44 s and verify 0.30 s (single run, warm cache; *not* the E9 benchmark). Manifest is 44,037 B. Clean copy → `verified` (exit 0). Results for each attack:

  | Attack | Result | Mismatch reported |
  |---|---|---|
  | 1-bit flip of one pixel | `integrity_violation` | exactly 1: that SOPInstanceUID, `Pixel` |
  | SliceThickness edit | `integrity_violation` | exactly 1: `Metadata` |
  | Slice deleted | `integrity_violation` | exactly 1: the deleted UID, `SeriesStructure` |
  | Slice duplicated | `integrity_violation` | exactly 1: `SeriesStructure` |

  The audit log line contains no paths and no pixel data.

## 2026-11-22 (cont.): Phase 1b NIfTI integrity; LIDC hash index; CT-GAN exact-match attempt

- **LIDC canonical hash index:** all 1,018 series hashed with `medtamper-verify hash` (6 workers): 0 errors, 6 min 38 s wall for ~130 GB (≈330 MB/s aggregate; likely disk-bound). Stored at `derived/hash_index/lidc/<SeriesUID>.json`.
- **CT-GAN → LIDC exact matching:** canonical slice-hash lookup links only 1/100 CT-GAN scans (34/133 slices). CT-GAN rewrote pixel values as well as UIDs, so R-003 needs HU/geometry-based matching.
- **Phase 1b:** the delegated run could not write (sandbox), so it was implemented directly from the spec (D-015).
  - **Built:** NIfTI-1 streaming canonicalization, dispatcher `digest_path`, generalized `ContentSummary` (kind/UIDs/case id/optional modality), and CLI support (`--modality` required for NIfTI; default sidecar `<stem>.medtamper.json`; audit `case_id`).
  - **Tests:** 78 pass, plus 2 real-data tests run on demand. The DICOM structure hash of LIDC-IDRI-0001 is unchanged versus the pre-refactor index.
- **Real MSD validation (BRATS_001, 240×240×155×4 float32, 142 MB decompressed):**
  - Clean file → `verified`.
  - +1.0 on a single voxel (971→972) → `integrity_violation` with exactly one mismatch (`BRATS_001`, `Pixel`).
  - `.nii.gz` and its decompressed `.nii` give identical hashes.
  - Sign and verify ≈0.16 s each (single run); manifest 1,209 B.
  - The label file (uint8) also round-trips.
