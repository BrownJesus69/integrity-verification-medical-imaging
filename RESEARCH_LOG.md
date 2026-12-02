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
- **CT-GAN → LIDC mapping (R-003):** CT-GAN rewrote UIDs, z-positions, thickness and the stored-value encoding (intercept 0, HU stored directly).
  - **Exact matching:** geometry prefilter (slice count + pixel spacing) plus exact per-slice HU SHA-256 maps 98/100 scans to 96 LIDC patients. The median fraction of identical slices is 0.73 (min 0.04: even a single identical 512×512 HU slice is a unique fingerprint).
  - **Scan 1402:** had no exact slice; maps to LIDC-IDRI-0011 by HU correlation, r = 1.0000 versus ≤0.894 for the other candidates (max diff 866 HU, a localized edit).
  - **Scan 1003:** 480 slices, a geometry absent from LIDC; source unresolved.
  - **Outputs:** `derived/hash_index/ctgan_to_lidc_final.csv`; `force_test_lidc.txt` (97 patients). The analysis scripts are to be moved into `python/scripts/` once the Phase 2a code lands.

## 2026-11-22 (cont.): Phase 2a — metadata, nodules, splits

- **Implementation:** delegated (write access confirmed) and reviewed; 48 Python tests pass.
- **Review fix:** forced (CT-GAN source) patients were added on top of the test fraction, which would make test ~23% and train ~63%. They now fill the per-stratum test quota. Regression tests were added (D-016).
- **Hash index format:** regenerated in the current `ContentDigest` format, since the metadata builder correctly rejected the old index (no `kind`). 1,018/1,018 structure hashes are identical to the previous index.
- **Metadata build (real data, 3 workers; 8 workers exhausted available commit memory):** 576 s.
  - **LIDC:** 1,018 series / 1,010 patients, 0 missing hashes, 2 series with z-gaps. Slice thickness 0.6-5.0 mm (median 2.0). Manufacturers: GE 670 / Siemens 205 / Philips 74 / Toshiba 69.
  - **LIDC annotations:** 20,383 (7,050 >=3 mm, 13,333 <3 mm), 21,804 non-nodules, 283 radiograph XMLs skipped, 0 unmatched patients.
  - **LIDC nodules:** 2,700 clusters (readers 1/2/3/4 = 810/504/488/898); 796 patients have a >=2-reader nodule.
  - **MSD:** 484 cases, all with tumour.
- **MSD duplicates:** 162 near-duplicate pairs (116 at r = 1.0000). Spot-checked (BRATS_001/275, 002/293): the same FLAIR linearly rescaled with identical labels (Dice 1.0). MSD Task01 = **343 independent subjects**, not 484.
- **Splits v1:** LIDC 706/151/153 patients; MSD 241/51/51 groups. The independent audit found 0 duplicate pairs split, 97/97 forced patients in test, and 0 CT-GAN sources outside test.
- **Correction:** the MedForge Hub release does include `real/` and 10 editors (the earlier claim came from a truncated listing). The remaining brain-MRI editors and real images are downloading.
- **BraTS 2023:** GLI-Validation (no labels) and MEN-Training (1,000 meningioma) archives are verified (CRC OK). The GLI-Training download by the project lead is in progress.

## 2026-11-22 (cont.): MedForge-90K brain-MRI subset complete

- **Windows path limit:** the redownload failed on HF cache `.incomplete` paths longer than 260 characters. The remaining files were fetched into a short temporary root (`E:\mf`) and then moved into `raw/medforge90k`. Long-path support was not enabled (system setting).
- **Verification against the pinned commit's full `list_repo_files`:** the first check found 27,285 files missing (SD-3.5-large gt from the interrupted first run, and `real/gt`, which the earlier pattern did not cover). These were fetched, and a re-check shows **130,449/130,449 brain-MRI files present, 0 missing**. 713 overlapping files were byte-identical to those already present.
- **Counts:** 20,088 forgeries across 10 editors (1,967-2,032 each), each with bbox_mask/cot/explanation/triplet gt; 9,998 real images. `real/gt/explanation` has 10,000 files against 9,998 images (not investigated; text only, unused for scoring). 0 `.py` files fetched.
- **Supersedes** the earlier "expected 8,104 brain-MRI forgery images" figure, which came from the truncated listing.

## 2026-11-23: Phase 2b pilot generation, BraTS 2023 data, MSD split leakage fixed

- **Pilot tampered set (pilot v1, 60 subjects × 12 families, 2 workers):** generation took 31 min and `--verify` (re-sample parameters from seeds, replay, compare every file hash) 63 min, both exit 0. 615/620 written, 32 GB (LIDC 28.2 GB, ~0.94 GB per subject; MSD 2.8 GB).
  - **Skips:** 2 MSD `lesion_removal` (whole tumour above `max_region_voxels`, as configured) and 3 MSD `copy_move` (placement attempts exhausted).
- **Copy-move sampler fix:** uniform corner sampling over the whole field of view rarely placed both patches inside a brain that fills a small part of the volume, which quietly biased the family toward large brains. The sampler now draws only from corners whose whole patch lies in anatomy, using an exact summed-volume table (`box_corners`, tested against brute force). After regenerating, all **560/560 non-copy-move recipes are byte-identical** to the first run (a second, independent determinism check), and copy-move wrote 60/60.
- **Lesion-insertion QA:** in 8 random pilot CT scans, 100% of each insert's support lies inside the source lung mask; overlays confirm parenchymal placement.
- **BraTS 2023 archives:** GLI validation (219 unlabelled, 199 subjects), MEN training (1,000 cases, 944 subject numbers) and GLI training (1,251 cases, 1,133 subjects; downloaded 2026-11-23) were verified and extracted. Details are in DATASET_REGISTRY.
  - **Fastlane samples:** the 5 labelled "fastlane" cases are byte-identical to 5 GLI validation cases.
- **BraTS GLI ↔ MSD (R-004):** 262 GLI training cases are exact MSD scans (r > 0.999, median tumour Dice 1.0), covering 378/484 MSD cases. There is a clean gap: no best match in (0.98, 0.999]. No validation case overlaps.
- **MSD split leakage found and fixed (D-018):** the same analysis showed that MSD contains repeat scans of one patient (e.g. BRATS_208-216). These correlate at 0.98 <= r < 0.995, below the v1 near-duplicate threshold, and 48 such pairs crossed v1 splits.
  - **Testing the linking rule against identities:** BraTS 2023 Local IDs showed that r alone is not specific (verified different-patient pairs at r 0.98), and that a looser adjacency rule was 0/13 correct.
  - **New rule:** link when r >= 0.995, or r >= 0.98 corroborated by close case numbers or tumour overlap. Splits v2: MSD 309 groups (216/48/45); LIDC unchanged.
  - **Pilot v2:** the cohort was redrawn (LIDC identical, MSD 28/30 new) and regenerated as tampered set `v2`.
- **Pilot tampered set v2 (2 workers):** generation took 32 min and `--verify` 63 min, both exit 0. 616/620 written.
  - **LIDC:** all 310 recipes' output hashes are byte-identical to v1 (only `config_sha256` differs), which is a third determinism check.
  - **MSD:** 306 written. The 4 skips are all `lesion_removal` on test subjects (BRATS_132, 145, 320, 331), each with a whole tumour above `max_region_voxels`. Copy-move wrote 30/30.
  - **Held-out eligibility:** with the 60,000-voxel cap, only 16/64 MSD test cases could ever receive `lesion_removal` (median whole tumour 94,222 voxels). Held-out MRI removal therefore covers small tumours only (R-018). The cap is unchanged; this is a decision for Phase 4.
- **Test fix:** a config-error test edited the literal `version = "v1"`, so after the bump to v2 it quietly validated an unchanged config. It now matches any version and asserts that each edit target exists exactly once. Python 131 pass; Rust 78 pass / 2 ignored.
- **Housekeeping:** the superseded tampered set v1 was deleted on instruction (E: 399 GB free).

## 2026-11-23 (cont.): Phase 2c — trust-state simulation on the pilot (D-019)

- **Implementation:** delegated and reviewed (`medtamper.trust_sim`, `scripts/simulate_trust_states.py`, `configs/trust_sim.toml`). All 616 written pilot samples were run through the release `medtamper-verify` under 11 scenarios: 6,776 verifier decisions in 26.8 min (3 workers).
- **Result:** 6,776/6,776 decisions match the expectation table, and 6,776/6,776 labels agree with the Python mirror of the decision table.
  - Observed states: Valid 1,292, Missing 1,232, UntrustedSigner 1,232, Replayed 624, Malformed 616, SignatureInvalid 616, ValidDerivation 612, ContentMismatch 552. Every expected state was observed.
  - All 60 clean controls written by the tampering pipeline verify `verified` against a signature over the raw source.
- **No false accepts outside the documented blind spot:** a tampered sample was accepted only in `signed_after_tamper` (556/556, by construction). Under the source signature, 556/556 tampered samples were rejected or quarantined. A tampered sample re-signed as a lossless derivation of its source was quarantined (`derivation_altered_content`) in 552/552 cases; the other 4 were `Replayed` (below).
- **Cryptographic localization** (source-signed tampered samples with a content comparison): 552/552 exact against recipe ground truth.
  - CT: per slice, with pixel precision and recall 1.0 in every family; deleted and duplicated slices are flagged as series-structure changes.
  - MRI (NIfTI): per volume only.
  - 9/9 orientation-flip metadata edits on CT also produce series-structure findings, because the verifier's geometric slice order changes. These are recorded separately.
- **Correction (first full run, 8/6,776 disagreements):** 4 CT `identity` metadata edits (rewritten PatientID and Study/Series UIDs) verify as `Replayed`, not `ContentMismatch`. Subject binding is checked before content. The verifier was correct and the table was fixed (D-019). Consequence: identifier rewrites are quarantined, not rejected, and have no slice localization.
- **Bug fixed:** non-strict `Path.resolve()` on a not-yet-created directory intermittently returned a `//?/`-prefixed path under concurrent creation, which made the containment check reject valid paths. The check now resolves only existing ancestors (regression tests added).
- **Systems (E9 pilot figures):** verify wall time (process included) median 0.37 s / p95 0.63 s per CT series and 0.30 s / 0.35 s per MRI volume. Median manifest size is 57.6 KB for CT (one entry per slice) and 1.2 KB for MRI.
- **Tests:** Python 201 pass, 1 skipped (the symlink-escape test needs a Windows privilege).

## 2026-11-23 (cont.): Phase 3a — localizer bring-up (D-020, D-021, EXP-20261123-01)

- **Environment (D-020):** torch 2.14.1+cu126 (explicit uv index), MONAI 1.6.2, onnx 1.23.2, onnxruntime 1.32.0 (CPU). The RTX 4080 Laptop GPU (12 GB, sm_89) is visible and supports bf16.
  - An ONNX parity probe on a MONAI BasicUNet gave a maximum difference of 0.004 for CUDA torch with TF32 on vs onnxruntime, and 2.7e-6 for CPU torch vs onnxruntime. TF32 therefore stays off (`allow_tf32 = false`).
  - The exporter needs `verbose=False` (or `-X utf8`) on this cp1252 console.
- **Implementation (D-021):** delegated and reviewed. Covers the lossless hash-identified cache, CT/MRI/naive normalization, 1/3/5-slice slabs, a Bernoulli positive sampler, a 1.94M-parameter U-Net with a slice head, bf16 training, and per-family validation metrics. Review fixes:
  - containment checks on not-yet-created roots;
  - a subject-filtered build no longer drops other subjects from the manifest.
- **Cache v2 (`derived/cache/v2`):** 450 train/val samples (LIDC 180/45, MSD 180/45; 9 families × 50), 75,433 slices, 1,464 positive, 62 GB.
  - The first build with 3 workers ran out of memory: about 9 GB of commit memory was free alongside other applications. Rebuilt with 1 worker in 21.4 min.
  - The manifest was written only at the end, so that crash lost all progress. The builder now persists `manifest.partial.json` after every sample and resumes after re-hashing, and `load_cache` refuses a cache while a partial file exists. The v2 manifest is unchanged and re-verifies (SHA-256 `2e6cbdfe…`).
- **Pilot trainings:** 8 runs × 1,000 iterations, all exit 0, peak reserved VRAM 0.98–1.07 GiB, 5–12 min each, CPU-bound on data loading. Results and caveats are in EXPERIMENT_REGISTRY (EXP-20261123-01).
  - **What worked:** 2.5D models localize the inter-slice families (duplicate/reorder/substitute: CT Dice 0.52–0.95, mri_3 0.81–0.86). 2D models localize none of them.
  - **What didn't:** pixel-content families remain near zero Dice. Max-over-slices volume scoring is weak; in ct_2d all copies of a subject share the same untouched maximum slice, which gives AUROC exactly 0.5.
  - **Status:** bring-up only, not hypothesis evidence.
- **Reproducibility gap:** the runs recorded HEAD `0a61bb0` while the Phase 3a code was uncommitted. `summary.json` now records `git_dirty`.
- **Tests:** Python 258 pass, 1 skipped; ruff and format clean.

## 2026-11-23 (cont.): Phase 3b/3c — calibration, ONNX export, Rust inference (D-022, EXP-20261123-03)

- **Parallel delegation:** two implementers worked at once with disjoint file scopes. 3b covered calibration, volume scoring, the abstention band, LOSO reporting and `calibration.json`. 3c covered ONNX export with parity, the Rust `ort` backend (dynamic load of the pinned wheel's onnxruntime 1.32.0 DLL, no build-time download) and Rust parsing of the calibration contract. Both were reviewed; the interface between them is the versioned `medtamper.calibration/1` JSON.
- **Spec error caught in review:** the 3b plan expected a fitted temperature of T0 for logits z/T0. The correct value is 1/T0, and the implementer used it.
- **Temperature scaling failed on real data (fixed):**
  - Pilot validation slice prevalence is 1.7% (CT) and 2.3% (MRI), while training samples 50/50. Temperature scaling has no intercept and cannot correct the prior. Its LOSO slice NLL was 0.45–0.70, worse than a constant prevalence guess (0.085–0.115), and two fits hit the T = 20 bound.
  - Platt scaling was added and made primary (config v2). Its LOSO NLL is ≤ the constant guess in 8/8 models and below isotonic in 8/8, and the intercepts (−3.4 to −4.4) match the validation log-odds.
- **Boundary instability (fixed):** the first Rust↔Python calibration cross-check matched scores to 1e-6 but had state differences in 4/8 runs. The cause: thresholds equal to validation scores put those volumes on a boundary. Thresholds now sit at gap midpoints, which leaves the validation rates unchanged, and both sides use the same fp32 inputs and f64 arithmetic. Result: 450/450 states identical.
- **Export and runtime parity:** 8/8 models pass, with PyTorch↔onnxruntime ≤ 2.9e-5 and Rust↔onnxruntime exactly 0. A negative control (wrong model) fails as expected.
- **Not evidence:** volume AUROC is 0.50–0.71 and band rates rest on 5 clean volumes per modality.
- **Tests:** Rust 85 pass / 4 ignored (the parity and cross-check tests need artifacts and were run on all 8 models); Python 318 pass / 1 skipped; fmt, clippy (`-D warnings`) and ruff clean.
- **Process note:** a Python `write_text` on Windows briefly wrote EXPERIMENT_REGISTRY.md as cp1252 with CRLF line endings; it was repaired. Record edits now go through byte-level UTF-8 writes.
- **5× training probe (EXP-20261123-02, ct_3 and mri_3 at 5,000 iterations, same seed):** both runs exited 0 at ≤ 1.04 GiB peak VRAM.
  - **MRI improves broadly:** volume AUROC 0.65 → 0.78, pixel Dice 0.14 → 0.33; lesion insertion Dice 0.08 → 0.42 and slice duplication 0.05 → 0.31.
  - **CT does not:** intensity, lesion insertion and noise stay at Dice 0, and copy-move improves to 0.24. The CT bottleneck is therefore not the iteration count alone.
  - Input scaling, positive-pixel fraction and loss balance are untested candidates for Phase 4.
  - The exact code is preserved as a hashed snapshot because the tree was uncommitted.

## 2026-11-23 (cont.): Phase 3 item 8 — end-to-end smoke test (EXP-20261123-05), run in parallel with the CT ablation

- **Implementation** (delegated, reviewed):
  - `dicom-integrity` returns the canonical digest and the decoded stored pixels from one read; existing digests are unchanged;
  - `inference::ct` reproduces the training CT transform (slope 1 / integer intercept, f32 clip, ÷ 1000, clamped slabs);
  - `medtamper-verify analyze` checks model and calibration identity (ONNX hash against `export.json`, `run_id`, model triple) and counts 26-connected regions;
  - `verify` accepts a bound `--analysis` or runs the model inline;
  - the decision table is untouched.
- **Result:** 60 held-out pilot CT series × 3 trust scenarios. All 14 check types pass (180/180 decisions match the decision table and its invariants), Rust equals Python exactly on 12 series, and a mismatched analysis is refused.
  - Latency: `analyze` takes a median of 19 s per series (0.11 s/slice, 4 threads, shared CPU) at a peak RSS of about 2.5 GB; `verify` takes 0.56 s.
  - No accuracy is reported on these test subjects.
- **New risk R-019:** precomputed analyses are unsigned. The decision table bounds the impact to removing an advisory.
- **Process failure and fix:** to speed up the CT ablation I set `num_workers = 2`. With concurrent test and build jobs, the spawned workers exhausted commit memory: 3 runs died and 2 tests failed (one because a test edits the literal `num_workers = 0`).
  - Reverted to 0 and relaunched (attempt 2). The failed partial runs are kept and labelled in EXPERIMENT_REGISTRY.
  - Lesson: on this machine, parallel data loading needs headroom that concurrent jobs do not leave.
- **CT edit magnitudes (diagnostic for EXP-20261123-04, 20 LIDC train subjects, medians within mask):**
  - noise 6.5 HU against 69 HU local texture std;
  - intensity 15.5 against 140;
  - lesion insertion 617 HU but 0.24% of a 256² crop (and nodule-like);
  - copy-move 536.
  - The noise and intensity edits sit well below the natural texture, which motivates the residual channel.

## 2026-11-23 (cont.): Phase 4 planning and first implementation wave

- **Hypotheses made explicit:** H1–H6 were referenced by ID but never written in the project files. They are now quoted verbatim from the project command in MASTER_PLAN, with operational tests in `plans/phase4-plan.md`. H1's false-authenticity rate is 0 by construction (D-002); its empirical content is the binary detector's error and review-queue quality.
- **Decisions (project lead):**
  - delta cache with all families (D-024, closes R-017);
  - keep the R-018 cap with size-stratified reporting;
  - MedForge via the naive 2D model only;
  - consistency checks feed the forensic state (D-023).
- **Wave 1, three parallel implementers on disjoint files, all reviewed:**
  - **P1 delta cache:** `medtamper.delta`; a pure `make_sample` split from the writer with byte-identical recipes; ~2 KB per synthetic delta. The CT orientation metadata edit re-sorts slices and needs a full override, which is stored exactly. Full-cohort LIDC series choice: gap-free first, then most slices, then UID, the same order as the pilot (8/1,010 patients have several series; 2 patients have gaps in all of theirs). All 1,018 LIDC series satisfy the lossless rescale contract.
  - **P2 statistics:** patient-cluster bootstrap and paired bootstrap; AP; risk at coverage; the binary detector (Youden / FPR); false-authenticity counting; 26-connected lesion detection, FROC interpolation and HD95; results writers. Note: bootstrap copies the frame per resample, so aggregate to patients before bootstrapping slice-level data.
  - **P3 consistency checks (D-023):** Rust `check` command; `analysis/2` with `model_state` + consistency report; `verify` recomputes the report from its own read and requires equality. Hard findings raise the state to `Suspicious` and keep the model score. Tolerances are provisional until the train/val study.
- **Expected coverage of the consistency checks:** the tamper code keeps the original IPPs on slice operations. Deletions leave a position gap and duplications a duplicate position and InstanceNumber, so the checks should catch both. Reorder and substitute leave no geometric trace, and NIfTI has no per-slice geometry.
- **Memory discipline:** commit memory is the binding limit (as low as 3.4 GB free during this wave).
  - The ablation run `ct_3_residual_posw` crashed inside torch under memory pressure and was rerun alone.
  - New work is launched only when headroom allows, with test runs limited to focused files and single-threaded BLAS.

## 2026-11-23 (cont.): Phase 4 wave 2 — CT gate, delta acceptance, consistency tolerances, delta-backed training

- **CT input gate (D-025):** all four variants failed the pre-registered rule. Noise and intensity stay at Dice 0 in every configuration, and copy-move Dice drops with residual or weighting. Phase 4 keeps `hu1000`. This is a negative result, recorded in EXP-20261123-04.
- **Delta cache acceptance (D-024):** on the 60 pilot subjects, recipes are byte-identical (616/616) and reconstructions bit-identical to the verified legacy cache (450/450). The full-cohort build started (2 workers, ~16 h).
  - **Profile (one LIDC subject, ~109 s):** writing and hashing the tampered DICOM (needed for recipe output hashes) 28 s; anatomy masks recomputed per family 25 s; lesion-placement distance transforms 12 s; delta encode/verify/hash ~35 s.
  - Caching anatomy and copy-free hashing could save ~35%. That was not done, to avoid re-running acceptance; 2 workers give ~2×.
- **Consistency tolerances frozen on train/val (D-023 amendment):**
  - clean raw LIDC hard-fire rate 0.81% (7/865, all genuine source irregularities);
  - `slice_delete` and `slice_duplicate` detected 25/25 each;
  - every other family 0/25.
  - A study-script bug (MSD samples addressed as DICOM folders) was fixed and covered by a test.
- **P4 delivered and reviewed:**
  - `data/sources.py` (legacy and delta volume sources with windowed reads) and `load_delta_cache` (train/val only, no held-out, no metadata);
  - crop-first CT batches, bit-identical, 2.01× faster on synthetic data, including the residual halo at image borders;
  - learning-curve evaluation on a seeded fixed val subset with RNG isolation;
  - `bench_loader.py`.
  - Full suite 520 passed / 2 skipped.

## 2026-11-24: delta build stall, diagnosis and fix

- **Symptom:** the full-cohort build stopped logging at 00:19 after LIDC-IDRI-0065, but both workers stayed busy. No Windows crash event for the build's processes; the low-memory events are from the earlier ablation runs.
- **Cause:**
  - The builder consumed results in submission order. When the worker task for LIDC-IDRI-0066 raised, `future.result()` left the loop, and the `ProcessPoolExecutor` context exit then waited for every remaining subject without recording any of them or logging the error.
  - LIDC-IDRI-0066 is the largest series (733 × 512 × 512; median 141 slices). Rebuilt alone with 1 worker, it verifies cleanly in 541 s, so the failure was transient, most likely memory exhaustion with ~6 GB of commit memory free.
  - About 4 h of worker output (subjects 0067–0291) was never recorded and is rebuilt on the restart.
- **Fix (`delta/build.py`):**
  - results are recorded as each subject completes (`as_completed`), and each failure is logged at once with its traceback;
  - the build continues and raises `DeltaError` at the end, naming the failed subjects; verified subjects stay checkpointed.
  - New test: `test_failed_subject_does_not_block_others`. Delta tests: 51 passed.
- **Restart:** 2026-11-24 04:27, 2 workers, with an automatic 1-worker retry pass for any failed subject. It resumed with all 124 recorded subjects re-verified and reused.
- **Unrelated:** a separate Windows service on this machine (`TradingLiveRefresh`, from `E:\trading`) exits and restarts about every 37 min. It is not part of this project.

## 2026-11-24: Phase 4 wave 3 (built while the delta build runs)
- **4e predictor** (`plans/phase4e-predict.md`).
  - Writes per-slice raw logits and per-sample 3D Dice/IoU, HD95 (single-component GT, pre-specified families) and region counts on a fixed threshold grid, plus packed 0.5 masks. Later tables can then be computed without touching the test set again.
  - Test discipline: calibration must exist first, every access is logged, and completed test outputs are never rerun.
  - Reviewer fix: the configured `experiments_dir` replaces a hard-coded path.
- **4f E9 tool** (`plans/phase4f-e9-bench.md`): `medtamper-bench hash|series|inference`. BLAKE3 is a benchmark-only dependency; manifests stay SHA-256. Timings wait for an idle machine.
- **4g matrix driver** (`plans/phase4g-matrix.md`): `[matrix]` config support, seed override, per-run `code_state.json`/`code_snapshot/`, `scripts/run_matrix.py`.
  - Reviewer fixes: a manifest-only cache identity for `--status`, and `--retry-failed`.
- **Full suite after all three:** 603 passed / 1 skipped.
- **Open for the project lead:** the naive model's iteration budget when the budgets are frozen.
  - The larger per-modality budget, or the sum (equal total compute to the two branch models).

## 2026-11-25: full-cohort delta cache complete
- **Build:** finished 08:36. The first pass exited 0 after 28.1 h, roughly 75% over the ~16 h estimate (MSD went at ~144 subjects/h, the LIDC CT subjects far slower). No subject failed, so the retry pass was not needed.
- **Totals:** 1,494 subjects, 15,301 samples, 230.1 GB.
- **73 skips, all rule-based:**
  - 46 MSD `lesion_removal` above `max_region_voxels`, leaving 18/64 MSD test subjects for held-out removal (R-018);
  - 24 LIDC `lesion_removal` with no nodule clusters;
  - 3 LIDC `lesion_insertion` with no valid centre.
- **Checks:**
  - pilot cross-check on the full cache: 616/616 recipes and 450/450 reconstructions bit-exact;
  - stratified spot check: 75 samples, every hash verified, 0 failures.
- **Next:** loader benchmark on real data, then the per-modality learning curves.

## 2026-11-25 (cont.): Phase 4 wave 4 (parallel to the budget runs)
- **Loader benchmark on real data** (`plans/phase4d-delta-training.md`):
  - CT delta with crop-first: 0.18 s/batch, 1.44× faster than without crop-first (the target was 2×);
  - legacy pilot cache: 0.12 s/batch;
  - MRI/naive delta: 3.7–4.9 s/batch cold, from the one-time per-sample normalization statistics, cached afterwards;
  - all batches bit-identical to the legacy path.
- **D-026:** budgets come from separate full-schedule runs (cosine annealing makes mid-run checkpoints under-annealed). The runs started 13:20; `configs/train.toml` now uses `cache_backend = "delta"`. Tests that build legacy fixtures set the legacy backend explicitly (7 test-only edits).
- **4h evaluation driver** (`plans/phase4h-evaluate.md`): E3/E4/E5/E7 tables with patient-cluster bootstrap, joint paired bootstrap across seeds, and stratified-only MSD removal. Open follow-up: parallelize over measures (~2 days single-process at test scale).
- **4i CT-GAN** (`plans/phase4i-ctgan.md`, D-027):
  - voxel ground truth by exact difference from the matched LIDC source;
  - CT-GAN rewrites a whole 64³ cube, so the masks are graded |Δ| > 0/10/50 HU;
  - 68 tampered and 30 control scans; labels agree 108/108 and 56/56;
  - external cache 17 GB.
- **4j full trust simulation** (`plans/phase4j-trust-full.md`): streams one test subject at a time (regenerate, verify, simulate, delete); the real run started.

## 2026-11-25 (cont.): full-cohort trust simulation on the test split (E1)

- Run: `scripts/simulate_trust_full.py` (`configs/trust_sim_full.toml` v2), streaming one subject at a time; output `E:/MedicalTamperData/derived/trust_sim/v2/`, log `E:/MedicalTamperData/logs/trust_sim_full_v2.log`.
- **Result (exit 0, 9.4 h wall time while sharing the machine with GPU training):**
  - 2,533 test samples (217 subjects: 153 LIDC, 64 MSD; exactly the delta manifest's test split, held-out and `metadata` families included) × 11 scenarios = 27,863 verifier decisions.
  - 27,863/27,863 match the expectation table, and 27,863/27,863 labels agree with the Python mirror of the decision table. 0 mismatching rows.
  - Every regenerated sample matched its manifest recipe hash and read-back image digest before use; no staging was left behind.
  - Observed states: Valid 5,283, Missing 5,066, UntrustedSigner 5,066, Replayed 2,589, Malformed 2,533, SignatureInvalid 2,533, ValidDerivation 2,505, ContentMismatch 2,288. `Missing` appears only in the two stripped scenarios, as `unverified_not_analyzed` (ReviewRequired) or `missing_provenance_policy_violation`, never as tampered or authentic.
  - **No false accepts outside the documented blind spot:** a tampered sample was accepted only in `signed_after_tamper` (2,316/2,316, by construction). Under the source signature, 2,288 tampered samples were rejected (`integrity_violation`) and 28 quarantined as `Replayed`. The 28 are CT `identity` metadata edits, which change the subject binding (D-019, as in the pilot).
  - Clean controls: 217/217 verified under the source signature and as a lossless derivation.
  - **Cryptographic localization:** 2,288/2,288 exact against recipe ground truth (LIDC 1,630 per instance, MSD 658 per volume).
  - Verifier wall time (process included, under load, so not an E9 figure): median 0.83 s / p95 2.80 s per CT series, 0.36 s / 1.45 s per MRI volume. Median manifest size is 73.2 KB for CT and 1.2 KB for MRI.
- Input hashes in `summary.json`: delta manifest `dbdadfc7…`, verifier binary `ac9fae10…`. Code identity: uncommitted tree on HEAD `0a61bb0`.

## 2026-11-26: per-modality iteration budgets (D-026, EXP-20261126-01)

- Runs (seed 2026112301, delta backend, full validation split, last-iteration weights): CT `20261125-132543`, `-160056`, `-185410`, `-221725`, `20261126-022719`; MRI `20261125-144823`, `-173002`, `-203405`, `20261126-001006`, `-045304` (all `*_3`). All exit 0; peak reserved VRAM 1.00 GiB (CT) and 1.04 GiB (MRI).

| Budget | CT slice AUROC | CT volume AUROC | CT pixel Dice | MRI slice AUROC | MRI volume AUROC | MRI pixel Dice |
|---|---|---|---|---|---|---|
| 2,500 | 0.687 | 0.634 | 0.138 | 0.764 | 0.717 | 0.148 |
| 5,000 | 0.698 | 0.656 | 0.151 | 0.894 | 0.824 | 0.457 |
| 10,000 | 0.715 | 0.666 | 0.142 | 0.905 | 0.835 | 0.510 |
| 20,000 | 0.817 | 0.728 | 0.395 | 0.926 | 0.871 | 0.557 |
| 40,000 | 0.843 | 0.744 | 0.362 | **0.9414** | 0.879 | 0.600 |
| 80,000 | **0.855** | 0.784 | 0.356 | 0.9409 | 0.896 | 0.658 |

- **Criterion (smallest B with slice AUROC ≥ 0.99 × best):** CT best 0.843 → threshold 0.834 → **40,000**; MRI best 0.941 → threshold 0.932 → **40,000**.
- **The rule selects the top of the grid for both modalities, so the curves have not saturated.** From 20k to 40k, CT slice AUROC rose 0.026 and MRI 0.015. The largest per-family gains were copy-move (CT 0.787 → 0.849, MRI 0.881 → 0.944) and CT lesion insertion (0.919 → 0.952). CT noise (0.58–0.60) and intensity (0.59–0.66) stay close to chance at every budget.
- Validation loss is not logged by the trainer (`metrics.jsonl` holds training losses only), so it cannot be reported alongside as D-026 intended.
- Wall time per run (training plus full validation): CT 82–145 min, MRI 72–214 min (40k: CT 2.4 h, MRI 3.6 h).
- **80,000 extension (2026-11-26/27, D-026 amendment):** CT `20261126-195313-ct_3` (3.5 h), MRI `20261126-232119-mri_3` (6.2 h); both exit 0, same VRAM peaks.
  - CT 40k → 80k per-family slice AUROC: copy-move 0.849 → 0.882, slice delete 0.948 → 0.982, lesion insertion 0.952 → 0.961; noise 0.599 → 0.609 and intensity 0.660 → 0.669 stay near chance.
  - MRI 40k → 80k: slice AUROC 0.9414 → 0.9409 (flat); volume AUROC 0.879 → 0.896 and pixel Dice 0.600 → 0.658 rose, but D-026 lets only slice AUROC decide.
- **Criterion over six budgets:** CT best 0.855 (80k), threshold 0.847, 40k (0.843) misses → **CT 80,000**. MRI best 0.9414 (40k), threshold 0.932, 20k (0.926) misses → **MRI 40,000**. Naive (`both`) = the larger per-modality budget → **80,000**.
- **CT is again at the top of the grid** (+0.012 from 40k to 80k, against +0.026 from 20k to 40k). Further CT gains from training length alone are possible but shrinking; this is reported as a limitation, and the grid is not extended again.
- **Frozen:** `configs/train.toml` `[matrix]`: 8 configurations × seeds 2026112701/02/03 (distinct from the budget-run seed), iterations ct 80,000, mri 40,000, both 80,000. `run_matrix.py --status` lists 24 pending jobs.
- Test fix: the evaluation and matrix tests appended their own `[matrix]` to a copy of the shipped `train.toml`; they now strip the shipped table first (`_without_matrix`).


## 2026-11-27 – 2026-12-01: training matrix (D-026, EXP-20261127-01) and post-matrix fixes (D-028, D-029)

- **Matrix:** 24 jobs (8 configurations × seeds 2026112701/02/03), started 2026-11-27 09:08 IST from commit `95a3de9` with a clean tree, finished 2026-12-01 11:17 IST (exit 0). Every run recorded `git_dirty: false`. Log: `logs/matrix_runs.log` under the data root.
  - To keep the tree clean during training, record updates were parked on the data drive and code work ran in a detached worktree (`D:/Papers/medtamper-wt-eval`). The untracked `configs/splits/pilot_v1.csv` (sha `526dcaa19bf0…`) and `pilot_v1.json` (`62ddb46203e6…`) were moved to `archive/repo_untracked/configs/splits/` under the data root.
- **Validation results (training-time `summary.json`, raw scores, before calibration; the test split is untouched).** Pixel Dice is at the fixed 0.5 threshold.
volume_auroc (mean ± sd over 3 seeds)

| Family | ct_2d | ct_3 | ct_5 | mri_2d | mri_3 | mri_5 | naive_2d | naive_5 |
|---|---|---|---|---|---|---|---|---|
| overall | 0.662 ± 0.013 | 0.780 ± 0.015 | 0.814 ± 0.005 | 0.666 ± 0.017 | 0.886 ± 0.012 | 0.904 ± 0.012 | 0.642 ± 0.009 | 0.778 ± 0.043 |
| copy_move | 0.907 ± 0.034 | 0.829 ± 0.011 | 0.864 ± 0.006 | 0.922 ± 0.086 | 0.957 ± 0.019 | 0.967 ± 0.005 | 0.822 ± 0.038 | 0.856 ± 0.046 |
| intensity | 0.604 ± 0.030 | 0.535 ± 0.011 | 0.541 ± 0.006 | 0.522 ± 0.020 | 0.553 ± 0.041 | 0.592 ± 0.034 | 0.550 ± 0.014 | 0.523 ± 0.019 |
| lesion_insertion | 0.972 ± 0.006 | 0.938 ± 0.005 | 0.946 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.001 | 1.000 ± 0.000 | 0.946 ± 0.004 | 0.811 ± 0.045 |
| noise | 0.817 ± 0.043 | 0.500 ± 0.000 | 0.503 ± 0.003 | 0.890 ± 0.034 | 0.914 ± 0.005 | 0.903 ± 0.011 | 0.823 ± 0.022 | 0.544 ± 0.051 |
| slice_delete | 0.497 ± 0.002 | 0.703 ± 0.087 | 0.778 ± 0.030 | 0.499 ± 0.001 | 0.810 ± 0.044 | 0.858 ± 0.045 | 0.498 ± 0.002 | 0.698 ± 0.071 |
| slice_duplicate | 0.500 ± 0.000 | 0.837 ± 0.027 | 0.962 ± 0.007 | 0.500 ± 0.001 | 0.893 ± 0.016 | 0.940 ± 0.011 | 0.500 ± 0.001 | 0.840 ± 0.096 |
| slice_reorder | 0.500 ± 0.000 | 0.948 ± 0.010 | 0.959 ± 0.008 | 0.500 ± 0.000 | 0.980 ± 0.005 | 0.981 ± 0.007 | 0.500 ± 0.000 | 0.973 ± 0.021 |
| slice_substitute | 0.500 ± 0.000 | 0.948 ± 0.010 | 0.961 ± 0.008 | 0.496 ± 0.005 | 0.982 ± 0.007 | 0.988 ± 0.003 | 0.500 ± 0.000 | 0.979 ± 0.017 |

slice_auroc (mean ± sd over 3 seeds)

| Family | ct_2d | ct_3 | ct_5 | mri_2d | mri_3 | mri_5 | naive_2d | naive_5 |
|---|---|---|---|---|---|---|---|---|
| overall | 0.784 ± 0.014 | 0.856 ± 0.003 | 0.871 ± 0.003 | 0.853 ± 0.009 | 0.933 ± 0.006 | 0.948 ± 0.003 | 0.730 ± 0.007 | 0.792 ± 0.056 |
| copy_move | 0.934 ± 0.034 | 0.876 ± 0.015 | 0.922 ± 0.008 | 0.978 ± 0.029 | 0.898 ± 0.006 | 0.968 ± 0.003 | 0.852 ± 0.020 | 0.878 ± 0.029 |
| intensity | 0.649 ± 0.026 | 0.683 ± 0.012 | 0.699 ± 0.005 | 0.732 ± 0.011 | 0.746 ± 0.039 | 0.781 ± 0.012 | 0.574 ± 0.004 | 0.615 ± 0.071 |
| lesion_insertion | 0.922 ± 0.005 | 0.963 ± 0.003 | 0.970 ± 0.005 | 0.956 ± 0.005 | 0.971 ± 0.001 | 0.979 ± 0.001 | 0.848 ± 0.012 | 0.814 ± 0.073 |
| noise | 0.785 ± 0.034 | 0.607 ± 0.012 | 0.631 ± 0.005 | 0.907 ± 0.018 | 0.975 ± 0.004 | 0.978 ± 0.007 | 0.787 ± 0.011 | 0.631 ± 0.082 |
| slice_delete | 0.572 ± 0.012 | 0.972 ± 0.021 | 0.990 ± 0.002 | 0.560 ± 0.008 | 0.920 ± 0.004 | 0.931 ± 0.012 | 0.492 ± 0.007 | 0.933 ± 0.020 |
| slice_duplicate | 0.562 ± 0.006 | 0.998 ± 0.000 | 1.000 ± 0.000 | 0.538 ± 0.012 | 0.933 ± 0.003 | 0.934 ± 0.004 | 0.485 ± 0.008 | 0.970 ± 0.004 |
| slice_reorder | 0.564 ± 0.006 | 0.998 ± 0.001 | 0.998 ± 0.001 | 0.580 ± 0.012 | 0.991 ± 0.004 | 0.993 ± 0.003 | 0.497 ± 0.009 | 0.999 ± 0.001 |
| slice_substitute | 0.565 ± 0.003 | 0.998 ± 0.001 | 0.997 ± 0.003 | 0.564 ± 0.013 | 0.997 ± 0.001 | 0.998 ± 0.001 | 0.499 ± 0.006 | 0.998 ± 0.001 |

pixel_dice (mean ± sd over 3 seeds)

| Family | ct_2d | ct_3 | ct_5 | mri_2d | mri_3 | mri_5 | naive_2d | naive_5 |
|---|---|---|---|---|---|---|---|---|
| overall | 0.093 ± 0.003 | 0.252 ± 0.182 | 0.174 ± 0.143 | 0.494 ± 0.067 | 0.585 ± 0.010 | 0.560 ± 0.066 | 0.122 ± 0.024 | 0.138 ± 0.080 |
| copy_move | 0.083 ± 0.040 | 0.359 ± 0.215 | 0.347 ± 0.168 | 0.694 ± 0.215 | 0.449 ± 0.019 | 0.583 ± 0.147 | 0.111 ± 0.036 | 0.373 ± 0.110 |
| intensity | 0.029 ± 0.010 | 0.021 ± 0.017 | 0.024 ± 0.021 | 0.034 ± 0.029 | 0.032 ± 0.048 | 0.047 ± 0.039 | 0.027 ± 0.011 | 0.011 ± 0.006 |
| lesion_insertion | 0.051 ± 0.014 | 0.526 ± 0.391 | 0.331 ± 0.304 | 0.700 ± 0.070 | 0.733 ± 0.008 | 0.659 ± 0.075 | 0.097 ± 0.035 | 0.203 ± 0.143 |
| noise | 0.075 ± 0.028 | 0.001 ± 0.001 | 0.001 ± 0.002 | 0.517 ± 0.070 | 0.564 ± 0.018 | 0.503 ± 0.096 | 0.132 ± 0.034 | 0.029 ± 0.032 |
| slice_delete | – | – | – | – | – | – | – | – |
| slice_duplicate | 0.308 ± 0.091 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.134 ± 0.127 | 0.299 ± 0.023 | 0.349 ± 0.124 | 0.001 ± 0.000 |
| slice_reorder | 0.305 ± 0.085 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.001 ± 0.000 | 0.887 ± 0.070 | 0.918 ± 0.030 | 0.296 ± 0.038 | 0.034 ± 0.013 |
| slice_substitute | 0.318 ± 0.092 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.923 ± 0.031 | 0.944 ± 0.014 | 0.306 ± 0.037 | 0.053 ± 0.021 |

- ct_2d: 20261127-091333-ct_2d-seed2026112701, 20261127-114534-ct_2d-seed2026112702, 20261127-142105-ct_2d-seed2026112703; wall 2.53–2.80 h; peak reserved 0.98 GiB
- ct_3: 20261127-170911-ct_3-seed2026112701, 20261127-204959-ct_3-seed2026112702, 20261128-002549-ct_3-seed2026112703; wall 3.54–3.68 h; peak reserved 0.98 GiB
- ct_5: 20261128-035817-ct_5-seed2026112701, 20261128-085151-ct_5-seed2026112702, 20261128-134219-ct_5-seed2026112703; wall 4.85–5.23 h; peak reserved 0.98 GiB
- mri_2d: 20261128-185625-mri_2d-seed2026112701, 20261128-204418-mri_2d-seed2026112702, 20261128-222934-mri_2d-seed2026112703; wall 1.75–1.80 h; peak reserved 0.98 GiB
- mri_3: 20261129-001440-mri_3-seed2026112701, 20261129-034540-mri_3-seed2026112702, 20261129-071755-mri_3-seed2026112703; wall 3.47–3.54 h; peak reserved 0.98 GiB
- mri_5: 20261129-104714-mri_5-seed2026112701, 20261129-152249-mri_5-seed2026112702, 20261129-200508-mri_5-seed2026112703; wall 4.60–4.76 h; peak reserved 1.14 GiB
- naive_2d: 20261130-005105-naive_2d-seed2026112701, 20261130-050439-naive_2d-seed2026112702, 20261130-090623-naive_2d-seed2026112703; wall 3.99–4.22 h; peak reserved 1.14 GiB
- naive_5: 20261130-130539-naive_5-seed2026112701, 20261130-203803-naive_5-seed2026112702, 20261201-040423-naive_5-seed2026112703; wall 7.31–7.54 h; peak reserved 1.14 GiB

- **Reading:**
  - slab context is the main effect: slice-structure edits are at chance for every 2D model (0.50) and detected by 3/5-slice models (volume AUROC 0.70–0.99);
  - modality-specific 5-slice models beat the shared naive model (ct_5 0.814, mri_5 0.904, naive_5 0.778 ± 0.043);
  - intensity edits are near chance in every configuration (0.52–0.60), as D-025 expected;
  - CT slab models do not detect noise (volume AUROC exactly 0.500 for ct_3, 0.503 for ct_5). Checked for a data bug: logits of the edited slices differ from the clean volume's (0/703 identical), but score low (median 0.25), so untouched slices dominate the top-k and volume scores tie. `ct_2d` detects noise (0.82);
  - CT slab pixel heads collapse on some seeds while slice detection holds (lesion-insertion Dice ct_3 0.742 / 0.761 / 0.075; ct_5 0.645 / 0.311 / 0.037);
  - slice-structure edits mark whole slices, so CT slab pixel Dice is 0.000 on them at slice AUROC ≥ 0.99;
  - peak reserved VRAM ≤ 1.14 GiB (limit 10 GB).
- **Fixes adopted before any test access:** D-028 (validation-chosen pixel threshold; slice edits scored by `slice_hit_rate`; CT 2D + 5-slice fusion) and D-029 (seed ensembles; MRI 2D + 5-slice fusion). Rules were written to DECISIONS before the code.
- **Bug fixed (found on the first two matrix runs):** `calibration/run.py` required the run model to have exactly {pipeline, modality, slab}, but `train_config` resolves `ct_input` and `pos_weight` into every run, so every matrix run failed calibration with "Invalid source model". Training-only keys are now accepted, CT runs with `ct_input != hu1000` are refused, the artifact `model` keeps the three keys the Rust reader accepts, and the report records `training_model`. All 24 runs are calibrated after the matrix from committed code.
- **Evaluation code added (2026-11-27, worktree, then brought into the main tree on 2026-12-01):** E2/E6 trust driver (`evaluate_trust.py`, decision mirror checked against the verifier's observed action on every row), E8 external driver (`evaluate_external.py`; CT-GAN per D-027, MedForge image AUROC and box localization), shared interval engine (`evaluation/intervals.py`), MedForge index (`derived/external/medforge/v1`, index sha `761887b9…`: 9,998 real + 20,088 fake, 10,267 edit / 9,821 remove, 10 editors). Null policy rules arrive as pandas NA in an Arrow string column; fixed with a regression test.
- **Tests:** 750 passed, 1 skipped (main tree, 2026-12-01); ruff clean.

## 2026-12-01 – 2026-12-02: calibration of the 24 matrix runs, fusion rules, seed-ensemble validation dry run, E9 timings

- **Code identity:** commit `373810c` (D-028/D-029 code, evaluation drivers, calibration fix, MRI end-to-end in Rust), pushed to the public repository. One later change is uncommitted: `python/scripts/ensemble_seeds.py` now loads one configuration (three seeds) at a time. Loading all 24 runs' slice tables at once raised `MemoryError`.
- **Calibration (D-022, `configs/calibration.toml` v2):** all 24 runs calibrated on validation: `experiments/calibration/v2/<run_id>/` under the data root; log `logs/calibrate_matrix.log`. Counts per run:
  - CT: 151 subjects, 1,359 volumes (151 clean, 1,208 tampered), 342,929 slices;
  - MRI: 96 subjects, 864 volumes (96 / 768), 133,820 slices;
  - naive: 247 subjects, 2,223 volumes (247 / 1,976), 476,749 slices.
  - The session restarted at 21/24; the three `naive_5` runs were rerun.
- **Fusion rules frozen on validation (D-028 fix 3, D-029):** `experiments/fusion/v1/<system>/selection.json` (schema `medtamper.fusion-selection/1`, input hashes recorded); top-k k = 3.

| System | Parts (seed-mean overall volume AUROC) | max | mean | Chosen |
|---|---|---|---|---|
| ct_fused | ct_2d 0.660, ct_5 0.811 | 0.853 | 0.855 | mean |
| mri_fused | mri_2d 0.666, mri_5 0.906 | 0.892 | 0.893 | mean |

  - CT fusion beats both parts on every seed (mean rule 0.862 / 0.853 / 0.849 against ct_5 0.808 / 0.817 / 0.809).
  - MRI fusion is *below* mri_5 on every seed (0.896 / 0.910 / 0.872 against 0.906 / 0.917 / 0.895). The rule is frozen as pre-registered and `mri_fused` will be reported on test regardless. A plausible but untested reading: mri_5 already detects noise (0.90), so the slice-blind 2D scores add little on MRI and dilute it.
- **Seed-ensemble validation dry run (D-029):** `results/phase4/v1/val-ensemble/` (`ensemble_per_config`, `ensemble_vs_single`, `inputs.json`); 2,000 paired patient-bootstrap resamples. It ran 21:59 → 09:10 IST (11.2 h on one CPU core, about 1.8 GB RAM); the bootstrap over slice-level AUROC dominates the time. Overall volume AUROC, ensemble against the mean of the three single seeds:

| Configuration | Modality | Ensemble | Seed mean | Δ [95% CI] |
|---|---|---|---|---|
| ct_2d | CT | 0.671 | 0.660 | +0.010 [0.007, 0.014] |
| ct_3 | CT | 0.803 | 0.789 | +0.014 [0.011, 0.016] |
| ct_5 | CT | 0.822 | 0.812 | +0.011 [0.007, 0.014] |
| mri_2d | MRI | 0.678 | 0.666 | +0.012 [0.008, 0.016] |
| mri_3 | MRI | 0.903 | 0.886 | +0.018 [0.013, 0.022] |
| mri_5 | MRI | 0.921 | 0.906 | +0.015 [0.011, 0.019] |
| naive_2d | CT | 0.667 | 0.659 | +0.008 [0.006, 0.011] |
| naive_2d | MRI | 0.643 | 0.634 | +0.008 [0.005, 0.012] |
| naive_5 | CT | 0.788 | 0.771 | +0.018 [0.014, 0.021] |
| naive_5 | MRI | 0.838 | 0.797 | +0.041 [0.033, 0.048] |

  - The ensemble beats the seed mean in 2,000/2,000 resamples on overall volume AUROC for every configuration. Across all 520 rows, 291 intervals lie above 0, 2 below 0 (mri_5 slice_duplicate −0.002, naive_2d CT slice_substitute −0.004, both tiny), and 120 are undefined ("class empty": inpaint, metadata and CT lesion_removal have no validation positives in these volumes; some MRI lesion_removal size strata are empty).
  - The largest gain is naive_5 MRI (+0.041), the configuration with the largest seed spread (sd 0.043).
  - Ensembling does **not** fix CT slab noise: Δ volume AUROC −0.000 (ct_3) and −0.001 (ct_5). This supports the reading that the noise failure is a model weakness, not seed variance.
  - Provenance gap: the result files record `git.commit = null` with an empty reason. `_git_revision` returns the commit correctly when rerun (`373810c`, dirty because of the uncommitted ensemble change). The cause at write time is unknown. This is a validation dry run, so it is kept, but the test-split runs must not be accepted without a recorded commit.
- **E9 systems benchmark (idle machine, release build, `configs/bench.toml`):** `experiments/e9/v1/` under the data root; log `logs/e9_bench.log`; 13/13 measurements exit 0.
  - Hashing (single thread, in memory): SHA-256 median 2,777 MB/s, BLAKE3 6,421 MB/s (BLAKE3 is benchmark-only; manifests stay SHA-256).
  - Series, LIDC-IDRI-0001 (133 DICOM objects, 70.0 MB, manifest 44,037 B; 10 repeats, CLI wall time including process start): hash median 0.334 s, in-process digest 0.327 s, sign 2.149 s (p5 1.264, p95 2.368), verify 2.235 s (p5 1.223, p95 2.363); provenance `Valid`.
  - Series, BRATS_001 (one NIfTI, 10.6 MB, manifest 1,209 B): hash 0.138 s, digest 0.134 s, sign 2.007 s, verify 1.800 s (p5 0.596, p95 2.153); provenance `Valid`.
  - ONNX inference (CPU, one intra-op thread, warm batch-1 calls, 100 repeats, model load excluded), median per forward pass: CT 512×512 input ct_2d 183 ms, ct_3 180 ms, ct_5 183 ms, naive_2d 180 ms, naive_5 184 ms; MRI input mri_2d 40 ms, mri_3 41 ms, mri_5 43 ms, naive_2d 39 ms, naive_5 40 ms.
  - **Superseded by E9 v2 (2026-12-02, below):** sign and verify took ~1.7–1.9 s more than hashing, size-independent and bimodal. The overhead was outside the verifier's own work; v1 latency figures are not used.
  - **ONNX export:** the seven seed-1 models exported with parity inside atol 1e-4. `naive_5` seed 1 failed parity (max abs diff 1.07e-4 at [1, 5, 256, 256]). The tolerance was not changed; `naive_5` seed 2 (`20261130-203803-naive_5-seed2026112702`) passed and was used for E9 instead. This must be reported with E9.
- Test split: untouched.

## 2026-12-02: E9 sign/verify overhead explained, E9 v2

- **Diagnosis:** the verifier is not slow. Run by hand, `sign` and `verify` of LIDC-IDRI-0001 take 0.33–0.37 s (≈ the 0.33 s digest). The extra time appeared only when the series path reached the verifier with forward slashes (`E:/…`), which is what Git Bash's path conversion produced for the v1 run:
  - Python harness, same binary and files: verify with a backslash series path 0.33 s on every repeat; with a forward-slash path 0.34 / 2.37 / 0.77 / 0.94 s on some runs.
  - `medtamper-bench series` from PowerShell (native paths): sign 0.337 s, verify 0.333 s; from Git Bash with Windows paths and `MSYS_NO_PATHCONV=1`: 0.338 / 0.329 s; from Git Bash with converted paths: sign 0.97 s, verify 1.02 s (p95 2.35 s).
  - Hashing with a forward-slash path stayed fast, and the effect varied run to run, so the extra latency is in the OS file-access path, not in verifier code. Not root-caused further (consistent with on-access file scanning, unproven).
  - Also found: the release `medtamper-verify.exe` used for v1 was built 2026-11-23, before later Rust changes; rebuilt from `2e88b74`.
- **Fix:** `medtamper-bench series` now passes the verifier absolute, platform-native paths (`std::path::absolute`), so the measurement no longer depends on the launching shell. E9 is launched from PowerShell.
- **E9 v2** (`experiments/e9/v2/`, log `logs/e9_bench_v2.log`, 13/13 exit 0; commit `2e88b74` plus the bench path change, uncommitted at run time; release build; idle machine; same `configs/bench.toml`):
  - SHA-256 2,724 MB/s (512 KiB) / 2,588 MB/s (64 MiB); BLAKE3 6,445 / 5,328 MB/s; single thread, in memory.
  - LIDC-IDRI-0001 (133 objects, 70.0 MB), median [p5, p95], CLI wall time including process start: hash 0.336 s [0.327, 0.354], sign 0.345 s [0.336, 0.352], verify 0.340 s [0.332, 0.355]; in-process digest 0.333 s.
  - BRATS_001 (10.6 MB): hash 0.137 s, sign 0.139 s [0.136, 0.143], verify 0.140 s [0.136, 0.144].
  - ONNX inference per forward pass (CPU, one thread), median: CT inputs 181–186 ms, MRI inputs 39–44 ms; unchanged from v1.
  - Sign and verify cost about one content digest plus ~10 ms. `naive_5` uses seed 2 (seed 1 failed export parity, see above).

## 2026-12-02 (cont.): results provenance, end-to-end smoke v2, faster ensemble bootstrap

- **Results must record a commit (follow-up to the `git.commit = null` in `val-ensemble`):**
  - `evaluation/results.py`: git is retried up to 3 times. A failure now records the command and exit code even with empty stderr ("git rev-parse HEAD exited 128: no stderr"), so the 2026-12-01 failure mode is diagnosable next time.
  - `require_commit(repo)` refuses when no commit can be recorded; `write_results(..., commit_required=True)` refuses before writing anything.
  - Test-split writers require a commit, checked at the start (before hours of bootstrap) and again at write time: `evaluate_matrix` (split test), `evaluate_trust`, `evaluate_external`, `fuse_pair --test`, `ensemble_seeds --split test`. Validation runs still record an unknown state explicitly instead of failing.
  - Driver tests now run in a throwaway git repository (`tests/git_repo.py`); new tests cover refusal, retry and the exit-code reason.
- **End-to-end smoke v2 (EXP-20261202-01):** the same 60 LIDC test-split pilot series and 3 trust scenarios as EXP-20261123-05, now with `analysis/2` and the frozen `configs/consistency.toml`. All 15 check types pass (180/180 decisions; consistency recomputed by `verify` and equal on every row; Rust/Python parity exact on 12 series). `analyze` median 14.9 s per series, `verify` 0.45 s. No accuracy computed; no new test exposure.
- **Ensemble bootstrap in worker processes:** `ensemble.build_tables(..., workers=N)` and `ensemble_seeds.py --workers N` evaluate each configuration's point and paired intervals in a process pool; each interval restarts the generator from the configured seed, so values do not depend on order or worker count. The paired statistic splits each draw by side with one `groupby` (row order kept) instead of four boolean masks.
  - Checks: synthetic driver run with 2 workers writes byte-identical files to the serial run; on real data, mri_2d validation with 4 workers took 7.3 min (27 min serial on 2026-12-01) and its 55 + 55 rows are identical to the committed `results/phase4/v1/val-ensemble/` rows.
  - Expected full validation or test run: ~3 h with 4 workers (11.2 h serial); each worker holds one configuration's frames.
- **Tests (2026-12-02):** Python 766 passed, ruff and format clean; Rust fmt, clippy `-D warnings` and `cargo test --workspace` pass.
