# Dataset registry

The primary unit is the patient or source subject. "Verified" means checked from the source itself this project, not from memory. Online paths stay empty until uploads are authorized (D-006).

---

## LIDC-IDRI (CT, primary)
| Field | Value |
|---|---|
| Official source | https://www.cancerimagingarchive.net/collection/lidc-idri/ (TCIA). API: `https://services.cancerimagingarchive.net/nbia-api/services/v1` |
| Version | TCIA listing snapshot `raw/lidc-idri/metadata/series_ct_2026-11-22.json` (DateReleased fields per series) |
| License | CC BY 3.0 (verified: `LicenseName` field on every series returned by the API, and the collection page) |
| Access | Public NBIA v1 REST API, no login (verified 2026-11-22) |
| Download date | 2026-11-22 (complete; 121 GiB on disk under `dicom/`) |
| Local path | `E:/MedicalTamperData/raw/lidc-idri/` (`dicom/`, `annotations/`, `metadata/`) |
| Online path | none (upload not authorized) |
| Patients | 1,010 patients with CT, 1,018 CT series (8 patients have 2 CT series); 243,958 CT images. Collection page: 1,010 subjects, 244,527 images incl. DX/CR |
| Modality / format | CT, DICOM |
| Annotations | `LIDC-XML-only.zip` (9.03 MB), XML documentation `.doc`, `LIDC-IDRI-voi-array.zip`, `lidc-idri-nodule-counts-6-23-2015.xlsx`, `tcia-diagnosis-data-2012-04-20.xls`, each with SHA-256 in `annotations/SHA256SUMS`. Both zips were re-hashed (matching SHA256SUMS) and extracted on 2026-11-23 to `annotations/LIDC-XML-only/` (1,319 files) and `annotations/LIDC-IDRI-voi-array/` (one XSD schema). The pipeline still reads the XMLs from the zip |
| Preprocessing version | none yet |
| Overlap risks | CT-GAN tampered scans are derived from LIDC (R-003). LUNA16 is a subset. |
| Citation | Armato III SG et al. (2015) Data From LIDC-IDRI. TCIA. doi:10.7937/K9/TCIA.2015.LO9QL9SX; Armato SG 3rd et al. Med Phys 38:915–931 (2011) doi:10.1118/1.3528204. Plus the TCIA acknowledgement sentence and the TCIA citation (Clark et al. 2013) |
| Redistribution | CC BY 3.0 permits redistribution with attribution. We still will not re-host originals without approval |
| Verification status | **Complete (2026-11-22): 1,018/1,018 CT series, 0 failures.** Each series' image count matches TCIA; zip sha256 recorded per series in `logs/acquisition/lidc_idri.jsonl` (1,018 entries) and `.complete` markers. Header inventory of all 1,018 series: transfer syntax Implicit VR LE 746 / Explicit VR LE 272 (no compressed pixel data); pixel representation (16,16,signed) 731 / (16,12,unsigned) 287; `PatientIdentityRemoved=YES` in 1,018/1,018 |

## MSD Task01_BrainTumour (MRI, primary for pilot)
| Field | Value |
|---|---|
| Official source | Medical Segmentation Decathlon, http://medicaldecathlon.com/ (site failed TLS during the check on 2026-11-22); paper: Antonelli et al., Nat Commun 13:4128 (2022) |
| Download URL | https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar (verified HTTP 200; Last-Modified 2020-08-14) |
| Version | `dataset.json` release "2.0 04/05/2018"; tar sha256 `d423911308d2ae5396d9c6bf4fad2b68cfde2dd09044269da9c0d639c22753c4`, 7,608,266,240 bytes (matches Content-Length) |
| License | **CC-BY-SA 4.0** (verified from the `licence` field of `dataset.json`, 2026-11-22) |
| Access | Public HTTPS |
| Download date | 2026-11-22 (complete; extracted without macOS `._*` metadata files) |
| Local path | `E:/MedicalTamperData/raw/msd/Task01_BrainTumour/` (`imagesTr` 484, `labelsTr` 484, `imagesTs` 266) |
| Subjects | 484 labelled training cases + 266 unlabelled test cases (case IDs `BRATS_###`). **Verified 2026-11-22: cases are NOT independent subjects.** 162 near-duplicate pairs (FLAIR fingerprint r >= 0.995; spot checks show the same volume linearly rescaled, r = 1.000000, with identical labels) collapse the 484 labelled cases into **343 independent subject groups**; splits are made by group (`configs/splits/msd_v1.csv`). Only the 484 labelled cases are used |
| Modality / format | multi-parametric MRI (FLAIR, T1w, T1gd, T2w), 4D NIfTI; labels 0 background, 1 edema, 2 non-enhancing tumour, 3 enhancing tumour |
| Overlap risks | Derived from BraTS 2016/2017, so it overlaps BraTS 2021 (R-004) |
| Citation | Antonelli M. et al. The Medical Segmentation Decathlon. Nat Commun 13, 4128 (2022). Simpson A.L. et al. arXiv:1902.09063 (2019). Plus BraTS source citations |
| Redistribution | CC-BY-SA 4.0 permits redistribution with attribution under the same license (derived data would inherit share-alike). Still not uploaded without approval |
| Verification status | Download complete; checksum, member-path safety and file counts verified. NIfTI header validation pending (Phase 2) |

## MedForge-90K (external 2D forgery benchmark: evaluation only)
| Field | Value |
|---|---|
| Official source | https://huggingface.co/datasets/RichardChenZH/MedForge-90K; paper arXiv:2603.18577; code https://github.com/richardChenzhihui/ACL2026-MedForge |
| Version | HF commit `7bbf54f870584b37d6594593da76b2fc78fe4c5b` (last modified 2026-04-12) |
| License | C-UDA (dataset card metadata, verified 2026-11-22) |
| Access | Public, not gated (verified via Hub API) |
| Local path | `E:/MedicalTamperData/raw/medforge90k/` |
| Size | ~6.27 GB, ~100k files |
| Content | 2D JPEG; brain MRI, chest X-ray, fundus; real images plus edits/removals from multiple editors; bbox masks in `deepfake/<editor>/gt/`; `dataset_mapping.json` index |
| **Hub contents (corrected 2026-11-22)** | An earlier listing via `dataset_info` was truncated and wrongly suggested no `real/` folder and only 4 editors. A full `list_repo_files` at the pinned commit shows 412,557 files: `real/` (95,999, incl. 9,998 brain-MRI images: glioma, meningioma, metastases, pituitary-adenoma, normal), **10 editors** (flux.1-dev, gemini, gpt, qwen, seeddream, stable-diffusion-3.5-large, stable-diffusion-3.5-medium, stable-diffusion-xl-1.0-inpainting-0.1, stable-diffusion-inpainting, step1x-edit; ~2,000 brain-MRI forgeries each), plus `sft_train_dataset.json`, `test_dataset.json`, `stats.txt`. `real/brain-mri/resize_to_1024.py` is excluded from download (no third-party code is fetched or run) |
| Downloaded subset | Brain-MRI only, **complete and verified 2026-11-22**: every brain-MRI file in the pinned commit's `list_repo_files` (130,449 files) is present locally, 0 missing (plus 2 stray `.DS_Store` files). Contents: 20,088 forgeries across 10 editors (flux.1-dev 2,016; gemini 2,031; gpt 2,025; qwen 2,032; seeddream 2,032; SD-3.5-large 2,000; SD-3.5-medium 2,000; SD-inpainting 1,985; SDXL-inpainting-0.1 2,000; step1x-edit 1,967), each with 4 gt files (bbox_mask, cot, explanation, triplet); 9,998 real brain-MRI images with `real/gt` cot (9,998) and explanation (10,000) text; `README.md`, `dataset_mapping.json`, `stats.txt`, `test_dataset.json`. Patterns: `deepfake/*/brain-mri-*/**`, `deepfake/*/gt/*/brain-mri-*/**`, `real/brain-mri/**`, `real/gt/*/brain-mri/**`; `*.py` excluded (0 present). The first full-repo attempt was stopped after ~4.5k files (Windows small-file throughput ≈ 2 files/s). Already-downloaded chest/fundus files are left in place and are unused |
| Use | External evaluation of the MRI branch on brain-MRI slices only (2D, lossy domain). Never used for training |
| Overlap risks | Brain-MRI originals come from public sources (see paper). Domain mismatch with volumetric NIfTI (R-005) |
| Citation | Chen et al., MedForge: Interpretable Medical Deepfake Detection via Forgery-aware Reasoning, arXiv:2603.18577 (2026); exact BibTeX from the dataset card |
| Redistribution | C-UDA: computational use; do not redistribute the data |
| Verification status | **Brain-MRI subset complete (2026-11-22):** 130,449/130,449 Hub files at the pinned commit present (20,088 forgeries across 10 editors, 9,998 real); see RESEARCH_LOG |

## CT-GAN medical deepfakes (external CT tampering benchmark)
| Field | Value |
|---|---|
| Official source | https://github.com/ymirsky/CT-GAN · https://www.kaggle.com/datasets/ymirsky/medical-deepfakes-lung-cancer |
| License | GNU AGPL-3.0 (Kaggle metadata, verified 2026-11-22) |
| Size | 11.98 GB uncompressed (Kaggle metadata); the download button shows ~6 GB (compressed archive) |
| Access | Kaggle account required. **Manual download by the project lead** (`docs/data_acquisition.md` §B1) |
| Local path | `E:/MedicalTamperData/raw/ct-gan/archive.zip` (sha256 `c6960cd4e00b1ecc932c2643539ee30dec1a67c2553d7a923187e93848a986e8`, 6,432,255,707 B); extracted to `raw/ct-gan/extracted/` (22,768 files, 11,975,664,136 B, all CRCs OK, no unsafe paths) |
| Overlap risks | Source scans come from LIDC-IDRI, so their patients must be excluded from LIDC training/validation (R-003) |
| Citation | Mirsky Y. et al., CT-GAN: Malicious Tampering of 3D Medical Imagery using Deep Learning, USENIX Security 2019 (arXiv:1901.03597) |
| Verification status | Downloaded 2026-11-22 by the project lead and verified. 100 scans: `CT_Scans/EXP1_blind` 80, `EXP2_open` 20, all Explicit VR LE; `labels_exp1.csv` (133 rows) / `labels_exp2.csv` (36 rows) with columns type, uuid, slice, x, y; reviewer/AI response CSVs. **UIDs were re-anonymized**: 0/100 scans map to LIDC via Study/Series UID (R-003). A partial manual extraction at `raw/ct-gan/CT_Scans/` (1 file) is unused |
| Derived external cache | `derived/external/ctgan/v1/` (2026-11-25, 17 GB, `medtamper.external.ctgan/1`). Per scan: HU volume in source order plus graded difference mask (\|Δ\| > 0/10/50 HU). 68 tampered, 30 untampered controls, 1 point-label-only (1402), 1 unmapped (1003); labels agree 108/108 FM/FB, 56/56 TM/TB (D-027, `plans/phase4i-ctgan.md`) |

## BraTS 2021 (MRI expansion; optional)
| Field | Value |
|---|---|
| Official source | https://www.med.upenn.edu/cbica/brats2021/ · TCIA https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/ (DOI 10.7937/jc8x-9874) |
| License | CC BY 4.0 (TCIA page) |
| Access | BraTS 2021 Synapse project (syn25829067) is archived and serves no data (checked 2026-11-22). Recommended: the BraTS 2023 Adult Glioma (BraTS-GLI) training set on Synapse (syn64952532). Its challenge page states it contains the same cases as BraTS 2021, with ET relabelled 4→3; post-challenge terms; **CC BY-NC 4.0**. Alternative: TCIA IBM Aspera package (142 GB, CC BY 4.0). **Manual** (`docs/data_acquisition.md` §B2) |
| Subjects | 1,480 on TCIA (page) |
| Overlap risks | Overlaps MSD Task01 (R-004) |
| Citation | Baid U. et al. (2023) TCIA doi:10.7937/jc8x-9874; Baid et al. arXiv:2107.02314; Menze et al. IEEE TMI 2015 doi:10.1109/TMI.2014.2377694; Bakas et al. Sci Data 2017 doi:10.1038/sdata.2017.117 |
| Verification status | Download in progress (project lead). Metadata bundle verified (MD5 vs Synapse `manifest.csv`): `BraTS2023_2017_GLI_Mapping.xlsx` lists 1,255 cases / **1,133 subjects (118 with a second timepoint `-001`)**; 285 cases carry a BraTS2017 ID and 30 are 'priorToBraTS2017', so they are candidate overlaps with MSD Task01 (R-004). Splits must group timepoints by subject |

## Not used / unverified
- **LUNA16:** subset of LIDC-IDRI; redundant (D-005).
- **LuNoTim-CT:** public access not verified.
- **SMARTMed:** related work only; data availability not verified.

## BraTS 2023 — additional archives present (downloaded 2026-11-22 by the project lead)
| Archive | Content | Size | SHA-256 | Integrity | Planned use |
|---|---|---|---|---|---|
| `ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData.zip` | 219 glioma cases, 4 sequences, **no labels** (1,096 members) | 2,363,186,157 B (2.39 GB unpacked) | `a280cfb88d5f075d39036e0640040e000dab895b49d54d00acd7fc62c87dac52` | all CRCs OK; no unsafe paths. **Extracted 2026-11-23** to `raw/brats2023-gli/validation/` (SHA-256 re-checked, 876 files, 2,392,941,647 B; `EXTRACTION.json`). Headers: 219 cases × {t1c, t1n, t2f, t2w}, all 240×240×155 at 1.0 mm; int16 (717) or float32 (159) on disk; 199 subjects (20 with a second timepoint `-001`, which must share a split). 20 volumes fully decoded (the other 856 were header-read only). The BraTS-GLI-01760-000 t2w volume reaches the int16 ceiling (max 32767), so normalization must use robust percentiles. None of the 219 IDs appear in `BraTS2023_2017_GLI_Mapping.xlsx`, so overlap with MSD cannot be excluded from IDs alone; image-level dedup is pending with the training set (R-004) | unlabelled clean controls only |
| `ASNR-MICCAI-BraTS2023-MEN-Challenge-TrainingData.zip` | 1,000 meningioma cases, 4 sequences + segmentation (6,001 members) | 20,178,168,566 B (20.7 GB unpacked) | `1bacab417db1f37c67116340770dc48fa5f7a0bd03ef7d6b9ee6e1bbcd07063c` | all CRCs OK; no unsafe paths. **Extracted 2026-11-23** to `raw/brats2023-men/training/BraTS-MEN-Train/` (SHA-256 re-checked; 5,000 files, 20,695,540,133 B; `EXTRACTION.json`). Headers: 1,000 cases × {t1c, t1n, t2f, t2w, seg}, all 240×240×155 at 1.0 mm; images float32, seg uint16. 944 distinct subject numbers: 56 cases share a number with another case (suffixes -001 to -013), so splits must group by subject number. 100 segmentations decoded (every 10th): label values {0, 1, 2, 3}, none empty, label 3 present in all 100 | second MRI source with an unseen tumour type (generalization test), CC BY-NC 4.0 |
| `ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip` (syn51514132) | 1,251 glioma cases with labels (6,255 files) | 13,172,616,844 B (13.39 GB unpacked) | `e1f6b0ff1320dcf2fc1d472cdf823190446783701f2dd705ac3b4c14a2a97d3f` | downloaded by the project lead 2026-11-23; all CRCs OK, no unsafe paths. The Synapse `manifest.csv` has no entry for this zip, so there is no publisher MD5. Extracted to `raw/brats2023-gli/training/`. Headers: 1,251 × {t1c, t1n, t2f, t2w, seg}, all 240×240×155 at 1.0 mm; images int16 (4,240) or float32 (764), seg float32. 1,133 subjects (118 with `-001`). All IDs appear in the mapping sheet. 126 segmentations decoded: labels {0, 1, 2, 3}, none empty, label 3 absent in 2 | primary BraTS expansion; overlap with MSD below |
| `meta/BraTS-GLI-fastlane.tar.gz` | 5 GLI cases × 4 sequences + `seg` (sample/test data) | 82,207,292 B | `3a706d3b8e1f39411887c980b2ee5f62a7fa314a88811cdc0f5f8909d05126e5` | extracted 2026-11-23 to `fastlane-gli/` (tar `data` filter; no links or unsafe paths). The 20 images are **byte-identical to validation cases** BraTS-GLI-00001-000/-001, 00013-000/-001, 00015-000, so these 5 validation cases have public labels | not an extra source; keep the 5 cases grouped with validation |
| `meta/BraTS-Local-Synthesis-fastlane.tar.gz` | the same 5 cases: t1n, t1n-voided, mask, mask-healthy (local-inpainting task sample) | 28,541,783 B | `981c97f4bf2b39543d62e2815f71cb2edcab67be97631a938bd72f23a27ae54c` | extracted 2026-11-23 to `fastlane-local-synthesis/` | reference only (unused) |

## BraTS 2023 GLI ↔ MSD Task01 overlap (R-004, measured 2026-11-23)
- **Method:** the Phase 2a FLAIR fingerprint (24×24×16 area pooling, z-score) of every GLI t2f (1,251 training + 219 validation), in all 8 axis-flip variants (the releases store different affines), against the stored MSD fingerprints. Outputs: `derived/metadata/brats2023_gli_vs_msd_v1.{csv,npy}` and `brats2023_gli_msd_matches_v1.csv`.
- **Result:** **262 GLI training cases are exact MSD scans** (r > 0.999, all under the same x/y flip; median whole-tumour Dice 1.0, and 24 below 0.95 because BraTS 2021+ revised the labels). With MSD's internal duplicates, they cover **378 of the 484 MSD cases**. No best-match r falls in (0.98, 0.999], so the separation is clean. All 262 carry a BraTS 2017 ID. 23 other BraTS2017-linked cases (TCIA 6xx IDs) are not in MSD (best r <= 0.977). **106 MSD cases have no GLI 2023 counterpart.**
- **Validation set:** 0 of 219 GLI validation cases match MSD or GLI training.
- **Consequence:** never mix MSD and GLI 2023 without inheriting groups. Any GLI split must place these 262 cases, and their BraTS subjects, with their MSD group. The same analysis exposed MSD repeat scans that splits v1 had separated (D-018). Splits v2 links 162 near-duplicate and 103 longitudinal pairs into 309 MSD patient groups (216/48/45); `configs/splits/msd_patient_links_v2.csv` lists every link with its reason.

## Delta cache v2 (derived; full cohort; D-024)
- **What:** each subject's clean volume plus a verified sparse delta per tampered variant (`E:/MedicalTamperData/derived/delta/v2/`, `manifest.json` schema `medtamper.delta/1`). Covers all LIDC and MSD subjects in splits v2, all splits, all 12 families (held-out families for test subjects only). Built by `scripts/build_delta_cache.py` from tamper config v2.
- **Acceptance (2026-11-23):** built first for the 60 pilot subjects.
  - 616/616 recipes are byte-identical to `derived/tampered/v2/pilot`.
  - 450/450 reconstructions equal the verified legacy cache v2 (`image.npy`, `mask_changed.npy`) bit for bit, with 0 differences.
  - The same 4 samples were skipped (MSD `lesion_removal` above `max_region_voxels`).
  - 8.1 GB for 60 subjects (105 min, 1 worker, under CPU contention).
- **Full build:** first started 2026-11-23 23:06 with 2 workers. It stalled at 00:19 when LIDC-IDRI-0066 (733 slices, the largest series; median 141) failed in a worker, most likely from memory exhaustion. The subject builds cleanly on its own (541 s, 1 worker). The builder was fixed and the build restarted 2026-11-24 04:27 (2 workers, then a 1-worker retry pass for any failed subject). Resumable; it reuses verified subjects.
- **Full build result (finished 2026-11-25 08:36):**
  - first pass exit 0 after 28.1 h (estimate was ~16 h); no subject failed, so the retry pass was not needed;
  - **1,494 subjects** (LIDC 1,010 = 706/151/153 train/val/test; MSD 484 = 324/96/64), **15,301 samples**, **230.1 GB** (230,143,630,652 bytes); E: has 135 GB free afterwards;
  - samples by split: LIDC 7,058/1,510/1,811, MSD 3,240/960/722;
  - every subject has all 10 training families except the skips below. The held-out families are on test subjects only: `inpaint` 217 (153 LIDC + 64 MSD) and `lesion_removal` 147 (129 LIDC + 18 MSD).
- **73 skipped samples, all expected by the recipe rules:**
  - MSD `lesion_removal`, 46: the whole tumour exceeds `max_region_voxels` (R-018). Only 18/64 MSD test subjects are eligible.
  - LIDC `lesion_removal`, 24: no nodule clusters.
  - LIDC `lesion_insertion`, 3: no centre inside the radius-eroded anatomy.
- **Post-build checks (2026-11-25, log `E:/MedicalTamperData/logs/delta_full_postcheck.log`):**
  - pilot cross-check on the full cache: 616/616 recipes byte-identical and 450/450 reconstructions bit-identical to the legacy cache, 0 differences;
  - stratified spot check: 75 samples (seed 20261125; 3 per dataset × family, plus the first, last and largest samples) reconstructed with every file hash and reconstructed image/mask hash verified, 0 failures.
- **Series choice for non-pilot LIDC patients:** gap-free first, then most slices, then UID (the pilot's own order, without its pilot-only filters). Pilot subjects keep their exact pilot series. 8/1,010 patients have more than one series, and 2 patients have gaps in every series. All 1,018 series satisfy the lossless rescale contract (slope 1, integer intercept).
