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
| Annotations | `LIDC-XML-only.zip` (9.03 MB), XML documentation `.doc`, `LIDC-IDRI-voi-array.zip`, `lidc-idri-nodule-counts-6-23-2015.xlsx`, `tcia-diagnosis-data-2012-04-20.xls`, each with SHA-256 in `annotations/SHA256SUMS` |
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
| Subjects | 484 labelled training cases + 266 unlabelled test cases (case IDs `BRATS_###`). **Unverified assumption:** one case = one distinct subject. BraTS-era data may contain multiple time points per patient, and MSD gives no patient mapping. Only the 484 labelled cases are used (labels are needed for lesion-aware tampering) |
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
| **Hub contents vs card (verified from the file listing at this revision)** | The card describes `real/`, 10 editors, `sft_train_dataset.json`, `test_dataset.json`, `stats.txt`. The repo actually contains **no `real/` folder**, **4 editors** (`flux.1-dev`, `gemini`, `gpt` complete; `qwen` partial: brain-MRI and chest only), no SFT/test JSON and no `stats.txt`. Authentic counterparts must be resolved from `dataset_mapping.json` source paths. Brain-MRI file names (`Te-no_0013`, `Tr-gl_0159`) suggest a public Kaggle brain-tumour MRI collection; **unverified**, to be confirmed from the paper/mapping |
| Downloaded subset | Brain-MRI only: `README.md`, `dataset_mapping.json`, `deepfake/*/brain-mri-*/**`, `deepfake/*/gt/*/brain-mri-*/**`. The first full-repo attempt was stopped after ~4.5k files (Windows small-file throughput ≈ 2 files/s). Already-downloaded chest/fundus files are left in place and are unused |
| Use | External evaluation of the MRI branch on brain-MRI slices only (2D, lossy domain). Never used for training |
| Overlap risks | Brain-MRI originals come from public sources (see paper). Domain mismatch with volumetric NIfTI (R-005) |
| Citation | Chen et al., MedForge: Interpretable Medical Deepfake Detection via Forgery-aware Reasoning, arXiv:2603.18577 (2026); exact BibTeX from the dataset card |
| Redistribution | C-UDA: computational use; do not redistribute the data |
| Verification status | download in progress |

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
