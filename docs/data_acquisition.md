# Data acquisition guide

All data goes under `E:\MedicalTamperData\raw\<dataset>`. Nothing is committed to Git, and nothing is uploaded anywhere until the project lead explicitly approves it (DECISIONS D-006).

## A. Downloaded automatically (no account needed)

| Dataset | Command | Destination |
|---|---|---|
| LIDC-IDRI CT (all 1,018 CT series, 1,010 patients, ~128 GB) | `python python/scripts/acquire/download_lidc_idri.py --all --workers 4` | `raw/lidc-idri/dicom/` |
| LIDC-IDRI radiologist XML + nodule counts + diagnosis sheet | see `RESEARCH_LOG.md` 2026-11-22. The files are the five TCIA links listed in `DATASET_REGISTRY.md` | `raw/lidc-idri/annotations/` (with `SHA256SUMS`) |
| MSD Task01_BrainTumour (~7.1 GB tar) | `curl -L -C - -o Task01_BrainTumour.tar https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar` | `raw/msd/` |
| MedForge-90K, brain-MRI subset (pinned revision) | `python -c "from huggingface_hub import snapshot_download as s; s('RichardChenZH/MedForge-90K', repo_type='dataset', revision='7bbf54f870584b37d6594593da76b2fc78fe4c5b', local_dir=r'E:\MedicalTamperData\raw\medforge90k', allow_patterns=['README.md','dataset_mapping.json','deepfake/*/brain-mri-*/**','deepfake/*/gt/*/brain-mri-*/**'], ignore_patterns=['*.DS_Store'], max_workers=8)"` (re-run if it fails with HTTP 499; it resumes). Do not pass several patterns to one `hf download --include`: the CLI treats the extra values as file names | `raw/medforge90k/` |

The LIDC script is resumable. Re-running it skips series that already have a `.complete` marker. Each series is checked against the image count TCIA reports before it is accepted, and every completed series is appended to `E:\MedicalTamperData\logs\acquisition\lidc_idri.jsonl`.

## B. Manual downloads: needs your account

### B1. CT-GAN tampered lung CT (external CT tampering benchmark)
- **Source:** https://www.kaggle.com/datasets/ymirsky/medical-deepfakes-lung-cancer (linked from the official repository https://github.com/ymirsky/CT-GAN)
- **Size / license (from Kaggle metadata, 2026-11-22):** 11.98 GB, GNU Affero General Public License 3.0.
- **Why manual:** Kaggle needs a signed-in account to download.

**Option 1: browser (simplest)**
1. Sign in at https://www.kaggle.com (or create a free account).
2. Open https://www.kaggle.com/datasets/ymirsky/medical-deepfakes-lung-cancer.
3. Click **Download** (top right) and save the zip. The button shows about 6 GB: that is the compressed archive. The 11.98 GB in the metadata is the uncompressed total. After extraction we check that the total is about 12 GB.
4. Create `E:\MedicalTamperData\raw\ct-gan\` and move the zip there. Do **not** extract it yourself. Tell me it's there, and I will verify, extract (with path-traversal checks) and register it.

**Option 2: command line**
1. Kaggle → your avatar → **Settings** → **API** → **Create New Token**. This downloads `kaggle.json`.
2. Move it to `C:\Users\<you>\.kaggle\kaggle.json`. Never put it inside the project folder.
3. Run:
   ```powershell
   uvx kaggle datasets download -d ymirsky/medical-deepfakes-lung-cancer -p E:\MedicalTamperData\raw\ct-gan
   ```
4. Tell me when it finishes.

### B2. BraTS 2021 (preferred MRI expansion source; optional for the pilot)
- **Pages:** https://www.med.upenn.edu/cbica/brats2021/ · https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/
- **License (TCIA page):** CC BY 4.0. **Format:** NIfTI, 240×240×155, four sequences (T1, T1Gd, T2, FLAIR) + segmentation labels.
- **Note:** MSD Task01 (already downloading) is built from BraTS 2016/2017, so the two overlap in subjects. BraTS 2021 is for *expansion*. We will not mix it with MSD without de-duplication.

**Route 1 (recommended): Synapse, via the BraTS 2023 Adult Glioma (BraTS-GLI) dataset**
The BraTS 2021 Synapse project (syn25829067) is archived and no longer serves data (checked 2026-11-22). The BraTS 2023 Challenge page states that its Adult Glioma training and validation data are the same cases as BraTS 2021 (1,251 training subjects). One label changed: enhancing tumour is now `3` instead of `4`. The license is **CC BY-NC 4.0** (non-commercial; acceptable for this research).
1. Sign in at https://www.synapse.org.
2. Open the BraTS 2023 data folder https://www.synapse.org/Synapse:syn64952532.
3. Click **Request to Download** in the sidebar. Read the post-challenge terms and accept them if you agree (you accept them, not us).
4. In the Data folder, download **only the Adult Glioma (GLI) training-data zip**, named like `ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`. Skip the validation zip (it has no labels) and the MEN/MET/PED/SSA sets.
5. Put the zip, unextracted, in `E:\MedicalTamperData\raw\brats2023-gli\` and tell me.
Do **not** use the BraTS 2024/2025 GLI sets: they add post-treatment scans and use different preprocessing.

**Route 2 (alternative, CC BY 4.0): TCIA via IBM Aspera.** No registration is stated on the page, but the package is 142 GB and includes classification DICOMs.
1. Install IBM Aspera Connect (the TCIA page prompts you for it).
2. On the TCIA BraTS 2021 page, click the download for "Challenge data both tasks".
3. Save to `E:\MedicalTamperData\raw\brats2021-tcia\` and tell me. Also download the ID crosswalk `BraTS2021_MappingToTCIA.xlsx` from the same page.

### B3. Optional comparisons: not required, access unverified
- **LuNoTim-CT / ConnectionNet:** https://par.nsf.gov/servlets/purl/10279866. We could not confirm public data access. We will contact the authors only if you want this comparison.
- **SMARTMed:** https://www.nature.com/articles/s41598-026-60362-8. Related work only, unless the paper's data-availability statement provides a public link.

## C. After any manual download
Tell me, and I will:
1. Record SHA-256 and size in `DATASET_REGISTRY.md` and in the acquisition ledger.
2. Extract with path-traversal checks into a fresh directory.
3. Validate file counts, headers and de-identification status.
4. Run overlap checks (CT-GAN to LIDC patients; BraTS 2021 to MSD) before anything enters a split.
