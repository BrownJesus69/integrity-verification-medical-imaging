# Project state

_Last updated: 2026-11-22_

## Current phase
**Phase 0 (repository foundation): complete.** Phase 2 acquisition (part of the dataset foundation) is running in parallel. Next is Phase 1 (Rust integrity layer).

## Completed
- Git repository, directory structure, `.gitignore`, storage config (`configs/storage.toml`, data root `E:/MedicalTamperData`)
- Persistent files: MASTER_PLAN, DECISIONS (D-001…D-010), RISKS (R-001…R-016), DATASET_REGISTRY, EXPERIMENT_REGISTRY, RESEARCH_LOG, PAPER_PLAN (claim map only), HANDOFF
- Docs: architecture (four-channel model, 12-row decision table, canonicalization spec), threat model, dataset, evaluation protocol, reproducibility, deployment, data acquisition guide
- Rust workspace (`manifest`, `dicom-integrity`, `trust-policy`, `inference`, `verifier`, `integration-tests`): trust types + decision table + manifest schema + CLI `decide`. **22/22 tests pass** (WSL), clippy `-D warnings` clean
- Python package `medtamper` (config, trust mirror, subpackage skeletons): **19/19 tests pass**, ruff clean, `uv.lock` committed
- Data: MSD Task01 downloaded and verified. LIDC annotation files downloaded with checksums

## Active (background)
- LIDC-IDRI full CT download (1,018 series, ~128 GB): log `E:/MedicalTamperData/logs/lidc_full_download.log`, ledger `E:/MedicalTamperData/logs/acquisition/lidc_idri.jsonl`. Resumable: re-run the same command
- MedForge-90K brain-MRI subset download: log `E:/MedicalTamperData/logs/medforge_brain_download.log`

## Blocked / awaiting the project lead
- CT-GAN (Kaggle account) and BraTS 2021 (Synapse/Aspera): manual download, see `docs/data_acquisition.md`
- Build toolchain decision (R-015): install VS 2022 Build Tools, or keep Rust in WSL
- Cloud uploads: **on hold until instructed** (D-006)
- Paper drafting: **on hold until instructed** (D-007)
- Target venue (security / medical imaging / applied AI): undecided

## Next actions
1. When downloads finish: verify the LIDC ledger (1,018 complete, 0 failed); full transfer-syntax and geometry inventory; MedForge file counts
2. Phase 1: integrate `dicom` (dicom-rs) after an API review on docs.rs; implement canonical pixel/metadata/series hashing, Ed25519 manifests, trust store, all 8 provenance states, with CLI integration tests
3. Phase 2: metadata tables, patient-level split (seed 20261122), pilot cohort of 30 CT + 30 MRI

## Dataset status
| Dataset | State |
|---|---|
| LIDC-IDRI CT | downloading (verified per series) |
| LIDC annotations | complete, checksummed |
| MSD Task01 | complete, verified, CC-BY-SA 4.0 |
| MedForge-90K | brain-MRI subset downloading; Hub release incomplete versus card |
| CT-GAN | awaiting manual download |
| BraTS 2021 | optional, awaiting manual download |

## Experiment / model / paper status
- Experiments: none run
- Models: none trained. torch/MONAI not yet installed (D-010)
- Paper: not started, by instruction

## Known issues
- Windows host lacks the MSVC linker (R-015)
- Locked temp directories from a sandboxed process (R-016). pytest needs `--basetemp` (see HANDOFF)
- `medtamper-verify decide` emits `null` scores for forensic states (scores are not CLI inputs yet)

## Verified facts
- The TCIA NBIA v1 API serves LIDC-IDRI without auth; CC BY 3.0 per series
- LIDC: 1,010 CT patients / 1,018 CT series / 243,958 CT images
- The first 101 LIDC series are uncompressed little-endian (explicit/implicit); `PatientIdentityRemoved=YES`
- MSD Task01: 484 labelled + 266 test; CC-BY-SA 4.0; release 2.0
- MedForge Hub commit `7bbf54f8…` lacks `real/` and 6 of 10 editors
- CT-GAN Kaggle: 11.98 GB, AGPL-3.0

## Unverified assumptions
- One MSD case corresponds to one subject
- MedForge brain-MRI originals come from a public Kaggle brain-tumour collection
- All LIDC series use uncompressed transfer syntaxes (only 101/1,018 checked so far)
