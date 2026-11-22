# Project state

_Last updated: 2026-11-22_

## Current phase
**Phase 0 complete. Phase 1 (Rust integrity layer for DICOM) complete:** canonical hashing, signed manifests, trust store, all 8 provenance states, and CLI, validated on real LIDC data. Phase 1b (NIfTI) complete. **Phase 2a complete**: metadata tables, LIDC nodules, CT-GAN to LIDC mapping, splits v1 (leakage-audited). **Next: Phase 2b**: controlled tampering families with exact masks and recipes, then trust-state simulation.

## Completed
- Git repository, directory structure, `.gitignore`, storage config (`configs/storage.toml`, data root `E:/MedicalTamperData`)
- Persistent files: MASTER_PLAN, DECISIONS (D-001…D-010), RISKS (R-001…R-016), DATASET_REGISTRY, EXPERIMENT_REGISTRY, RESEARCH_LOG, PAPER_PLAN (claim map only), HANDOFF
- Docs: architecture (four-channel model, 12-row decision table, canonicalization spec), threat model, dataset, evaluation protocol, reproducibility, deployment, data acquisition guide
- Rust workspace (`manifest`, `dicom-integrity`, `trust-policy`, `inference`, `verifier`, `integration-tests`): trust types + decision table + manifest schema + CLI `decide`. **22/22 tests pass** natively on Windows (MSVC) and in WSL; clippy `-D warnings` clean
- Python package `medtamper` (config, trust mirror, subpackage skeletons): **19/19 tests pass**, ruff clean, `uv.lock` committed
- Data: MSD Task01 downloaded and verified. LIDC annotation files downloaded with checksums

## Active (background)
- MedForge-90K brain-MRI subset download: log `E:/MedicalTamperData/logs/medforge_brain_download.log`

## Blocked / awaiting the project lead
- CT-GAN (Kaggle account) and BraTS 2021 (Synapse/Aspera): manual download, see `docs/data_acquisition.md`
- Cloud uploads: **on hold until instructed** (D-006)
- Paper drafting: **on hold until instructed** (D-007)
- Target venue (security / medical imaging / applied AI): undecided

## Next actions
1. When downloads finish: verify the LIDC ledger (1,018 complete, 0 failed); full transfer-syntax and geometry inventory; MedForge file counts
2. Phase 2b: tampering library (copy-move, noise, intensity, lesion insertion, inpainting-based removal [held out], slice ops, metadata edits) writing tampered DICOM/NIfTI + exact masks + JSON recipes; determinism tests
3. Phase 2: metadata tables, patient-level split (seed 20261122), pilot cohort of 30 CT + 30 MRI

## Dataset status
| Dataset | State |
|---|---|
| LIDC-IDRI CT | complete: 1,018/1,018 series verified, 0 failures |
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
- Locked temp directories from a sandboxed process (R-016). pytest needs `--basetemp` (see HANDOFF)
- `medtamper-verify decide` emits `null` scores for forensic states (scores are not CLI inputs yet)

## Verified facts
- The TCIA NBIA v1 API serves LIDC-IDRI without auth; CC BY 3.0 per series
- LIDC: 1,010 CT patients / 1,018 CT series / 243,958 CT images
- All 1,018 LIDC series are uncompressed little-endian (implicit 746 / explicit 272); `PatientIdentityRemoved=YES` in all
- MSD Task01: 484 labelled + 266 test; CC-BY-SA 4.0; release 2.0
- MedForge Hub commit `7bbf54f8…` has `real/` and 10 editors (an earlier claim otherwise came from a truncated listing); MSD Task01 = 343 independent subjects (162 duplicate pairs)
- CT-GAN Kaggle: 11.98 GB, AGPL-3.0

## Unverified assumptions
- MedForge brain-MRI originals come from a public Kaggle brain-tumour collection
