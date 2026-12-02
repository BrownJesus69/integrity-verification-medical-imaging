# Project state

_Last updated: 2026-12-02 (evening)_

## Current phase
**Phases 0, 1 (DICOM integrity), 1b (NIfTI) and 2 (2a metadata/splits, 2b controlled tampering, 2c trust-state simulation) complete.**
- Phase 2b delivered 12 tampering families with exact masks and replayable JSON recipes.
- A pilot tampered set (`derived/tampered/v2/pilot`) was generated on splits v2 and verified by replay.
- Splits v2 fixed an MSD patient leak found during the BraTS 2023 audit (D-018).
- Phase 2c ran every pilot sample through the real verifier under 11 trust scenarios: 6,776/6,776 decisions as expected, cryptographic localization exact (D-019).

**Phase 3a (localizer bring-up) done:** pinned torch/MONAI/ONNX environment (D-020), lossless train/val cache v2, matched 2D/2.5D CT, MRI and naive localizers (D-021). 8 pilot trainings all ran, peaking at ≤1.07 GiB VRAM (EXP-20261123-01, bring-up only).

**Phase 3b (calibration) and 3c (ONNX export, Rust inference) done:**
- Platt slice calibration (temperature failed on the balanced-sampling prior shift), a top-3 volume score and a mid-gap abstention band from validation FPR/FNR targets (D-022).
- 8/8 pilot models exported with PyTorch↔onnxruntime parity ≤ 2.9e-5; Rust ONNX Runtime reproduces them exactly; Rust calibration equals Python on 450/450 volumes (EXP-20261123-03).
- A 5× training probe (EXP-20261123-02) improves MRI broadly, but CT intensity, lesion insertion and noise stay unlearned.

**Phase 3 complete for CT** (item 8: EXP-20261123-05, all checks pass on 60 held-out series).

**Phase 4 in progress** (`plans/phase4-plan.md`; decisions D-023, D-024, D-025):
- **Wave 1 delivered and reviewed:** delta cache, statistics/baselines, consistency checks.
- **Wave 2 delivered:** delta-backed training with crop-first loading and learning curves (4d).
- **Wave 3 delivered and reviewed (2026-11-24):**
  - test-split predictor with test-access logging (4e);
  - E9 benchmark tool `medtamper-bench` (4f);
  - multi-seed matrix driver with per-run code snapshots (4g).
- **Full-cohort delta cache built and checked (2026-11-25):** 1,494 subjects, 15,301 samples, 230 GB, 0 failures (DATASET_REGISTRY).
- **Budgets frozen (2026-11-27, D-026):** CT 80,000, MRI 40,000, naive 80,000 iterations; `[matrix]` in `configs/train.toml` (24 jobs).
- **Training matrix done (2026-11-27 → 2026-12-01, EXP-20261127-01):** 24/24 runs from commit `95a3de9`, all `git_dirty: false`, peak VRAM ≤ 1.14 GiB. Validation: overall volume AUROC ct_5 0.814, mri_5 0.904, naive_5 0.778; slice edits invisible to 2D models; intensity near chance everywhere; CT slab models blind to noise.
- **Post-matrix fixes (D-028, D-029):** code committed (`373810c`, public repository). All 24 runs calibrated. Fusion rules frozen on validation: ct_fused mean (0.855 vs ct_5 0.811), mri_fused mean (0.893, below mri_5 0.906; reported anyway). Seed-ensemble validation dry run: ensemble beats the seed mean for every configuration (+0.008 to +0.041 volume AUROC) but does not fix CT slab noise.
- **E9 timings (EXP-20261201-02, v2):** sign 0.345 s / verify 0.340 s per CT series (LIDC-IDRI-0001), 0.139 / 0.140 s per MRI volume. The v1 overhead was OS file-access latency from forward-slash paths under Git Bash, not the verifier.
- **Next (deferred together, project lead):** CT slab noise/intensity study, validation threshold pass, test scoring and longer CT training.

## Completed
- Git repository, structure, storage config (`configs/storage.toml`, data root `E:/MedicalTamperData`)
- Persistent files: MASTER_PLAN, DECISIONS (D-001…D-022), RISKS (R-001…R-018), DATASET_REGISTRY, EXPERIMENT_REGISTRY, RESEARCH_LOG, PAPER_PLAN (claim map only), HANDOFF
- Docs: architecture, threat model, dataset, evaluation protocol, reproducibility, deployment, data acquisition guide
- Rust workspace: canonical DICOM/NIfTI hashing, Ed25519 manifests, trust store, 8 provenance states, 12-row decision table, `medtamper-verify` CLI, ONNX Runtime inference backend (`ort`, dynamic load) and strict calibration parsing. **85 tests pass, 4 ignored** (2 need real ONNX/calibration artifacts and were run on all 8 pilot models); clippy `-D warnings` clean
- Python package `medtamper`: metadata, nodules, splits, patient linking, tampering library, pilot cohort, trust-state simulation, localizer cache/data/model/training/metrics, calibration, ONNX export. **318 tests pass, 1 skipped** (symlink test needs a Windows privilege); ruff and format clean
- Localizer cache v2 (`derived/cache/v2`): 450 train/val samples, 62 GB, manifest SHA-256 `2e6cbdfe…`. The builder resumes after a crash (`manifest.partial.json`)
- Splits v2 (`configs/splits/*_v2.*`): LIDC 706/151/153 patients (identical to v1); MSD 309 patient groups (216/48/45), 484 cases (324/96/64)
- Pilot tampered set v2: 60 subjects × 12 families, 616 written / 4 skipped, `--verify` exit 0
- Trust simulation v1 (`derived/trust_sim/v1`): 616 samples × 11 scenarios, all as expected; tampered samples accepted only when signed after tampering
- Trust simulation v2, full test split (`derived/trust_sim/v2`, EXP-20261125-01): 2,533 samples × 11 scenarios = 27,863 decisions, all as expected; localization exact 2,288/2,288; tampered samples accepted only when signed after tampering

## Active (background)
- None.

## Blocked / awaiting the project lead
- Cloud uploads: **on hold until instructed** (D-006)
- Paper drafting: **on hold until instructed** (D-007)
- Target venue (security / medical imaging / applied AI): undecided
- Go-ahead for the deferred group: CT slab noise/intensity study, validation threshold pass, test scoring, longer CT training
- Decision before Phase 4 scale-up: full-cohort tampered data does not fit on E: (R-017)

## Next actions
1. Commit the 2026-12-02 fixes (results commit requirement, bench native paths, ensemble workers, e2e v2 config) and records (project lead)
2. Done 2026-12-02: E9 overhead explained and E9 v2 measured; test-split results now refuse to save without a git commit; end-to-end smoke v2 passes (EXP-20261202-01); ensemble bootstrap runs in workers (`--workers`, identical values)
3. Deferred together (project lead): CT slab noise/intensity input study (pilot first), validation threshold pass (D-028), test scoring of all runs, longer CT training (D-026 budget at the top of its grid)
4. Decide the MSD `lesion_removal` eligibility bias (R-018) before Phase 4 evaluation
5. Decide full-cohort disk use (R-017) before Phase 4 scale-up

## Dataset status
| Dataset | State |
|---|---|
| LIDC-IDRI CT | complete: 1,018/1,018 series verified, 0 failures |
| LIDC annotations | complete, checksummed, extracted |
| MSD Task01 | complete, verified, CC-BY-SA 4.0. 343 near-duplicate groups / 309 patient groups (D-018) |
| MedForge-90K | brain-MRI subset complete: 130,449/130,449 Hub files |
| CT-GAN | complete, verified, extracted. 98/100 scans mapped to LIDC (R-003) |
| BraTS 2023 GLI | training (1,251 cases), validation (219) and fastlane samples verified and extracted. 262 training cases are MSD scans (R-004) |
| BraTS 2023 MEN | training (1,000 cases) verified and extracted |
| BraTS 2021 | optional, not downloaded (BraTS 2023 GLI is in hand) |

## Experiment / model / paper status
- Experiments: EXP-20261123-01 (3a bring-up, 8 runs), -02 (5× training probe, ct_3/mri_3), -03 (3b/3c calibration, export, parity). All done; none is hypothesis evidence; code identity incomplete (uncommitted tree; -02 has a code snapshot)
- Models: 8 pilot localizers plus 2 probe models (last-iteration checkpoints, `E:/MedicalTamperData/checkpoints/`). The 8 pilot models are calibrated (`experiments/calibration/v2`) and exported to ONNX (`checkpoints/<run_id>/onnx`)
- Paper: not started, by instruction

## Known issues
- Locked temp directories from a sandboxed process (R-016). pytest needs a fresh `--basetemp` (see HANDOFF)
- `medtamper-verify decide` emits `null` scores for forensic states (scores are not CLI inputs yet)
- Tampered MSD files are named `image.nii.gz`; the trust simulation stages them as `<case_id>.nii.gz` hard links (D-019). Any other verifier use must do the same
- Identifier-rewriting metadata edits verify as `Replayed` (quarantine), not `ContentMismatch`, and get no slice localization (D-019)
- MSD `lesion_removal` (held out) fits only small tumours under `max_region_voxels = 60000`: 16/64 MSD test cases eligible (R-018)
- Pilot training is CPU-bound on data loading (`num_workers` 0; ~257 ms per CT batch vs ~60 ms of GPU compute). Fine for the pilot, needs parallel loading at full-cohort scale
- Volume discrimination remains weak (AUROC 0.50–0.71 at 1,000 iterations; mri_3 at 5,000 iterations 0.78). Band rates rest on 5 clean validation volumes per modality (EXP-20261123-03)
- CT intensity, lesion-insertion and noise edits are not localized even after 5,000 iterations (Dice 0; EXP-20261123-02)
- The real-data cache build ran out of memory with 3 workers (about 9 GB of commit memory free alongside other apps). Use `--workers 1`

## Verified facts
- The TCIA NBIA v1 API serves LIDC-IDRI without auth; CC BY 3.0 per series
- LIDC: 1,010 CT patients / 1,018 CT series / 243,958 CT images; all uncompressed little-endian; `PatientIdentityRemoved=YES` in all
- MSD Task01: 484 labelled + 266 test; CC-BY-SA 4.0; release 2.0. 162 near-duplicate pairs and 103 longitudinal links (D-018)
- BraTS 2023 GLI ↔ MSD: 262 GLI training cases ↔ 262 MSD cases at r > 0.999, covering 378/484 MSD cases; no validation overlap
- Tampering replay: regenerating from recipes reproduces every written file's SHA-256 (pilot v1 and v2). LIDC v2 outputs are byte-identical to v1 (310/310)
- Trust simulation: 6,776/6,776 verifier decisions as expected and equal to the Python mirror; 552/552 content-mismatch localizations exact (CT per slice, MRI per volume); verify median 0.37 s per CT series, 0.30 s per MRI volume
- CT-GAN Kaggle: 11.98 GB, AGPL-3.0

## Unverified assumptions
- MedForge brain-MRI originals come from a public Kaggle brain-tumour collection
