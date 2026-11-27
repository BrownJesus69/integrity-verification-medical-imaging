# Master plan

**Working title:** A Provenance-Aware Trust Architecture for Tamper Localization and Integrity Verification in Multi-Modal Medical Imaging
**Status:** Phases 0, 1, 1b and 2 (2a-2c) complete; Phase 3 complete for CT (items 1-8; the end-to-end path is CT only). Phase 4 preparation (CT input ablation, EXP-20261123-04) is running (2026-11-23).
**Gates set by the project lead:** no cloud uploads until told (D-006). No paper drafting until told (D-007).

## 1. Scientific contribution (what must be shown)

| # | Novelty component | Hypotheses | Primary evidence |
|---|---|---|---|
| N1 | Trust-state-aware localization | H5, H1 | Confusion matrix of trust states on the simulated trust-state test set. False-authenticity rate vs binary detector |
| N2 | Modality-aware forensic representation | H3 | CT/MRI localization (Dice, patient AUROC): modality branches vs a naive shared pipeline |
| N3 | Missing-provenance localization | H1, H6 | Forensic localization quality within the `Missing` stratum, labelled as suspicion |
| N4 | Lightweight volumetric (2.5D) localization | H2 | 2.5D vs matched 2D on volumetric families (slice ops, lesion insertion/removal); same split and parameter budget |
| N5 | Provenance-bound decision policy | H5, H6, H4 | Decision-table correctness. Selective risk/coverage with calibrated abstention |

### Hypotheses (verbatim from the project command)
- **H1:** A provenance-aware decision system reduces false authenticity claims under missing provenance compared with a binary detector.
- **H2:** A compact 2.5D cross-slice model improves localization of selected volumetric manipulations over a matched 2D model.
- **H3:** Modality-aware preprocessing and model branches improve CT/MRI generalization compared with a naive shared pipeline.
- **H4:** Calibration improves selective decision-making under uncertain forensic evidence.
- **H5:** The trust-state engine correctly distinguishes valid provenance, failed verification, missing provenance, untrusted signer, policy violation, and inconclusive forensic evidence.
- **H6:** The full system improves localization under missing provenance while preserving cryptographic integrity guarantees when provenance is valid.

Their operational tests are in `plans/phase4-plan.md` §1. Note that H1's false-authenticity rate is 0 by construction (D-002), so the empirical content of H1 is the binary detector's error and review-queue quality.

## 2. Milestones and success criteria

### Phase 0: Repository foundation
- [x] Git, structure, `.gitignore`, storage config
- [x] Architecture, threat model, decisions, risks, dataset registry
- [x] Rust workspace and Python package compile and pass tests (trust types + decision table)
- [x] Initial commit
**Done when:** `cargo test --workspace` and `uv run pytest` pass, and the persistent files are complete.

### Phase 1: Systems foundation (Rust) — DICOM path complete 2026-11-22; NIfTI (1b) pending
1. dicom-rs parsing and transfer-syntax inventory of LIDC (API verified on docs.rs first)
2. Canonicalization per `docs/architecture.md` §4: pixel, metadata and series-structure hashes; NIfTI voxel hash
3. Manifest schema finalization, canonical bytes, Ed25519 sign/verify (`ed25519-dalek`)
4. Trust store (key IDs, roles, modalities, validity), replay binding checks, derivation chain
5. `medtamper-verify` CLI: `hash`, `sign`, `verify`, `decide`. Audit log (JSONL, tracing)
6. Tests: canonicalization stability, every provenance state reachable from a fixture, signature failure, missing manifest, untrusted signer, replay, lossless re-encode → `ValidDerivation`, lossy → `ContentMismatch`
**Done when:** each of the 8 provenance states is produced by a CLI integration test on real LIDC DICOM fixtures generated at test time (no committed patient data).

### Phase 2: Dataset foundation
1. [x] Acquire LIDC-IDRI CT, MSD Task01, MedForge-90K (brain-MRI subset), CT-GAN, BraTS 2023 GLI and MEN (`docs/data_acquisition.md`)
2. [x] Validate: counts, readability, transfer syntaxes, geometry (spacing, orientation, slice gaps), de-identification spot checks
3. [x] Metadata tables (Parquet under `derived/metadata`)
4. [x] Patient-level split, 70/15/15, fixed seed, stored in `configs/splits/` (IDs only, no image data). CT-GAN source patients forced into test (R-003). Splits v2 groups MSD repeat scans (D-018)
5. [x] Pilot cohort: 30 CT patients + 30 MRI subjects drawn *within* the split (stratified), for pipeline bring-up (`pilot_v2`)
6. [x] Controlled tampering families with exact masks + JSON recipes (§3). Pilot set `derived/tampered/v2/pilot`, 616/620 written
7. [x] Signed manifests for clean data. Trust-state simulation (strip, replay, foreign key, policy break, post-sign edit, lossless re-encode). Pilot: 6,776/6,776 decisions as expected (D-019)
8. [x] Leakage, mask-validity and recipe-reproducibility tests (`--verify` replays every recipe and compares file hashes)
**Done when:** a single command regenerates the pilot tampered set bit-identically from seeds, and the leakage tests pass.

### Phase 3: Model foundation
1. [x] Install a pinned torch/MONAI CUDA build. Verify GPU (D-020)
2. [x] Patch/slab extraction (2D: single slice; 2.5D: k adjacent slices as channels, k ∈ {3,5})
3. [x] Compact 2D U-Net-style localizer and matched 2.5D variant (parameter counts within ±10%)
4. [x] Modality branches: CT (HU windowing; body crop, not lung, per D-021) vs MRI (per-volume z-score, multi-sequence). Naive shared baseline for H3
5. [x] Pilot training, peak VRAM < 10 GB recorded, AMP (EXP-20261123-01: ≤1.07 GiB, bf16)
6. [x] Temperature scaling / isotonic calibration on validation. Abstention band selection on validation (Platt primary after temperature failed on the prior shift; mid-gap band thresholds; D-022, EXP-20261123-03)
7. [x] ONNX export with parity test (PyTorch vs onnxruntime ≤ 1e-4). Rust `ort` integration with parity test (8/8 pilot models: ≤ 2.9e-5; Rust = onnxruntime exactly; Rust calibration = Python on 450/450 volumes)
8. [x] End-to-end smoke test: DICOM → verify → infer → decide (EXP-20261123-05: 60 held-out pilot CT series × 3 trust scenarios, all checks pass; CT only, MRI end to end not yet)
**Done when:** the end-to-end smoke test passes on held-out pilot patients and the latency/VRAM figures are logged.

### Phase 4: Full evaluation
**Plan:** `plans/phase4-plan.md` (2026-11-23). Decisions taken: delta cache, keep the R-018 cap with stratified reporting, MedForge via the naive 2D model (D-024); consistency checks feed the forensic state (D-023).
Scale up the cohorts. Run the experiment matrix (§4) with ≥3 seeds. Run baselines, ablations, external CT-GAN and MedForge evaluation, missing-provenance and held-out-family tests, and calibration analysis. Results go to CSV/JSON in `results/`, with figures generated by script. Statistics: patient-level bootstrap 95% CIs, paired tests between matched models.

### Phase 5: Release (gated by the project lead)
Paper drafting starts only on instruction. Then come the reproducibility package, the dataset card, uploads to HF/Zenodo only on instruction, and the release tag.

## 3. Tampering families (Phase 2)

| Family | Scope | Pixel/meta | Detectable by | Volumetric? |
|---|---|---|---|---|
| copy-move (intra-slice / cross-slice) | local | pixel | integrity + forensic | partly |
| inpainting (classical, e.g. biharmonic/TV) | local | pixel | integrity + forensic | no |
| Gaussian noise injection | local | pixel | integrity + forensic | no |
| intensity modification (HU/intensity shift, contrast) | local | pixel | integrity + forensic | no |
| synthetic lesion insertion (parametric 3D nodule/blob, HU/intensity-matched, across slices) | local 3D | pixel | integrity + forensic | **yes** |
| lesion removal/suppression (inpaint over an annotated LIDC nodule / MSD tumour region) | local 3D | pixel | integrity + forensic | **yes** |
| slice deletion / duplication / reordering / substitution | series | structure | integrity + cross-slice | **yes** |
| metadata manipulation (spacing, position, orientation, IDs) | series | meta | integrity + consistency checks | n/a |
| authorized lossless re-encode | object | none (values) | integrity → `ValidDerivation` | n/a |
| unauthorized post-sign pixel edit | object | pixel | integrity → `ContentMismatch` | n/a |
| manifest stripping / replay / untrusted signer | provenance | none | provenance states | n/a |

Held-out family for generalization: **inpainting** is excluded from training and used only in test (fixed before any training run). Generative tampering (CT-GAN, MedForge editors) is external only.

## 4. Experiment matrix (Phase 4)

| ID | Hypothesis | Compare | Metric (primary) | Data |
|---|---|---|---|---|
| E1 | H5 | decision table vs ground-truth trust state | per-state precision/recall, confusion matrix | simulated trust-state set (CT+MRI) |
| E2 | H1 | binary detector (thresholded forensic score → tampered/authentic) vs proposed | false-authenticity rate on tampered `Missing` objects; review-queue AUPRC | `Missing` stratum |
| E3 | H2 | 2D vs 2.5D (matched) | pixel Dice, lesion sensitivity, patient AUROC on volumetric families | CT + MRI test |
| E4 | H3 | shared naive pipeline vs modality branches | Dice, patient AUROC per modality | CT + MRI test |
| E5 | H4 | uncalibrated vs temperature vs isotonic | ECE, selective risk–coverage AURC | val (fit) / test (report) |
| E6 | H6 | crypto-only, forensic-only, full system | localization under `Missing`; integrity guarantees under `Valid` (0 false accepts on post-sign edits) | full test set |
| E7 | generalization | trained families vs held-out inpainting | Dice / AUROC drop | CT + MRI test |
| E8 | external | CT branch on CT-GAN; MRI branch on MedForge brain MRI (2D) | patient/slice AUROC, localization (bbox hit / IoU) | external |
| E9 | systems | SHA-256 vs BLAKE3; manifest size; verify latency; inference latency CPU/GPU | ms/series, bytes/series | LIDC series |
| A1–A5 | ablations | − cross-slice context, − modality branch, − calibration, − consistency checks, − provenance (forensic-only) | as above | test |

Every experiment logs: config hash, git commit, seed, split version, hardware, wall time, peak VRAM, disk use.

## 5. Mandatory baselines
1. Signed integrity verification alone. 2. Metadata/series-consistency checks alone. 3. Matched 2D localizer. 4. 2.5D localizer without the provenance-aware policy. 5. Full system. 6. Ablations A1–A5. 7. CT-GAN external. 8. MedForge external (brain-MRI 2D subset).

## 6. Risk mitigation
See `RISKS.md`. The highest-priority risks are R-001 (leakage), R-002 (shortcut learning), R-003 (CT-GAN/LIDC overlap) and R-010 (over-claiming).
