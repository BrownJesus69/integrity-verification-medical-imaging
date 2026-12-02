# Experiment registry

Planned experiments (E1–E9, A1–A5) are defined in `MASTER_PLAN.md` §4. Each entry is added here **when the run is launched**, and its results are filled in from logged outputs only.

Template:

```
## EXP-YYYYMMDD-NN: <short name>
- Hypothesis:
- Dataset / split version:
- Model / config (path + hash):
- Seed(s):
- Hardware:
- Runtime / peak VRAM / disk:
- Metrics (with 95% CI):
- Artifacts (paths under E:/MedicalTamperData/experiments/...):
- Status: planned | running | done | failed
- Interpretation:
- Reproduction command:
```

## EXP-20261123-01: Phase 3a pilot bring-up of the forensic localizers
- Hypothesis: none. This is pipeline bring-up: confirm that all 8 configurations train end to end on real data within the VRAM budget. Its metrics are not evidence for H2/H3 (pilot-sized, single seed, no tuning, last-iteration weights).
- Dataset / split version: tampered set v2 pilot, train/val only (20/5 subjects per modality), 9 families (metadata and held-out excluded, D-021); cache `derived/cache/v2` (450 samples, manifest SHA-256 recorded per run).
- Model / config: `configs/train.toml` runs ct_2d, ct_3, ct_5, mri_2d, mri_3, mri_5, naive_2d, naive_5. Compact U-Net, ~1.94M params, 1,000 iterations, batch 16, AdamW 1e-3, bf16 autocast, TF32 off.
- Seed(s): 2026112301 (config).
- Hardware: RTX 4080 Laptop 12 GB, driver 560.94, torch 2.14.1+cu126.
- Runtime / peak VRAM / disk: 8 sequential runs, 2026-11-23 06:33–07:40, all exit 0. Peak reserved VRAM 0.98–1.07 GiB (allocated 0.72–0.82), `vram_ok` true in all 8. Wall time 5.0–12.0 min per run, dominated by CPU data loading (one CT batch ~257 ms from disk vs ~60 ms of GPU compute; `num_workers` 0) and full-slice validation. Params 1.943M ±0.15% across 2D/2.5D.
- Metrics (val split, last-iteration weights, from each run's `summary.json`; val has only 5 subjects per modality, so volume AUROC rests on 5 clean volumes per modality):

  | Run | Slice AUROC | Volume AUROC | Pixel Dice | Dice dup / reorder / substitute | Loss first → last | Peak reserved GiB | Min |
  |---|---|---|---|---|---|---|---|
  | ct_2d | 0.588 | 0.500 | 0.000 | 0.00 / 0.00 / 0.00 | 2.29 → 1.80 | 0.98 | 5.0 |
  | ct_3 | 0.654 | 0.688 | 0.159 | 0.88 / 0.95 / 0.92 | 2.29 → 0.80 | 1.00 | 6.9 |
  | ct_5 | 0.640 | 0.725 | 0.153 | 0.52 / 0.90 / 0.92 | 2.40 → 1.17 | 1.01 | 8.7 |
  | mri_2d | 0.732 | 0.513 | 0.060 | 0.01 / 0.03 / 0.05 | 2.32 → 1.57 | 0.99 | 5.8 |
  | mri_3 | 0.781 | 0.650 | 0.141 | 0.05 / 0.81 / 0.86 | 2.93 → 0.98 | 1.04 | 9.4 |
  | mri_5 | 0.729 | 0.480 | 0.043 | 0.01 / 0.06 / 0.06 | 2.78 → 1.65 | 1.07 | 11.2 |
  | naive_2d (CT+MRI) | 0.707 | 0.498 | 0.000 | 0.00 / 0.00 / 0.00 | 2.95 → 1.65 | 0.98 | 7.1 |
  | naive_5 (CT+MRI) | 0.746 | 0.576 | 0.071 | 0.03 / 0.42 / 0.43 | 3.20 → 1.69 | 1.01 | 12.0 |

  Pixel-content families (noise, intensity, lesion insertion) reach pixel Dice ≤ 0.08 and copy-move ≤ 0.14 in every run. CT 2.5D slice AUROC for lesion insertion is below 0.5 (ct_3 0.42, ct_5 0.40). `slice_delete` has no changed pixels; its slice AUROC is 0.68 (ct_2d), 0.89 (ct_3), 0.92 (ct_5).
- Artifacts: run IDs `20261123-063321-ct_2d`, `-063825-ct_3`, `-064524-ct_5`, `-065408-mri_2d`, `-065957-mri_3`, `-070923-mri_5`, `-072037-naive_2d`, `-072746-naive_5` under `E:/MedicalTamperData/experiments/` (config.json, metrics.jsonl, val_predictions.parquet, summary.json; 580 KB total); checkpoints `E:/MedicalTamperData/checkpoints/<run_id>/last.pt` (202 MB total). The earlier `20261123-062610-ct_5` directory is the 50-iteration smoke run. Cache manifest SHA-256 `2e6cbdfe…f20a` in every run; it still verifies after the cache-builder change.
- Code identity caveat: the summaries record `git_commit 0a61bb01`, but the Phase 3a code was uncommitted (partly untracked) at run time, so the commit does not fully identify the code. Summaries now also record `git_dirty`. A rerun from a commit is needed before any of these numbers are cited.
- Status: done (bring-up)
- Interpretation:
  - **The pipeline works and the budget is not a constraint:** all 8 configurations train and validate on real data at about 1 GiB peak, a tenth of the 10 GB limit.
  - **Slab context is what the inter-slice families need:** 2D models localize none of duplicate/reorder/substitute (a single slice cannot show order), and ct_3/ct_5/mri_3 localize them at Dice 0.81–0.95. This direction is expected by construction and agrees with H2, but it is one seed on 5 val subjects, not evidence.
  - **Pixel-content families are essentially unlearned at 1,000 iterations.**
  - **mri_5 underperforms mri_3 and ended at a higher loss (1.65 vs 0.98):** read as under-training or seed noise, not as a k=5 effect.
  - **Volume scoring via max-over-slices is weak:** clean volumes get median max scores of 0.56–0.88. In ct_2d, all 9 copies of a subject share the same untouched maximum slice, so there are 5 unique volume scores and AUROC is exactly 0.5. Volume aggregation and calibration belong to Phase 3b.
  - **Not supported:** no claim about H2/H3 and no model comparison.
- Reproduction command: `cd python; uv run python scripts/build_cache.py --workers 1; uv run python scripts/train_localizer.py --run <name> --device cuda`

## EXP-20261123-02: Phase 3a iteration-budget probe (5× training)
- Question (exploratory, no hypothesis): do the pixel-content families (noise, intensity, lesion insertion, copy-move), which were essentially unlearned at 1,000 iterations in EXP-20261123-01, start to be localized with 5,000 iterations? This informs the Phase 4 training budget. It is not evidence for any hypothesis.
- Dataset / split version: as EXP-20261123-01 (cache `derived/cache/v2`, manifest SHA-256 `2e6cbdfe…f20a`), val split only.
- Model / config: `configs/train.toml` runs `ct_3` and `mri_3`, unchanged except `--iterations 5000` (the cosine schedule spans the full 5,000).
- Seed(s): 2026112301 (config), the same as EXP-20261123-01, so only the budget differs.
- Hardware: RTX 4080 Laptop 12 GB; shares the CPU with concurrent development work, so wall times are not comparable to EXP-20261123-01.
- Code identity: uncommitted tree on HEAD `0a61bb0`. The exact code is snapshotted at `E:/MedicalTamperData/experiments/code_snapshots/exp_20261123_02.tar.gz`, SHA-256 `81d41fbc5b6da7d23cf456223eb5a450eb8fadfcdc9d1d419622c66c8096e66c` (`python/src/medtamper`, the train script, `pyproject.toml`, `uv.lock`, `configs/`).
- Metrics: as EXP-20261123-01, compared per family against the matching 1,000-iteration run.
- Runtime / peak VRAM: ct_3 22.4 min, mri_3 26.6 min, both exit 0; peak reserved 1.00 / 1.04 GiB (`vram_ok` true). Final training loss 0.80 → 0.40 (ct_3) and 0.98 → 0.42 (mri_3) against the 1,000-iteration runs.
- Results (val, 1,000 → 5,000 iterations, same seed; single seed, 5 val subjects per modality):

  | Family | ct_3 slice AUROC | ct_3 pixel Dice | mri_3 slice AUROC | mri_3 pixel Dice | mri_3 volume AUROC |
  |---|---|---|---|---|---|
  | overall | 0.654 → 0.633 | 0.159 → 0.183 | 0.781 → 0.855 | 0.141 → 0.331 | 0.650 → 0.775 |
  | copy_move | 0.724 → 0.720 | 0.002 → 0.244 | 0.691 → 0.685 | 0.127 → 0.060 | 0.60 → 0.64 |
  | intensity | 0.595 → 0.479 | 0.000 → 0.000 | 0.635 → 0.686 | 0.003 → 0.000 | 0.52 → 0.56 |
  | lesion_insertion | 0.422 → 0.389 | 0.000 → 0.000 | 0.821 → 0.903 | 0.078 → 0.417 | 0.64 → 1.00 |
  | noise | 0.614 → 0.624 | 0.000 → 0.000 | 0.762 → 0.880 | 0.074 → 0.146 | 0.40 → 0.60 |
  | slice_delete | 0.887 → 0.962 | n/a | 0.846 → 0.877 | n/a | 0.52 → 0.72 |
  | slice_duplicate | 1.000 → 0.997 | 0.881 → 0.948 | 0.670 → 0.982 | 0.046 → 0.311 | 0.52 → 0.68 |
  | slice_reorder | 0.999 → 0.999 | 0.948 → 0.950 | 0.952 → 0.993 | 0.813 → 0.976 | 1.00 → 1.00 |
  | slice_substitute | 0.999 → 0.997 | 0.917 → 0.862 | 0.999 → 0.999 | 0.860 → 0.983 | 1.00 → 1.00 |

  ct_3 volume AUROC is 0.688 → 0.725 overall (copy_move 0.50 → 0.80, slice_delete 0.50 → 0.68, slice_duplicate 1.00 → 0.82; intensity, lesion insertion and noise stay at 0.50).
- Artifacts: runs `20261123-133044-ct_3` and `20261123-135244-mri_3` under `E:/MedicalTamperData/experiments/` (checkpoints under `E:/MedicalTamperData/checkpoints/`); log `E:/MedicalTamperData/logs/exp_20261123_02.log`. The summaries record `git_dirty` true; the code is identified by the snapshot above.
- Status: done (exploratory)
- Interpretation:
  - **MRI benefits broadly from 5× training:** lesion insertion Dice reaches 0.42 (volume AUROC 1.0 on 5 subjects), noise Dice 0.15, slice duplication Dice 0.31, and overall volume AUROC 0.78. The 1,000-iteration budget was too short for MRI.
  - **CT pixel-content families are still not learned at all:** intensity, lesion insertion and noise stay at Dice 0, and the CT intensity and lesion-insertion slice AUROCs are below 0.5. Only copy-move improved (Dice 0.24). So the CT bottleneck is not the iteration count alone.
  - **Candidate causes, not tested:** the HU/1000 input scaling compresses small HU offsets; changed pixels are a tiny fraction of a 256² body crop; or the BCE + Dice balance. These are Phase 4 design questions to test explicitly, not conclusions.
  - **Caveats:** single seed; last-iteration weights; val used for reporting only.
- Reproduction command: `cd python; uv run python scripts/train_localizer.py --run ct_3 --iterations 5000 --device cuda` (then `mri_3`)

## EXP-20261123-03: Phase 3b/3c pilot calibration, ONNX export and cross-language parity
- Question (pipeline bring-up, no hypothesis): do calibration, abstention-band selection, ONNX export and the Rust inference/calibration path work end to end on the 8 EXP-20261123-01 models, and do Python and Rust agree?
- Inputs: the 8 EXP-20261123-01 runs (val predictions and `last.pt`); validation split only (5 subjects per modality); `configs/calibration.toml` v2 (primary Platt, top-3 mean, fpr_max = fnr_max = 0.05); `configs/export.toml` v1 (opset 18, parity_atol 1e-4).
- Code identity: uncommitted tree on HEAD `0a61bb0` (Phase 3b/3c code under review in the working tree).
- Calibration (v2; v1 kept as the record of the failed temperature primary, D-022), leave-one-subject-out within validation:

  | Model | Platt a / b | Slice NLL: constant prior / none / temperature / Platt / isotonic | Slice ECE: Platt / isotonic | Volume AUROC (top-3, Platt) | Band coverage / FPR / FNR |
  |---|---|---|---|---|---|
  | ct_2d | 1.29 / −3.91 | 0.085 / 0.622 / 0.562 / 0.085 / 0.093 | 0.009 / 0.010 | 0.50 | 0.20 / 0.20 / 0.00 |
  | ct_3 | 1.02 / −4.14 | 0.085 / 0.642 / 0.693 / 0.077 / 0.091 | 0.006 / 0.011 | 0.71 | 0.47 / 0.20 / 0.00 |
  | ct_5 | 1.33 / −4.40 | 0.085 / 0.758 / 0.696 / 0.078 / 0.081 | 0.005 / 0.009 | 0.71 | 0.53 / 0.20 / 0.00 |
  | mri_2d | 0.71 / −3.71 | 0.115 / 0.643 / 0.631 / 0.109 / 0.181 | 0.012 / 0.019 | 0.51 | 0.42 / 0.20 / 0.20 |
  | mri_3 | 0.77 / −3.40 | 0.115 / 0.449 / 0.451 / 0.100 / 0.107 | 0.008 / 0.008 | 0.67 | 0.53 / 0.20 / 0.15 |
  | mri_5 | 0.69 / −3.70 | 0.115 / 0.657 / 0.619 / 0.108 / 0.115 | 0.009 / 0.013 | 0.50 | 0.40 / 0.20 / 0.20 |
  | naive_2d | 0.96 / −4.11 | 0.100 / 0.746 / 0.701 / 0.095 / 0.096 | 0.009 / 0.008 | 0.50 | 0.00 / 0.00 / 0.00 |
  | naive_5 | 1.22 / −4.37 | 0.100 / 0.783 / 0.696 / 0.091 / 0.095 | 0.004 / 0.007 | 0.57 | 0.28 / 0.10 / 0.075 |

  - Platt a/b are the fits on all validation subjects (the shipped `calibration.json`); all other columns are LOSO.
  - Each FPR rests on 5 clean volumes per modality (10 for naive), so 0.20 means one volume. Every report carries a warning that `fpr_max` = 0.05 cannot be resolved at that count.
- ONNX export: 8/8 models exported and pass `check_model`. PyTorch↔onnxruntime max |Δ| is ≤ 2.9e-5 over shapes (1, C, 256, 256), (2, C, 512, 512) and (1, C, 240, 240); the worst case is naive_2d. The largest branch-model difference is 5.2e-6.
- Rust ONNX Runtime backend (`ort` 2.0.0-rc.15, load-dynamic, onnxruntime 1.32.0 DLL from the pinned wheel): 8/8 fixtures reproduced with max |Δ| = 0 (same runtime and kernels). Negative control: the naive_2d model against the ct_2d fixture fails (max |Δ| 7.68).
- Rust calibration vs Python: 450/450 validation volumes give identical forensic states; volume scores agree to ≤ 2.9e-8. This is after the mid-gap threshold amendment (D-022); before it, 4/8 runs had state differences at thresholds.
- Artifacts: `E:/MedicalTamperData/experiments/calibration/v2/<run_id>/` (calibration.json, report.json, oof_predictions.parquet, oof_volumes.parquet, crosscheck.json); `E:/MedicalTamperData/checkpoints/<run_id>/onnx/` (model.onnx, export.json, fixture/).
- Status: done (bring-up)
- Interpretation:
  - **The path works end to end:** checkpoint → ONNX → Rust inference → calibrated volume score → `ForensicState`, with verified parity at each step.
  - **Calibration:** balanced training makes a prior correction mandatory, so temperature-only scaling is unsuitable here.
  - **Not evidence:** volume discrimination stays weak (AUROC 0.50–0.71). This is a model limitation that calibration cannot fix. With 5 clean validation volumes per modality the band rates are illustrative only.
- Reproduction command: `cd python; uv run python scripts/calibrate.py --run-id <id> [--overwrite]; uv run python scripts/export_onnx.py --run-id <id>; uv run python scripts/calibration_crosscheck.py --run-id <id>`; then in `rust/` with `MEDTAMPER_ORT_DYLIB`, `MEDTAMPER_ONNX_FIXTURE` and `MEDTAMPER_CALIBRATION_DIR` set: `cargo test -p inference -- --ignored`

## EXP-20261123-04: CT input-representation and pixel-weighting ablation (Phase 3e)
- Question (exploratory, no hypothesis): EXP-20261123-02 left CT intensity, lesion insertion and noise at pixel Dice 0 after 5,000 iterations. Do clinical-window channels, a high-pass residual channel or positive-pixel weighting change that? This informs the Phase 4 CT design, not H2/H3.
- Pre-registered expectations, from within-mask edit statistics on the 20 LIDC train subjects (median |ΔHU|):
  - noise is 6.5 HU against 69 HU local texture, and intensity 15.5 against 140, so the residual channel is the most plausible help;
  - lesion insertion is 617 HU but covers 0.24% of a 256² crop and resembles real nodules, so weighting may help only partly.
- Dataset / split version: as EXP-20261123-01 (cache `derived/cache/v2`, manifest `2e6cbdfe…f20a`), val only.
- Model / config: `configs/train.toml` runs `ct_3_windows`, `ct_3_residual`, `ct_3_posw` (`pos_weight` 10) and `ct_3_residual_posw`, each at `--iterations 5000`. The comparator is EXP-20261123-02 `ct_3` at 5,000 iterations with the same seed.
- Seed(s): 2026112301 (config). Single seed.
- Hardware: RTX 4080 Laptop 12 GB. The CPU is shared with concurrent development work, so wall times are indicative only.
- Code identity: uncommitted tree on HEAD `0a61bb0`; snapshot `E:/MedicalTamperData/experiments/code_snapshots/exp_20261123_04.tar.gz`, SHA-256 `e4765283a1ae92e7cfc133fb9a2d4e2662c55ddaff747085b4aeeaff51b2e7cf`.
- Metrics: as EXP-20261123-01, per family, against the EXP-20261123-02 `ct_3` run.
- Attempt 1 failed (2026-11-23 19:04–19:19): with `num_workers` = 2, data-loader workers hit `MemoryError` / OpenBLAS allocation failures while concurrent test and build jobs shared the machine's ~11 GB of free commit memory.
  - Partial runs without summaries, kept and not to be used: `20261123-190539-ct_3_residual` (to iteration ~1,130), `20261123-190907-ct_3_windows` and `20261123-191830-ct_3_posw`; `ct_3_residual_posw` was stopped at start.
  - Snapshot `exp_20261123_04.tar.gz` describes attempt 1.
- Attempt 2 (from 2026-11-23 19:2x) runs with `num_workers` = 0, the setting proven in EXP-20261123-01/-02, and the same sample stream. Snapshot `E:/MedicalTamperData/experiments/code_snapshots/exp_20261123_04_r2.tar.gz`, SHA-256 `7b76fdccdb3bb89c59d3363706f0da92dbfee675f7c26fcca6f3d6839cda393e`.
- Attempt 2 results: `ct_3_residual`, `ct_3_windows` and `ct_3_posw` completed (exit 0). `ct_3_residual_posw` crashed at iteration ~1,770 with an access violation in torch's `c10.dll` (0xC0000005). Free commit memory was ~6.9 GB at the time, with three concurrent implementer jobs and an unrelated background service. The partial run `20261123-210032-ct_3_residual_posw` is kept and unused.
- Attempt 3 (2026-11-23 21:15) reruns `ct_3_residual_posw` alone, on the same code.
- Attempt 3: `ct_3_residual_posw` completed (exit 0, 37 min).
- Runs used: `20261123-192005-ct_3_residual`, `20261123-200045-ct_3_windows`, `20261123-203738-ct_3_posw`, `20261123-211601-ct_3_residual_posw`; comparator `20261123-133044-ct_3` (EXP-20261123-02). Peak reserved VRAM 1.00–1.04 GiB.
- Results (val, 5,000 iterations, single seed; columns ct_3 / residual / windows / posw / residual+posw):

  | Family | Pixel Dice | Slice AUROC |
  |---|---|---|
  | copy_move | 0.244 / 0.110 / 0.244 / 0.076 / 0.029 | 0.720 / 0.814 / 0.820 / 0.805 / 0.474 |
  | intensity | 0 / 0 / 0 / 0 / 0 | 0.479 / 0.530 / 0.518 / 0.525 / 0.556 |
  | lesion_insertion | 0 / 0.038 / 0 / 0 / 0.004 | 0.389 / 0.591 / 0.566 / 0.434 / 0.444 |
  | noise | 0 / 0 / 0 / 0 / 0 | 0.624 / 0.582 / 0.652 / 0.667 / 0.630 |
  | slice_delete | n/a | 0.962 / 0.859 / 0.908 / 0.903 / 0.780 |
  | slice_duplicate | 0.948 / 0.859 / 0.846 / 1.000 / 0.988 | ≥ 0.994 for all |
  | slice_reorder | 0.950 / 0.933 / 0.930 / 0.942 / 0.948 | 0.998–0.999 |
  | slice_substitute | 0.862 / 0.770 / 0.801 / 0.942 / 0.907 | 0.996–0.999 |

  Overall volume AUROC: 0.725 / 0.713 / 0.725 / 0.688 / 0.688.
- Status: done
- Interpretation:
  - **The pre-registered expectation is not supported.** The residual channel did not make noise or intensity edits localizable (Dice 0), and positive weighting did not help lesion insertion.
  - **Weak gains are slice-level only:** copy-move slice AUROC 0.72 → 0.81–0.82 and lesion insertion 0.39 → 0.59 (residual). Neither translates into localization.
  - **Pixel weighting trades one family for another:** it improves slice-duplicate/substitute Dice but sharply reduces copy-move Dice.
  - **Gate outcome:** keep `hu1000` (D-025). Single seed and pilot scale; not evidence about the hypotheses.
- Interpretation: (pending)
- Reproduction command: `cd python; uv run python scripts/train_localizer.py --run <ct_3_windows|ct_3_residual|ct_3_posw|ct_3_residual_posw> --iterations 5000 --device cuda`

## EXP-20261123-05: Phase 3 end-to-end smoke test (DICOM → verify → infer → decide)
- Question (functional, no hypothesis): does one Rust path take a CT DICOM series to a trust decision, with verification and forensic analysis on the same single canonical read, and do its decisions obey the decision table and its invariants? Does the Rust analysis numerically equal the Python pipeline?
- Inputs:
  - the 60 written LIDC **test**-split pilot series (5 subjects × 12 families, including held-out `inpaint`/`lesion_removal` and pixel-identical `metadata`);
  - trust scenarios `source_signed`, `stripped` and `signed_after_tamper`, using the trust-simulation v1 keys, stores and manifests;
  - model `20261123-063825-ct_3` (EXP-20261123-01; re-exported with `run_id`) with calibration v2;
  - `configs/e2e.toml` v1 (4 inference threads, batch 8, pixel threshold 0.5).
- **Test-split exposure:** the model, calibration and band were fixed beforehand. No accuracy metric was computed, and nothing was tuned from this run. The per-sample forensic states exist only in the per-sample artifacts. These 5 subjects have nonetheless now been seen by a pilot model.
- Code identity: uncommitted tree on HEAD `0a61bb0` (`summary.json` records `dirty: true`).
- Results (34.7 min, exit 0; all 14 check types passed, 0 failures):
  - analysis bound to the verified series digest: 60/60;
  - provenance equals the trust-simulation expectation: 180/180;
  - `Missing` never Accept/Reject, `ContentMismatch` → Reject (Cryptographic), Valid + Compliant + Suspicious → AcceptWithAdvisory: 180/180 each;
  - action, label, basis and exit code equal the Python mirror of the decision table: 180/180;
  - inline `verify --model` equals the `--analysis` decision: 2/2;
  - a tampered analysis file is refused with no decision printed: 1/1.
  - **Rust vs Python on 12 series (1 subject):** identical SOP order, slice logits max |Δ| = 0, calibrated volume score |Δ| ≤ 1.9e-9, identical states.
- Systems (CPU, 4 threads, shared with a concurrent GPU training job, so indicative):
  - `analyze`: median 18.9 s per series (p95 33.9 s), 0.113 s per slice; median 167 slices (134–302); peak RSS median 2.48 GB, max 2.62 GB, dominated by batch-8 activations at 512²;
  - `verify` with a precomputed analysis: median 0.56 s per series (p95 0.99 s), peak RSS ≤ 8.4 MB.
- Artifacts: `E:/MedicalTamperData/experiments/e2e/v1/` (analyses/, results.parquet, summary.json); log `E:/MedicalTamperData/logs/e2e_smoke_v1.log`.
- Status: done
- Interpretation:
  - **Phase 3 item 8 is satisfied for CT:** the end-to-end path works on held-out pilot patients, its decisions obey every invariant, and Rust reproduces the Python pipeline exactly.
  - **Not covered:** MRI/NIfTI end to end (MRI preprocessing needs the brain mask in Rust). Forensic quality is not assessed here.
  - **Limitation:** an unsigned precomputed analysis can at most remove an advisory (R-019).
- Reproduction command: `cd rust; cargo build --release -p verifier; cd ..\python; uv run python scripts/e2e_smoke.py [--overwrite]`

## EXP-20261125-01: E1 full-cohort trust-state simulation (test split)
- Question (H5): on every test-split sample of the full cohort, does each trust scenario produce exactly the pre-registered provenance state, policy rule, label and action, and is cryptographic localization exact?
- Inputs: delta cache v2 test split (2,533 samples, 217 subjects), regenerated per subject and checked against the manifest; `configs/trust_sim_full.toml` v2 (same scenarios, keys policy and verifier settings as v1); release `medtamper-verify` built 2026-11-23.
- Test-split exposure: model-independent. No trained model, threshold or calibration is involved.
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
- Artifacts: `E:/MedicalTamperData/derived/trust_sim/v2/` (observations.parquet, summary.json with the confusion matrix and per-state precision/recall, audit.jsonl, parts/, progress.json).
- Status: done (to be rerun from a commit before any number is cited)
- Reproduction command: `cd python; uv run python scripts/simulate_trust_full.py [--overwrite]`

## EXP-20261126-01: per-modality iteration budgets (D-026)
- Question: the smallest training budget B ∈ {2.5k, 5k, 10k, 20k, 40k} whose final full-validation slice AUROC is within 1% of the best, separately for CT (`ct_3`) and MRI (`mri_3`), each budget a complete cosine schedule.
- Test-split exposure: none (validation only).
- Code identity: uncommitted tree on HEAD `0a61bb0` (`git_dirty: true`).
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
- Artifacts: `E:/MedicalTamperData/experiments/<run_id>/` (summary.json, val_predictions.parquet, metrics.jsonl); log `E:/MedicalTamperData/logs/budget_runs.log`.
- **80,000 extension (2026-11-26/27, D-026 amendment):** CT `20261126-195313-ct_3` (3.5 h), MRI `20261126-232119-mri_3` (6.2 h); both exit 0, same VRAM peaks.
  - CT 40k → 80k per-family slice AUROC: copy-move 0.849 → 0.882, slice delete 0.948 → 0.982, lesion insertion 0.952 → 0.961; noise 0.599 → 0.609 and intensity 0.660 → 0.669 stay near chance.
  - MRI 40k → 80k: slice AUROC 0.9414 → 0.9409 (flat); volume AUROC 0.879 → 0.896 and pixel Dice 0.600 → 0.658 rose, but D-026 lets only slice AUROC decide.
- **Criterion over six budgets:** CT best 0.855 (80k), threshold 0.847, 40k (0.843) misses → **CT 80,000**. MRI best 0.9414 (40k), threshold 0.932, 20k (0.926) misses → **MRI 40,000**. Naive (`both`) = the larger per-modality budget → **80,000**.
- **CT is again at the top of the grid** (+0.012 from 40k to 80k, against +0.026 from 20k to 40k). Further CT gains from training length alone are possible but shrinking; this is reported as a limitation, and the grid is not extended again.
- Status: done; budgets frozen in D-026 (CT 80,000, MRI 40,000, naive 80,000).
- Reproduction command: `cd python; uv run python scripts/train_localizer.py --run <ct_3|mri_3> --iterations <B>`


## EXP-20261127-01: training matrix (D-026)
- Question: per-configuration detection and localization of the 8 matrix configurations (CT/MRI 2D, 3- and 5-slice branch models; naive 2D and 5-slice), three training seeds each.
- Test-split exposure: none yet (validation only).
- Code identity: commit `95a3de9`, `git_dirty: false` on all 24 runs.
- Budgets: CT 80,000, MRI 40,000, naive 80,000 iterations (D-026); seeds 2026112701/02/03; delta backend; last-iteration weights.
- Runs:
- ct_2d: 20261127-091333-ct_2d-seed2026112701, 20261127-114534-ct_2d-seed2026112702, 20261127-142105-ct_2d-seed2026112703; wall 2.53–2.80 h; peak reserved 0.98 GiB
- ct_3: 20261127-170911-ct_3-seed2026112701, 20261127-204959-ct_3-seed2026112702, 20261128-002549-ct_3-seed2026112703; wall 3.54–3.68 h; peak reserved 0.98 GiB
- ct_5: 20261128-035817-ct_5-seed2026112701, 20261128-085151-ct_5-seed2026112702, 20261128-134219-ct_5-seed2026112703; wall 4.85–5.23 h; peak reserved 0.98 GiB
- mri_2d: 20261128-185625-mri_2d-seed2026112701, 20261128-204418-mri_2d-seed2026112702, 20261128-222934-mri_2d-seed2026112703; wall 1.75–1.80 h; peak reserved 0.98 GiB
- mri_3: 20261129-001440-mri_3-seed2026112701, 20261129-034540-mri_3-seed2026112702, 20261129-071755-mri_3-seed2026112703; wall 3.47–3.54 h; peak reserved 0.98 GiB
- mri_5: 20261129-104714-mri_5-seed2026112701, 20261129-152249-mri_5-seed2026112702, 20261129-200508-mri_5-seed2026112703; wall 4.60–4.76 h; peak reserved 1.14 GiB
- naive_2d: 20261130-005105-naive_2d-seed2026112701, 20261130-050439-naive_2d-seed2026112702, 20261130-090623-naive_2d-seed2026112703; wall 3.99–4.22 h; peak reserved 1.14 GiB
- naive_5: 20261130-130539-naive_5-seed2026112701, 20261130-203803-naive_5-seed2026112702, 20261201-040423-naive_5-seed2026112703; wall 7.31–7.54 h; peak reserved 1.14 GiB
- Validation (training-time `summary.json`; mean ± sd over seeds): see RESEARCH_LOG 2026-11-27 – 2026-12-01. Overall volume AUROC ct_2d 0.662, ct_3 0.780, ct_5 0.814, mri_2d 0.666, mri_3 0.886, mri_5 0.904, naive_2d 0.642, naive_5 0.778.
- Status: training done 2026-12-01 11:17 IST. Calibrated (v2, all 24) 2026-12-01 from commit `373810c`. Fusion rules frozen on validation: ct_fused mean (0.855 seed-mean volume AUROC vs ct_5 0.811), mri_fused mean (0.893 vs mri_5 0.906). Seed-ensemble validation dry run done 2026-12-02 (`results/phase4/v1/val-ensemble/`): ensemble beats the seed mean on overall volume AUROC for every configuration (+0.008 to +0.041). Details in RESEARCH_LOG 2026-12-01 – 2026-12-02. Pending (deferred together, project lead): validation threshold pass (D-028), test prediction and evaluation, CT slab noise/intensity study, longer CT training.
- Reproduction command: `cd python; uv run python scripts/run_matrix.py --next 24`


## EXP-20261201-02: E9 systems benchmark (preliminary)
- Question: hashing throughput, sign/verify wall time per series, and ONNX inference latency on CPU (E9).
- Test-split exposure: none (LIDC-IDRI-0001 and BRATS_001 originals; synthetic hash buffers; random inference inputs).
- Code identity: commit `373810c`, release build; `configs/bench.toml` (hash 30, series 10, inference 100 repeats; one thread).
- Models: ONNX exports of the seven seed-1 matrix models plus `naive_5` seed 2 (`20261130-203803-naive_5-seed2026112702`); `naive_5` seed 1 failed export parity (1.07e-4 > atol 1e-4) and was not used.
- Results: SHA-256 2,777 MB/s, BLAKE3 6,421 MB/s (median, single thread). LIDC-IDRI-0001 (133 objects, 70.0 MB): hash 0.334 s, sign 2.149 s, verify 2.235 s. BRATS_001 (10.6 MB): hash 0.138 s, sign 2.007 s, verify 1.800 s. Inference median per forward pass: CT 180–184 ms, MRI 39–43 ms.
- Status: **superseded by v2.** v1 sign/verify carried ~1.7–1.9 s of OS file-access latency triggered by forward-slash paths from a Git Bash launch (RESEARCH_LOG 2026-12-02). v2 (`experiments/e9/v2/`, PowerShell launch, bench passes native absolute paths): CT series sign 0.345 s / verify 0.340 s, MRI 0.139 s / 0.140 s, hashing SHA-256 2,724 MB/s, inference unchanged (CT 181–186 ms, MRI 39–44 ms). v2 figures are the citable ones; the code change was uncommitted at run time.
- Artifacts: `E:/MedicalTamperData/experiments/e9/v1/`; log `logs/e9_bench.log`.
- Reproduction command: `cd rust; cargo build --release -p verifier -p bench; target/release/medtamper-bench --config ../configs/bench.toml --out <file> hash|series|inference ...`

## EXP-20261202-01: end-to-end smoke test v2 (analysis/2 with frozen consistency checks)
- Question (functional, no hypothesis): does EXP-20261123-05 still pass with the current verifier, `analysis/2` and the frozen `configs/consistency.toml` (D-023 amendment), with `verify` recomputing the consistency report from its own read?
- Inputs: identical to EXP-20261123-05 (the same 60 LIDC test-split pilot series, 3 trust scenarios, model `20261123-063825-ct_3`, calibration v2); `configs/e2e.toml` v2 adds `consistency_config`.
- **Test-split exposure:** none new. Same 5 subjects as v1, same frozen pilot model; no accuracy metric computed, nothing tuned.
- Code identity: HEAD `2e88b74` with uncommitted changes (bench path normalization, results commit requirement), `summary.json` records `dirty: true`; release verifier rebuilt 2026-12-02.
- Results (exit 0; 15 check types, 0 failures): digest binding 60/60; provenance, missing, mismatch, advisory, mirror, exit code, consistency recomputed, forensic state preserved: 180/180 each; Rust/Python parity on 12 series (logits max abs diff 0.0, volume score 1.9e-9, state and order equal); inline decision 2/2; mismatched analysis refused 1/1.
- Latency (shared machine, 4 inference threads): `analyze` median 14.9 s per series (p95 24.1 s; 0.080 s per slice), peak RSS median 2.43 GB; `verify` with consistency recomputation median 0.45 s (p95 0.76 s).
- Artifacts: `E:/MedicalTamperData/experiments/e2e/v2/` (`summary.json`, `results.parquet`, `analyses/`); log `logs/e2e_smoke_v2.log`.
- Reproduction command: `cd rust; cargo build --release -p verifier; cd ..\python; uv run python scripts/e2e_smoke.py`
