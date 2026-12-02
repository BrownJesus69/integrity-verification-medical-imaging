# Handoff

_Session end: 2026-12-02 · branch `main`_

## Objective
Build and evaluate a provenance-aware trust architecture for CT/MRI tamper localization. Done so far: Phases 0–3, the Phase 4 tooling and the 24-run training matrix (EXP-20261127-01, commit `95a3de9`). Post-matrix evaluation fixes (D-028) and seed ensembles / MRI fusion (D-029) are pre-registered. Done since: commit `373810c` (public repository), all 24 runs calibrated, fusion rules frozen (both `mean`), seed-ensemble validation dry run, E9 timings (v2, citable; v1 superseded). The validation threshold pass, test scoring, longer CT training and the CT slab noise/intensity study run together later, on the project lead's word. Run order: `plans/phase4m-post-matrix-fixes.md`.

## Read first
`PROJECT_STATE.md` → `MASTER_PLAN.md` → `docs/architecture.md` → `DECISIONS.md` (D-017 tampering, D-018 MSD patient grouping, D-019 trust simulation, D-020 ML environment, D-021 localizer design, D-022 calibration and Rust inference contract) → `EXPERIMENT_REGISTRY.md` (EXP-20261123-01…03) → `RISKS.md` → `DATASET_REGISTRY.md`

## Standing instructions from the project lead
- Do **not** upload any data or artifacts to the cloud until told.
- Do **not** write the paper until told.
- Download whatever is obtainable without an account. Gated sources are documented in `docs/data_acquisition.md` for manual download.

## Commands
```powershell
# Rust (native; run from PowerShell, not Git Bash)
cd rust; cargo fmt --all --check; cargo clippy --workspace --all-targets -- -D warnings; cargo test --workspace
```
```powershell
# Python (a fresh basetemp avoids locked temp dirs, R-016)
cd python; uv sync; uv run ruff check .; uv run ruff format --check .; uv run pytest -q --basetemp "$env:LOCALAPPDATA\Temp\medtamper-pytest-$(Get-Random)" -p no:cacheprovider
```
```powershell
# Splits (configs/data.toml [splits] version), pilot cohort, tampered set and its replay check (configs/tamper.toml)
cd python; uv run python scripts/make_splits.py; uv run python scripts/make_pilot_cohort.py; uv run python scripts/make_tampered.py --workers 2; uv run python scripts/make_tampered.py --verify
```
Generation takes ~32 min and `--verify` ~63 min for the pilot. Logs go to `E:\MedicalTamperData\logs\tamper_pilot_v2_*.log`.
```powershell
# Trust-state simulation (configs/trust_sim.toml); needs the release verifier. ~27 min for the pilot; exits 1 on any unexpected decision
cd rust; cargo build --release -p verifier; cd ..\python; uv run python scripts/simulate_trust_states.py --overwrite
```

```powershell
# Localizer cache (configs/train.toml; ~21 min, 62 GB; use 1 worker on this machine) and one pilot training run (5-12 min on the GPU)
cd python; uv run python scripts/build_cache.py --workers 1; uv run python scripts/train_localizer.py --run ct_3 --device cuda
```
```powershell
# Calibration (configs/calibration.toml v2), ONNX export (configs/export.toml) and the Python reference for the Rust cross-check; seconds per run
cd python; uv run python scripts/calibrate.py --run-id <run_id>; uv run python scripts/export_onnx.py --run-id <run_id>; uv run python scripts/calibration_crosscheck.py --run-id <run_id>
```
```powershell
# Rust parity tests against real artifacts (ignored by default)
cd rust; $env:MEDTAMPER_ORT_DYLIB = (Resolve-Path ..\python\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll).Path; $env:MEDTAMPER_ONNX_FIXTURE = "E:\MedicalTamperData\checkpoints\<run_id>\onnx\fixture"; $env:MEDTAMPER_CALIBRATION_DIR = "E:\MedicalTamperData\experiments\calibration\v2\<run_id>"; cargo test -p inference -- --ignored
```
An interrupted cache build leaves `manifest.partial.json`. Training refuses the cache until a rerun of `build_cache.py` completes; the rerun re-hashes finished samples and reuses them.

## Background jobs at session end
- None.

## Exact next steps
1. **Project lead:** commit the `ensemble_seeds.py` memory fix and the 2026-12-02 record updates. Done 2026-12-02: E9 v2 (overhead was OS file-access latency from Git Bash paths), test-split results refuse to save without a commit, e2e smoke v2 passes, and `ensemble_seeds.py --workers 4` cuts the ~11 h bootstrap to ~3 h with identical values.
2. **Full-cohort delta build: done 2026-11-25.** 1,494 subjects, 15,301 samples, 230 GB; pilot cross-check and spot check passed. Counts are in DATASET_REGISTRY. Rebuild command, if ever needed: `cd python; uv run python scripts/build_delta_cache.py --dataset all --split all --workers 2`.
3. **After the build:**
   - run `scripts/bench_loader.py` on real data (legacy vs delta, crop-first);
   - run the per-modality learning-curve runs with `cache_backend = "delta"` and a `[learning_curve]` table (plans/phase4-plan.md §3 4c);
   - freeze the iteration budgets in DECISIONS.
4. **Then:**
   - **Training matrix (24 runs, 3 seeds).** Add `[matrix]` (runs, seeds, per-modality iterations) to `configs/train.toml` once the budgets are frozen; the naive (`both`) budget needs the project lead's choice. Then `cd python; uv run python scripts/run_matrix.py --status` and `--next N` (one GPU job at a time; `--retry-failed` reruns crashed attempts).
   - **Calibration (Platt)** on val for every run: `scripts/calibrate.py --run-id ...`.
   - **Test predictions**, once per frozen and calibrated run: `uv run python scripts/predict_split.py --run-id <id> --split test`. The largest CT series needs ~3 GB of RAM; each test access is appended to `experiments/predictions/v1/test_access.jsonl`.
   - **Test-set evaluation** E1–E9 with the P2 statistics.
   - **E8 externals:** CT-GAN; MedForge via naive 2D.
   - **E9 timings** on an idle machine: `cargo build --release -p verifier -p bench`, then `target/release/medtamper-bench --config ../configs/bench.toml --out <file> hash|series|inference ...`. Launch from PowerShell with native paths and rebuild the release verifier first: Git Bash path conversion added 0.3–2 s of OS file-access latency to sign/verify in E9 v1.
5. **Open engineering items:**
   - E2E smoke under `analysis/2` with the frozen consistency config: done 2026-12-02 (EXP-20261202-01, all checks pass);
   - optional builder speed-ups (anatomy caching, copy-free hashing) need a new acceptance run;
   - MRI end to end in Rust (lower priority).
6. **Memory rule on this machine:** at most one heavy job beside a long build. No DataLoader workers. Single-threaded BLAS for test runs.

## Data housekeeping
- 2026-11-23: `derived/tampered/v1` (superseded, 32 GB) was deleted on the project lead's instruction. The project lead deleted `E:\mf`. E: has 399 GB free.

## Cleanup needing an elevated (admin) PowerShell (R-016)
```powershell
takeown /f "$env:LOCALAPPDATA\Temp\pytest-of-adity" /r /d y; Remove-Item -Recurse -Force "$env:LOCALAPPDATA\Temp\pytest-of-adity"
```
```powershell
cd "D:\Papers\Integrity Verification in Medical Imaging"; takeown /f python\.pytest-tmp /r /d y; takeown /f .sandbox-leftover-venv /r /d y; Remove-Item -Recurse -Force python\.pytest-tmp, .sandbox-leftover-venv
```

## Current experiment / dataset / paper
EXP-20261123-01…03 done (Phase 3 bring-up, probe, calibration/parity; not hypothesis evidence). Datasets: see PROJECT_STATE. Paper: on hold.
