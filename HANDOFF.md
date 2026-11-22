# Handoff

_Session end: 2026-11-22 · branch `main`_

## Objective
Build and evaluate a provenance-aware trust architecture for CT/MRI tamper localization. Phases 0 and 1 (DICOM) are done. Next: Phase 1b (NIfTI hashing) and Phase 2 (metadata tables, patient-level splits, controlled tampering).

## Read first
`PROJECT_STATE.md` → `MASTER_PLAN.md` → `docs/architecture.md` → `DECISIONS.md` → `RISKS.md` → `DATASET_REGISTRY.md`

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
# Python (basetemp avoids the locked %TEMP%\pytest-of-adity, R-016)
cd python; uv sync; uv run ruff check .; uv run pytest -q --basetemp "$env:LOCALAPPDATA\Temp\medtamper-pytest" -p no:cacheprovider
```
```powershell
# Resume or verify the LIDC download (idempotent)
python python/scripts/acquire/download_lidc_idri.py --all --workers 4
```

## Background jobs at session end
- LIDC full download: `E:\MedicalTamperData\logs\lidc_full_download.log` (last line shows progress; `exit=` is appended at the end)
- MedForge brain subset: complete and verified (logs `medforge_brain_download*.log`, `medforge_gt_download3.log`). `E:\mf` is a leftover temporary download folder holding only duplicates and an HF cache; it can be deleted by hand

## Exact next steps
1. Confirm the LIDC download finished: `exit=0` in the log, and 1,018 `.complete` markers. Re-run the script if anything failed.
2. Run the full LIDC transfer-syntax/geometry inventory. Record it in RESEARCH_LOG and DATASET_REGISTRY.
3. Phase 1b: NIfTI canonicalization in `dicom-integrity` (or a sibling crate) feeding the same manifest/trust path. Then Phase 2. To demo the CLI: `medtamper-verify keygen|trust-store init|trust-store add-key|sign|verify` (see `cargo run -p verifier -- --help`).
4. When CT-GAN arrives: verify, extract safely, map scans to LIDC patients (R-003).

## Cleanup needing an elevated (admin) PowerShell (R-016)
```powershell
takeown /f "$env:LOCALAPPDATA\Temp\pytest-of-adity" /r /d y; Remove-Item -Recurse -Force "$env:LOCALAPPDATA\Temp\pytest-of-adity"
```
```powershell
cd "D:\Papers\Integrity Verification in Medical Imaging"; takeown /f python\.pytest-tmp /r /d y; takeown /f .sandbox-leftover-venv /r /d y; Remove-Item -Recurse -Force python\.pytest-tmp, .sandbox-leftover-venv
```

## Current experiment / dataset / paper
No experiments run. Datasets: see PROJECT_STATE. Paper: on hold.
