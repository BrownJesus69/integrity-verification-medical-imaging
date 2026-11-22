# Reproducibility

## Environment
| Component | Version (verified 2026-11-22) |
|---|---|
| OS | Windows 11 (WSL2 available) |
| GPU | NVIDIA GeForce RTX 4080 Laptop GPU, 12,282 MiB, driver 560.94 |
| Rust (Windows, MSVC target, primary) | rustc 1.98.0, cargo 1.98.0 |
| C++ toolchain | Visual Studio 2022 Build Tools 17.14 (Desktop C++ workload) |
| Rust (WSL Parrot, secondary Linux check) | rustup stable, cargo 1.100.0 |

Run `cargo` from PowerShell or cmd. In Git Bash, `/usr/bin/link` shadows the MSVC `link.exe`.
| Python | 3.12.10, uv 0.12.7 |
| Git | 2.55.0 |

The Python dependencies are locked in `python/uv.lock`, the Rust ones in `rust/Cargo.lock`. Both are committed.

## Rules
1. All paths, seeds and hyperparameters come from versioned TOML configs. No absolute paths in code.
2. Every run writes `run.json` with git commit, dirty flag, config hash, seed, split version, hardware, wall time, peak VRAM and disk use.
3. Raw data is immutable. Derived data is versioned by generator commit + config hash.
4. Tampered datasets regenerate bit-identically from (source data, recipe JSON, seed). A test enforces this.
5. Downloads are recorded in append-only ledgers (`E:/MedicalTamperData/logs/acquisition/*.jsonl`) with checksums.

## Reproducing from scratch
```powershell
# 1. data (see docs/data_acquisition.md for manual sources)
python python/scripts/acquire/download_lidc_idri.py --all --workers 4
# 2. build and test
cd rust; cargo test --workspace; cd ..
cd python; uv sync; uv run pytest -q
```
Later phases add their commands here as they land.

## Reproducibility checklist (filled in during Phase 4/5)
- [ ] Code, configs, lockfiles committed
- [ ] Split files committed (IDs only)
- [ ] Seeds documented per run
- [ ] All tables and figures regenerate from logged predictions
- [ ] Hardware and runtime reported
- [ ] Dataset licenses and citations listed
