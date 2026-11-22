# Provenance-Aware Trust Architecture for Medical Imaging Integrity

Research prototype for **integrity verification and tamper localization in CT and MRI**. It keeps four questions apart that are usually collapsed into one "tampered / authentic" bit:

1. **Cryptographic integrity.** Does a signed manifest exist, and does it verify and bind to this exact content?
2. **Signer trust and policy.** Is the signer trusted and authorised? Is any derivation permitted?
3. **Forensic suspicion.** Where does the pixel content look manipulated? This is probabilistic and never proof.
4. **Model uncertainty.** Is the forensic evidence confident enough to act on, or should the system abstain?

A missing manifest is its own state, never treated as either tampered or authentic. The system never modifies or "repairs" image content.

> **Not for clinical use.** This is research software without clinical validation or regulatory clearance.

## Layout
| Path | Contents |
|---|---|
| `rust/` | Integrity layer: manifest schema, DICOM/NIfTI canonical hashing, Ed25519 signing, trust-state engine, ONNX inference, `medtamper-verify` CLI |
| `python/` | Research layer: data pipeline, patient-level splits, controlled tampering, 2D/2.5D localizers, calibration, evaluation, ONNX export |
| `configs/` | Storage and experiment configuration (TOML) |
| `docs/` | Architecture, threat model, dataset, evaluation, reproducibility, deployment, data acquisition |
| `results/` | Generated tables, figures and reports (produced by scripts only) |
| Top-level `*.md` | Project state, plan, decisions, risks, dataset and experiment registries, research log, handoff |

Large data, checkpoints and derived arrays live outside the repository (see `configs/storage.toml`).

## Quick start
```powershell
cd rust; cargo test --workspace; cd ..
cd python; uv sync; uv run pytest -q
```
Data acquisition: [`docs/data_acquisition.md`](docs/data_acquisition.md).

## Data sources
LIDC-IDRI (TCIA, CC BY 3.0), Medical Segmentation Decathlon Task01, MedForge-90K (C-UDA, evaluation only), CT-GAN (AGPL-3.0, evaluation only), and optionally BraTS 2021 (CC BY 4.0). Full citations and license details are in [`DATASET_REGISTRY.md`](DATASET_REGISTRY.md). No original scans are redistributed from this repository.

## License
Code: Apache-2.0 (license file to be added before any public release). Datasets keep their original licenses.
