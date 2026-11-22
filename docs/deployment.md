# Deployment (research prototype)

This system is **not** a clinical product. It has no regulatory clearance and no clinical validation, and it must not be used for patient care. "Deployment" here means running it locally for research.

## Planned form (Phase 1 and Phase 3)
- `medtamper-verify`: a single Rust binary.
  - `hash <series_dir>`: canonical hashes
  - `sign --key <path> <series_dir>`: produce a signed manifest
  - `verify --trust-store <path> <series_dir> [--manifest <path>]`: produce a `ProvenanceState`
  - `analyze --model <onnx> <series_dir>`: produce a forensic map and a `ForensicState`
  - `decide ...`: produce a `TrustDecision` (JSON), appended to the audit log
- Optional local HTTP API (axum), bound to 127.0.0.1 only, behind the same code paths.
- Keys: Ed25519 private keys live outside the repository and are never logged. The trust store is a versioned JSON file of public keys, roles, modalities and validity windows.

## Audit log
Append-only JSONL. Each record holds a timestamp, a verifier version, the input object reference, the provenance, policy and forensic states, the action, the evidence basis and a model hash (if forensics ran). It never contains pixel data or patient identifiers beyond the de-identified object reference.
