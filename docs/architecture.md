# Architecture

Status: design baseline v0.1 (2026-11-22). The Rust and Python skeletons implement the type model and the decision table below. Hashing, signing and models come in Phases 1–3.

## 1. Design principle: four separate evidence channels

The system never reduces its output to a single "tampered / authentic" bit. Every decision is built from four separately computed and separately reported channels:

| Channel | Question it answers | Produced by | Evidence strength |
|---|---|---|---|
| **Provenance** | Is there a manifest? Does its signature verify? Does it bind to *this* object? Do the content hashes match? | Rust `manifest` + `dicom-integrity` | Cryptographic: exact and binary. It covers only changes made *after* signing. |
| **Signer trust** | Is the signing key in the local trust store and authorised? | Rust `trust-policy` (trust store) | Cryptographic plus administrative |
| **Policy** | Is this signer or derivation allowed for this modality and role? Are the required fields present? | Rust `trust-policy` | Rule-based |
| **Forensics** | Does the pixel content show statistical traces of local manipulation? Where are they? | Python-trained model, ONNX, Rust `inference` | Probabilistic suspicion. **Never proof.** |

Calibrated forensic confidence is a fifth, derived signal. It controls abstention ("inconclusive").

## 2. Trust-state model

### 2.1 Provenance states (`ProvenanceState`)

The checks run in this order. The first failure determines the state.

1. `Missing`: no manifest is attached to or registered for the object.
2. `Malformed`: a manifest exists but fails to parse, or its schema version is unsupported.
3. `SignatureInvalid`: the Ed25519 signature does not verify over the canonical manifest bytes.
4. `UntrustedSigner`: the signature verifies, but the key is not in the trust store, or the key is revoked or expired.
5. `Replayed`: the manifest is valid and trusted but binds to a different object (Study/Series UID or source reference mismatch), or it violates freshness rules.
6. `ContentMismatch`: the manifest is valid, trusted and bound, but one or more per-object hashes (pixel, metadata, series structure) differ. The list of mismatching objects and components is reported. This gives *exact* integrity localization at instance/slice granularity.
7. `ValidDerivation`: the object carries its own valid manifest, which references a valid parent manifest through an allow-listed transform (e.g. lossless transfer-syntax re-encoding).
8. `Valid`: all checks pass.

*Missing* and *failed* are different states by construction. A missing manifest is never treated as tampering or as authenticity.

### 2.2 Policy state (`PolicyState`)
`Compliant | Violation{rule}`. Examples of violations: a signer role not authorised for the modality, a derivation transform not on the allow-list, a required manifest field absent.

### 2.3 Forensic state (`ForensicState`)
`NotRun | NoSuspicion{score} | Suspicious{score, regions} | Inconclusive{score}`. The thresholds and the abstention band come from post-hoc calibration on the validation split (Phase 3). They are never set by hand on the test set.

### 2.4 Decision table (authoritative implementation: `rust/trust-policy`)

Rows are evaluated top to bottom; the first match wins.

| # | Condition | Action | Evidence basis | Label |
|---|---|---|---|---|
| 1 | Malformed / SignatureInvalid / Replayed | Quarantine | Cryptographic | `verification_failed` |
| 2 | ContentMismatch | Reject | Cryptographic | `integrity_violation` |
| 3 | UntrustedSigner | Quarantine | Cryptographic | `untrusted_signer` |
| 4 | Valid / ValidDerivation, policy Violation | Quarantine | Cryptographic | `policy_violation` |
| 5 | Valid / ValidDerivation, forensic Suspicious | AcceptWithAdvisory | Cryptographic | `verified_with_forensic_advisory` |
| 6 | Valid | Accept | Cryptographic | `verified` |
| 7 | ValidDerivation | Accept | Cryptographic | `verified_authorized_derivation` |
| 8 | Missing, policy Violation | Quarantine | None | `missing_provenance_policy_violation` |
| 9 | Missing, Suspicious | ReviewRequired | Forensic | `unverified_forensic_suspicion` |
| 10 | Missing, Inconclusive | ReviewRequired | Forensic | `unverified_inconclusive` |
| 11 | Missing, NoSuspicion | ReviewRequired | Forensic | `unverified_no_forensic_suspicion` |
| 12 | Missing, NotRun | ReviewRequired | None | `unverified_not_analyzed` |

Invariants, enforced by exhaustive tests in both Rust and Python:
- `Missing` never yields `Accept` or `Reject`. Forensics can raise priority for an unverified object but can never certify or condemn it.
- When a manifest is present, the evidence basis is always cryptographic. A forensic score can add an advisory (row 5) but cannot override a cryptographic verdict in either direction.
- Row 5 exists because a valid signature proves only that the content is *unchanged since signing*. A forensic anomaly on a verified object points to pre-signing manipulation or a false positive. It must be surfaced for audit, not hidden.
- No action ever modifies image content. The permitted actions are accept, advise, review, quarantine and reject. Retrieving an archived original is a separate operation against a protected store. It is never a synthesis.

## 3. Component layout

```
rust/
  manifest/          versioned manifest schema, canonical bytes, Ed25519 sign/verify (Phase 1)
  dicom-integrity/   dicom-rs parsing, canonicalization, pixel/metadata/series hashing; NIfTI voxel hashing
  trust-policy/      ProvenanceState, PolicyState, ForensicState, decision table, trust store
  inference/         LocalizationModel trait; ONNX Runtime backend (Phase 3)
  verifier/          `medtamper-verify` CLI (decide | hash | sign | verify | analyze), optional axum API
  tests/             cross-crate integration tests (assert_cmd)
python/src/medtamper/
  config.py          storage/config resolution (TOML)
  trust.py           Python mirror of the decision table for large-scale trust-state simulation
  data/              acquisition validation, metadata, patient-level splits, patch extraction
  tamper/            controlled manipulation families with exact masks + recipes
  models/            2D and 2.5D compact localizers, CT/MRI branches
  train/ evaluation/ export/   training, calibration, metrics/statistics, ONNX export
```

## 4. Integrity canonicalization (Phase 1 specification draft)

- **Pixel hash.** SHA-256 over the decoded stored pixel values in a fixed canonical byte layout: little-endian, row-major, frame-major. The input also includes a canonical header of Rows, Columns, SamplesPerPixel, BitsAllocated, BitsStored, PixelRepresentation, PhotometricInterpretation and NumberOfFrames. Because the hash is computed over decoded values, lossless transfer-syntax changes keep the pixel hash while lossy changes alter it. This is what allows *authorized lossless re-encoding* to verify as `ValidDerivation`.
- **Metadata hash.** SHA-256 over a canonical serialization of a versioned allow-list of clinically and geometrically relevant attributes: patient/study/series identifiers, ImagePositionPatient, ImageOrientationPatient, PixelSpacing, SliceThickness, RescaleSlope/Intercept, window settings, modality and acquisition parameters. Group 0002 (file meta) is excluded by design. Private tags are excluded unless listed.
- **Series-structure hash.** Hash over the ordered list of (SOPInstanceUID, position index, pixel hash, metadata hash). This detects slice deletion, duplication, reordering and substitution. Per-instance entries give exact localization.
- **NIfTI.** SHA-256 over the voxel array in canonical dtype/byte order, plus a canonical header subset (dim, pixdim, qform/sform, datatype, scl_slope/inter).
- **BLAKE3** is measured as an alternative for throughput (manifest-overhead experiment). SHA-256 remains the normative hash.
- **Signature.** Ed25519 over the canonical JSON bytes of `ManifestBody`.

## 5. Data flow

```
raw DICOM/NIfTI --(Rust) hash+sign--> signed manifests (clean, signed state)
        |                                     |
        +--(Python) patient-level split -->  controlled tampering (+exact masks, recipes)
                                              |
                     trust-state simulation: strip / replay / foreign key / policy break / post-sign edit
                                              |
              (Rust) verify -> ProvenanceState      (ONNX in Rust) forensic map -> ForensicState
                                   \                      /
                                    decide() -> TrustDecision + localization (cryptographic and/or forensic)
```
