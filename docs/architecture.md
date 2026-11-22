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

## 4. Integrity canonicalization (Phase 1 specification, v0.1)

Authoritative rustdoc: `rust/dicom-integrity`. Versions: `medtamper.pixel/0.1`, `medtamper.meta/0.1`, `medtamper.series/0.1`, manifest `medtamper.manifest/0.1`, trust store `medtamper.truststore/0.1`.

- **Supported input (fail closed).** Only native transfer syntaxes are accepted: implicit and explicit VR little endian. These cover 100% of LIDC-IDRI (verified across all 1,018 series). Every other syntax, including encapsulated or compressed ones, raises `UnsupportedTransferSyntax`. The verifier then exits without a decision; it never hashes encoded bytes as a fallback (DECISIONS D-003, D-011). Input must be single-sample grayscale with BitsAllocated 8/16/32 and HighBit = BitsStored−1.
- **Pixel hash.** SHA-256 over: the version string; a header of rows, cols, frames, samples, bits stored, pixel representation and photometric interpretation; then every stored value masked to BitsStored, sign-extended when signed, and written as little-endian i32. BitsAllocated is a container detail and is not hashed. A lossless transfer-syntax change (e.g. implicit↔explicit VR) therefore keeps the pixel hash, which is what lets *authorized lossless re-encoding* verify as `ValidDerivation`. Any value change alters the hash.
- **Metadata hash.** SHA-256 over a fixed allow-list of 17 identity, geometry and display attributes: SOPClass/SOPInstance UID, Modality, PatientID, SliceThickness, SpacingBetweenSlices, Study/Series UID, InstanceNumber, ImagePositionPatient, ImageOrientationPatient, SliceLocation, PixelSpacing, WindowCenter/Width and RescaleIntercept/Slope. Attributes are taken in ascending tag order, each with an explicit absent/present marker and trimmed string values. File-meta group 0002 and private tags are never included, so transfer-syntax changes do not alter it.
- **Instance order.** Slices are ordered by projecting ImagePositionPatient onto the slice normal from ImageOrientationPatient. Ties and fallbacks use InstanceNumber, then SOPInstanceUID. Each instance's rank becomes its `position_index`.
- **Series-structure hash.** Hash over study/series UID and the position-ordered list of (SOPInstanceUID, pixel hash, metadata hash). Verification also compares the per-object entries, which yields exact localization: which instance, and whether its pixels, its metadata or its place in the series changed. Deleted, duplicated, inserted and reordered slices are reported as `SeriesStructure` mismatches.
- **Signature and keys.** Ed25519 (ed25519-dalek 2.2, `verify_strict`) over the canonical JSON of `ManifestBody`. The fields are declared in a fixed order and unknown fields are rejected. The body embeds the signer's public key, so a forged signature is detected (`SignatureInvalid`) before trust is checked. `key_id = "ed25519:" + first 16 hex chars of SHA-256(public key)`.
- **Trust and policy.** A trust store lists keys with roles (`acquisition`, `archive`, `derivation`), allowed modalities, a validity window and a revocation flag. It also lists the allowed derivation transforms and a `require_manifest` switch. The evaluation order is: Missing → Malformed → SignatureInvalid → UntrustedSigner → Replayed (subject binding / future timestamp) → ContentMismatch → ValidDerivation / Valid. Policy rules: signer role, modality, allowed derivation, and "lossless-transcode must not change content".
- **NIfTI** (implemented, `rust/dicom-integrity/src/nifti.rs`). A NIfTI *set* is one `.nii`/`.nii.gz` file or the NIfTI files directly inside a case directory. `object_ref` is the file name without its NIfTI extension, so compression changes keep identity. The voxel hash covers the datatype, the used dims and every element as little-endian bits of its own type: big-endian files are byte-swapped, there is no scaling, and NaNs are bit-exact. The header hash covers dim, intent_code, datatype, bitpix, pixdim, scl_slope/inter, xyzt_units, q/sform codes, the quaternion/offset and srow. Storage and free-text fields (vox_offset, descrip, aux_file, cal/gl, extensions) are excluded. Only NIfTI-1 single-file scalar images are supported; NIfTI-2, `ni1` pairs and complex/RGB datatypes fail closed. NIfTI has no intrinsic UIDs, so manifests bind `subject.source_ref` to the case id (file stem or directory name), and the modality is the signer's declaration, which is still constrained by the key's authorized modalities (D-014). Volumes are streamed in ≤4 MiB buffers.
- **BLAKE3** is measured only as a throughput alternative (E9). SHA-256 is normative.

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
