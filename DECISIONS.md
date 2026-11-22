# Decisions

Format: ID, date, status, decision, alternatives, rationale, trade-offs, consequences.

---

## D-001: Four-channel evidence model with a 12-row decision table
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** Keep provenance, signer trust, policy and forensics as separate channels and combine them only through the explicit table in `docs/architecture.md` §2.4. The Rust `trust-policy` crate is authoritative. `python/src/medtamper/trust.py` mirrors it for simulation.
- **Alternatives:** (a) a binary detector with a confidence score; (b) a learned fusion of signature and forensic features.
- **Rationale:** (a) cannot express missing provenance and conflates proof with suspicion. (b) would let a model override cryptographic facts, which is unsound.
- **Trade-offs:** A hand-specified table must be justified in the paper. Learned fusion might score higher on a single metric but would break the security semantics.
- **Consequences:** H1/H5/H6 are evaluated against the table. Any table change requires a new decision entry and regression tests.

## D-002: Missing provenance never maps to Accept or Reject
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** `Missing` always yields `ReviewRequired` (or `Quarantine` on a policy violation), whatever the forensic output.
- **Rationale:** Project rule 7 and rule 8. Forensic evidence can prioritise review but cannot certify or condemn.
- **Consequences:** H1 is measured as the rate of false authenticity claims (an `Accept` on an unverified tampered object), which is 0 by construction for the proposed system. The interesting quantity is review-queue prioritisation quality (AUROC/AUPRC of the forensic score within the `Missing` stratum).

## D-003: Pixel hash over decoded values, not encoded bytes
- **Date:** 2026-11-22 · **Status:** Accepted (to be validated in Phase 1)
- **Decision:** Hash decoded stored values plus a canonical pixel-module header.
- **Alternatives:** Hash the raw PixelData element bytes.
- **Rationale:** With decoded values, a lossless transfer-syntax change verifies as an authorized derivation, while any value change is caught.
- **Trade-offs:** Requires a correct decoder for every supported transfer syntax (dicom-rs `dicom-pixeldata`). Unsupported syntaxes must fail closed (`Malformed`), not hash raw bytes silently.

## D-004: Ed25519 and SHA-256 normative; BLAKE3 measured only
- **Date:** 2026-11-22 · **Status:** Accepted
- **Rationale:** These are widely reviewed primitives with mature Rust implementations (`ed25519-dalek`, `sha2`). BLAKE3 is reported in the overhead experiment for throughput comparison.

## D-005: Data sources for the pilot (defaults chosen under the user's "download whatever is possible" instruction)
- **Date:** 2026-11-22 · **Status:** Accepted, revisitable
- **Decision:**
  - CT: **LIDC-IDRI directly** from the TCIA public NBIA v1 API (no login needed; CC BY 3.0). LUNA16 is not used: it is a derived subset of LIDC and adds nothing once LIDC is local.
  - MRI: **MSD Task01_BrainTumour** as the immediately available primary source (public S3 tarball). BraTS 2021 needs registration (Synapse) or an Aspera client (TCIA), so it is documented for manual download and is the preferred *expansion* source.
  - External: **MedForge-90K** (Hugging Face, ungated, C-UDA), pinned to revision `7bbf54f8…`. **CT-GAN** (Kaggle, AGPL-3.0) needs a Kaggle account, so it is documented for manual download.
- **Rationale:** The user asked to download everything possible without waiting. These defaults stay within verified licenses and need no account creation on the user's behalf.
- **Consequences:** MSD Task01 comes from BraTS 2016/2017. If BraTS 2021 is added, subject overlap must be resolved before mixing (R-004). CT-GAN scans come from LIDC-IDRI, so CT-GAN source patients must be excluded from LIDC training and validation (R-003).

## D-006: Storage tiers and cloud upload deferred
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** All raw and derived data lives under `E:/MedicalTamperData` (configurable in `configs/storage.toml`). **Nothing is uploaded to Hugging Face, Kaggle or Zenodo until the user explicitly says so.**
- **Consequences:** Online-storage tasks in `MASTER_PLAN.md` are gated on user approval.

## D-007: Paper drafting deferred
- **Date:** 2026-11-22 · **Status:** Accepted (user instruction)
- **Decision:** No `paper/main.tex` or section drafts until the user says to start. `PAPER_PLAN.md` holds only the claim-to-evidence map, so that experiments are designed to answer the paper's questions.

## D-008: Orchestration artifacts stay out of version control
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** Internal task specs for implementation work (`plans/`) and local tool configuration are excluded through `.git/info/exclude` and are not part of the repository.

## D-009: Acquisition scripts use the standard library only
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** `python/scripts/acquire/*.py` depend only on the Python standard library, plus the `hf` CLI for Hugging Face.
- **Rationale:** They must run before the research environment exists, and they must be auditable. Each series is validated against the TCIA-reported image count before being marked complete. Archives are extracted with path-traversal checks.

## D-010: Torch/MONAI/ONNX installation deferred to Phase 3
- **Date:** 2026-11-22 · **Status:** Accepted
- **Rationale:** The CUDA build must match driver 560.94. It will be pinned deliberately and verified on the GPU, rather than pulled in as a side effect of scaffolding.

## D-011: Phase 1 supports native (uncompressed) DICOM transfer syntaxes only
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** Canonical pixel hashing accepts implicit and explicit VR little endian only. Everything else fails closed.
- **Rationale:** An inventory of all 1,018 LIDC series shows 100% native syntaxes. Decoding compressed syntaxes would pull in image codec stacks, and with them a larger attack surface. It would add nothing for the current data.
- **Consequences:** The "authorized lossless re-encoding" experiment uses implicit↔explicit VR transcoding. JPEG-lossless/JPEG2000 support is future work, gated on a dataset that needs it.

## D-012: Signer public key embedded in the manifest; trust decided by the store
- **Date:** 2026-11-22 · **Status:** Accepted
- **Rationale:** Embedding the public key lets the verifier separate `SignatureInvalid` (the bytes were altered) from `UntrustedSigner` (the signature is valid but the key is not trusted), in the order defined in §2.1. Trust never comes from the manifest itself; only the trust store confers it.

## D-013: ed25519-dalek 2.2.x instead of 3.0.0
- **Date:** 2026-11-22 · **Status:** Accepted
- **Rationale:** The mature, widely deployed 2.x line is preferred for the normative signature primitive. Keys are generated from a 32-byte `getrandom` seed, which avoids coupling to a specific `rand_core` version.

## D-014: NIfTI identity, binding and modality
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** NIfTI objects are identified by file stem; a manifest binds to the case id (file stem or directory name). Modality must be declared at signing (`--modality`) and is checked only against the key's authorized modalities.
- **Rationale:** NIfTI carries no study, series or modality identifiers. The case id is the only stable identity available, and stripping the extension makes `.nii`↔`.nii.gz` a verifiable lossless derivation.
- **Trade-off:** Renaming a case directory breaks binding (it appears as `Replayed`). This is intended: a renamed case is a different subject claim.

## D-015: Phase 1b implemented directly after a failed delegation
- **Date:** 2026-11-22 · **Status:** Accepted
- **Context:** The second delegated run could not write to the workspace (its sandbox denied writes), and no changes landed. The sandbox configuration was left unchanged; it is the project lead's setting.
- **Decision:** Phase 1b was implemented and reviewed directly against the same written specification.

## D-016: Split policy (v1)
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** 70/15/15 by group, seed 20261122, largest-remainder counts within strata.
  - **LIDC:** group = patient; stratum = has a nodule with >=2 readers. The 97 CT-GAN source patients are forced into test and **count toward each stratum's test quota**, so overall proportions stay 70/15/15 (rather than inflating test to ~23%).
  - **MSD:** group = near-duplicate component (FLAIR r >= 0.995); stratum = whole-tumour-volume tertile.
- **Result:** LIDC train/val/test = 706/151/153 patients. MSD 241/51/51 subject groups (336/79/69 cases). An independent audit found 0 leakage.

## D-018: MSD patient groups include corroborated repeat scans (splits v2)
- **Date:** 2026-11-23 · **Status:** Accepted (supersedes the MSD grouping in D-016; LIDC unchanged)
- **Finding:** splits v1 grouped MSD cases only by near-duplicate FLAIR fingerprints (r >= 0.995). The BraTS 2023 matching (R-004) showed 108 further MSD pairs at 0.98 <= r < 0.995. These are mostly consecutively numbered (98/108 within 10 case numbers) with overlapping tumours (median whole-tumour Dice 0.52-0.66, against 0.003 for pairs at r 0.95-0.97). They are repeat scans of one patient (e.g. BRATS_208-216, nine scans), mostly ones that later BraTS releases dropped. **48 of these pairs crossed splits in v1** (44 with tumour Dice > 0.3, 20 of those touching test), and pilot v1 contained affected subjects.
- **Decision:** link two MSD cases into one group when r >= 0.995 (near-duplicate), or when r >= 0.98 **and** a second, independent signal agrees: case numbers at most 10 apart, or whole-tumour Dice >= 0.3 (`configs/data.toml` `[splits]`). Links are written to `configs/splits/msd_patient_links_v2.csv` (IDs, r, case gap, Dice, reason). `make_splits.py` refuses to write a split if any link crosses groups.
- **Rejected:** (a) r >= 0.98 alone: every such pair with known identities on both sides (BraTS 2023 Local ID / BraTS 2013 patient) joined two different patients (BRATS_154/435 = TCGA-06-0139 vs BRATS_169 = TCGA-DU-7301; r 0.98, Dice 0.04, 15+ numbers apart). (b) A looser rule (0.96 <= r < 0.98, adjacent numbers, Dice >= 0.3): **0/13** verifiable links were the same patient, because adjacent numbers reflect a shared source cohort, not a shared patient.
- **Result (verified):** 309 MSD groups (v1: 343), 216/48/45 groups and 324/96/64 cases in train/val/test. 104/108 audit pairs are grouped; the 4 that are not are exactly the verified different-patient pairs. No BraTS 2023 subject spans two MSD groups, and no MSD group holds two known identities. LIDC v2 = v1 (0/1,010 changed). Pilot v2: LIDC membership identical, MSD redrawn (one case per v2 group).
- **Residual risk:** repeat scans with r < 0.98 (e.g. after resection) and without identity metadata cannot be detected from images alone. Group counts are therefore an upper bound on independent patients.
