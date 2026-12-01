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

## D-017: Held-out family = every inpainting-based manipulation
- **Date:** 2026-11-22 · **Status:** Accepted
- **Decision:** the held-out generalization family is defined by the fill mechanism, not the name. Both `inpaint` (random region) and `lesion_removal` (annotated nodule / tumour region) fill with classical biharmonic inpainting, so both are held out. They are generated only for test-split subjects and never seen in training or calibration.
- **Why:** if lesion removal were trained on, the model would learn inpainting statistics, and the held-out `inpaint` test (E7) would no longer measure generalization to an unseen manipulation.
- **Also fixed for Phase 2b:** per-sample seeds are derived by hashing (config seed, dataset, subject, family), so outputs do not depend on worker count or order. Every family splits into random parameter sampling and a pure `apply(params)`, so recipes regenerate from parameters alone. Clean controls go through the identical writer (R-002). Pixels outside the manipulated region are copied verbatim, so `mask_changed` is exact and lies inside `mask_region`.

## D-018: MSD patient groups include corroborated repeat scans (splits v2)
- **Date:** 2026-11-23 · **Status:** Accepted (supersedes the MSD grouping in D-016; LIDC unchanged)
- **Finding:** splits v1 grouped MSD cases only by near-duplicate FLAIR fingerprints (r >= 0.995). The BraTS 2023 matching (R-004) showed 108 further MSD pairs at 0.98 <= r < 0.995. These are mostly consecutively numbered (98/108 within 10 case numbers) with overlapping tumours (median whole-tumour Dice 0.52-0.66, against 0.003 for pairs at r 0.95-0.97). They are repeat scans of one patient (e.g. BRATS_208-216, nine scans), mostly ones that later BraTS releases dropped. **48 of these pairs crossed splits in v1** (44 with tumour Dice > 0.3, 20 of those touching test), and pilot v1 contained affected subjects.
- **Decision:** link two MSD cases into one group when r >= 0.995 (near-duplicate), or when r >= 0.98 **and** a second, independent signal agrees: case numbers at most 10 apart, or whole-tumour Dice >= 0.3 (`configs/data.toml` `[splits]`). Links are written to `configs/splits/msd_patient_links_v2.csv` (IDs, r, case gap, Dice, reason). `make_splits.py` refuses to write a split if any link crosses groups.
- **Rejected:** (a) r >= 0.98 alone: every such pair with known identities on both sides (BraTS 2023 Local ID / BraTS 2013 patient) joined two different patients (BRATS_154/435 = TCGA-06-0139 vs BRATS_169 = TCGA-DU-7301; r 0.98, Dice 0.04, 15+ numbers apart). (b) A looser rule (0.96 <= r < 0.98, adjacent numbers, Dice >= 0.3): **0/13** verifiable links were the same patient, because adjacent numbers reflect a shared source cohort, not a shared patient.
- **Result (verified):** 309 MSD groups (v1: 343), 216/48/45 groups and 324/96/64 cases in train/val/test. 104/108 audit pairs are grouped; the 4 that are not are exactly the verified different-patient pairs. No BraTS 2023 subject spans two MSD groups, and no MSD group holds two known identities. LIDC v2 = v1 (0/1,010 changed). Pilot v2: LIDC membership identical, MSD redrawn (one case per v2 group).
- **Residual risk:** repeat scans with r < 0.98 (e.g. after resection) and without identity metadata cannot be detected from images alone. Group counts are therefore an upper bound on independent patients.

## D-019: Trust-state simulation runs the real verifier under fixed scenarios with recipe-only ground truth
- **Date:** 2026-11-23 · **Status:** Accepted
- **Decision:** Phase 2c evaluates every written pilot sample with the Rust `medtamper-verify` binary (not the Python mirror) under eleven scenarios (`configs/trust_sim.toml`): source-signed, stripped, stripped with a manifest-requiring policy, malformed, forged hashes with the original signature, foreign signer, expired signer, replay of another subject's manifest, signer not authorized for the modality, signed after tampering, and a lossless re-encode signed as a derivation. The expected provenance, policy rule, label and exit code come from one pure table (`trust_sim/scenarios.py`). Any disagreement fails the run, and every label is cross-checked against the Python mirror of the decision table.
- **Ground truth:** expectations and localization targets come from recipes and masks only (`mask_changed`, `meta_changes`, `slice_ops`), never from verifier hashes. Localization is scored only where a content comparison is expected.
- **Correction during the first full run:** the `identity` metadata sub-kind rewrites PatientID, StudyInstanceUID and SeriesInstanceUID. The verifier checks subject binding before content, so such a sample under its source manifest is `Replayed`, not `ContentMismatch`. The verifier was right and the table was wrong. The table now takes a recipe-derived `binding_changed` flag, applied to the source-signed and derivation scenarios. Consequence: identifier rewrites are quarantined (fail closed), not rejected, and have no slice localization.
- **Included on purpose:** `signed_after_tamper` verifies tampered content as `verified`. It measures the documented blind spot (a signature proves only that content is unchanged since signing) instead of hiding it; architecture row 5 exists for this case.
- **Staging:** tampered MSD files are named `image.nii.gz`, but NIfTI case IDs come from the file stem. The simulation hard-links each file as `<case_id>.nii.gz` under the run directory instead of regenerating tampered set v2.
- **Rejected:** (a) simulating states in Python only, which would test the mirror, not the verifier; (b) assigning one scenario per sample, which would leave most samples × states unobserved. The full cross product costs ~26 min for the pilot.

## D-020: ML environment pinned to the CUDA 12.6 torch build
- **Date:** 2026-11-23 · **Status:** Accepted (implements D-010)
- **Decision:** torch 2.14.1+cu126 from an explicit `pytorch-cu126` uv index (only `torch` resolves from it), monai 1.6.2, onnx 1.23.2, onnxruntime 1.32.0 (CPU), onnxscript 0.7.2. All pins are exact in `python/pyproject.toml` and locked in `uv.lock`.
- **Rationale:** driver 560.94 supports CUDA <= 12.6. 2.14.1 is the newest torch published as a cu126 wheel for CPython 3.12 on Windows; 2.15.0 has no cu126 build. A driver update is a system change and was not made.
- **Verified on the GPU (RTX 4080 Laptop, 12 GB, sm_89, bf16 supported):** a ~1.95M-parameter 2D U-Net at batch 16, 256×256 with autocast trains at ~60 ms/step with ~1 GiB peak allocated. The 2.5D (k=5) variant differs by 0.03% in parameters. ONNX export (dynamo) to onnxruntime CPU agrees with torch CPU to 2.7e-6.
- **Consequence for parity tests:** GPU convolutions use TF32 by default, which moves outputs by ~1e-3 (measured 8e-4). Parity is measured fp32 against fp32 with TF32 disabled (GPU vs CPU then 2.6e-6). `configs/train.toml` exposes `allow_tf32` (default false). The ONNX exporter prints non-ASCII progress marks, so scripts must set `verbose=False` or run in UTF-8 mode on the Windows console.

## D-021: Forensic localizer design for Phase 3 (targets, inputs, scope)
- **Date:** 2026-11-23 · **Status:** Accepted
- **Targets come from recipe ground truth only:** the pixel target is `mask_changed` per output slice. The slice label is "slice has changed pixels", plus the two slices bordering a deletion gap. A deletion changes no pixel, so without the gap label no forensic target would exist for it. This label is what lets E3 test whether 2.5D context detects slice operations that a single slice cannot show.
- **Metadata edits are excluded from forensic training and evaluation:** they are pixel-identical by construction and are covered by the cryptographic and metadata channels.
- **Held-out families and test subjects are not read in Phase 3.**
- **CT crop = body, not lung field (amends MASTER_PLAN Phase 3 item 4):** copy-move, noise, intensity and inpainting regions are sampled inside the CT body mask; only lesion insertion is confined to the lung. A lung-field crop would discard real targets. CT input is HU clipped to [-1024, 3071] and divided by 1000 (about 1 HU resolution in bf16 near 1.0), without a narrow window that would clip soft-tissue or bone edits.
- **E4 baseline (naive shared pipeline):** one network for both modalities. Input is one channel (CT HU or MRI FLAIR), scaled per volume to its own 1st/99th percentiles. The modality branches use the CT HU transform above, or all four MRI sequences z-scored within the brain.
- **Model:** a plain-torch compact U-Net with a pixel head and a slice head (pooled bottleneck). 2D and 2.5D differ only in first-layer input channels, so the parameter budgets match within ±10% by construction.
- **No resampling anywhere:** crops only, which removes interpolation as a shortcut cue (R-002).

## D-022: Calibration, volume scoring, abstention band and the Rust inference contract (Phase 3b/3c)
- **Date:** 2026-11-23 · **Status:** Accepted
- **Calibration unit:** slices, one map per trained model, fitted on validation only. `temperature` is the pre-specified primary method; `none` and `isotonic` are always reported alongside it. Temperature has a single parameter. Isotonic regression is flexible enough to overfit the pilot's ~700 positive slices per modality.
- **Volume score = mean of the top-3 calibrated slice probabilities (pre-specified):** max (top-1) is also reported. EXP-20261123-01 showed that max-over-slices ties across a subject's families when the maximum falls on an untouched slice. The aggregator is still fixed in advance rather than chosen on validation: there are only 5 clean volumes per modality at pilot scale, and selecting on them would be noise.
- **Abstention band from error-rate targets, not hand-set thresholds:**
  - `t_high` is the lowest threshold whose false-positive rate on clean validation volumes is at most `fpr_max`.
  - `t_low` is the highest threshold whose miss rate on tampered validation volumes is at most `fnr_max` (both 0.05).
  - Scores above `t_high` are `Suspicious`, scores below `t_low` are `NoSuspicion`, and the rest are `Inconclusive`. If the targets do not conflict, the band collapses to a single threshold.
  - Rates rather than precision targets keep the band independent of the validation prevalence (8 of 9 volumes are tampered by construction).
  - Counts too small to resolve a rate are reported as warnings.
- **Honest estimate at pilot scale:** leave-one-subject-out within validation, refitting both the map and the band per fold. In-sample figures are labelled as such. Test data stays untouched until Phase 4.
- **Rust contract:** a versioned `medtamper.calibration/1` JSON file is written by Python and parsed strictly by Rust (`deny_unknown_fields`). Its semantics are normative and specified identically in both plans: sigmoid with temperature, `numpy.interp` clamping for isotonic, top-k mean, and the band rule.
  - The ONNX model outputs **logits** (`pixel_logits`, `slice_logit`), because calibration needs them.
  - Rust loads ONNX Runtime with `ort` 2.0.0-rc.15 (`load-dynamic`, API 31) from an explicit DLL path, never downloading binaries at build time. Locally the path is the onnxruntime 1.32.0 DLL from the pinned Python wheel; newer runtimes serve the older API. An explicit `init_from` returns a typed error, whereas the implicit env-var path panics, so the backend always initializes explicitly.
- **Rejected:**
  - (a) Calibrating volume scores directly: 5 negatives per modality.
  - (b) Precision/NPV targets: prevalence-dependent.
  - (c) ort `download-binaries`: an unpinned third-party binary fetched at build time.
  - (d) Exporting probabilities: they lose information near 0 and 1 and would force calibration on clipped values.
- **Amendment (2026-11-23, after the first pilot calibration):** the primary method is now **Platt scaling**, p = σ(a·ℓ + b) with a > 0 (`configs/calibration.toml` v2; `medtamper.calibration/1` gains `{"method":"platt","a":…,"b":…}`). Temperature scaling, the original primary, failed on all 8 pilot models.
  - **Why it failed:** training samples positive and negative slices 50/50, so the logits encode a 50% prior. Validation slice prevalence is 1.7% (CT) and 2.3% (MRI). Temperature scaling has no intercept and cannot shift a prior. Its leave-one-subject-out slice NLL was 0.45–0.70, against 0.085–0.115 for a constant prevalence guess; two fits ran to the T = 20 bound (all probabilities ≈ 0.5).
  - **Platt result:** its LOSO NLL is at or below the constant-prior baseline in 8/8 models and below isotonic in 8/8. The fitted intercepts (−3.4 to −4.4) match the validation log-odds, as the prior-shift explanation predicts.
  - The v1 outputs (temperature primary) are kept as the record. Temperature stays in every report as a negative result.
- **Amendment 2 (2026-11-23, Rust cross-check):** band thresholds are placed at the **midpoint of the gap** between the selected validation score and the next distinct score (or 0/1 at the ends), not on the observed score.
  - **Why:** the first Rust↔Python cross-check matched scores to 1e-6 but in 4 of 8 runs at least one volume's state differed. Each such volume lay within 1e-6 of a threshold (the thresholds were themselves validation scores), where unavoidable last-bit differences (fp32 vs fp64 logits, summation order) decide the state.
  - **Validation outcomes are unchanged:** FPR and FNR are constant within a gap, so the validation rates and states are identical by construction (checked by a 200-case randomized test).
  - **Effect on unseen subjects:** the band is slightly more conservative, i.e. wider. Under LOSO, ct_3 coverage went from 0.62 to 0.47 and FNR from 0.125 to 0. ct_2d's `t_high` rose to 0.51, because no validation score lies between its top clean score and 1.0.
  - **Same arithmetic on both sides:** logits are fitted as fp32 (what the model emits and Rust receives), top-k sums run in descending order in f64 on both sides, and Rust compares scores to thresholds in f64.
  - **Result:** 450/450 pilot validation volumes give identical states in Rust and Python; scores agree to ≤ 2.9e-8.

## D-023: Series-consistency checks feed the forensic state
- **Date:** 2026-11-23 · **Status:** Accepted (project lead, Phase 4 planning)
- **Decision:** non-cryptographic series-consistency checks run on every analyzed series:
  - IPP spacing uniformity and gaps;
  - duplicate or non-monotone positions;
  - orientation consistency;
  - InstanceNumber order;
  - UID and identity consistency;
  - slice thickness against spacing.

  A hard inconsistency makes the forensic state `Suspicious` (logical OR with the model's calibrated band), and the triggering check and its reason are recorded.
- **Rationale:**
  - MASTER_PLAN §5 lists consistency checks as a mandatory baseline, and A4 ablates them from the full system, so the full system must contain them.
  - Under `Missing` provenance they are the cheapest evidence for slice-structure edits.
- **Constraints:**
  - The checks are statistical/heuristic evidence, never proof.
  - They enter the decision only through `ForensicState`, so they can affect only the forensic rows of the decision table: the advisory on `Valid` (row 5) and the review labels under `Missing`. The cryptographic rows and the D-002 invariants are unchanged.
  - A clean series that fails a check is a false positive and is reported as such.
  - Ablation A4 removes the checks.
  - Thresholds (e.g. the spacing tolerance) are fixed on validation, never on test.

## D-024: Phase 4 data and evaluation scope
- **Date:** 2026-11-23 · **Status:** Accepted (project lead)
- **Storage (closes the R-017 decision):** a delta cache.
  - Each subject's clean volume is stored once. Each tampered variant is an index map (output slice → source subject and slice) plus a sparse bounding-box override and its mask, generated from the recipe and verified bit-for-bit against the replayed output at write time.
  - All 12 families are kept for every subject. Tampered DICOM/NIfTI files for verifier and trust-simulation runs are regenerated per subject on demand and deleted afterwards (recipes replay bit-identically).
  - Estimated ~150 GB, against ~950 GB for writing every LIDC variant.
- **Held-out MSD lesion removal (closes the R-018 decision):** keep `max_region_voxels = 60000`, because removing a large glioma is not a plausible covert forgery. Every held-out MRI removal result is reported stratified by tumour size, with eligibility counts, and is never pooled into an all-size claim. The tamper config is unchanged.
- **External MRI (E8, MedForge):** evaluate the single-channel naive 2D model only. The 4-sequence MRI branch cannot ingest 2D single-channel JPEG; that limitation is stated with the results. No extra branch is trained.
- **Plan:** `plans/phase4-plan.md`.

## D-025: Phase 4 CT input stays HU/1000 (pre-registered gate, EXP-20261123-04)
- **Date:** 2026-11-23 · **Status:** Accepted
- **Rule** (plans/phase4-plan.md §6, fixed before the results): adopt a CT input variant only if it gains ≥ 0.05 validation pixel Dice on at least one CT pixel family (copy-move, intensity, lesion insertion, noise) without losing > 0.05 on copy-move or the slice families. Otherwise keep `hu1000`.
- **Result** (5,000 iterations, same seed as the `ct_3` comparator):
  - No variant qualifies. The best pixel-family gain is +0.038 (lesion insertion, residual).
  - Copy-move Dice drops from 0.244 to 0.110 (residual), 0.076 (pos_weight 10) and 0.029 (residual + pos_weight), and is unchanged with windows.
  - Intensity and noise stay at Dice 0 in all five configurations.
- **Decision:** the Phase 4 CT branch uses `hu1000`. The variants remain in the code (`ct_input`, `pos_weight`) for documented ablations but are not part of the matrix.
- **Consequence:** CT noise and intensity localization is expected to stay weak in Phase 4 and will be reported as such. The model's CT contribution rests on copy-move, slice-structure edits and (via D-023) consistency checks. Single-seed pilot evidence cannot rule out that a variant helps at full scale; that is not tested in Phase 4 unless the project lead asks.
- **Amendment (2026-11-23): tolerances frozen on train/val.** `configs/consistency.toml` keeps its provisional values unchanged: `iop_tol` 1e-4, `duplicate_tol_mm` 0.01, `gap_ratio` 1.5, `spacing_tol_mm` 0.1, `thickness_tol_mm` 0.5. The study (`scripts/consistency_study.py --splits train,val`; `E:/MedicalTamperData/experiments/consistency_study/v1_provisional.json`) found:
  - **Clean raw LIDC series:** hard findings on 7/865 (0.81%). All seven are real source irregularities that no tolerance would separate from tampering signals: 4 series with slices at identical positions (0 mm), the 2 series the metadata already flags as gapped (one with a 38 mm hole), and 1 with non-monotone InstanceNumbers.
  - **Soft findings:** thickness-spacing mismatch on 19% of clean series (overlapping reconstructions). Soft findings never affect decisions.
  - **Pilot tampered train/val series:** `slice_delete` 25/25 (`slice_gap`); `slice_duplicate` 25/25 (`duplicate_position` + `instance_number_order`); every other family, including `metadata`, 0/25, as predicted from the tamper code (IPPs are kept; reorder and substitute leave no geometric trace).
  - MSD NIfTI samples are counted as not applicable.
- **Test data:** never used.
- **Config identity:** the study ran with `configs/consistency.toml` SHA-256 `1ce82b6877e068d745d9b7c6c66580c60abf9f6e687b3bc70508e71c55fb9f42`. The frozen file differs only in its header comment, and analyses embed its SHA-256 `c6120d4d5c99df29f114024dc13e30b3c21ef7812c219c21ffe7bf6db07b729e`.

## D-026: Iteration budgets from separate full-schedule runs (amends plans/phase4-plan.md §4c)
- **Date:** 2026-11-25 · **Status:** Accepted (fixed before any budget run started)
- **Problem:** the training schedule is cosine annealing with `T_max` equal to the run's iteration count. Reading validation at 2.5k/5k/10k/20k inside one 40k run measures under-annealed weights (learning rate still 99%, 85% and 50% of its peak at 2.5k, 10k and 20k), not what a run with that budget ends with. That would bias the choice toward the longest budget.
- **Protocol:**
  - per modality, one complete run per budget B ∈ {2,500, 5,000, 10,000, 20,000, 40,000}, each with `--iterations B` (so the schedule anneals to zero at B);
  - configurations `ct_3` and `mri_3` (the middle slab depth), training seed 2026112301 (the config seed; matrix seeds will be different), `cache_backend = "delta"`;
  - **criterion:** each run's final full-validation slice AUROC (`summary.json` `val_metrics.overall.slice_auroc`, complete val split, last-iteration weights). The budget is the smallest B with AUROC ≥ 0.99 × the best of the five. Validation loss and volume AUROC are reported alongside and do not decide;
  - budgets are frozen in this file before any matrix run;
  - order: CT and MRI alternate in ascending budget (2.5k CT, 2.5k MRI, 5k CT, …), so both curves fill in together and early runs are sanity checks.
- **Cost:** 77,500 iterations per modality instead of 40,000. The test split is not touched.
- **Naive (`both`) budget:** still the project lead's choice (the larger per-modality budget, or their sum).
- **Result (2026-11-26):** the rule gives 40,000 iterations for both CT and MRI, the top of the grid (EXP-20261126-01). Because the curves are still rising there, freezing at 40,000 or extending the grid (one more budget per modality) is put to the project lead before any matrix run.
- **Amendment (2026-11-26, project lead):** because both modalities selected the top of the grid, B = 80,000 is added for `ct_3` and `mri_3` (same seed, backend and schedule rule). The same criterion is then applied over all six budgets, and the result is frozen here before any matrix run. The naive (`both`) runs use the larger per-modality budget, so every configuration gets the same number of updates.
- **Frozen (2026-11-27, before any matrix run):** six-budget criterion gives **CT 80,000** (0.855 best; 40k at 0.843 misses the 0.847 threshold) and **MRI 40,000** (0.9414 best; 80k 0.9409). Naive (`both`) **80,000**. Matrix seeds 2026112701, 2026112702, 2026112703. CT selected the top of the extended grid again; reported as a limitation, not extended further (EXP-20261126-01).

## D-027: CT-GAN (E8) ground truth and reported metrics
- **Date:** 2026-11-25 · **Status:** Accepted (fixed before any model was run on CT-GAN)
- **Ground truth:**
  - 98 CT-GAN scans map exactly to their LIDC source series (identical HU slices), so the tampered voxels are the exact difference from the source. They are stored as nested levels: |Δ| > 0 (primary), > 10 and > 50 HU.
  - 30 scans have no difference and only untouched-nodule labels; these are clean controls.
  - Label agreement under the selected convention: FM/FB 108/108 inside, TM/TB 56/56 outside.
- **Metrics:**
  - scan-level and slice-level AUROC;
  - hit rate at the published FM/FB label points;
  - Dice/IoU per level.
- **Not reported:** region sensitivity and HD95. CT-GAN rewrites a whole 64³ cube with mostly 1–10 HU changes, so higher levels are speckled (median 384–512 components) and level 1 fragments in a few scans.
- **Excluded from voxel metrics:** scan 1402 (correlation-mapped) and 1003 (unmapped) appear only in the point-hit report.
- **Details:** `plans/phase4i-ctgan.md`.

## D-028: Post-matrix evaluation fixes (validation only; fixed before any test access)
- **Date:** 2026-12-01 · **Status:** Accepted (project lead, after reviewing the 24-run training-time validation metrics; no test prediction exists)
- **Evidence (validation, raw end-of-training scores):**
  - CT slab runs lose pixel localization on some seeds while slice detection holds (lesion-insertion Dice ct_3 0.74 / 0.76 / 0.08, ct_5 0.65 / 0.31 / 0.04), with every run thresholded at a fixed 0.5;
  - slice-structure edits mark the whole slice, so CT slab runs score pixel Dice 0.000 on them while detecting the edited slices at slice AUROC ≥ 0.99;
  - CT slab runs do not detect noise (volume AUROC 0.50) while `ct_2d` does (0.82), and `ct_2d` cannot see slice-structure edits (0.50).
- **Fix 1, pixel threshold chosen on validation:**
  - grid 0.05, 0.10, …, 0.95; every prediction records predicted and intersecting voxels at each grid value;
  - per run, the threshold maximizes the mean per-volume Dice over validation volumes with changed voxels in the trained local families (copy-move, intensity, lesion insertion, noise); ties go to the value closest to 0.5, then the lower one;
  - the chosen threshold is frozen before test access and used for test and external masks, Dice, IoU and HD95. Dice at the pre-registered 0.5 is reported alongside;
  - region detection (FROC) keeps its own threshold sweep and is unchanged.
- **Fix 2, slice-structure edits scored by slice:**
  - slice delete, duplicate, reorder and substitute leave every pixel metric (Dice, IoU, HD95, FROC), including pooled scopes;
  - they are scored by `slice_hit_rate`: the share of tampered volumes whose top-scoring slice (calibrated probability; lowest z on ties) is an edited slice. Slice and volume AUROC are unchanged.
- **Fix 3, CT 2D + 5-slice fusion (`ct_fused`):**
  - per training seed, `ct_2d` and `ct_5` with the same seed; slice probability is the rule applied to the two frozen Platt probabilities, then the frozen top-k volume mean (k from calibration, which must agree);
  - rule ∈ {max, mean}, chosen by the higher seed-mean validation volume AUROC over all CT validation volumes; ties go to mean. Validation inputs are the logits the calibration was fitted on;
  - detection only (volume AUROC/AUPRC, slice AUROC, slice hit rate). Localization and trust decisions are not fused. Paired patient-bootstrap comparisons against `ct_5` and `ct_2d` use the `evaluate.toml` settings;
  - reported whatever the outcome.
- **Deferred:** CT slab noise/intensity training changes. D-025 found Dice 0 for intensity and noise in all five pilot inputs, so a new input design needs its own pilot first (project lead: after these fixes).
- **Details:** `plans/phase4m-post-matrix-fixes.md`.

## D-029: Seed ensembles and MRI 2D + 5-slice fusion (fixed before any test access)
- **Date:** 2026-12-01 · **Status:** Accepted (project lead)
- **Seed ensemble (every matrix configuration):**
  - per configuration, the ensemble slice probability is the mean of the three seeds' frozen Platt probabilities; the volume score is the frozen top-k mean (k must agree across seeds);
  - no rule is chosen, so nothing is fitted on validation; validation numbers are reported as a dry run;
  - detection only (volume AUROC/AUPRC, slice AUROC, slice hit rate, per family and pooled); pixel maps are not saved, so there is no ensemble localization;
  - each ensemble is compared with the seed-mean of its single-seed runs by a patient bootstrap on the same draws (`evaluate.toml` settings);
  - reported whatever the outcome.
- **MRI fusion (`mri_fused`):** `mri_2d` + `mri_5` under exactly the D-028 CT rule (same-seed pairs; max or mean chosen by seed-mean validation volume AUROC, ties to mean; detection only).
- **Deferred together (project lead):** CT slab noise/intensity input study, the validation threshold pass, test scoring of all runs, and longer CT training (D-026 budget at the top of its grid).
- **Details:** `plans/phase4n-ensemble-fusion.md`.
