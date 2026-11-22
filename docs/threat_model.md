# Threat model

Status: v0.1 (2026-11-22). This is a research prototype. No clinical deployment is assumed or claimed.

## Assets
1. Pixel content of CT/MRI series and volumes: diagnostic anatomy and lesions.
2. Clinically relevant metadata: identity linkage, geometry, acquisition parameters, ordering.
3. Integrity manifests and signing keys.
4. The trust store: which keys are trusted, for which roles and modalities.

## Trusted computing base (assumed)
- The signing environment at acquisition or archive time (e.g. the modality or the PACS ingest point) is honest *at the moment of signing*.
- The Ed25519 private keys of trusted signers are not compromised.
- The verifier binary and its trust store are not modified by the adversary.

## Adversary capabilities (in scope)
| ID | Capability | Example | Expected detection channel |
|---|---|---|---|
| A1 | Modify pixels after signing | lesion injection/removal, copy-move, inpainting, noise, intensity edits | Cryptographic (`ContentMismatch`, exact slice), forensic map supplementary |
| A2 | Modify metadata after signing | geometry, spacing, patient linkage edits | Cryptographic (metadata hash) and series-consistency checks |
| A3 | Restructure series after signing | delete, duplicate, reorder or substitute slices | Cryptographic (series-structure hash), cross-slice consistency |
| A4 | Strip the manifest | remove the sidecar or registry entry | `Missing` state; forensic localization as suspicion only |
| A5 | Replay a valid manifest | attach a genuine manifest from another series or object | `Replayed` (binding check) |
| A6 | Re-sign with their own key | tamper, then sign with an attacker key | `UntrustedSigner` |
| A7 | Exploit policy gaps | apply a transform outside the allow-list and claim derivation | `policy_violation` |
| A8 | Manipulate *before* signing | tamper upstream of the signing point | Not detectable cryptographically. Forensic advisory only (row 5) |
| A9 | Manipulate unsigned legacy data | no manifest ever existed | `Missing` plus forensic suspicion |

## Out of scope
- Compromise of signing keys or of the verifier itself.
- Adversarial attacks crafted against the forensic model (white-box evasion). These are discussed as a limitation and may be added later as a robustness experiment.
- Denial of service, network transport security, PACS access control.
- Clinical harm assessment. We measure detection and localization, not diagnostic outcomes.

## Security claims we will and will not make
- **Will claim (if tests pass):** any post-signing change to the canonicalized pixels, metadata allow-list or series structure is detected with cryptographic certainty, and localized to the affected instance. Lossless re-encoding verifies as an authorized derivation.
- **Will not claim:** that forensic localization proves tampering, that the absence of forensic suspicion proves authenticity, or that the system is clinically validated.
