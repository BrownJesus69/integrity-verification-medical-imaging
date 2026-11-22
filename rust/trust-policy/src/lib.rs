//! Trust decisions keep cryptographic provenance separate from forensic suspicion.
#![deny(missing_docs)]
use serde::{Deserialize, Serialize};
mod provenance;
pub use provenance::*;

/// Component of an object covered by an integrity digest.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum HashComponent {
    /// Decoded pixel content.
    Pixel,
    /// Canonical metadata.
    Metadata,
    /// Ordering and membership of a series.
    SeriesStructure,
}
/// An object component whose digest does not match the manifest.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ContentMismatch {
    /// Reference to the affected object.
    pub object_ref: String,
    /// Component that failed verification.
    pub component: HashComponent,
}
/// Independently assessed cryptographic provenance.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum ProvenanceState {
    /// No provenance was supplied.
    Missing,
    /// Provenance could not be parsed.
    Malformed {
        /// Parsing failure.
        reason: String,
    },
    /// The signature failed verification.
    SignatureInvalid,
    /// The signing key is outside the trust policy.
    UntrustedSigner {
        /// Identifier of the signing key.
        key_id: String,
    },
    /// Provenance was replayed in an invalid context.
    Replayed {
        /// Replay failure.
        reason: String,
    },
    /// Manifest digests disagree with content.
    ContentMismatch {
        /// Affected components.
        mismatches: Vec<ContentMismatch>,
    },
    /// Content and signature verify.
    Valid,
    /// An authorized transformation of a verified parent.
    ValidDerivation {
        /// Parent manifest identifier.
        parent_manifest_id: String,
        /// Authorized transformation.
        transform: String,
    },
}
/// Result of evaluating the applicable policy.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum PolicyState {
    /// All applicable rules hold.
    Compliant,
    /// A policy rule failed.
    Violation {
        /// Failed rule.
        rule: String,
    },
}
/// Statistical forensic evidence, never cryptographic proof.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub enum ForensicState {
    /// No model analysis was run.
    NotRun,
    /// Analysis found no suspicion.
    NoSuspicion {
        /// Model score.
        score: f32,
    },
    /// Analysis found suspicious regions.
    Suspicious {
        /// Model score.
        score: f32,
        /// Number of suspicious regions.
        region_count: u32,
    },
    /// Analysis cannot support a clear assessment.
    Inconclusive {
        /// Model score.
        score: f32,
    },
}
/// Operational disposition; no action changes anatomy.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Accept verified content.
    Accept,
    /// Accept verified content with an advisory.
    AcceptWithAdvisory,
    /// Require human review.
    ReviewRequired,
    /// Isolate pending investigation.
    Quarantine,
    /// Reject content with a verified integrity violation.
    Reject,
}
/// Evidence supporting the disposition.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum EvidenceBasis {
    /// Cryptographic verification evidence.
    Cryptographic,
    /// Statistical forensic assessment.
    Forensic,
    /// Neither evidence source supports a content claim.
    None,
}
/// Disposition together with the original evidence and explanation.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct TrustDecision {
    /// Operational disposition.
    pub action: Action,
    /// Evidence supporting the disposition.
    pub basis: EvidenceBasis,
    /// Stable machine-readable label.
    pub label: String,
    /// Original provenance assessment.
    pub provenance: ProvenanceState,
    /// Original policy assessment.
    pub policy: PolicyState,
    /// Original forensic assessment.
    pub forensic: ForensicState,
    /// Human-readable explanation of evidence limits.
    pub rationale: String,
}
/// Apply the ordered twelve-row trust table; first matching row wins.
pub fn decide(p: &ProvenanceState, pol: &PolicyState, f: &ForensicState) -> TrustDecision {
    use Action::*;
    use EvidenceBasis::{Cryptographic, Forensic, None};
    use ProvenanceState::*;
    let (action, basis, label, rationale) = match (p, pol, f) {
        (Malformed { .. } | SignatureInvalid | Replayed { .. }, _, _) =>
            (Quarantine, Cryptographic, "verification_failed", "Provenance verification failed."),
        (ContentMismatch { .. }, _, _) =>
            (Reject, Cryptographic, "integrity_violation", "Content differs from the signed manifest."),
        (UntrustedSigner { .. }, _, _) =>
            (Quarantine, Cryptographic, "untrusted_signer", "The signer is not trusted."),
        (Valid | ValidDerivation { .. }, PolicyState::Violation { .. }, _) =>
            (Quarantine, Cryptographic, "policy_violation", "Verified provenance violates policy."),
        (Valid | ValidDerivation { .. }, _, ForensicState::Suspicious { .. }) =>
            (AcceptWithAdvisory, Cryptographic, "verified_with_forensic_advisory", "A valid signature proves only that content is unchanged since signing; forensic suspicion is advisory."),
        (Valid, _, _) => (Accept, Cryptographic, "verified", "Content is unchanged since signing by a trusted signer."),
        (ValidDerivation { .. }, _, _) => (Accept, Cryptographic, "verified_authorized_derivation", "The authorized derivation verifies against its provenance."),
        (Missing, PolicyState::Violation { .. }, _) =>
            (Quarantine, None, "missing_provenance_policy_violation", "Missing provenance violates policy; this result is not cryptographic evidence."),
        (Missing, _, ForensicState::Suspicious { .. }) =>
            (ReviewRequired, Forensic, "unverified_forensic_suspicion", "Forensic suspicion requires review; this result is not cryptographic evidence."),
        (Missing, _, ForensicState::Inconclusive { .. }) =>
            (ReviewRequired, Forensic, "unverified_inconclusive", "Inconclusive analysis requires review; this result is not cryptographic evidence."),
        (Missing, _, ForensicState::NoSuspicion { .. }) =>
            (ReviewRequired, Forensic, "unverified_no_forensic_suspicion", "No forensic suspicion establishes no provenance; this result is not cryptographic evidence."),
        (Missing, _, ForensicState::NotRun) =>
            (ReviewRequired, None, "unverified_not_analyzed", "No provenance or forensic analysis is available; this result is not cryptographic evidence."),
    };
    TrustDecision {
        action,
        basis,
        label: label.into(),
        provenance: p.clone(),
        policy: pol.clone(),
        forensic: f.clone(),
        rationale: rationale.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(
        p: ProvenanceState,
        pol: PolicyState,
        f: ForensicState,
        action: Action,
        basis: EvidenceBasis,
        label: &str,
    ) {
        let result = decide(&p, &pol, &f);
        assert_eq!(result.action, action);
        assert_eq!(result.basis, basis);
        assert_eq!(result.label, label);
        assert_eq!(result.provenance, p);
        assert_eq!(result.policy, pol);
        assert_eq!(result.forensic, f);
        if label == "verified_with_forensic_advisory" {
            assert!(result
                .rationale
                .contains("valid signature proves only that content is unchanged since signing"));
        }
        if matches!(p, ProvenanceState::Missing) {
            assert!(result.rationale.contains("not cryptographic evidence"));
        }
    }
    #[test]
    fn verification_failed() {
        check(
            ProvenanceState::Malformed {
                reason: "invalid".into(),
            },
            PolicyState::Violation {
                rule: "rule".into(),
            },
            ForensicState::Suspicious {
                score: 0.8,
                region_count: 1,
            },
            Action::Quarantine,
            EvidenceBasis::Cryptographic,
            "verification_failed",
        );
    }
    #[test]
    fn integrity_violation() {
        check(
            ProvenanceState::ContentMismatch { mismatches: vec![] },
            PolicyState::Violation {
                rule: "rule".into(),
            },
            ForensicState::Suspicious {
                score: 0.8,
                region_count: 1,
            },
            Action::Reject,
            EvidenceBasis::Cryptographic,
            "integrity_violation",
        );
    }
    #[test]
    fn untrusted_signer() {
        check(
            ProvenanceState::UntrustedSigner {
                key_id: "unknown".into(),
            },
            PolicyState::Violation {
                rule: "rule".into(),
            },
            ForensicState::Suspicious {
                score: 0.8,
                region_count: 1,
            },
            Action::Quarantine,
            EvidenceBasis::Cryptographic,
            "untrusted_signer",
        );
    }
    #[test]
    fn policy_violation() {
        check(
            ProvenanceState::Valid,
            PolicyState::Violation {
                rule: "rule".into(),
            },
            ForensicState::Suspicious {
                score: 0.8,
                region_count: 1,
            },
            Action::Quarantine,
            EvidenceBasis::Cryptographic,
            "policy_violation",
        );
    }
    #[test]
    fn verified_with_forensic_advisory() {
        check(
            ProvenanceState::Valid,
            PolicyState::Compliant,
            ForensicState::Suspicious {
                score: 0.8,
                region_count: 1,
            },
            Action::AcceptWithAdvisory,
            EvidenceBasis::Cryptographic,
            "verified_with_forensic_advisory",
        );
    }
    #[test]
    fn verified() {
        check(
            ProvenanceState::Valid,
            PolicyState::Compliant,
            ForensicState::Inconclusive { score: 0.5 },
            Action::Accept,
            EvidenceBasis::Cryptographic,
            "verified",
        );
    }
    #[test]
    fn verified_authorized_derivation() {
        check(
            ProvenanceState::ValidDerivation {
                parent_manifest_id: "parent".into(),
                transform: "authorized".into(),
            },
            PolicyState::Compliant,
            ForensicState::NoSuspicion { score: 0.1 },
            Action::Accept,
            EvidenceBasis::Cryptographic,
            "verified_authorized_derivation",
        );
    }
    #[test]
    fn missing_provenance_policy_violation() {
        check(
            ProvenanceState::Missing,
            PolicyState::Violation {
                rule: "rule".into(),
            },
            ForensicState::Suspicious {
                score: 0.8,
                region_count: 1,
            },
            Action::Quarantine,
            EvidenceBasis::None,
            "missing_provenance_policy_violation",
        );
    }
    #[test]
    fn unverified_forensic_suspicion() {
        check(
            ProvenanceState::Missing,
            PolicyState::Compliant,
            ForensicState::Suspicious {
                score: 0.8,
                region_count: 1,
            },
            Action::ReviewRequired,
            EvidenceBasis::Forensic,
            "unverified_forensic_suspicion",
        );
    }
    #[test]
    fn unverified_inconclusive() {
        check(
            ProvenanceState::Missing,
            PolicyState::Compliant,
            ForensicState::Inconclusive { score: 0.5 },
            Action::ReviewRequired,
            EvidenceBasis::Forensic,
            "unverified_inconclusive",
        );
    }
    #[test]
    fn unverified_no_forensic_suspicion() {
        check(
            ProvenanceState::Missing,
            PolicyState::Compliant,
            ForensicState::NoSuspicion { score: 0.1 },
            Action::ReviewRequired,
            EvidenceBasis::Forensic,
            "unverified_no_forensic_suspicion",
        );
    }
    #[test]
    fn unverified_not_analyzed() {
        check(
            ProvenanceState::Missing,
            PolicyState::Compliant,
            ForensicState::NotRun,
            Action::ReviewRequired,
            EvidenceBasis::None,
            "unverified_not_analyzed",
        );
    }
    #[test]
    fn exhaustive_state_combinations() {
        let provenance = [
            ProvenanceState::Missing,
            ProvenanceState::Malformed {
                reason: "invalid".into(),
            },
            ProvenanceState::SignatureInvalid,
            ProvenanceState::UntrustedSigner {
                key_id: "unknown".into(),
            },
            ProvenanceState::Replayed {
                reason: "replay".into(),
            },
            ProvenanceState::ContentMismatch { mismatches: vec![] },
            ProvenanceState::Valid,
            ProvenanceState::ValidDerivation {
                parent_manifest_id: "parent".into(),
                transform: "authorized".into(),
            },
        ];
        for p in &provenance {
            for pol in &[
                PolicyState::Compliant,
                PolicyState::Violation {
                    rule: "rule".into(),
                },
            ] {
                for f in &[
                    ForensicState::NotRun,
                    ForensicState::NoSuspicion { score: 0.1 },
                    ForensicState::Suspicious {
                        score: 0.8,
                        region_count: 1,
                    },
                    ForensicState::Inconclusive { score: 0.5 },
                ] {
                    let result = decide(p, pol, f);
                    if *p == ProvenanceState::Missing {
                        assert!(!matches!(result.action, Action::Accept | Action::Reject));
                    } else {
                        assert_eq!(result.basis, EvidenceBasis::Cryptographic);
                    }
                    // Policy overrides suspicion; invalid provenance overrides both.
                    if matches!(
                        p,
                        ProvenanceState::Malformed { .. }
                            | ProvenanceState::SignatureInvalid
                            | ProvenanceState::Replayed { .. }
                    ) {
                        assert_eq!(result.label, "verification_failed");
                    }
                    if matches!(
                        p,
                        ProvenanceState::Valid | ProvenanceState::ValidDerivation { .. }
                    ) && matches!(pol, PolicyState::Violation { .. })
                    {
                        assert_eq!(result.label, "policy_violation");
                    }
                }
            }
        }
    }
}
