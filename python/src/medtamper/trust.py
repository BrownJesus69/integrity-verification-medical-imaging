"""Mirror of the ordered trust table for simulations.

The Rust implementation is authoritative. A parity test will be added once the CLI
is wired into CI. Forensic scores never establish cryptographic provenance.
"""

from dataclasses import dataclass
from enum import Enum


class ProvenanceKind(Enum):
    """Cryptographic provenance assessment kinds."""

    MISSING = "Missing"
    MALFORMED = "Malformed"
    SIGNATURE_INVALID = "SignatureInvalid"
    UNTRUSTED_SIGNER = "UntrustedSigner"
    REPLAYED = "Replayed"
    CONTENT_MISMATCH = "ContentMismatch"
    VALID = "Valid"
    VALID_DERIVATION = "ValidDerivation"


class HashComponent(Enum):
    """Manifest-covered object components."""

    PIXEL = "Pixel"
    METADATA = "Metadata"
    SERIES_STRUCTURE = "SeriesStructure"


@dataclass(frozen=True)
class ContentMismatch:
    """An object component whose digest differs from the manifest."""

    object_ref: str
    component: HashComponent


@dataclass(frozen=True)
class ProvenanceState:
    """Provenance kind and associated verification details."""

    kind: ProvenanceKind
    reason: str | None = None
    key_id: str | None = None
    mismatches: tuple[ContentMismatch, ...] = ()
    parent_manifest_id: str | None = None
    transform: str | None = None


class PolicyKind(Enum):
    """Policy assessment kinds."""

    COMPLIANT = "Compliant"
    VIOLATION = "Violation"


@dataclass(frozen=True)
class PolicyState:
    """Policy assessment and the failed rule, if present."""

    kind: PolicyKind
    rule: str | None = None


class ForensicKind(Enum):
    """Statistical assessment kinds, separate from provenance."""

    NOT_RUN = "NotRun"
    NO_SUSPICION = "NoSuspicion"
    SUSPICIOUS = "Suspicious"
    INCONCLUSIVE = "Inconclusive"


@dataclass(frozen=True)
class ForensicState:
    """Forensic assessment with any supplied model score and region count."""

    kind: ForensicKind
    score: float | None = None
    region_count: int | None = None


class Action(Enum):
    """Operational dispositions; none changes anatomy."""

    ACCEPT = "Accept"
    ACCEPT_WITH_ADVISORY = "AcceptWithAdvisory"
    REVIEW_REQUIRED = "ReviewRequired"
    QUARANTINE = "Quarantine"
    REJECT = "Reject"


class EvidenceBasis(Enum):
    """Evidence supporting the disposition."""

    CRYPTOGRAPHIC = "Cryptographic"
    FORENSIC = "Forensic"
    NONE = "None"


@dataclass(frozen=True)
class TrustDecision:
    """Disposition, original evidence, stable label, and explanatory rationale."""

    action: Action
    basis: EvidenceBasis
    label: str
    provenance: ProvenanceState
    policy: PolicyState
    forensic: ForensicState
    rationale: str


def decide(p: ProvenanceState, pol: PolicyState, f: ForensicState) -> TrustDecision:
    """Apply the twelve rows in order, preserving the original evidence."""
    pk = p.kind
    verified = pk in (ProvenanceKind.VALID, ProvenanceKind.VALID_DERIVATION)
    if pk in (
        ProvenanceKind.MALFORMED,
        ProvenanceKind.SIGNATURE_INVALID,
        ProvenanceKind.REPLAYED,
    ):
        action, basis, label, rationale = (
            Action.QUARANTINE,
            EvidenceBasis.CRYPTOGRAPHIC,
            "verification_failed",
            "Provenance verification failed.",
        )
    elif pk is ProvenanceKind.CONTENT_MISMATCH:
        action, basis, label, rationale = (
            Action.REJECT,
            EvidenceBasis.CRYPTOGRAPHIC,
            "integrity_violation",
            "Content differs from the signed manifest.",
        )
    elif pk is ProvenanceKind.UNTRUSTED_SIGNER:
        action, basis, label, rationale = (
            Action.QUARANTINE,
            EvidenceBasis.CRYPTOGRAPHIC,
            "untrusted_signer",
            "The signer is not trusted.",
        )
    elif verified and pol.kind is PolicyKind.VIOLATION:
        action, basis, label, rationale = (
            Action.QUARANTINE,
            EvidenceBasis.CRYPTOGRAPHIC,
            "policy_violation",
            "Verified provenance violates policy.",
        )
    elif verified and f.kind is ForensicKind.SUSPICIOUS:
        action, basis, label, rationale = (
            Action.ACCEPT_WITH_ADVISORY,
            EvidenceBasis.CRYPTOGRAPHIC,
            "verified_with_forensic_advisory",
            "A valid signature proves only that content is unchanged since signing; "
            "forensic suspicion is advisory.",
        )
    elif pk is ProvenanceKind.VALID:
        action, basis, label, rationale = (
            Action.ACCEPT,
            EvidenceBasis.CRYPTOGRAPHIC,
            "verified",
            "Content is unchanged since signing by a trusted signer.",
        )
    elif pk is ProvenanceKind.VALID_DERIVATION:
        action, basis, label, rationale = (
            Action.ACCEPT,
            EvidenceBasis.CRYPTOGRAPHIC,
            "verified_authorized_derivation",
            "The authorized derivation verifies against its provenance.",
        )
    elif pol.kind is PolicyKind.VIOLATION:
        action, basis, label, rationale = (
            Action.QUARANTINE,
            EvidenceBasis.NONE,
            "missing_provenance_policy_violation",
            "Missing provenance violates policy; this result is not cryptographic evidence.",
        )
    else:
        action = Action.REVIEW_REQUIRED
        basis, label, explanation = {
            ForensicKind.SUSPICIOUS: (
                EvidenceBasis.FORENSIC,
                "unverified_forensic_suspicion",
                "Forensic suspicion requires review",
            ),
            ForensicKind.INCONCLUSIVE: (
                EvidenceBasis.FORENSIC,
                "unverified_inconclusive",
                "Inconclusive analysis requires review",
            ),
            ForensicKind.NO_SUSPICION: (
                EvidenceBasis.FORENSIC,
                "unverified_no_forensic_suspicion",
                "No forensic suspicion establishes no provenance",
            ),
            ForensicKind.NOT_RUN: (
                EvidenceBasis.NONE,
                "unverified_not_analyzed",
                "No provenance or forensic analysis is available",
            ),
        }[f.kind]
        rationale = f"{explanation}; this result is not cryptographic evidence."
    return TrustDecision(action, basis, label, p, pol, f, rationale)
