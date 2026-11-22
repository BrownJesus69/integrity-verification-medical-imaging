"""Check each trust-table row and every representative state combination."""

from itertools import product

import pytest

from medtamper.trust import (
    Action,
    EvidenceBasis,
    ForensicKind,
    ForensicState,
    PolicyKind,
    PolicyState,
    ProvenanceKind,
    ProvenanceState,
    decide,
)


@pytest.mark.parametrize(
    ("pk", "pol", "fk", "action", "basis", "label"),
    [
        (
            ProvenanceKind.MALFORMED,
            PolicyKind.VIOLATION,
            ForensicKind.SUSPICIOUS,
            Action.QUARANTINE,
            EvidenceBasis.CRYPTOGRAPHIC,
            "verification_failed",
        ),
        (
            ProvenanceKind.CONTENT_MISMATCH,
            PolicyKind.VIOLATION,
            ForensicKind.SUSPICIOUS,
            Action.REJECT,
            EvidenceBasis.CRYPTOGRAPHIC,
            "integrity_violation",
        ),
        (
            ProvenanceKind.UNTRUSTED_SIGNER,
            PolicyKind.VIOLATION,
            ForensicKind.SUSPICIOUS,
            Action.QUARANTINE,
            EvidenceBasis.CRYPTOGRAPHIC,
            "untrusted_signer",
        ),
        (
            ProvenanceKind.VALID,
            PolicyKind.VIOLATION,
            ForensicKind.SUSPICIOUS,
            Action.QUARANTINE,
            EvidenceBasis.CRYPTOGRAPHIC,
            "policy_violation",
        ),
        (
            ProvenanceKind.VALID,
            PolicyKind.COMPLIANT,
            ForensicKind.SUSPICIOUS,
            Action.ACCEPT_WITH_ADVISORY,
            EvidenceBasis.CRYPTOGRAPHIC,
            "verified_with_forensic_advisory",
        ),
        (
            ProvenanceKind.VALID,
            PolicyKind.COMPLIANT,
            ForensicKind.INCONCLUSIVE,
            Action.ACCEPT,
            EvidenceBasis.CRYPTOGRAPHIC,
            "verified",
        ),
        (
            ProvenanceKind.VALID_DERIVATION,
            PolicyKind.COMPLIANT,
            ForensicKind.NO_SUSPICION,
            Action.ACCEPT,
            EvidenceBasis.CRYPTOGRAPHIC,
            "verified_authorized_derivation",
        ),
        (
            ProvenanceKind.MISSING,
            PolicyKind.VIOLATION,
            ForensicKind.SUSPICIOUS,
            Action.QUARANTINE,
            EvidenceBasis.NONE,
            "missing_provenance_policy_violation",
        ),
        (
            ProvenanceKind.MISSING,
            PolicyKind.COMPLIANT,
            ForensicKind.SUSPICIOUS,
            Action.REVIEW_REQUIRED,
            EvidenceBasis.FORENSIC,
            "unverified_forensic_suspicion",
        ),
        (
            ProvenanceKind.MISSING,
            PolicyKind.COMPLIANT,
            ForensicKind.INCONCLUSIVE,
            Action.REVIEW_REQUIRED,
            EvidenceBasis.FORENSIC,
            "unverified_inconclusive",
        ),
        (
            ProvenanceKind.MISSING,
            PolicyKind.COMPLIANT,
            ForensicKind.NO_SUSPICION,
            Action.REVIEW_REQUIRED,
            EvidenceBasis.FORENSIC,
            "unverified_no_forensic_suspicion",
        ),
        (
            ProvenanceKind.MISSING,
            PolicyKind.COMPLIANT,
            ForensicKind.NOT_RUN,
            Action.REVIEW_REQUIRED,
            EvidenceBasis.NONE,
            "unverified_not_analyzed",
        ),
    ],
)
def test_table_row(
    pk: ProvenanceKind,
    pol: PolicyKind,
    fk: ForensicKind,
    action: Action,
    basis: EvidenceBasis,
    label: str,
) -> None:
    p = ProvenanceState(pk)
    policy = PolicyState(pol)
    forensic = ForensicState(fk)
    result = decide(p, policy, forensic)
    assert (result.action, result.basis, result.label) == (action, basis, label)
    assert (result.provenance, result.policy, result.forensic) == (p, policy, forensic)
    if label == "verified_with_forensic_advisory":
        assert (
            "valid signature proves only that content is unchanged since signing"
            in result.rationale
        )
    if pk is ProvenanceKind.MISSING:
        assert "not cryptographic evidence" in result.rationale


def test_exhaustive_state_combinations() -> None:
    for pk, pol, fk in product(ProvenanceKind, PolicyKind, ForensicKind):
        result = decide(ProvenanceState(pk), PolicyState(pol), ForensicState(fk))
        if pk is ProvenanceKind.MISSING:
            assert result.action not in (Action.ACCEPT, Action.REJECT)
        else:
            assert result.basis is EvidenceBasis.CRYPTOGRAPHIC
        if pk in (
            ProvenanceKind.MALFORMED,
            ProvenanceKind.SIGNATURE_INVALID,
            ProvenanceKind.REPLAYED,
        ):
            assert result.label == "verification_failed"
        if pk in (ProvenanceKind.VALID, ProvenanceKind.VALID_DERIVATION):
            if pol is PolicyKind.VIOLATION:
                assert result.label == "policy_violation"
            elif fk is ForensicKind.SUSPICIOUS:
                assert result.label == "verified_with_forensic_advisory"
