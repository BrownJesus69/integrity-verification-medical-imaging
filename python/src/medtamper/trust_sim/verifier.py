"""Strict subprocess boundary for the authoritative verifier."""

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medtamper import trust
from medtamper.trust_sim import TrustSimError


def parse_states(value: dict[str, Any]) -> tuple[trust.ProvenanceState, trust.PolicyState]:
    """Decode the Rust externally tagged enums, rejecting malformed decisions."""
    p = value["provenance"]
    if isinstance(p, str):
        kind, details = trust.ProvenanceKind(p), {}
        if kind not in (
            trust.ProvenanceKind.MISSING,
            trust.ProvenanceKind.VALID,
            trust.ProvenanceKind.SIGNATURE_INVALID,
        ):
            raise ValueError("Provenance variant requires details")
    else:
        if not isinstance(p, dict) or len(p) != 1:
            raise ValueError("Invalid provenance enum")
        name, details = next(iter(p.items()))
        kind = trust.ProvenanceKind(name)
        if not isinstance(details, dict):
            raise ValueError("Invalid provenance details")
        required = {
            trust.ProvenanceKind.MALFORMED: ("reason",),
            trust.ProvenanceKind.REPLAYED: ("reason",),
            trust.ProvenanceKind.UNTRUSTED_SIGNER: ("key_id",),
            trust.ProvenanceKind.VALID_DERIVATION: ("parent_manifest_id", "transform"),
            trust.ProvenanceKind.CONTENT_MISMATCH: ("mismatches",),
        }
        if kind not in required or set(details) != set(required[kind]):
            raise ValueError("Invalid provenance detail fields")
        for key in required[kind]:
            if key == "mismatches":
                if not isinstance(details[key], list) or not details[key]:
                    raise ValueError("ContentMismatch requires mismatches")
            elif not isinstance(details[key], str):
                raise ValueError("Provenance details must be strings")
    mismatches = tuple(
        trust.ContentMismatch(m["object_ref"], trust.HashComponent(m["component"]))
        for m in details.get("mismatches", [])
    )
    provenance = trust.ProvenanceState(
        kind,
        details.get("reason"),
        details.get("key_id"),
        mismatches,
        details.get("parent_manifest_id"),
        details.get("transform"),
    )
    pol = value["policy"]
    if pol == "Compliant":
        policy = trust.PolicyState(trust.PolicyKind.COMPLIANT)
    else:
        if not isinstance(pol, dict) or set(pol) != {"Violation"}:
            raise ValueError("Invalid policy enum")
        rule = pol["Violation"]["rule"]
        if not isinstance(rule, str) or not rule:
            raise ValueError("Invalid policy rule")
        policy = trust.PolicyState(trust.PolicyKind.VIOLATION, rule)
    trust.Action(value["action"])
    trust.EvidenceBasis(value["basis"])
    if not isinstance(value["label"], str) or value["forensic"] != "NotRun":
        raise ValueError("Invalid decision label or forensic state")
    return provenance, policy


@dataclass(frozen=True)
class Observation:
    """Parsed decision plus actual subprocess status and elapsed wall time."""

    decision: dict[str, Any]
    provenance: trust.ProvenanceState
    policy: trust.PolicyState
    exit_code: int
    seconds: float


class Verifier:
    """Invoke the executable without a shell or any silent failure fallback."""

    def __init__(self, binary: Path) -> None:
        self.binary = binary

    def call(
        self, args: list[str | Path], context: str, verify: bool = False
    ) -> tuple[str, int, float]:
        """Run one command, accepting disposition exits only for verification."""
        start = time.perf_counter()
        try:
            result = subprocess.run(
                [str(self.binary), *map(str, args)], capture_output=True, text=True, check=False
            )
        except OSError as exc:
            raise TrustSimError(f"{context}: cannot execute verifier: {exc}") from exc
        elapsed = time.perf_counter() - start
        if result.returncode not in ((0, 10, 20, 30) if verify else (0,)):
            raise TrustSimError(
                f"{context}: verifier exit {result.returncode}; stderr={result.stderr!r}; "
                f"stdout={result.stdout!r}"
            )
        return result.stdout, result.returncode, elapsed

    def json(self, args: list[str | Path], context: str) -> dict[str, Any]:
        """Run a successful command returning a JSON object."""
        raw, _, _ = self.call(args, context)
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("Expected an object")
            return value
        except (ValueError, TypeError) as exc:
            raise TrustSimError(f"{context}: invalid JSON stdout: {raw!r}") from exc

    def verify(self, args: list[str | Path], context: str) -> Observation:
        """Measure and decode one verify; exit 3 is always an operational error."""
        raw, code, elapsed = self.call(["verify", *args], context, verify=True)
        try:
            decision = json.loads(raw)
            provenance, policy = parse_states(decision)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise TrustSimError(f"{context}: invalid decision stdout: {raw!r}") from exc
        return Observation(decision, provenance, policy, code, elapsed)
