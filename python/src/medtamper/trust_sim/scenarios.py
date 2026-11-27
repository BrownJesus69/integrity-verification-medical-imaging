"""Pure expectation table and deliberately invalid manifest construction."""

import copy
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

SCENARIOS = (
    "source_signed",
    "stripped",
    "stripped_required",
    "malformed",
    "forged_manifest",
    "foreign_signer",
    "expired_signer",
    "replayed",
    "unauthorized_modality",
    "signed_after_tamper",
    "lossless_derivation",
)


@dataclass(frozen=True)
class Expected:
    """Four independently compared outcomes from the specification."""

    provenance: str
    policy_rule: str | None
    label: str
    exit_code: int


BINDING_TAGS = frozenset({"StudyInstanceUID", "SeriesInstanceUID"})


def binding_changed(recipe: dict[str, Any]) -> bool:
    """Whether the recipe rewrote an identifier that DICOM manifests bind to.

    Derived from the recipe only. NIfTI binding is the staged file name (the case id),
    which the simulation never changes.
    """
    return recipe["dataset"] == "lidc" and any(
        change.get("tag") in BINDING_TAGS for change in recipe["effects"]["meta_changes"]
    )


def expected(is_clean: bool, scenario: str, rebound: bool = False) -> Expected:
    """Return the specification's outcome without consulting observed content.

    ``rebound`` marks tampered content whose binding identifiers were rewritten. The
    verifier checks subject binding before content (architecture section 2.1), so a
    manifest bound to the original identifiers, or a derivation whose parent is, is
    ``Replayed``: no content comparison and no localization take place.
    """
    if rebound and not is_clean and scenario in ("source_signed", "lossless_derivation"):
        return Expected("Replayed", None, "verification_failed", 20)
    table = {
        "source_signed": Expected("Valid", None, "verified", 0)
        if is_clean
        else Expected("ContentMismatch", None, "integrity_violation", 30),
        "stripped": Expected("Missing", None, "unverified_not_analyzed", 10),
        "stripped_required": Expected(
            "Missing", "manifest_required", "missing_provenance_policy_violation", 20
        ),
        "malformed": Expected("Malformed", None, "verification_failed", 20),
        "forged_manifest": Expected("SignatureInvalid", None, "verification_failed", 20),
        "foreign_signer": Expected("UntrustedSigner", None, "untrusted_signer", 20),
        "expired_signer": Expected("UntrustedSigner", None, "untrusted_signer", 20),
        "replayed": Expected("Replayed", None, "verification_failed", 20),
        "unauthorized_modality": Expected(
            "Valid", "modality_not_authorized", "policy_violation", 20
        ),
        "signed_after_tamper": Expected("Valid", None, "verified", 0),
        "lossless_derivation": Expected(
            "ValidDerivation", None, "verified_authorized_derivation", 0
        )
        if is_clean
        else Expected("ValidDerivation", "derivation_altered_content", "policy_violation", 20),
    }
    return table[scenario]


def truncate_manifest(raw: bytes) -> bytes:
    """Keep exactly the first half of the serialized source manifest."""
    return raw[: len(raw) // 2]


def forge_manifest(raw: bytes, digest: dict[str, Any], is_clean: bool) -> bytes:
    """Replace signed digests without re-signing, forcing even a clean body to differ."""
    manifest = copy.deepcopy(json.loads(raw))
    body = manifest["body"]
    body["series_structure_sha256"] = digest["series_structure_sha256"]
    fields = ("object_ref", "pixel_sha256", "metadata_sha256", "position_index")
    body["objects"] = [{key: obj[key] for key in fields} for obj in digest["instances"]]
    if is_clean:
        created = datetime.fromisoformat(body["created_utc"])
        body["created_utc"] = (created - timedelta(seconds=1)).isoformat().replace("+00:00", "Z")
    return json.dumps(manifest).encode()
