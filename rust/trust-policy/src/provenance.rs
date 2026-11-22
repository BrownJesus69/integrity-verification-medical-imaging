//! Trust store loading and ordered provenance evaluation.
use crate::{ContentMismatch, HashComponent, PolicyState, ProvenanceState};
use chrono::{DateTime, Duration, Utc};
use manifest::{ManifestError, ObjectEntry, SignedManifest, Subject, SubjectKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Trust store schema version.
pub const TRUST_STORE_VERSION: &str = "medtamper.truststore/0.1";
/// Errors loading trust policy.
#[derive(Debug, thiserror::Error)]
pub enum TrustStoreError {
    /// Invalid trust store JSON.
    #[error("trust store JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Unsupported schema.
    #[error("unsupported trust store version: {0}")]
    Version(String),
}
/// Versioned local trust policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrustStore {
    /// Schema identifier.
    pub version: String,
    /// Whether missing provenance violates policy.
    pub require_manifest: bool,
    /// Permitted derivation names.
    pub allowed_derivations: Vec<String>,
    /// Locally trusted public keys.
    pub keys: Vec<TrustedKey>,
}
impl TrustStore {
    /// Parse a store, rejecting unknown fields and versions.
    pub fn from_json(bytes: &[u8]) -> Result<Self, TrustStoreError> {
        let value: Self = serde_json::from_slice(bytes)?;
        if value.version != TRUST_STORE_VERSION {
            return Err(TrustStoreError::Version(value.version));
        }
        Ok(value)
    }
}
/// Public key authorization and current validity interval (inclusive).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrustedKey {
    /// Stable key identifier.
    pub key_id: String,
    /// Public key in hexadecimal.
    pub public_key_hex: String,
    /// Authorized signer roles.
    pub roles: Vec<String>,
    /// Authorized modalities.
    pub modalities: Vec<String>,
    /// Inclusive validity start.
    pub not_before: DateTime<Utc>,
    /// Inclusive validity end, or no expiration.
    pub not_after: Option<DateTime<Utc>>,
    /// Whether this key has been revoked.
    pub revoked: bool,
}
/// Neutral summary supplied by a content canonicalizer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentSummary {
    /// Canonicalization identifier that produced these digests.
    pub canon: String,
    /// Kind of content; must match the manifest subject kind.
    pub kind: SubjectKind,
    /// Study identifier (DICOM only).
    pub study_uid: Option<String>,
    /// Series identifier (DICOM only).
    pub series_uid: Option<String>,
    /// Case identifier (NIfTI only); binds the manifest `subject.source_ref`.
    pub case_id: Option<String>,
    /// Intrinsic modality when the format records one (DICOM); `None` for NIfTI,
    /// whose modality is only the signer's declaration.
    pub modality: Option<String>,
    /// Ordered membership digest.
    pub series_structure_sha256: String,
    /// Content object digests, retaining duplicate references.
    pub objects: Vec<ObjectEntry>,
}
fn malformed(reason: impl ToString) -> ProvenanceState {
    ProvenanceState::Malformed {
        reason: reason.to_string(),
    }
}
fn authenticate<'a>(
    bytes: &[u8],
    store: &'a TrustStore,
    now: DateTime<Utc>,
) -> Result<(SignedManifest, &'a TrustedKey, DateTime<Utc>), ProvenanceState> {
    let m = SignedManifest::from_json(bytes).map_err(malformed)?;
    let created = DateTime::parse_from_rfc3339(&m.body.created_utc)
        .map_err(malformed)?
        .with_timezone(&Utc);
    if let Err(e) = m.verify_signature() {
        return Err(match e {
            ManifestError::MalformedSignature(_) | ManifestError::KeyIdMismatch => malformed(e),
            _ => ProvenanceState::SignatureInvalid,
        });
    }
    let key = store.keys.iter().find(|k| {
        k.key_id == m.body.signer_key_id
            && k.public_key_hex
                .eq_ignore_ascii_case(&m.body.signer_public_key_hex)
            && !k.revoked
            && now >= k.not_before
            && k.not_after.is_none_or(|end| now <= end)
    });
    match key {
        Some(k) => Ok((m, k, created)),
        None => Err(ProvenanceState::UntrustedSigner {
            key_id: m.body.signer_key_id,
        }),
    }
}
fn violation(rule: &str) -> PolicyState {
    PolicyState::Violation { rule: rule.into() }
}
fn policy(
    m: &SignedManifest,
    key: &TrustedKey,
    store: &TrustStore,
    parent: Option<&SignedManifest>,
) -> PolicyState {
    let b = &m.body;
    let derived = b.parent_manifest_id.is_some();
    if !key.roles.contains(&b.signer_role)
        || if derived {
            b.signer_role != "derivation"
        } else {
            !["acquisition", "archive"].contains(&b.signer_role.as_str())
        }
    {
        return violation("signer_role_not_authorized");
    }
    if !key.modalities.contains(&b.modality) {
        return violation("modality_not_authorized");
    }
    if derived {
        if !b
            .derivation
            .as_ref()
            .is_some_and(|d| store.allowed_derivations.contains(d))
        {
            return violation("derivation_not_allowed");
        }
        if b.derivation.as_deref() == Some("lossless-transcode") {
            if let Some(parent) = parent {
                let same = b.objects.len() == parent.body.objects.len()
                    && b.objects.iter().all(|o| {
                        parent
                            .body
                            .objects
                            .iter()
                            .filter(|p| {
                                p.object_ref == o.object_ref
                                    && p.pixel_sha256 == o.pixel_sha256
                                    && p.metadata_sha256 == o.metadata_sha256
                            })
                            .count()
                            == 1
                    });
                if !same {
                    return violation("derivation_altered_content");
                }
            }
        }
    }
    PolicyState::Compliant
}
/// Subject binding: DICOM manifests bind Study/Series Instance UIDs; NIfTI manifests,
/// which have no intrinsic identifiers, bind `source_ref` to the case identifier.
fn binding_mismatch(subject: &Subject, content: &ContentSummary) -> Option<&'static str> {
    match subject.kind {
        SubjectKind::DicomSeries => (subject.study_uid != content.study_uid
            || subject.series_uid != content.series_uid
            || content.study_uid.is_none())
        .then_some("study/series identifier mismatch"),
        SubjectKind::NiftiVolume => (content.case_id.as_deref() != Some(&subject.source_ref))
            .then_some("case identifier mismatch"),
    }
}
/// Mark the members of one longest strictly increasing subsequence (O(n log n)).
fn in_longest_increasing_run(values: &[u32]) -> Vec<bool> {
    let mut tails: Vec<usize> = Vec::new(); // index of the smallest tail for each length
    let mut prev = vec![usize::MAX; values.len()];
    for i in 0..values.len() {
        let len = tails.partition_point(|&t| values[t] < values[i]);
        if len > 0 {
            prev[i] = tails[len - 1];
        }
        if len == tails.len() {
            tails.push(i);
        } else {
            tails[len] = i;
        }
    }
    let mut keep = vec![false; values.len()];
    let mut cur = tails.last().copied();
    while let Some(i) = cur {
        keep[i] = true;
        cur = (prev[i] != usize::MAX).then_some(prev[i]);
    }
    keep
}
fn compare(m: &SignedManifest, content: &ContentSummary) -> Vec<ContentMismatch> {
    let mut actual: BTreeMap<&str, Vec<&ObjectEntry>> = BTreeMap::new();
    let mut expected: BTreeMap<&str, Vec<&ObjectEntry>> = BTreeMap::new();
    for o in &content.objects {
        actual.entry(&o.object_ref).or_default().push(o);
    }
    for o in &m.body.objects {
        expected.entry(&o.object_ref).or_default().push(o);
    }
    let mut out = Vec::new();
    let mut add = |id: &str, component| {
        out.push(ContentMismatch {
            object_ref: id.into(),
            component,
        })
    };
    for (id, objects) in &expected {
        match actual.get(id) {
            None => add(id, HashComponent::SeriesStructure),
            Some(a) => {
                if a.len() != 1 || objects.len() != 1 {
                    add(id, HashComponent::SeriesStructure);
                }
                let a = a[0];
                let e = objects[0];
                if a.pixel_sha256 != e.pixel_sha256 {
                    add(id, HashComponent::Pixel);
                }
                if a.metadata_sha256 != e.metadata_sha256 {
                    add(id, HashComponent::Metadata);
                }
            }
        }
    }
    for id in actual.keys() {
        if !expected.contains_key(id) {
            add(id, HashComponent::SeriesStructure);
        }
    }
    // Ordering is judged relative to the other surviving objects, not by absolute
    // index: deleting or inserting one slice shifts every later index, and flagging
    // all of them would mislocalize the change. Objects outside the longest run that
    // kept its relative order form a minimal set of moved objects.
    let mut common: Vec<(&str, u32, u32)> = expected
        .iter()
        .filter_map(|(id, e)| match actual.get(id) {
            Some(a) if a.len() == 1 && e.len() == 1 => {
                Some((*id, e[0].position_index, a[0].position_index))
            }
            _ => None,
        })
        .collect();
    common.sort_by_key(|c| c.1);
    let kept = in_longest_increasing_run(&common.iter().map(|c| c.2).collect::<Vec<_>>());
    for (c, keep) in common.iter().zip(kept) {
        if !keep {
            add(c.0, HashComponent::SeriesStructure);
        }
    }
    if out.is_empty() && m.body.series_structure_sha256 != content.series_structure_sha256 {
        out.push(ContentMismatch {
            object_ref: "series".into(),
            component: HashComponent::SeriesStructure,
        });
    }
    out.sort_by(|a, b| {
        a.object_ref
            .cmp(&b.object_ref)
            .then(a.component.cmp(&b.component))
    });
    out.dedup();
    out
}
/// Evaluate missing, malformed, signature, trust, replay, content and parent checks
/// in that exact order. Earlier failures win; policy is assessed independently
/// once content comparison is reached. Parent authentication covers schema,
/// timestamp parsing, signature and current trust, without recursive ancestry.
pub fn evaluate_provenance(
    manifest_json: Option<&[u8]>,
    parent_json: Option<&[u8]>,
    content: &ContentSummary,
    store: &TrustStore,
    now: DateTime<Utc>,
) -> (ProvenanceState, PolicyState) {
    let Some(bytes) = manifest_json else {
        return (
            ProvenanceState::Missing,
            if store.require_manifest {
                violation("manifest_required")
            } else {
                PolicyState::Compliant
            },
        );
    };
    let (m, key, created) = match authenticate(bytes, store, now) {
        Ok(v) => v,
        Err(p) => return (p, PolicyState::Compliant),
    };
    // Digests from a different canonicalization are not comparable: reporting them as a
    // content mismatch would be a false integrity-violation claim, so fail as malformed.
    if m.body.canon != content.canon {
        return (
            malformed(format!(
                "unsupported canonicalization {:?}; verifier uses {:?}",
                m.body.canon, content.canon
            )),
            PolicyState::Compliant,
        );
    }
    if m.body.subject.kind != content.kind {
        return (malformed("subject kind mismatch"), PolicyState::Compliant);
    }
    if content
        .modality
        .as_deref()
        .is_some_and(|actual| actual != m.body.modality)
    {
        return (
            malformed("declared modality does not match content"),
            PolicyState::Compliant,
        );
    }
    if created.signed_duration_since(now) > Duration::minutes(5) {
        return (
            ProvenanceState::Replayed {
                reason: "manifest created in the future".into(),
            },
            PolicyState::Compliant,
        );
    }
    if let Some(reason) = binding_mismatch(&m.body.subject, content) {
        return (
            ProvenanceState::Replayed {
                reason: reason.into(),
            },
            PolicyState::Compliant,
        );
    }
    let pol = policy(&m, key, store, None);
    let mismatches = compare(&m, content);
    if !mismatches.is_empty() {
        return (ProvenanceState::ContentMismatch { mismatches }, pol);
    }
    if let Some(id) = &m.body.parent_manifest_id {
        let Some(bytes) = parent_json else {
            return (
                malformed("parent manifest not supplied"),
                PolicyState::Compliant,
            );
        };
        let (parent, _, _) = match authenticate(bytes, store, now) {
            Ok(v) => v,
            Err(p) => return (p, PolicyState::Compliant),
        };
        if parent.body.manifest_id != *id {
            return (
                malformed("parent manifest identifier mismatch"),
                PolicyState::Compliant,
            );
        }
        if parent.body.subject.kind != m.body.subject.kind
            || binding_mismatch(&parent.body.subject, content).is_some()
        {
            return (
                ProvenanceState::Replayed {
                    reason: "parent subject mismatch".into(),
                },
                PolicyState::Compliant,
            );
        }
        let pol = policy(&m, key, store, Some(&parent));
        return (
            ProvenanceState::ValidDerivation {
                parent_manifest_id: id.clone(),
                transform: m.body.derivation.clone().unwrap_or_default(),
            },
            pol,
        );
    }
    (ProvenanceState::Valid, pol)
}
#[cfg(test)]
mod tests;
