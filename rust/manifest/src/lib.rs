//! Versioned manifest schema and the byte representation used for signing.
#![deny(missing_docs)]
use serde::{Deserialize, Serialize};

/// Supported manifest schema identifier.
pub const SCHEMA_VERSION: &str = "medtamper.manifest/0.1";
/// Failures while encoding or loading manifest documents.
#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    /// Invalid JSON or a value that cannot be represented as JSON.
    #[error("manifest JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// The manifest uses an unsupported schema version.
    #[error("unsupported manifest schema: {0}")]
    UnsupportedSchema(String),
}
/// Ordered fields comprising the signed manifest body.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ManifestBody {
    /// Versioned schema identifier.
    pub schema: String,
    /// Unique manifest identifier.
    pub manifest_id: String,
    /// UTC creation timestamp.
    pub created_utc: String,
    /// Identifier of the signing key.
    pub signer_key_id: String,
    /// Subject described by this manifest.
    pub subject: Subject,
    /// Objects in declared order.
    pub objects: Vec<ObjectEntry>,
    /// Parent manifest for an authorized derivation.
    pub parent_manifest_id: Option<String>,
    /// Authorized transformation description.
    pub derivation: Option<String>,
}
/// Subject covered by a manifest.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct Subject {
    /// Subject format.
    pub kind: SubjectKind,
    /// DICOM study identifier, when applicable.
    pub study_uid: Option<String>,
    /// DICOM series identifier, when applicable.
    pub series_uid: Option<String>,
    /// Reference to the source subject.
    pub source_ref: String,
}
/// Supported subject formats.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub enum SubjectKind {
    /// Ordered DICOM series.
    DicomSeries,
    /// NIfTI volume.
    NiftiVolume,
}
/// Digests and position of an object in the subject.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ObjectEntry {
    /// Object reference.
    pub object_ref: String,
    /// Hexadecimal SHA-256 of pixel content.
    pub pixel_sha256: String,
    /// Hexadecimal SHA-256 of canonical metadata.
    pub metadata_sha256: String,
    /// Position within the declared subject.
    pub position_index: u32,
}
/// Manifest body and detached signature representation; loading does not verify it.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct SignedManifest {
    /// Signed manifest body.
    pub body: ManifestBody,
    /// Signature encoded as hexadecimal.
    pub signature_hex: String,
    /// Signing algorithm identifier.
    pub algorithm: String,
}
impl ManifestBody {
    /// Return the byte string that will be signed: compact JSON in declared struct
    /// field order. This format is schema-specific, not a general JSON canonicalizer.
    pub fn to_canonical_json(&self) -> Result<Vec<u8>, ManifestError> {
        Ok(serde_json::to_vec(self)?)
    }
}
impl SignedManifest {
    /// Parse JSON and reject unsupported schema versions, without verifying signatures.
    pub fn from_json(input: &[u8]) -> Result<Self, ManifestError> {
        let manifest: Self = serde_json::from_slice(input)?;
        if manifest.body.schema != SCHEMA_VERSION {
            return Err(ManifestError::UnsupportedSchema(manifest.body.schema));
        }
        Ok(manifest)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> SignedManifest {
        SignedManifest {
            body: ManifestBody {
                schema: SCHEMA_VERSION.into(),
                manifest_id: "manifest-1".into(),
                created_utc: "2026-11-22T00:00:00Z".into(),
                signer_key_id: "key-1".into(),
                subject: Subject {
                    kind: SubjectKind::DicomSeries,
                    study_uid: Some("1.2.3".into()),
                    series_uid: Some("1.2.3.4".into()),
                    source_ref: "study/series".into(),
                },
                objects: vec![ObjectEntry {
                    object_ref: "slice-1".into(),
                    pixel_sha256: hex::encode([0_u8; 32]),
                    metadata_sha256: hex::encode([1_u8; 32]),
                    position_index: 0,
                }],
                parent_manifest_id: None,
                derivation: None,
            },
            signature_hex: "00".into(),
            algorithm: "test-only".into(),
        }
    }
    #[test]
    fn round_trip() {
        let value = sample();
        assert_eq!(
            SignedManifest::from_json(&serde_json::to_vec(&value).unwrap()).unwrap(),
            value
        );
    }
    #[test]
    fn unknown_schema_rejected() {
        let mut value = sample();
        value.body.schema = "unknown".into();
        assert!(
            matches!(SignedManifest::from_json(&serde_json::to_vec(&value).unwrap()), Err(ManifestError::UnsupportedSchema(version)) if version == "unknown")
        );
    }
    #[test]
    fn canonical_json_is_byte_stable() {
        let body = sample().body;
        let first = body.to_canonical_json().unwrap();
        assert_eq!(first, body.to_canonical_json().unwrap());
        assert!(first.starts_with(br#"{"schema":"medtamper.manifest/0.1","manifest_id":"#));
        assert!(!first.contains(&b'\n'));
    }
}
