//! Versioned manifest schema and the byte representation used for signing.
#![deny(missing_docs)]
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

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
    /// Invalid hexadecimal encoding, length, key, or algorithm.
    #[error("malformed signature or key: {0}")]
    MalformedSignature(String),
    /// The identifier does not identify the public key.
    #[error("key identifier mismatch")]
    KeyIdMismatch,
    /// Signature does not authenticate the body.
    #[error("signature invalid")]
    SignatureInvalid,
    /// Operating system randomness was unavailable.
    #[error("randomness unavailable: {0}")]
    Random(String),
}
/// Ordered fields comprising the signed manifest body.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ManifestBody {
    /// Versioned schema identifier.
    pub schema: String,
    /// Unique manifest identifier.
    pub manifest_id: String,
    /// UTC creation timestamp.
    pub created_utc: String,
    /// Identifier of the signing key.
    pub signer_key_id: String,
    /// Hexadecimal Ed25519 public key.
    pub signer_public_key_hex: String,
    /// Role asserted by the signer.
    pub signer_role: String,
    /// Content canonicalization versions.
    pub canon: String,
    /// Subject described by this manifest.
    pub subject: Subject,
    /// DICOM modality covered by the signature.
    pub modality: String,
    /// Ordered series membership digest.
    pub series_structure_sha256: String,
    /// Objects in declared order.
    pub objects: Vec<ObjectEntry>,
    /// Parent manifest for an authorized derivation.
    pub parent_manifest_id: Option<String>,
    /// Authorized transformation description.
    pub derivation: Option<String>,
}
/// Subject covered by a manifest.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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
    /// Validate encodings, algorithm and key identifier, then verify strictly.
    pub fn verify_signature(&self) -> Result<(), ManifestError> {
        let pk = VerifyingKey::from_bytes(&decode::<32>(&self.body.signer_public_key_hex)?)
            .map_err(|e| ManifestError::MalformedSignature(e.to_string()))?;
        let signature = Signature::from_bytes(&decode::<64>(&self.signature_hex)?);
        if key_id_for(&pk) != self.body.signer_key_id {
            return Err(ManifestError::KeyIdMismatch);
        }
        if self.algorithm != "ed25519" {
            return Err(ManifestError::MalformedSignature(
                "unsupported algorithm".into(),
            ));
        }
        pk.verify_strict(&self.body.to_canonical_json()?, &signature)
            .map_err(|_| ManifestError::SignatureInvalid)
    }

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
                signer_public_key_hex: "00".repeat(32),
                signer_role: "acquisition".into(),
                canon: "test".into(),
                modality: "CT".into(),
                series_structure_sha256: "00".repeat(32),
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
/// Stable identifier from the first eight SHA-256 digest bytes.
pub fn key_id_for(vk: &VerifyingKey) -> String {
    format!(
        "ed25519:{}",
        &hex::encode(Sha256::digest(vk.as_bytes()))[..16]
    )
}
/// Secret signing seed and its public identity. Protect this file as a secret.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SecretKeyFile {
    /// Stable public key identifier.
    pub key_id: String,
    /// Signature algorithm, ed25519.
    pub algorithm: String,
    /// Public key in hexadecimal.
    pub public_key_hex: String,
    /// Private 32-byte seed in hexadecimal.
    pub secret_seed_hex: String,
}
/// Public verifying key suitable for distribution.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PublicKeyFile {
    /// Stable public key identifier.
    pub key_id: String,
    /// Signature algorithm, ed25519.
    pub algorithm: String,
    /// Public key in hexadecimal.
    pub public_key_hex: String,
}
fn decode<const N: usize>(value: &str) -> Result<[u8; N], ManifestError> {
    hex::decode(value)
        .map_err(|e| ManifestError::MalformedSignature(e.to_string()))?
        .try_into()
        .map_err(|_| ManifestError::MalformedSignature(format!("expected {N} bytes")))
}
/// Obtain a random 128-bit manifest identifier from operating system entropy.
pub fn random_manifest_id() -> Result<String, ManifestError> {
    let mut bytes = [0; 16];
    getrandom::fill(&mut bytes).map_err(|e| ManifestError::Random(e.to_string()))?;
    Ok(hex::encode(bytes))
}
/// Generate a fresh Ed25519 key pair using operating system entropy.
pub fn generate_keypair() -> Result<(SecretKeyFile, PublicKeyFile), ManifestError> {
    let mut seed = [0; 32];
    getrandom::fill(&mut seed).map_err(|e| ManifestError::Random(e.to_string()))?;
    let vk = SigningKey::from_bytes(&seed).verifying_key();
    let public = PublicKeyFile {
        key_id: key_id_for(&vk),
        algorithm: "ed25519".into(),
        public_key_hex: hex::encode(vk.as_bytes()),
    };
    let secret = SecretKeyFile {
        key_id: public.key_id.clone(),
        algorithm: public.algorithm.clone(),
        public_key_hex: public.public_key_hex.clone(),
        secret_seed_hex: hex::encode(seed),
    };
    Ok((secret, public))
}
/// Sign canonical bytes after validating the secret key and body identity.
pub fn sign(body: ManifestBody, key: &SecretKeyFile) -> Result<SignedManifest, ManifestError> {
    let sk = SigningKey::from_bytes(&decode::<32>(&key.secret_seed_hex)?);
    let vk = sk.verifying_key();
    if key.algorithm != "ed25519" {
        return Err(ManifestError::MalformedSignature(
            "unsupported key algorithm".into(),
        ));
    }
    if key_id_for(&vk) != key.key_id
        || hex::encode(vk.as_bytes()) != key.public_key_hex
        || body.signer_key_id != key.key_id
        || body.signer_public_key_hex != key.public_key_hex
    {
        return Err(ManifestError::KeyIdMismatch);
    }
    let signature_hex = hex::encode(sk.sign(&body.to_canonical_json()?).to_bytes());
    Ok(SignedManifest {
        body,
        signature_hex,
        algorithm: "ed25519".into(),
    })
}
#[cfg(test)]
mod signature_tests {
    use super::*;
    fn body(key: &SecretKeyFile) -> ManifestBody {
        ManifestBody {
            schema: SCHEMA_VERSION.into(),
            manifest_id: "m".into(),
            created_utc: "2026-11-22T00:00:00Z".into(),
            signer_key_id: key.key_id.clone(),
            signer_public_key_hex: key.public_key_hex.clone(),
            signer_role: "acquisition".into(),
            canon: "test".into(),
            subject: Subject {
                kind: SubjectKind::DicomSeries,
                study_uid: Some("2.25.1".into()),
                series_uid: Some("2.25.2".into()),
                source_ref: "test".into(),
            },
            modality: "CT".into(),
            series_structure_sha256: "00".repeat(32),
            objects: vec![],
            parent_manifest_id: None,
            derivation: None,
        }
    }
    #[test]
    fn sign_verify_roundtrip_and_every_body_field_is_signed() {
        let (key, public) = generate_keypair().unwrap();
        assert_eq!(key.key_id, public.key_id);
        let signed = sign(body(&key), &key).unwrap();
        assert_eq!(signed.signature_hex.len(), 128);
        signed.verify_signature().unwrap();
        let original = serde_json::to_value(&signed.body).unwrap();
        for field in [
            "schema",
            "manifest_id",
            "created_utc",
            "signer_role",
            "canon",
            "modality",
            "series_structure_sha256",
            "subject",
            "objects",
            "parent_manifest_id",
            "derivation",
        ] {
            let mut v = original.clone();
            match field {
                "subject" => v[field]["source_ref"] = "changed".into(),
                "objects" => {
                    v[field] = serde_json::json!([{"object_ref":"x","pixel_sha256":"a","metadata_sha256":"b","position_index":0}])
                }
                _ => v[field] = "changed".into(),
            };
            let mut m = signed.clone();
            m.body = serde_json::from_value(v).unwrap();
            assert!(
                matches!(m.verify_signature(), Err(ManifestError::SignatureInvalid)),
                "{field}"
            );
        }
        let mut m = signed.clone();
        m.body.signer_key_id = "wrong".into();
        assert!(matches!(
            m.verify_signature(),
            Err(ManifestError::KeyIdMismatch)
        ));
        m = signed;
        m.body.signer_public_key_hex =
            hex::encode(SigningKey::from_bytes(&[1; 32]).verifying_key().as_bytes());
        assert!(matches!(
            m.verify_signature(),
            Err(ManifestError::KeyIdMismatch)
        ));
    }
    #[test]
    fn unknown_fields_and_malformed_signature_rejected() {
        let (key, _) = generate_keypair().unwrap();
        let m = sign(body(&key), &key).unwrap();
        for path in ["root", "body", "subject"] {
            let mut v = serde_json::to_value(&m).unwrap();
            match path {
                "root" => v["extra"] = true.into(),
                "body" => v["body"]["extra"] = true.into(),
                _ => v["body"]["subject"]["extra"] = true.into(),
            };
            assert!(SignedManifest::from_json(&serde_json::to_vec(&v).unwrap()).is_err());
        }
        for value in ["xx".into(), "00".repeat(63)] {
            let mut m = m.clone();
            m.signature_hex = value;
            assert!(matches!(
                m.verify_signature(),
                Err(ManifestError::MalformedSignature(_))
            ));
        }
        let mut bad = m.clone();
        bad.algorithm = "other".into();
        assert!(matches!(
            bad.verify_signature(),
            Err(ManifestError::MalformedSignature(_))
        ));
        let mut bad = m;
        bad.body.signer_public_key_hex = "00".into();
        assert!(matches!(
            bad.verify_signature(),
            Err(ManifestError::MalformedSignature(_))
        ));
    }
    #[test]
    fn stable_key_id_and_signing_identity_checks() {
        let vk = SigningKey::from_bytes(&[0; 32]).verifying_key();
        assert_eq!(key_id_for(&vk), "ed25519:139e3940e64b5491");
        let (key, _) = generate_keypair().unwrap();
        let mut b = body(&key);
        b.signer_key_id = "wrong".into();
        assert!(matches!(sign(b, &key), Err(ManifestError::KeyIdMismatch)));
        let mut wrong = key.clone();
        wrong.public_key_hex = "00".repeat(32);
        assert!(matches!(
            sign(body(&wrong), &wrong),
            Err(ManifestError::KeyIdMismatch)
        ));
        let id = random_manifest_id().unwrap();
        assert_eq!(id.len(), 32);
        assert!(hex::decode(id).is_ok());
    }
}
