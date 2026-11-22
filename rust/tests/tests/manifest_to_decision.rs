//! Cross-crate contract: a manifest the loader rejects can only lead to a
//! verification-failure decision, never to acceptance or to the missing state.

use manifest::{ManifestBody, ObjectEntry, SignedManifest, Subject, SubjectKind, SCHEMA_VERSION};
use trust_policy::{decide, Action, EvidenceBasis, ForensicState, PolicyState, ProvenanceState};

fn manifest_with_schema(schema: &str) -> Vec<u8> {
    let m = SignedManifest {
        body: ManifestBody {
            schema: schema.into(),
            manifest_id: "m-1".into(),
            created_utc: "2026-11-22T00:00:00Z".into(),
            signer_key_id: "k-1".into(),
            signer_public_key_hex: "00".repeat(32),
            signer_role: "acquisition".into(),
            canon: "test".into(),
            modality: "CT".into(),
            series_structure_sha256: "00".repeat(32),
            subject: Subject {
                kind: SubjectKind::NiftiVolume,
                study_uid: None,
                series_uid: None,
                source_ref: "synthetic".into(),
            },
            objects: vec![ObjectEntry {
                object_ref: "vol".into(),
                pixel_sha256: "00".repeat(32),
                metadata_sha256: "11".repeat(32),
                position_index: 0,
            }],
            parent_manifest_id: None,
            derivation: None,
        },
        signature_hex: String::new(),
        algorithm: "ed25519".into(),
    };
    serde_json::to_vec(&m).expect("serializable")
}

fn provenance_from_load(bytes: &[u8]) -> Option<ProvenanceState> {
    match SignedManifest::from_json(bytes) {
        Ok(_) => None, // signature verification is Phase 1; nothing is concluded here
        Err(e) => Some(ProvenanceState::Malformed {
            reason: e.to_string(),
        }),
    }
}

#[test]
fn unsupported_schema_yields_verification_failed() {
    let p = provenance_from_load(&manifest_with_schema("medtamper.manifest/9.9"))
        .expect("unsupported schema must be rejected");
    for f in [
        ForensicState::NotRun,
        ForensicState::NoSuspicion { score: 0.01 },
    ] {
        let d = decide(&p, &PolicyState::Compliant, &f);
        assert_eq!(d.action, Action::Quarantine);
        assert_eq!(d.basis, EvidenceBasis::Cryptographic);
        assert_eq!(d.label, "verification_failed");
    }
}

#[test]
fn truncated_manifest_yields_verification_failed() {
    let bytes = manifest_with_schema(SCHEMA_VERSION);
    let p = provenance_from_load(&bytes[..bytes.len() / 2]).expect("truncated JSON must fail");
    let d = decide(&p, &PolicyState::Compliant, &ForensicState::NotRun);
    assert_eq!(d.label, "verification_failed");
}

#[test]
fn supported_schema_loads() {
    assert!(provenance_from_load(&manifest_with_schema(SCHEMA_VERSION)).is_none());
}
