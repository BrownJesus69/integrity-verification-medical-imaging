use super::*;
use manifest::{
    generate_keypair, sign, ManifestBody, SecretKeyFile, Subject, SubjectKind, SCHEMA_VERSION,
};
struct Fixture {
    key: SecretKeyFile,
    body: ManifestBody,
    content: ContentSummary,
    store: TrustStore,
    now: DateTime<Utc>,
}
impl Fixture {
    fn new() -> Self {
        let (key, _) = generate_keypair().unwrap();
        let now = DateTime::parse_from_rfc3339("2026-11-22T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let objects = vec![ObjectEntry {
            object_ref: "slice".into(),
            pixel_sha256: "11".repeat(32),
            metadata_sha256: "22".repeat(32),
            position_index: 0,
        }];
        let content = ContentSummary {
            canon: "test".into(),
            kind: SubjectKind::DicomSeries,
            study_uid: Some("2.25.1".into()),
            series_uid: Some("2.25.2".into()),
            case_id: None,
            modality: Some("CT".into()),
            series_structure_sha256: "33".repeat(32),
            objects: objects.clone(),
        };
        let body = ManifestBody {
            schema: SCHEMA_VERSION.into(),
            manifest_id: "original".into(),
            created_utc: now.to_rfc3339(),
            signer_key_id: key.key_id.clone(),
            signer_public_key_hex: key.public_key_hex.clone(),
            signer_role: "acquisition".into(),
            canon: "test".into(),
            subject: Subject {
                kind: SubjectKind::DicomSeries,
                study_uid: content.study_uid.clone(),
                series_uid: content.series_uid.clone(),
                source_ref: "test".into(),
            },
            modality: "CT".into(),
            series_structure_sha256: content.series_structure_sha256.clone(),
            objects,
            parent_manifest_id: None,
            derivation: None,
        };
        let store = TrustStore {
            version: TRUST_STORE_VERSION.into(),
            require_manifest: false,
            allowed_derivations: vec!["lossless-transcode".into()],
            keys: vec![TrustedKey {
                key_id: key.key_id.clone(),
                public_key_hex: key.public_key_hex.clone(),
                roles: vec!["acquisition".into(), "archive".into(), "derivation".into()],
                modalities: vec!["CT".into()],
                not_before: now - Duration::days(1),
                not_after: Some(now + Duration::days(1)),
                revoked: false,
            }],
        };
        Self {
            key,
            body,
            content,
            store,
            now,
        }
    }
    fn bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&sign(self.body.clone(), &self.key).unwrap()).unwrap()
    }
    fn eval(&self) -> (ProvenanceState, PolicyState) {
        evaluate_provenance(
            Some(&self.bytes()),
            None,
            &self.content,
            &self.store,
            self.now,
        )
    }
    fn parent_eval(&self, parent: Option<&[u8]>) -> (ProvenanceState, PolicyState) {
        evaluate_provenance(
            Some(&self.bytes()),
            parent,
            &self.content,
            &self.store,
            self.now,
        )
    }
}
#[test]
fn missing_optional_and_required() {
    let mut f = Fixture::new();
    assert_eq!(
        evaluate_provenance(None, None, &f.content, &f.store, f.now),
        (ProvenanceState::Missing, PolicyState::Compliant)
    );
    f.store.require_manifest = true;
    assert_eq!(
        evaluate_provenance(None, None, &f.content, &f.store, f.now),
        (ProvenanceState::Missing, violation("manifest_required"))
    );
}
#[test]
fn valid_and_malformed_inputs() {
    let mut f = Fixture::new();
    assert_eq!(f.eval(), (ProvenanceState::Valid, PolicyState::Compliant));
    for bytes in [
        b"{".to_vec(),
        {
            let mut m = sign(f.body.clone(), &f.key).unwrap();
            m.body.schema = "unknown".into();
            serde_json::to_vec(&m).unwrap()
        },
        {
            let mut m = sign(f.body.clone(), &f.key).unwrap();
            m.signature_hex = "gg".into();
            serde_json::to_vec(&m).unwrap()
        },
        {
            let mut m = sign(f.body.clone(), &f.key).unwrap();
            m.body.signer_key_id = "wrong".into();
            serde_json::to_vec(&m).unwrap()
        },
    ] {
        assert!(matches!(
            evaluate_provenance(Some(&bytes), None, &f.content, &f.store, f.now),
            (ProvenanceState::Malformed { .. }, PolicyState::Compliant)
        ));
    }
    f.body.created_utc = "bad date".into();
    assert!(matches!(f.eval().0, ProvenanceState::Malformed { .. }));
}
#[test]
fn signature_invalid_precedes_untrusted() {
    let mut f = Fixture::new();
    let mut m = sign(f.body.clone(), &f.key).unwrap();
    m.body.manifest_id.push('x');
    f.store.keys.clear();
    assert_eq!(
        evaluate_provenance(
            Some(&serde_json::to_vec(&m).unwrap()),
            None,
            &f.content,
            &f.store,
            f.now
        ),
        (ProvenanceState::SignatureInvalid, PolicyState::Compliant)
    );
}
#[test]
fn untrusted_absent_mismatched_revoked_and_time_bounds() {
    for case in 0..5 {
        let mut f = Fixture::new();
        match case {
            0 => f.store.keys.clear(),
            1 => f.store.keys[0].public_key_hex = "00".repeat(32),
            2 => f.store.keys[0].revoked = true,
            3 => f.store.keys[0].not_before = f.now + Duration::seconds(1),
            _ => f.store.keys[0].not_after = Some(f.now - Duration::seconds(1)),
        };
        assert_eq!(
            f.eval(),
            (
                ProvenanceState::UntrustedSigner {
                    key_id: f.key.key_id
                },
                PolicyState::Compliant
            )
        );
    }
    let mut f = Fixture::new();
    f.store.keys[0].not_before = f.now;
    f.store.keys[0].not_after = Some(f.now);
    assert_eq!(f.eval().0, ProvenanceState::Valid);
}
#[test]
fn replay_subject_and_future_boundary() {
    let mut f = Fixture::new();
    f.body.created_utc = (f.now + Duration::minutes(5)).to_rfc3339();
    assert_eq!(f.eval().0, ProvenanceState::Valid);
    f.body.created_utc = (f.now + Duration::minutes(5) + Duration::seconds(1)).to_rfc3339();
    assert!(matches!(f.eval().0, ProvenanceState::Replayed { .. }));
    for study in [true, false] {
        let mut f = Fixture::new();
        if study {
            f.body.subject.study_uid = Some("other".into())
        } else {
            f.body.subject.series_uid = Some("other".into())
        };
        assert!(matches!(f.eval().0, ProvenanceState::Replayed { .. }));
    }
}
#[test]
fn content_all_components_membership_duplicates_and_series_fallback() {
    for (case, component) in [
        (0, HashComponent::Pixel),
        (1, HashComponent::Metadata),
        (2, HashComponent::SeriesStructure),
        (3, HashComponent::SeriesStructure),
        (4, HashComponent::SeriesStructure),
        (5, HashComponent::SeriesStructure),
        (6, HashComponent::SeriesStructure),
    ] {
        let mut f = Fixture::new();
        match case {
            0 => f.content.objects[0].pixel_sha256 = "different".into(),
            1 => f.content.objects[0].metadata_sha256 = "different".into(),
            // A real index shift also changes the structure hash; relative order is
            // unchanged for a lone object, so it is reported via the series fallback.
            2 => {
                f.content.objects[0].position_index = 1;
                f.content.series_structure_sha256 = "different".into();
            }
            3 => f.content.objects.clear(),
            4 => {
                let mut extra = f.content.objects[0].clone();
                extra.object_ref = "extra".into();
                f.content.objects.push(extra)
            }
            5 => f.content.objects.push(f.content.objects[0].clone()),
            _ => f.content.series_structure_sha256 = "different".into(),
        };
        let ProvenanceState::ContentMismatch { mismatches } = f.eval().0 else {
            panic!("expected mismatch")
        };
        assert_eq!(mismatches.len(), 1);
        assert_eq!(mismatches[0].component, component);
    }
    let mut f = Fixture::new();
    f.content.objects[0].pixel_sha256 = "x".into();
    f.content.objects[0].metadata_sha256 = "x".into();
    f.content.objects[0].position_index = 2;
    let ProvenanceState::ContentMismatch { mismatches } = f.eval().0 else {
        panic!()
    };
    assert_eq!(
        mismatches
            .iter()
            .map(|m| m.component.clone())
            .collect::<Vec<_>>(),
        // Absolute index changes are not ordering evidence by themselves (see
        // `deleting_one_slice_flags_only_that_slice`), so only content components remain.
        vec![HashComponent::Pixel, HashComponent::Metadata]
    );
}
#[test]
fn policy_role_modality_and_first_violation() {
    let mut f = Fixture::new();
    f.body.signer_role = "derivation".into();
    // Content and declaration agree on MR; the key is authorized for CT only.
    f.body.modality = "MR".into();
    f.content.modality = Some("MR".into());
    assert_eq!(f.eval().1, violation("signer_role_not_authorized"));
    f.body.signer_role = "acquisition".into();
    assert_eq!(f.eval().1, violation("modality_not_authorized"));
    f.body.modality = "CT".into();
    f.content.modality = Some("CT".into());
    f.store.keys[0].roles = vec!["archive".into()];
    assert_eq!(f.eval().1, violation("signer_role_not_authorized"));
    f.body.signer_role = "archive".into();
    assert_eq!(f.eval().1, PolicyState::Compliant);
}
#[test]
fn derivation_parent_and_policy_rules() {
    let mut f = Fixture::new();
    let parent = f.bytes();
    f.body.manifest_id = "child".into();
    f.body.parent_manifest_id = Some("original".into());
    f.body.derivation = Some("lossless-transcode".into());
    f.body.signer_role = "derivation".into();
    assert_eq!(
        f.parent_eval(Some(&parent)),
        (
            ProvenanceState::ValidDerivation {
                parent_manifest_id: "original".into(),
                transform: "lossless-transcode".into()
            },
            PolicyState::Compliant
        )
    );
    assert_eq!(
        f.parent_eval(None).0,
        malformed("parent manifest not supplied")
    );
    f.body.derivation = Some("other".into());
    assert_eq!(
        f.parent_eval(Some(&parent)).1,
        violation("derivation_not_allowed")
    );
    f.body.derivation = None;
    assert_eq!(
        f.parent_eval(Some(&parent)).1,
        violation("derivation_not_allowed")
    );
    f.body.derivation = Some("lossless-transcode".into());
    f.body.objects[0].pixel_sha256 = "changed".into();
    f.content.objects = f.body.objects.clone();
    assert_eq!(
        f.parent_eval(Some(&parent)).1,
        violation("derivation_altered_content")
    );
    f.body.signer_role = "acquisition".into();
    assert_eq!(
        f.parent_eval(Some(&parent)).1,
        violation("signer_role_not_authorized")
    );
}
#[test]
fn parent_failures_map_to_provenance() {
    let mut f = Fixture::new();
    let parent_body = f.body.clone();
    f.body.parent_manifest_id = Some("original".into());
    f.body.signer_role = "derivation".into();
    f.body.derivation = Some("lossless-transcode".into());
    assert!(matches!(
        f.parent_eval(Some(b"bad")).0,
        ProvenanceState::Malformed { .. }
    ));
    for case in 0..6 {
        let mut b = parent_body.clone();
        match case {
            0 => b.manifest_id = "wrong".into(),
            1 => b.subject.series_uid = Some("other".into()),
            2 => b.created_utc = "invalid".into(),
            _ => {}
        };
        let mut m = sign(b, &f.key).unwrap();
        match case {
            3 => m.body.manifest_id.push('x'),
            4 => m.signature_hex = "xx".into(),
            5 => {
                let (other, _) = generate_keypair().unwrap();
                m.body.signer_key_id = other.key_id.clone();
                m.body.signer_public_key_hex = other.public_key_hex.clone();
                m = sign(m.body, &other).unwrap()
            }
            _ => {}
        };
        let p = f.parent_eval(Some(&serde_json::to_vec(&m).unwrap())).0;
        match case {
            1 => assert!(matches!(p, ProvenanceState::Replayed { .. })),
            3 => assert_eq!(p, ProvenanceState::SignatureInvalid),
            5 => assert!(matches!(p, ProvenanceState::UntrustedSigner { .. })),
            _ => assert!(matches!(p, ProvenanceState::Malformed { .. })),
        }
    }
}
#[test]
fn trust_store_rejects_version_and_unknown_fields() {
    let f = Fixture::new();
    let bytes = serde_json::to_vec(&f.store).unwrap();
    assert_eq!(TrustStore::from_json(&bytes).unwrap(), f.store);
    let mut v = serde_json::to_value(&f.store).unwrap();
    v["version"] = "unknown".into();
    assert!(matches!(
        TrustStore::from_json(&serde_json::to_vec(&v).unwrap()),
        Err(TrustStoreError::Version(_))
    ));
    v["version"] = TRUST_STORE_VERSION.into();
    v["extra"] = true.into();
    assert!(TrustStore::from_json(&serde_json::to_vec(&v).unwrap()).is_err());
}
#[test]
fn foreign_canonicalization_is_malformed_not_integrity_violation() {
    let mut f = Fixture::new();
    // Every digest differs, but because the canonicalization differs too, the
    // verifier must not claim tampering.
    f.body.canon = "medtamper.pixel/9.9".into();
    f.body.objects[0].pixel_sha256 = "99".repeat(32);
    assert!(matches!(f.eval().0, ProvenanceState::Malformed { .. }));
}
#[test]
fn declared_modality_must_match_content() {
    let mut f = Fixture::new();
    f.body.modality = "MR".into();
    f.store.keys[0].modalities.push("MR".into());
    assert!(matches!(f.eval().0, ProvenanceState::Malformed { .. }));
}
fn series_fixture(n: u32) -> Fixture {
    let mut f = Fixture::new();
    let objects: Vec<ObjectEntry> = (0..n)
        .map(|i| ObjectEntry {
            object_ref: format!("s{i:03}"),
            pixel_sha256: format!("{i:064x}"),
            metadata_sha256: "22".repeat(32),
            position_index: i,
        })
        .collect();
    f.body.objects = objects.clone();
    f.content.objects = objects;
    f
}
fn structure_refs(state: ProvenanceState) -> Vec<String> {
    match state {
        ProvenanceState::ContentMismatch { mismatches } => mismatches
            .into_iter()
            .filter(|m| m.component == HashComponent::SeriesStructure)
            .map(|m| m.object_ref)
            .collect(),
        other => panic!("expected ContentMismatch, got {other:?}"),
    }
}
#[test]
fn deleting_one_slice_flags_only_that_slice() {
    let mut f = series_fixture(10);
    f.content.objects.remove(4);
    for (i, o) in f.content.objects.iter_mut().enumerate() {
        o.position_index = i as u32; // every later slice shifts by one
    }
    assert_eq!(structure_refs(f.eval().0), vec!["s004".to_string()]);
}
#[test]
fn inserting_one_slice_flags_only_that_slice() {
    let mut f = series_fixture(6);
    let mut extra = f.content.objects[2].clone();
    extra.object_ref = "zz-inserted".into();
    f.content.objects.insert(3, extra);
    for (i, o) in f.content.objects.iter_mut().enumerate() {
        o.position_index = i as u32;
    }
    assert_eq!(structure_refs(f.eval().0), vec!["zz-inserted".to_string()]);
}
#[test]
fn moving_one_slice_flags_a_minimal_set() {
    let mut f = series_fixture(8);
    let moved = f.content.objects.remove(1);
    f.content.objects.insert(6, moved);
    for (i, o) in f.content.objects.iter_mut().enumerate() {
        o.position_index = i as u32;
    }
    assert_eq!(structure_refs(f.eval().0), vec!["s001".to_string()]);
}
#[test]
fn longest_increasing_run_marks_members() {
    assert_eq!(in_longest_increasing_run(&[0, 1, 2, 3]), vec![true; 4]);
    assert_eq!(
        in_longest_increasing_run(&[0, 5, 1, 2, 3]),
        vec![true, false, true, true, true]
    );
    assert!(in_longest_increasing_run(&[]).is_empty());
}

fn nifti_fixture() -> Fixture {
    let mut f = Fixture::new();
    f.content.kind = SubjectKind::NiftiVolume;
    f.content.study_uid = None;
    f.content.series_uid = None;
    f.content.case_id = Some("BRATS_001".into());
    f.content.modality = None;
    f.body.subject = Subject {
        kind: SubjectKind::NiftiVolume,
        study_uid: None,
        series_uid: None,
        source_ref: "BRATS_001".into(),
    };
    f.body.modality = "MR".into();
    f.store.keys[0].modalities = vec!["MR".into()];
    f
}
#[test]
fn nifti_binds_case_identifier() {
    let mut f = nifti_fixture();
    assert_eq!(f.eval(), (ProvenanceState::Valid, PolicyState::Compliant));
    f.content.case_id = Some("BRATS_002".into());
    assert!(matches!(f.eval().0, ProvenanceState::Replayed { .. }));
}
#[test]
fn subject_kind_must_match_content_kind() {
    let mut f = nifti_fixture();
    f.content.kind = SubjectKind::DicomSeries;
    assert!(matches!(f.eval().0, ProvenanceState::Malformed { .. }));
}
#[test]
fn nifti_declared_modality_still_governed_by_key() {
    // No intrinsic modality to cross-check, but the key must authorize the declaration.
    let mut f = nifti_fixture();
    f.store.keys[0].modalities = vec!["CT".into()];
    assert_eq!(
        f.eval(),
        (ProvenanceState::Valid, violation("modality_not_authorized"))
    );
}
