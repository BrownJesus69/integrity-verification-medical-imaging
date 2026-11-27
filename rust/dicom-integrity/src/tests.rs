#[allow(dead_code)]
#[path = "../../verifier/tests/common/mod.rs"]
mod common;
use super::*;
use common::*;
use dicom_core::{DataElement, PrimitiveValue, VR};
#[test]
fn deterministic_and_transcode_signed_unsigned() {
    for signed in [false, true] {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        series(a.path(), EXPLICIT, signed);
        series(b.path(), IMPLICIT, signed);
        let d = digest_series(a.path()).unwrap();
        assert_eq!(d, digest_series(a.path()).unwrap());
        assert_eq!(d, digest_series(b.path()).unwrap());
        for i in 0..4 {
            fs::rename(
                b.path().join(format!("{i}.dcm")),
                b.path().join(format!("renamed{}.DCM", 4 - i)),
            )
            .unwrap();
        }
        let renamed = digest_series(b.path()).unwrap();
        assert_eq!(d.series_structure_sha256, renamed.series_structure_sha256);
        for (a, b) in d.instances.iter().zip(renamed.instances) {
            assert_eq!(a.position_index, b.position_index);
            assert_eq!(a.pixel_sha256, b.pixel_sha256);
            assert_eq!(a.metadata_sha256, b.metadata_sha256);
        }
    }
}
#[test]
fn pixel_and_patient_changes_are_separate() {
    let a = tempfile::tempdir().unwrap();
    series(a.path(), EXPLICIT, false);
    let before = digest_series(a.path()).unwrap();
    pixel(&a.path().join("1.dcm"));
    let after = digest_series(a.path()).unwrap();
    for i in 0..4 {
        assert_eq!(
            before.instances[i].metadata_sha256,
            after.instances[i].metadata_sha256
        );
        assert_eq!(
            before.instances[i].pixel_sha256 == after.instances[i].pixel_sha256,
            i != 1
        );
    }
    for i in 0..4 {
        text(
            &a.path().join(format!("{i}.dcm")),
            tags::PATIENT_ID,
            VR::LO,
            "changed",
        );
    }
    let metadata = digest_series(a.path()).unwrap();
    for i in 0..4 {
        assert_eq!(
            after.instances[i].pixel_sha256,
            metadata.instances[i].pixel_sha256
        );
        assert_ne!(
            after.instances[i].metadata_sha256,
            metadata.instances[i].metadata_sha256
        );
    }
}
#[test]
fn unused_high_bits_are_ignored() {
    let a = tempfile::tempdir().unwrap();
    series(a.path(), EXPLICIT, false);
    let before = digest_series(a.path()).unwrap();
    edit(&a.path().join("0.dcm"), |o| {
        let v = o
            .element(tags::PIXEL_DATA)
            .unwrap()
            .to_multi_int::<u16>()
            .unwrap()
            .into_iter()
            .map(|v| v | 0xF000)
            .collect::<Vec<_>>();
        o.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U16(v.into()),
        ));
    });
    assert_eq!(before, digest_series(a.path()).unwrap());
}
#[test]
fn rejects_empty_mixed_and_unsupported() {
    let a = tempfile::tempdir().unwrap();
    assert!(matches!(
        digest_series(a.path()),
        Err(IntegrityError::EmptySeries(_))
    ));
    series(a.path(), EXPLICIT, false);
    text(
        &a.path().join("0.dcm"),
        tags::SERIES_INSTANCE_UID,
        VR::UI,
        "2.25.999",
    );
    assert!(matches!(
        digest_series(a.path()),
        Err(IntegrityError::MixedSeries(_))
    ));
    assert!(matches!(
        syntax("1.2.840.10008.1.2.4.50"),
        Err(IntegrityError::UnsupportedTransferSyntax(_))
    ));
    assert!(syntax("1.2.840.10008.1.2.1 \0").is_ok());
}
#[test]
fn pixel_canonical_bytes_widths_sign_extension_frames_and_padding() {
    let a = tempfile::tempdir().unwrap();
    series(a.path(), EXPLICIT, false);
    let path = a.path().join("0.dcm");
    for (allocated, stored, rep, frames, raw, values) in [
        (
            8_u16,
            8_u16,
            0_u16,
            1_u32,
            vec![0x7f, 0xff],
            vec![127_i32, 255],
        ),
        (16, 8, 0, 1, vec![0x7f, 0xab, 0xff, 0xcd], vec![127, 255]),
        (16, 12, 1, 1, vec![0xff, 0xaf, 0x00, 0x08], vec![-1, -2048]),
        (
            32,
            32,
            1,
            1,
            vec![0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0x80],
            vec![-1, i32::MIN],
        ),
        (
            32,
            32,
            0,
            1,
            vec![0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0x80],
            vec![-1, i32::MIN],
        ),
        (8, 8, 0, 2, vec![1, 2, 3, 4], vec![1, 2, 3, 4]),
    ] {
        let mut o = open_file(&path).unwrap();
        for (t, v) in [
            (tags::ROWS, 1),
            (tags::COLUMNS, 2),
            (tags::BITS_ALLOCATED, allocated),
            (tags::BITS_STORED, stored),
            (tags::HIGH_BIT, stored - 1),
            (tags::PIXEL_REPRESENTATION, rep),
        ] {
            o.put(DataElement::new(t, VR::US, PrimitiveValue::from(v)));
        }
        o.put(DataElement::new(
            tags::NUMBER_OF_FRAMES,
            VR::IS,
            PrimitiveValue::from(frames.to_string()),
        ));
        o.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OB,
            PrimitiveValue::from(raw.clone()),
        ));
        let mut bytes = b"medtamper.pixel/0.1\0".to_vec();
        for v in [1_u32, 2, frames, 1, u32::from(stored), u32::from(rep)] {
            bytes.extend(v.to_le_bytes());
        }
        bytes.extend(b"MONOCHROME2\0");
        for v in values {
            bytes.extend(v.to_le_bytes());
        }
        let expected = hex::encode(Sha256::digest(bytes));
        assert_eq!(pixels(&o, &path).unwrap(), expected);
        let mut padded = raw;
        padded.push(0xaa);
        o.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OB,
            PrimitiveValue::from(padded),
        ));
        assert_eq!(pixels(&o, &path).unwrap(), expected);
    }
}
#[test]
fn rejects_invalid_pixel_formats_and_lengths() {
    let a = tempfile::tempdir().unwrap();
    series(a.path(), EXPLICIT, false);
    let p = a.path().join("0.dcm");
    for (t, v) in [
        (tags::SAMPLES_PER_PIXEL, 2_u16),
        (tags::BITS_ALLOCATED, 12),
        (tags::BITS_STORED, 0),
        (tags::BITS_STORED, 17),
        (tags::HIGH_BIT, 12),
        (tags::PIXEL_REPRESENTATION, 2),
    ] {
        let mut o = open_file(&p).unwrap();
        o.put(DataElement::new(t, VR::US, PrimitiveValue::from(v)));
        assert!(matches!(
            pixels(&o, &p),
            Err(IntegrityError::UnsupportedPixelFormat(_))
        ));
    }
    let mut o = open_file(&p).unwrap();
    o.put(DataElement::new(
        tags::NUMBER_OF_FRAMES,
        VR::IS,
        PrimitiveValue::from("0"),
    ));
    assert!(matches!(
        pixels(&o, &p),
        Err(IntegrityError::UnsupportedPixelFormat(_))
    ));
    for len in [0, 127, 130] {
        let mut o = open_file(&p).unwrap();
        o.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OB,
            PrimitiveValue::from(vec![0_u8; len]),
        ));
        assert!(matches!(
            pixels(&o, &p),
            Err(IntegrityError::MalformedPixelData(_))
        ));
    }
    let mut o = open_file(&p).unwrap();
    o.remove_element(tags::HIGH_BIT);
    assert!(pixels(&o, &p).is_ok());
}
#[test]
fn ordering_geometry_fallback_ties_and_file_filtering() {
    let a = tempfile::tempdir().unwrap();
    series(a.path(), EXPLICIT, false);
    fs::write(a.path().join(".complete"), b"ignored").unwrap();
    fs::write(a.path().join("medtamper.manifest.json"), b"ignored").unwrap();
    let sub = a.path().join("nested.dcm");
    fs::create_dir(&sub).unwrap();
    fs::write(sub.join("bad.dcm"), b"ignored").unwrap();
    for i in 0..4 {
        text(
            &a.path().join(format!("{i}.dcm")),
            tags::INSTANCE_NUMBER,
            VR::IS,
            &(4 - i).to_string(),
        );
    }
    let d = digest_series(a.path()).unwrap();
    assert_eq!(d.instances[0].object_ref, "2.25.10001");
    edit(&a.path().join("0.dcm"), |o| {
        o.remove_element(tags::IMAGE_POSITION_PATIENT);
        o.remove_element(tags::INSTANCE_NUMBER);
    });
    let d = digest_series(a.path()).unwrap();
    assert_eq!(
        d.instances
            .iter()
            .map(|o| o.object_ref.as_str())
            .collect::<Vec<_>>(),
        ["2.25.10004", "2.25.10003", "2.25.10002", "2.25.10001"]
    );
    for i in 0..4 {
        text(
            &a.path().join(format!("{i}.dcm")),
            tags::IMAGE_POSITION_PATIENT,
            VR::DS,
            "0\\0\\0",
        );
        text(
            &a.path().join(format!("{i}.dcm")),
            tags::INSTANCE_NUMBER,
            VR::IS,
            "1",
        );
    }
    fs::copy(a.path().join("0.dcm"), a.path().join("a.dcm")).unwrap();
    let d = digest_series(a.path()).unwrap();
    assert_eq!(d.instances[0].file_name, "0.dcm");
    assert_eq!(d.instances[1].file_name, "a.dcm");
    assert_eq!(d.instances[2].object_ref, "2.25.10002");
}
#[test]
fn metadata_trimming_exclusions_absence_and_structure_bytes() {
    let a = tempfile::tempdir().unwrap();
    series(a.path(), EXPLICIT, false);
    let before = digest_series(a.path()).unwrap();
    let p = a.path().join("0.dcm");
    text(&p, tags::PATIENT_ID, VR::LO, " synthetic ");
    text(&p, Tag(0x0011, 0x0010), VR::LO, "private");
    text(&p, tags::INSTITUTION_NAME, VR::LO, "excluded");
    assert_eq!(digest_series(a.path()).unwrap(), before);
    let mut bytes = b"medtamper.series/0.1\0".to_vec();
    bytes.extend(b"2.25.100");
    bytes.push(0);
    bytes.extend(b"2.25.200\0");
    for o in &before.instances {
        bytes.extend(
            format!(
                "{}\0{}{}\n",
                o.object_ref, o.pixel_sha256, o.metadata_sha256
            )
            .as_bytes(),
        );
    }
    assert_eq!(
        before.series_structure_sha256,
        hex::encode(Sha256::digest(bytes))
    );
    text(&p, tags::WINDOW_CENTER, VR::DS, "");
    let after = digest_series(a.path()).unwrap();
    assert_ne!(
        before.instances[0].metadata_sha256,
        after.instances[0].metadata_sha256
    );
    assert!(METADATA_ALLOWLIST
        .windows(2)
        .all(|v| (v[0].0, v[0].1) < (v[1].0, v[1].1)));
}

#[test]
fn retained_pixels_match_digest_and_position() {
    for signed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        series(dir.path(), EXPLICIT, signed);
        let (digest, pixels) = digest_series_with_pixels(dir.path()).unwrap();
        assert_eq!(digest, digest_series(dir.path()).unwrap());
        assert_eq!((pixels.rows, pixels.cols), (8, 8));
        for (i, (instance, slice)) in digest.instances.iter().zip(&pixels.slices).enumerate() {
            assert_eq!(instance.position_index as usize, i);
            assert_eq!(
                slice.stored[0],
                if signed {
                    -32 + i as i32 * 10
                } else {
                    i as i32 * 64
                }
            );
        }
        for i in 0..4 {
            text(
                &dir.path().join(format!("{i}.dcm")),
                tags::IMAGE_POSITION_PATIENT,
                VR::DS,
                &format!("0\\0\\{}", 4 - i),
            );
        }
        let (reordered, retained) = digest_series_with_pixels(dir.path()).unwrap();
        assert_eq!(reordered, digest_series(dir.path()).unwrap());
        assert_eq!(reordered.instances[0].file_name, "3.dcm");
        for (i, slice) in retained.slices.iter().enumerate() {
            let original = 3 - i as i32;
            assert_eq!(
                slice.stored[0],
                if signed {
                    -32 + original * 10
                } else {
                    original * 64
                }
            );
        }
        let (content, retained) = digest_path_with_pixels(dir.path()).unwrap();
        assert_eq!(content, ContentDigest::DicomSeries(reordered));
        assert_eq!(retained.unwrap().slices.len(), 4);
        text(
            &dir.path().join("0.dcm"),
            tags::NUMBER_OF_FRAMES,
            VR::IS,
            "2",
        );
        assert!(matches!(
            digest_series_with_pixels(dir.path()),
            Err(IntegrityError::MultiFrame(_))
        ));
    }
}

fn consistency_config() -> consistency::ConsistencyConfig {
    consistency::ConsistencyConfig::from_toml(include_str!("../../../configs/consistency.toml"))
        .unwrap()
}
fn report(dir: &Path) -> consistency::ConsistencyReport {
    consistency::check(
        &digest_series_with_pixels(dir).unwrap().1.geometry,
        &consistency_config(),
    )
}
fn finding_names(r: &consistency::ConsistencyReport) -> Vec<&str> {
    r.findings.iter().map(|f| f.check.as_str()).collect()
}
#[test]
fn retained_geometry_and_digest_equality() {
    let dir = tempfile::tempdir().unwrap();
    series(dir.path(), EXPLICIT, false);
    for i in 0..4 {
        text(
            &dir.path().join(format!("{i}.dcm")),
            tags::SLICE_THICKNESS,
            VR::DS,
            "1.25",
        );
        text(
            &dir.path().join(format!("{i}.dcm")),
            tags::FRAME_OF_REFERENCE_UID,
            VR::UI,
            "2.25.999",
        );
    }
    let before = digest_series(dir.path()).unwrap();
    let (d, p) = digest_series_with_pixels(dir.path()).unwrap();
    assert_eq!(d, before);
    for (instance, g) in d.instances.iter().zip(&p.geometry.instances) {
        let o = open_file(dir.path().join(&instance.file_name)).unwrap();
        assert_eq!(
            g.ipp.unwrap().to_vec(),
            o.element(tags::IMAGE_POSITION_PATIENT)
                .unwrap()
                .to_multi_float64()
                .unwrap()
        );
        assert_eq!(
            g.iop.unwrap().to_vec(),
            o.element(tags::IMAGE_ORIENTATION_PATIENT)
                .unwrap()
                .to_multi_float64()
                .unwrap()
        );
        assert_eq!(
            g.instance_number,
            Some(o.element(tags::INSTANCE_NUMBER).unwrap().to_int().unwrap())
        );
        assert_eq!(g.slice_thickness, Some(1.25));
        assert_eq!(g.pixel_spacing, Some([1.0, 1.0]));
        assert_eq!(g.frame_of_reference_uid.as_deref(), Some("2.25.999"));
        assert_eq!(g.patient_id.as_deref(), Some("synthetic"));
        assert_eq!((g.rows, g.columns), (Some(8), Some(8)));
    }
    assert!(report(dir.path()).findings.is_empty());
}
#[test]
fn consistency_each_attribute_and_soft_spacing() {
    for (tag, vr, value, name, severity) in [
        (
            tags::IMAGE_ORIENTATION_PATIENT,
            VR::DS,
            "-1\\0\\0\\0\\1\\0",
            "orientation_inconsistent",
            consistency::Severity::Hard,
        ),
        (
            tags::PATIENT_ID,
            VR::LO,
            "other",
            "patient_id_mismatch",
            consistency::Severity::Hard,
        ),
        (
            tags::FRAME_OF_REFERENCE_UID,
            VR::UI,
            "2.25.99",
            "frame_of_reference_mismatch",
            consistency::Severity::Hard,
        ),
        (
            tags::PIXEL_SPACING,
            VR::DS,
            "1\\2",
            "pixel_spacing_mismatch",
            consistency::Severity::Hard,
        ),
        (
            tags::SLICE_THICKNESS,
            VR::DS,
            "4",
            "thickness_spacing_mismatch",
            consistency::Severity::Soft,
        ),
        (
            tags::IMAGE_POSITION_PATIENT,
            VR::DS,
            "0\\0\\1.4",
            "nonuniform_spacing",
            consistency::Severity::Soft,
        ),
        (
            tags::INSTANCE_NUMBER,
            VR::IS,
            "4",
            "instance_number_order",
            consistency::Severity::Hard,
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        series(dir.path(), EXPLICIT, false);
        text(&dir.path().join("1.dcm"), tag, vr, value);
        let r = report(dir.path());
        assert_eq!(
            finding_names(&r),
            if name == "nonuniform_spacing" {
                vec![name, name]
            } else {
                vec![name]
            },
            "{r:?}"
        );
        assert!(r.findings.iter().all(|f| f.severity == severity));
        assert!(r.findings.iter().all(|f| f.positions.contains(&1)));
        assert_eq!(r.hard, severity == consistency::Severity::Hard);
    }
    let dir = tempfile::tempdir().unwrap();
    series(dir.path(), EXPLICIT, false);
    edit(&dir.path().join("1.dcm"), |o| {
        o.put(DataElement::new(
            tags::ROWS,
            VR::US,
            PrimitiveValue::from(4_u16),
        ));
        o.put(DataElement::new(
            tags::COLUMNS,
            VR::US,
            PrimitiveValue::from(16_u16),
        ));
    });
    assert_eq!(
        finding_names(&report(dir.path())),
        vec!["dimension_mismatch"]
    );
}
#[test]
fn consistency_deletion_duplication_and_geometry_absence() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..7 {
        slice(&dir.path().join(format!("{i}.dcm")), i, EXPLICIT, false);
    }
    fs::remove_file(dir.path().join("3.dcm")).unwrap();
    let r = report(dir.path());
    assert_eq!(finding_names(&r), vec!["slice_gap"]);
    assert_eq!(r.findings[0].positions, vec![2, 3]);
    slice(&dir.path().join("3.dcm"), 3, EXPLICIT, false);
    fs::copy(dir.path().join("3.dcm"), dir.path().join("duplicate.dcm")).unwrap();
    text(
        &dir.path().join("duplicate.dcm"),
        tags::SOP_INSTANCE_UID,
        VR::UI,
        "2.25.888",
    );
    text(
        &dir.path().join("duplicate.dcm"),
        tags::INSTANCE_NUMBER,
        VR::IS,
        "5",
    );
    let r = report(dir.path());
    assert_eq!(
        finding_names(&r),
        vec![
            "duplicate_position",
            "instance_number_order",
            "nonuniform_spacing"
        ]
    );
    assert_eq!(r.findings[0].positions, vec![3, 4]);
    let dir = tempfile::tempdir().unwrap();
    series(dir.path(), EXPLICIT, false);
    edit(&dir.path().join("1.dcm"), |o| {
        o.remove_element(tags::IMAGE_POSITION_PATIENT);
    });
    assert_eq!(finding_names(&report(dir.path())), vec!["partial_geometry"]);
    for i in 0..4 {
        edit(&dir.path().join(format!("{i}.dcm")), |o| {
            o.remove_element(tags::IMAGE_POSITION_PATIENT);
            o.remove_element(tags::IMAGE_ORIENTATION_PATIENT);
        });
    }
    assert_eq!(finding_names(&report(dir.path())), vec!["no_geometry"]);
    for i in 1..4 {
        fs::remove_file(dir.path().join(format!("{i}.dcm"))).unwrap();
    }
    assert!(report(dir.path()).findings.is_empty());
}
#[test]
fn consistency_config_and_geometry_are_strict() {
    let text = include_str!("../../../configs/consistency.toml");
    for invalid in [
        text.replace("version = 1", "version = 2"),
        text.replace("gap_ratio = 1.5", "gap_ratio = 1.0"),
        text.replace("iop_tol = 0.0001", "iop_tol = nan"),
        text.replace("spacing_tol_mm = 0.1", "spacing_tol_mm = -1.0"),
        format!("{text}\nunknown = 1"),
    ] {
        assert!(consistency::ConsistencyConfig::from_toml(&invalid).is_err());
    }
    for (tag, value) in [
        (tags::PIXEL_SPACING, "bad"),
        (tags::SLICE_THICKNESS, "nan"),
        (tags::IMAGE_POSITION_PATIENT, "1\\2"),
        (tags::IMAGE_ORIENTATION_PATIENT, "inf\\0\\0\\0\\1\\0"),
        (tags::INSTANCE_NUMBER, "bad"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        series(dir.path(), EXPLICIT, false);
        text_value(&dir.path().join("0.dcm"), tag, value);
        assert!(matches!(
            digest_series_with_pixels(dir.path()),
            Err(IntegrityError::InvalidInput { .. })
        ));
    }
}
fn text_value(path: &Path, tag: Tag, value: &str) {
    text(
        path,
        tag,
        if tag == tags::INSTANCE_NUMBER {
            VR::IS
        } else {
            VR::DS
        },
        value,
    );
}
