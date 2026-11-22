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
