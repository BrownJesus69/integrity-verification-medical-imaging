use dicom_core::{DataElement, PrimitiveValue, VR};
use dicom_dictionary_std::tags;
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};
use std::path::Path;
pub const EXPLICIT: &str = "1.2.840.10008.1.2.1";
pub const IMPLICIT: &str = "1.2.840.10008.1.2";
pub fn series(dir: &Path, syntax: &str, signed: bool) {
    std::fs::create_dir_all(dir).unwrap();
    for i in 0..4 {
        slice(&dir.join(format!("{i}.dcm")), i, syntax, signed);
    }
}
pub fn slice(path: &Path, i: u16, syntax: &str, signed: bool) {
    let mut o = InMemDicomObject::new_empty();
    for (t, vr, v) in [
        (
            tags::SOP_CLASS_UID,
            VR::UI,
            "1.2.840.10008.5.1.4.1.1.2".to_string(),
        ),
        (
            tags::SOP_INSTANCE_UID,
            VR::UI,
            format!("2.25.1000{}", i + 1),
        ),
        (tags::STUDY_INSTANCE_UID, VR::UI, "2.25.100".into()),
        (tags::SERIES_INSTANCE_UID, VR::UI, "2.25.200".into()),
        (tags::MODALITY, VR::CS, "CT".into()),
        (tags::PATIENT_ID, VR::LO, "synthetic".into()),
        (tags::INSTANCE_NUMBER, VR::IS, (i + 1).to_string()),
        (
            tags::IMAGE_POSITION_PATIENT,
            VR::DS,
            format!("0\\0\\{}", f64::from(i) * 1.25),
        ),
        (
            tags::IMAGE_ORIENTATION_PATIENT,
            VR::DS,
            "1\\0\\0\\0\\1\\0".into(),
        ),
        (tags::PIXEL_SPACING, VR::DS, "1\\1".into()),
        (
            tags::PHOTOMETRIC_INTERPRETATION,
            VR::CS,
            "MONOCHROME2".into(),
        ),
    ] {
        o.put(DataElement::new(t, vr, PrimitiveValue::from(v)));
    }
    for (t, v) in [
        (tags::ROWS, 8),
        (tags::COLUMNS, 8),
        (tags::SAMPLES_PER_PIXEL, 1),
        (tags::BITS_ALLOCATED, 16),
        (tags::BITS_STORED, if signed { 16 } else { 12 }),
        (tags::HIGH_BIT, if signed { 15 } else { 11 }),
        (tags::PIXEL_REPRESENTATION, u16::from(signed)),
    ] {
        o.put(DataElement::new(t, VR::US, PrimitiveValue::from(v)));
    }
    let values: Vec<u16> = (0..64)
        .map(|n| {
            if signed {
                ((n as i16) - 32 + (i as i16) * 10) as u16
            } else {
                n + i * 64
            }
        })
        .collect();
    o.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::U16(values.into()),
    ));
    o.with_meta(FileMetaTableBuilder::new().transfer_syntax(syntax))
        .unwrap()
        .write_to_file(path)
        .unwrap();
}
pub fn edit(path: &Path, f: impl FnOnce(&mut dicom_object::DefaultDicomObject)) {
    let mut o = dicom_object::open_file(path).unwrap();
    f(&mut o);
    o.write_to_file(path).unwrap();
}
pub fn text(path: &Path, tag: dicom_core::Tag, vr: VR, value: &str) {
    edit(path, |o| {
        o.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
    });
}
pub fn pixel(path: &Path) {
    edit(path, |o| {
        let mut v = o
            .element(tags::PIXEL_DATA)
            .unwrap()
            .to_multi_int::<u16>()
            .unwrap();
        v[0] += 1;
        o.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U16(v.into()),
        ));
    });
}
