use super::*;
use flate2::{write::GzEncoder, Compression};
use std::io::Write;

/// Options for a synthetic NIfTI-1 file.
#[derive(Clone)]
struct Spec {
    big: bool,
    sizeof_hdr: i32,
    magic: [u8; 4],
    datatype: i16,
    bitpix: i16,
    dims: Vec<i16>,
    pixdim1: f32,
    scl_slope: f32,
    vox_offset: f32,
    truncate: usize,
}
impl Default for Spec {
    fn default() -> Self {
        Self {
            big: false,
            sizeof_hdr: 348,
            magic: *b"n+1\0",
            datatype: 4, // int16
            bitpix: 16,
            dims: vec![4, 3, 2],
            pixdim1: 1.0,
            scl_slope: 1.0,
            vox_offset: 352.0,
            truncate: 0,
        }
    }
}
fn values(s: &Spec) -> Vec<i64> {
    let n: i64 = s.dims.iter().map(|&d| d as i64).product();
    (0..n).map(|i| i * 7 - 20).collect()
}
fn encode(s: &Spec, vals: &[i64]) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    let put16 = |h: &mut Vec<u8>, o: usize, v: i16| {
        let b = if s.big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        h[o..o + 2].copy_from_slice(&b);
    };
    let put32 = |h: &mut Vec<u8>, o: usize, b4: [u8; 4]| h[o..o + 4].copy_from_slice(&b4);
    let f = |v: f32| {
        if s.big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    put32(
        &mut h,
        0,
        if s.big {
            s.sizeof_hdr.to_be_bytes()
        } else {
            s.sizeof_hdr.to_le_bytes()
        },
    );
    put16(&mut h, 40, s.dims.len() as i16);
    for (i, &d) in s.dims.iter().enumerate() {
        put16(&mut h, 42 + 2 * i, d);
    }
    put16(&mut h, 70, s.datatype);
    put16(&mut h, 72, s.bitpix);
    put32(&mut h, 76, f(1.0));
    put32(&mut h, 80, f(s.pixdim1));
    put32(&mut h, 108, f(s.vox_offset));
    put32(&mut h, 112, f(s.scl_slope));
    h[344..348].copy_from_slice(&s.magic);
    for &v in vals {
        let bytes: Vec<u8> = match s.datatype {
            4 => {
                let x = v as i16;
                (if s.big {
                    x.to_be_bytes()
                } else {
                    x.to_le_bytes()
                })
                .to_vec()
            }
            16 => {
                let x = if v == i64::MIN { f32::NAN } else { v as f32 };
                (if s.big {
                    x.to_be_bytes()
                } else {
                    x.to_le_bytes()
                })
                .to_vec()
            }
            _ => vec![v as u8],
        };
        h.extend(bytes);
    }
    h.truncate(h.len() - s.truncate);
    h
}
fn write(dir: &Path, name: &str, bytes: &[u8], gz: bool) -> PathBuf {
    let p = dir.join(name);
    if gz {
        let mut e = GzEncoder::new(Vec::new(), Compression::default());
        e.write_all(bytes).unwrap();
        fs::write(&p, e.finish().unwrap()).unwrap();
    } else {
        fs::write(&p, bytes).unwrap();
    }
    p
}
fn one(s: &Spec) -> (String, String) {
    let t = tempfile::tempdir().unwrap();
    let p = write(t.path(), "a.nii", &encode(s, &values(s)), false);
    digest_nifti_file(&p).unwrap()
}
fn err(s: &Spec) -> IntegrityError {
    let t = tempfile::tempdir().unwrap();
    let p = write(t.path(), "a.nii", &encode(s, &values(s)), false);
    digest_nifti_file(&p).unwrap_err()
}

#[test]
fn gzip_and_plain_files_hash_identically() {
    let s = Spec::default();
    let t = tempfile::tempdir().unwrap();
    let bytes = encode(&s, &values(&s));
    let a = write(t.path(), "a.nii", &bytes, false);
    let b = write(t.path(), "b.nii.gz", &bytes, true);
    assert_eq!(
        digest_nifti_file(&a).unwrap(),
        digest_nifti_file(&b).unwrap()
    );
}

#[test]
fn mri_decodes_integer_float_endian_gzip_and_axis_order() {
    let dir = tempfile::tempdir().unwrap();
    for datatype in [4, 16] {
        for big in [false, true] {
            for gzip in [false, true] {
                let s = Spec {
                    dims: vec![2, 3, 2, 4],
                    datatype,
                    bitpix: if datatype == 4 { 16 } else { 32 },
                    big,
                    ..Spec::default()
                };
                let vals = values(&s);
                let path = write(dir.path(), "mri.nii.gz", &encode(&s, &vals), gzip);
                let decoded = decode_mri(&path).unwrap();
                assert_eq!(decoded.shape, [2, 4, 3, 2]);
                for z in 0..2 {
                    for c in 0..4 {
                        for y in 0..3 {
                            for x in 0..2 {
                                assert_eq!(
                                    decoded.voxels[((z * 4 + c) * 3 + y) * 2 + x],
                                    vals[((c * 2 + z) * 3 + y) * 2 + x] as f32
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mri_rejects_shape_datatype_scaling_and_malformed_streams() {
    let dir = tempfile::tempdir().unwrap();
    let base = Spec {
        dims: vec![2, 3, 2, 4],
        ..Spec::default()
    };
    let huge = Spec {
        dims: vec![32767, 32767, 32767, 4],
        ..base.clone()
    };
    let p = write(dir.path(), "huge.nii", &encode(&huge, &[]), false);
    assert!(matches!(decode_mri(&p), Err(MriDecodeError::Allocation)));
    for dims in [
        vec![2, 3, 2],
        vec![2, 3, 2, 3],
        vec![2, 3, 2, 5],
        vec![0, 3, 2, 4],
    ] {
        let s = Spec {
            dims,
            ..base.clone()
        };
        let p = write(dir.path(), "a.nii", &encode(&s, &values(&s)), false);
        assert!(matches!(decode_mri(&p), Err(MriDecodeError::Dimensions)));
    }
    for (datatype, bitpix) in [(32, 64), (128, 24), (4, 32)] {
        let s = Spec {
            datatype,
            bitpix,
            ..base.clone()
        };
        let p = write(dir.path(), "a.nii", &encode(&s, &values(&s)), false);
        assert!(matches!(decode_mri(&p), Err(MriDecodeError::Datatype(..))));
    }
    let s = Spec {
        scl_slope: 2.0,
        ..base.clone()
    };
    let p = write(dir.path(), "a.nii", &encode(&s, &values(&s)), false);
    assert!(matches!(decode_mri(&p), Err(MriDecodeError::Scaling)));
    for offset in [f32::NAN, 348.0, 352.5, 4096.0] {
        let s = Spec {
            vox_offset: offset,
            ..base.clone()
        };
        let p = write(dir.path(), "a.nii", &encode(&s, &values(&s)), false);
        assert!(matches!(decode_mri(&p), Err(MriDecodeError::Integrity(_))));
    }
    for length in [0, 100, 348, 351, 360] {
        let mut bytes = encode(&base, &values(&base));
        bytes.truncate(length);
        let p = write(dir.path(), "a.nii", &bytes, false);
        assert!(matches!(decode_mri(&p), Err(MriDecodeError::Integrity(_))));
    }
    let s = Spec {
        datatype: 16,
        bitpix: 32,
        ..base.clone()
    };
    let mut vals = values(&s);
    vals[0] = i64::MIN;
    let p = write(dir.path(), "a.nii", &encode(&s, &vals), false);
    assert!(matches!(decode_mri(&p), Err(MriDecodeError::NonFinite)));
    let mut bytes = encode(&base, &values(&base));
    bytes.push(0);
    let p = write(dir.path(), "a.nii", &bytes, false);
    assert!(matches!(decode_mri(&p), Err(MriDecodeError::Integrity(_))));
    let p = write(dir.path(), "a.nii.gz", &encode(&base, &values(&base)), true);
    let mut bytes = fs::read(&p).unwrap();
    let last = bytes.len() - 5;
    bytes[last] ^= 1;
    fs::write(&p, bytes).unwrap();
    assert!(matches!(decode_mri(&p), Err(MriDecodeError::Integrity(_))));
}
#[test]
fn big_and_little_endian_hash_identically() {
    let le = Spec::default();
    let be = Spec {
        big: true,
        ..le.clone()
    };
    assert_eq!(one(&le), one(&be));
    let le32 = Spec {
        datatype: 16,
        bitpix: 32,
        ..le
    };
    let be32 = Spec {
        big: true,
        ..le32.clone()
    };
    assert_eq!(one(&le32), one(&be32));
}
#[test]
fn one_voxel_changes_only_voxel_hash() {
    let s = Spec::default();
    let t = tempfile::tempdir().unwrap();
    let mut v = values(&s);
    let a = write(t.path(), "a.nii", &encode(&s, &v), false);
    v[5] += 1;
    let b = write(t.path(), "b.nii", &encode(&s, &v), false);
    let (va, ha) = digest_nifti_file(&a).unwrap();
    let (vb, hb) = digest_nifti_file(&b).unwrap();
    assert_ne!(va, vb);
    assert_eq!(ha, hb);
}
#[test]
fn geometry_and_scaling_change_only_header_hash() {
    let base = one(&Spec::default());
    for s in [
        Spec {
            pixdim1: 0.9,
            ..Spec::default()
        },
        Spec {
            scl_slope: 2.0,
            ..Spec::default()
        },
    ] {
        let (v, h) = one(&s);
        assert_eq!(v, base.0);
        assert_ne!(h, base.1);
    }
}
#[test]
fn vox_offset_is_storage_only() {
    // Extra padding before the data (offset 360) must not change either hash.
    let s = Spec::default();
    let t = tempfile::tempdir().unwrap();
    let a = write(t.path(), "a.nii", &encode(&s, &values(&s)), false);
    let mut padded = encode(
        &Spec {
            vox_offset: 360.0,
            ..s.clone()
        },
        &[],
    );
    padded.extend(vec![0u8; 8]);
    padded.extend(&encode(&s, &values(&s))[352..]);
    let b = write(t.path(), "b.nii", &padded, false);
    assert_eq!(
        digest_nifti_file(&a).unwrap(),
        digest_nifti_file(&b).unwrap()
    );
}
#[test]
fn nan_voxels_hash_deterministically() {
    let s = Spec {
        datatype: 16,
        bitpix: 32,
        dims: vec![2, 2, 2, 2],
        ..Spec::default()
    };
    let t = tempfile::tempdir().unwrap();
    let mut v = values(&s);
    v[3] = i64::MIN; // encoded as NaN
    let a = write(t.path(), "a.nii", &encode(&s, &v), false);
    assert_eq!(
        digest_nifti_file(&a).unwrap(),
        digest_nifti_file(&a).unwrap()
    );
}
#[test]
fn malformed_and_unsupported_inputs_fail_closed() {
    assert!(matches!(
        err(&Spec {
            truncate: 3,
            ..Spec::default()
        }),
        IntegrityError::MalformedVoxelData(_)
    ));
    assert!(matches!(
        err(&Spec {
            sizeof_hdr: 540,
            ..Spec::default()
        }),
        IntegrityError::UnsupportedFormat(_)
    ));
    assert!(matches!(
        err(&Spec {
            magic: *b"ni1\0",
            ..Spec::default()
        }),
        IntegrityError::UnsupportedFormat(_)
    ));
    assert!(matches!(
        err(&Spec {
            vox_offset: 0.0,
            ..Spec::default()
        }),
        IntegrityError::InvalidInput { .. }
    ));
    assert!(matches!(
        err(&Spec {
            datatype: 128,
            bitpix: 24,
            ..Spec::default()
        }),
        IntegrityError::UnsupportedFormat(_)
    ));
    assert!(matches!(
        err(&Spec {
            bitpix: 8,
            ..Spec::default()
        }),
        IntegrityError::InvalidInput { .. }
    ));
}
#[test]
fn directory_set_is_ordered_and_case_bound() {
    let s = Spec::default();
    let root = tempfile::tempdir().unwrap();
    let case = root.path().join("CASE-1");
    fs::create_dir(&case).unwrap();
    let bytes = encode(&s, &values(&s));
    write(&case, "CASE-1-t2w.nii.gz", &bytes, true);
    write(&case, "CASE-1-seg.nii", &bytes, false);
    fs::write(case.join("notes.txt"), "ignored").unwrap();
    let d = digest_nifti_set(&case).unwrap();
    assert_eq!(d.case_id, "CASE-1");
    let refs: Vec<_> = d
        .instances
        .iter()
        .map(|i| (i.object_ref.as_str(), i.position_index))
        .collect();
    assert_eq!(refs, vec![("CASE-1-seg", 0), ("CASE-1-t2w", 1)]);
    // Renaming the case directory changes the structure hash (case binding).
    let other = root.path().join("CASE-2");
    fs::rename(&case, &other).unwrap();
    assert_ne!(
        digest_nifti_set(&other).unwrap().series_structure_sha256,
        d.series_structure_sha256
    );
}
#[test]
fn single_file_case_id_and_duplicates() {
    let s = Spec::default();
    let t = tempfile::tempdir().unwrap();
    let bytes = encode(&s, &values(&s));
    let f = write(t.path(), "BRATS_001.nii.gz", &bytes, true);
    assert_eq!(digest_nifti_set(&f).unwrap().case_id, "BRATS_001");
    write(t.path(), "BRATS_001.nii", &bytes, false);
    assert!(matches!(
        digest_nifti_set(t.path()),
        Err(IntegrityError::DuplicateObject(r)) if r == "BRATS_001"
    ));
}
#[test]
fn mixed_directories_are_rejected_by_dispatcher() {
    let s = Spec::default();
    let t = tempfile::tempdir().unwrap();
    write(t.path(), "a.nii", &encode(&s, &values(&s)), false);
    fs::write(t.path().join("b.dcm"), b"not parsed").unwrap();
    assert!(matches!(
        crate::digest_path(t.path()),
        Err(IntegrityError::MixedContent(_))
    ));
}
