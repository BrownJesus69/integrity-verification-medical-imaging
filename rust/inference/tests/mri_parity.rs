//! Synthetic cross-language MRI decoding, normalization and slab parity.
use dicom_integrity::nifti::decode_mri;
use inference::mri;
use std::path::Path;

#[test]
fn python_normalized_slabs() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mri");
    let decoded = decode_mri(&directory.join("synthetic.nii.gz")).unwrap();
    assert_eq!(decoded.shape, [3, 4, 16, 16]);
    let normalized = mri::normalize(&decoded.voxels, decoded.shape).unwrap();
    for k in [1, 3, 5] {
        let bytes = std::fs::read(directory.join(format!("slabs_{k}.npy"))).unwrap();
        // The committed fixture uses NumPy v1's little-endian float32 C-order format.
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        let offset = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let header = std::str::from_utf8(&bytes[10..offset]).unwrap();
        assert!(header.contains("'descr': '<f4'"));
        assert!(header.contains("'fortran_order': False"));
        assert!(header.contains(&format!("'shape': (3, {}, 16, 16)", 4 * k)));
        let reference: Vec<f32> = bytes[offset..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let actual = mri::slabs(&normalized, decoded.shape, k, 0, 3).unwrap();
        assert_eq!(actual.len(), reference.len());
        let mut max_diff = 0.0_f32;
        for (i, (a, b)) in actual.iter().zip(&reference).enumerate() {
            max_diff = max_diff.max((a - b).abs());
            assert!(
                (a - b).abs() <= 1e-6 + 1e-6 * b.abs(),
                "k={k} element {i}: {a} != {b}"
            );
            if *b == 0.0 {
                assert_eq!(*a, 0.0, "background and constant channels must be exact");
            }
        }
        println!("slab {k}: max absolute difference {max_diff:e}");
        // Batching must preserve all tensor values, including both replicated edges.
        let batched: Vec<_> = (0..3)
            .flat_map(|z| mri::slabs(&normalized, decoded.shape, k, z, 1).unwrap())
            .collect();
        assert_eq!(actual, batched);
    }
}
