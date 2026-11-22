//! End-to-end NIfTI signing and verification through the executable.
use flate2::{write::GzEncoder, Compression};
use serde_json::Value;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

fn cmd(args: &[&str]) -> assert_cmd::assert::Assert {
    assert_cmd::Command::cargo_bin("medtamper-verify")
        .unwrap()
        .args(args)
        .assert()
}
fn run(args: &[&str], code: i32) -> Value {
    let out = cmd(args).code(code).get_output().stdout.clone();
    serde_json::from_slice(&out).unwrap_or(Value::Null)
}
fn p(path: &Path) -> &str {
    path.to_str().unwrap()
}
/// Little-endian NIfTI-1 int16 volume (4x3x2) with a value offset and pixdim[1].
fn volume(offset: i16, pixdim1: f32) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    h[0..4].copy_from_slice(&348i32.to_le_bytes());
    for (i, d) in [3i16, 4, 3, 2].iter().enumerate() {
        h[40 + 2 * i..42 + 2 * i].copy_from_slice(&d.to_le_bytes());
    }
    h[70..72].copy_from_slice(&4i16.to_le_bytes());
    h[72..74].copy_from_slice(&16i16.to_le_bytes());
    h[76..80].copy_from_slice(&1f32.to_le_bytes());
    h[80..84].copy_from_slice(&pixdim1.to_le_bytes());
    h[108..112].copy_from_slice(&352f32.to_le_bytes());
    h[112..116].copy_from_slice(&1f32.to_le_bytes());
    h[344..348].copy_from_slice(b"n+1\0");
    for v in 0..24i16 {
        h.extend((v * 3 + offset).to_le_bytes());
    }
    h
}
fn gz(bytes: &[u8]) -> Vec<u8> {
    let mut e = GzEncoder::new(Vec::new(), Compression::default());
    e.write_all(bytes).unwrap();
    e.finish().unwrap()
}
struct Fx {
    root: tempfile::TempDir,
    store: PathBuf,
}
impl Fx {
    /// Trust store with an MR acquisition key `acq`, a CT-only key `ct`, and a
    /// derivation key `der`.
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let store = root.path().join("trust.json");
        run(&["trust-store", "init", "--out", p(&store)], 0);
        for (name, roles, modality) in [
            ("acq", "acquisition", "MR"),
            ("ct", "acquisition", "CT"),
            ("der", "derivation", "MR"),
        ] {
            run(&["keygen", "--out-dir", p(root.path()), "--name", name], 0);
            run(
                &[
                    "trust-store",
                    "add-key",
                    "--store",
                    p(&store),
                    "--pub",
                    p(&root.path().join(format!("{name}.pub.json"))),
                    "--roles",
                    roles,
                    "--modalities",
                    modality,
                    "--not-before",
                    "2020-01-01T00:00:00Z",
                ],
                0,
            );
        }
        Self { root, store }
    }
    fn key(&self, name: &str) -> PathBuf {
        self.root.path().join(format!("{name}.key.json"))
    }
    fn file(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let path = self.root.path().join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }
    fn sign(&self, key: &str, target: &Path, extra: &[&str]) {
        let k = self.key(key);
        let mut args = vec![
            "sign",
            "--key",
            p(&k),
            "--role",
            "acquisition",
            "--modality",
            "MR",
        ];
        args.extend_from_slice(extra);
        args.push(p(target));
        run(&args, 0);
    }
    fn verify(&self, target: &Path, extra: &[&str], code: i32) -> Value {
        let mut args = vec!["verify", "--trust-store", p(&self.store)];
        args.extend_from_slice(extra);
        args.push(p(target));
        run(&args, code)
    }
}
fn mismatches(v: &Value) -> Vec<(String, String)> {
    v["provenance"]["ContentMismatch"]["mismatches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            (
                m["object_ref"].as_str().unwrap().to_string(),
                m["component"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

#[test]
fn single_file_sign_verify_and_voxel_tamper() {
    let f = Fx::new();
    let vol = f.file("BRATS_001.nii.gz", &gz(&volume(0, 1.0)));
    f.sign("acq", &vol, &[]);
    assert!(f.root.path().join("BRATS_001.medtamper.json").exists());
    assert_eq!(f.verify(&vol, &[], 0)["label"], "verified");
    fs::write(&vol, gz(&volume(1, 1.0))).unwrap();
    let v = f.verify(&vol, &[], 30);
    assert_eq!(v["label"], "integrity_violation");
    assert_eq!(mismatches(&v), vec![("BRATS_001".into(), "Pixel".into())]);
}
#[test]
fn header_geometry_change_is_metadata_mismatch() {
    let f = Fx::new();
    let vol = f.file("BRATS_002.nii", &volume(0, 1.0));
    f.sign("acq", &vol, &[]);
    fs::write(&vol, volume(0, 0.9)).unwrap();
    let v = f.verify(&vol, &[], 30);
    assert_eq!(
        mismatches(&v),
        vec![("BRATS_002".into(), "Metadata".into())]
    );
}
#[test]
fn nifti_requires_declared_modality() {
    let f = Fx::new();
    let vol = f.file("BRATS_003.nii", &volume(0, 1.0));
    let k = f.key("acq");
    cmd(&["sign", "--key", p(&k), "--role", "acquisition", p(&vol)]).failure();
}
#[test]
fn case_directory_and_removed_file() {
    let f = Fx::new();
    for (i, s) in ["t1c", "t2w", "seg"].iter().enumerate() {
        f.file(
            &format!("CASE-7/CASE-7-{s}.nii.gz"),
            &gz(&volume(i as i16, 1.0)),
        );
    }
    let case = f.root.path().join("CASE-7");
    f.sign("acq", &case, &[]);
    assert_eq!(f.verify(&case, &[], 0)["label"], "verified");
    fs::remove_file(case.join("CASE-7-t2w.nii.gz")).unwrap();
    let v = f.verify(&case, &[], 30);
    assert_eq!(
        mismatches(&v),
        vec![("CASE-7-t2w".into(), "SeriesStructure".into())]
    );
}
#[test]
fn compression_change_verifies_as_authorized_derivation() {
    let f = Fx::new();
    let plain = f.file("orig/BRATS_004.nii", &volume(0, 1.0));
    f.sign("acq", &plain, &[]);
    let parent = f.root.path().join("orig/BRATS_004.medtamper.json");
    let packed = f.file("packed/BRATS_004.nii.gz", &gz(&volume(0, 1.0)));
    let k = f.key("der");
    run(
        &[
            "sign",
            "--key",
            p(&k),
            "--role",
            "derivation",
            "--modality",
            "MR",
            "--parent",
            p(&parent),
            "--derivation",
            "lossless-transcode",
            p(&packed),
        ],
        0,
    );
    let v = f.verify(&packed, &["--parent", p(&parent)], 0);
    assert_eq!(v["label"], "verified_authorized_derivation");
}
#[test]
fn manifest_replayed_onto_another_case_fails_verification() {
    let f = Fx::new();
    let a = f.file("BRATS_010.nii", &volume(0, 1.0));
    let b = f.file("BRATS_011.nii", &volume(0, 1.0)); // identical voxels, other case
    f.sign("acq", &a, &[]);
    let manifest = f.root.path().join("BRATS_010.medtamper.json");
    let v = f.verify(&b, &["--manifest", p(&manifest)], 20);
    assert_eq!(v["label"], "verification_failed");
    assert!(v["provenance"]["Replayed"].is_object());
}
#[test]
fn key_not_authorized_for_declared_modality() {
    let f = Fx::new();
    let vol = f.file("BRATS_020.nii", &volume(0, 1.0));
    f.sign("ct", &vol, &[]); // CT-only key declares MR
    let v = f.verify(&vol, &[], 20);
    assert_eq!(v["label"], "policy_violation");
}
#[test]
#[ignore = "requires MEDTAMPER_NIFTI_FILE pointing at a real .nii/.nii.gz file"]
fn real_nifti_file_roundtrip() {
    let Ok(src) = std::env::var("MEDTAMPER_NIFTI_FILE") else {
        return;
    };
    let f = Fx::new();
    let src = PathBuf::from(src);
    let dst = f.root.path().join(src.file_name().unwrap());
    fs::copy(&src, &dst).unwrap();
    f.sign("acq", &dst, &[]);
    assert_eq!(f.verify(&dst, &[], 0)["label"], "verified");
}
