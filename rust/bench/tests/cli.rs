//! Tiny synthetic end-to-end benchmark contracts.
use dicom_core::{DataElement, PrimitiveValue, VR};
use dicom_dictionary_std::tags;
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

const CONFIG: &str = "seed = 20261124\n[hash]\nsizes_bytes = [1024]\nwarmup = 1\nrepeats = 3\n[series]\nwarmup = 1\nrepeats = 2\n[inference]\nwarmup = 1\nrepeats = 3\nthreads = 1\n";

struct Fixture {
    root: tempfile::TempDir,
    config: PathBuf,
    out: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let config = root.path().join("bench.toml");
        fs::write(&config, CONFIG).unwrap();
        let out = root.path().join("result.json");
        Self { root, config, out }
    }

    fn command(&self, subcommand: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_medtamper-bench"));
        command
            .arg("--config")
            .arg(&self.config)
            .arg("--out")
            .arg(&self.out)
            .arg(subcommand);
        command
    }

    fn report(&self) -> Value {
        serde_json::from_slice(&fs::read(&self.out).unwrap()).unwrap()
    }
}

fn success(command: &mut Command) -> Output {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn hash_json_contract() {
    let f = Fixture::new();
    let output = success(&mut f.command("hash"));
    assert_eq!(String::from_utf8(output.stdout).unwrap().lines().count(), 1);
    let v = f.report();
    assert_eq!(v["schema"], "medtamper.bench/1");
    assert_eq!(v["subcommand"], "hash");
    assert_eq!(
        v["config_sha256"],
        hex::encode(Sha256::digest(CONFIG.as_bytes()))
    );
    assert_eq!(v["config"]["seed"], 20261124);
    assert_eq!(v["input_file_names"]["config"], "bench.toml");
    assert!(v["available_parallelism"].as_u64().unwrap() > 0);
    chrono::DateTime::parse_from_rfc3339(v["timestamp_utc"].as_str().unwrap()).unwrap();
    let m = &v["measurements"];
    assert_eq!(m["hashing_threads"], 1);
    assert_eq!(m["bytes_per_mb"], 1_000_000);
    let results = m["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    for (result, algorithm) in results.iter().zip(["sha256", "blake3"]) {
        assert_eq!(result["algorithm"], algorithm);
        assert_eq!(result["per_run_seconds"].as_array().unwrap().len(), 3);
        let rates = result["per_run_mb_per_second"].as_array().unwrap();
        assert_eq!(rates.len(), 3);
        assert!(rates.iter().all(|v| v.as_f64().unwrap() > 0.0));
        for stat in ["median", "p5", "p95"] {
            assert!(result["mb_per_second"][stat].as_f64().unwrap() > 0.0);
        }
    }
    assert!(!fs::read_to_string(&f.out)
        .unwrap()
        .contains(f.root.path().to_str().unwrap()));
}

#[test]
fn refuses_existing_output() {
    let f = Fixture::new();
    fs::write(&f.out, b"keep me").unwrap();
    assert!(!f.command("hash").output().unwrap().status.success());
    assert_eq!(fs::read(&f.out).unwrap(), b"keep me");
}

#[test]
fn rejects_invalid_configs() {
    let f = Fixture::new();
    for invalid in [
        format!("unknown = 1\n{CONFIG}"),
        CONFIG.replace("sizes_bytes = [1024]", "sizes_bytes = [1024]\nunknown = 1"),
        CONFIG.replace("[series]", "[series]\nunknown = 1"),
        CONFIG.replace("threads = 1", "threads = 1\nunknown = 1"),
        CONFIG.replace("repeats = 3", "repeats = 0"),
        CONFIG.replace("repeats = 2", "repeats = 0"),
        CONFIG.replace("warmup = 1", "warmup = 0"),
        CONFIG.replace("threads = 1", "threads = 0"),
        CONFIG.replace("sizes_bytes = [1024]", "sizes_bytes = []"),
        CONFIG.replace("sizes_bytes = [1024]", "sizes_bytes = [0]"),
    ] {
        fs::write(&f.config, invalid).unwrap();
        assert!(!f.command("hash").output().unwrap().status.success());
        assert!(!f.out.exists());
    }
}

#[test]
fn inference_validates_arguments_without_runtime() {
    let f = Fixture::new();
    for (channels, height, width) in [
        ("0", "16", "16"),
        ("1", "0", "16"),
        ("1", "15", "16"),
        ("1", "16", "17"),
    ] {
        let output = f
            .command("inference")
            .args([
                "--dylib",
                "missing.dll",
                "--model",
                "missing.onnx",
                "--channels",
                channels,
                "--height",
                height,
                "--width",
                width,
            ])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("must be positive"));
        assert!(!f.out.exists());
    }
    assert!(!f.command("inference").output().unwrap().status.success());
}

fn synthetic_series(dir: &Path) {
    fs::create_dir(dir).unwrap();
    for i in 0..3_u16 {
        let mut object = InMemDicomObject::new_empty();
        for (tag, vr, value) in [
            (
                tags::SOP_CLASS_UID,
                VR::UI,
                "1.2.840.10008.5.1.4.1.1.2".to_owned(),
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
            (
                tags::PHOTOMETRIC_INTERPRETATION,
                VR::CS,
                "MONOCHROME2".into(),
            ),
        ] {
            object.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
        }
        for (tag, value) in [
            (tags::ROWS, 8),
            (tags::COLUMNS, 8),
            (tags::SAMPLES_PER_PIXEL, 1),
            (tags::BITS_ALLOCATED, 16),
            (tags::BITS_STORED, 12),
            (tags::HIGH_BIT, 11),
            (tags::PIXEL_REPRESENTATION, 0),
        ] {
            object.put(DataElement::new(
                tag,
                VR::US,
                PrimitiveValue::from(value as u16),
            ));
        }
        let values: Vec<u16> = (0..64).map(|n| n + i * 64).collect();
        object.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U16(values.into()),
        ));
        object
            .with_meta(FileMetaTableBuilder::new().transfer_syntax("1.2.840.10008.1.2.1"))
            .unwrap()
            .write_to_file(dir.join(format!("{i}.dcm")))
            .unwrap();
    }
}

fn snapshot(dir: &Path) -> BTreeMap<PathBuf, String> {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (
                e.path(),
                hex::encode(Sha256::digest(fs::read(e.path()).unwrap())),
            )
        })
        .collect()
}

fn verifier() -> PathBuf {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    // Cargo exposes CARGO_BIN_EXE only for this package: explicitly build the other
    // package, then use its debug binary, respecting an alternate target directory.
    success(
        Command::new(env!("CARGO"))
            .current_dir(workspace)
            .env("CARGO_BUILD_JOBS", "2")
            .args(["build", "-p", "verifier"]),
    );
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace.join("target"));
    let target = if target.is_absolute() {
        target
    } else {
        workspace.join(target)
    };
    target
        .join("debug")
        .join(format!("medtamper-verify{}", std::env::consts::EXE_SUFFIX))
}

#[test]
fn synthetic_series_roundtrip_and_read_only_inputs() {
    let f = Fixture::new();
    let verifier = verifier();
    let dir = f.root.path().join("series");
    synthetic_series(&dir);
    let before = snapshot(&dir);
    let store = f.root.path().join("trust.json");
    let key = f.root.path().join("acq.key.json");
    success(
        Command::new(&verifier)
            .args(["keygen", "--name", "acq", "--out-dir"])
            .arg(f.root.path()),
    );
    success(
        Command::new(&verifier)
            .args(["trust-store", "init", "--out"])
            .arg(&store),
    );
    success(
        Command::new(&verifier)
            .args(["trust-store", "add-key", "--store"])
            .arg(&store)
            .arg("--pub")
            .arg(f.root.path().join("acq.pub.json"))
            .args([
                "--roles",
                "acquisition",
                "--modalities",
                "CT",
                "--not-before",
                "2020-01-01T00:00:00Z",
            ]),
    );
    let mut command = f.command("series");
    command
        .arg("--verifier")
        .arg(&verifier)
        .arg("--key")
        .arg(&key)
        .arg("--trust-store")
        .arg(&store)
        .arg("--series")
        .arg(&dir)
        .args(["--source-ref", "synthetic"]);
    success(&mut command);
    let v = f.report();
    let m = &v["measurements"];
    assert_eq!(m["object_count"], 3);
    assert_eq!(
        m["total_input_bytes"].as_u64().unwrap(),
        before
            .keys()
            .map(|p| fs::metadata(p).unwrap().len())
            .sum::<u64>()
    );
    assert_eq!(m["provenance"], "Valid");
    assert!(m["manifest_size_bytes"]
        .as_array()
        .unwrap()
        .iter()
        .all(|s| s.as_u64().unwrap() > 0));
    for run in m["exit_codes"].as_array().unwrap() {
        assert!(run.as_object().unwrap().values().all(|code| code == 0));
    }
    for step in ["startup", "hash", "sign", "verify", "digest_in_process"] {
        let report = &m["measurements"][step];
        let samples = report["per_run_seconds"].as_array().unwrap();
        assert_eq!(samples.len(), 2);
        assert_eq!(report["first_run_seconds"], samples[0]);
    }
    assert_eq!(snapshot(&dir), before);
    fs::remove_file(&f.out).unwrap();
    let mut forbidden = Command::new(env!("CARGO_BIN_EXE_medtamper-bench"));
    let rejected = forbidden
        .arg("series")
        .arg("--config")
        .arg(&f.config)
        .arg("--out")
        .arg(dir.join("forbidden.json"))
        .arg("--verifier")
        .arg(&verifier)
        .arg("--key")
        .arg(&key)
        .arg("--trust-store")
        .arg(&store)
        .arg("--series")
        .arg(&dir)
        .args(["--source-ref", "synthetic"])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("outside --series"));
    assert_eq!(snapshot(&dir), before);
    let encoded = serde_json::to_string(&v).unwrap();
    assert!(!encoded.contains(&f.root.path().to_string_lossy().replace('\\', "\\\\")));
}

#[test]
#[ignore = "needs MEDTAMPER_ORT_DYLIB and MEDTAMPER_ONNX_FIXTURE"]
fn inference_smoke() {
    let f = Fixture::new();
    let dylib =
        PathBuf::from(std::env::var_os("MEDTAMPER_ORT_DYLIB").expect("MEDTAMPER_ORT_DYLIB"));
    let fixture_dir =
        PathBuf::from(std::env::var_os("MEDTAMPER_ONNX_FIXTURE").expect("MEDTAMPER_ONNX_FIXTURE"));
    let fixture = inference::fixture::Fixture::load(&fixture_dir).unwrap();
    let [_, channels, height, width] = fixture.input_shape;
    success(
        f.command("inference")
            .arg("--dylib")
            .arg(dylib)
            .arg("--model")
            .arg(fixture_dir.parent().unwrap().join("model.onnx"))
            .args([
                "--channels",
                &channels.to_string(),
                "--height",
                &height.to_string(),
                "--width",
                &width.to_string(),
            ]),
    );
    let v = f.report();
    assert_eq!(v["measurements"]["per_run_ms"].as_array().unwrap().len(), 3);
    assert_eq!(v["measurements"]["outputs_finite"], true);
}
