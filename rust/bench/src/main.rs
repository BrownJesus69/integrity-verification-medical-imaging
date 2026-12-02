use anyhow::{ensure, Context, Result};
use bench::{check_known_answers, hash_bytes, median, percentile, seeded_buffer, SplitMix64};
use clap::{Args, Parser, Subcommand};
use inference::{ort_backend::OrtLocalizer, LocalizationModel};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    hint::black_box,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::Instant,
};

#[derive(Parser)]
#[command(
    name = "medtamper-bench",
    version,
    about = "Reproducible E9 systems timings"
)]
struct Cli {
    /// Required path to the strict benchmark TOML configuration.
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Required JSON destination; existing files are never overwritten.
    #[arg(long, global = true)]
    out: Option<PathBuf>,
    #[command(subcommand)]
    command: BenchCommand,
}

#[derive(Subcommand)]
enum BenchCommand {
    /// Compare single-threaded SHA-256 and BLAKE3 throughput.
    Hash,
    /// Measure canonical hashing, signing and provenance verification.
    Series(SeriesArgs),
    /// Measure warm batch-1 ONNX Runtime CPU latency.
    Inference(InferenceArgs),
}

#[derive(Args)]
struct SeriesArgs {
    #[arg(long)]
    verifier: PathBuf,
    #[arg(long)]
    key: PathBuf,
    #[arg(long)]
    trust_store: PathBuf,
    #[arg(long)]
    series: PathBuf,
    #[arg(long)]
    modality: Option<String>,
    #[arg(long)]
    source_ref: Option<String>,
}

/// Pass the verifier absolute, platform-native paths. On Windows this turns `E:/a/b`
/// (as MSYS shells pass it) into `E:\a\b`; E9 timings taken with forward-slash series
/// paths showed 0.3–2 s of extra, run-to-run variable latency outside the verifier.
fn normalized(args: &SeriesArgs) -> Result<SeriesArgs> {
    let absolute = |path: &PathBuf| {
        std::path::absolute(path).with_context(|| format!("resolving {}", path.display()))
    };
    Ok(SeriesArgs {
        verifier: absolute(&args.verifier)?,
        key: absolute(&args.key)?,
        trust_store: absolute(&args.trust_store)?,
        series: absolute(&args.series)?,
        modality: args.modality.clone(),
        source_ref: args.source_ref.clone(),
    })
}

#[derive(Args)]
struct InferenceArgs {
    #[arg(long)]
    dylib: PathBuf,
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    channels: usize,
    #[arg(long)]
    height: usize,
    #[arg(long)]
    width: usize,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Config {
    seed: u64,
    hash: HashConfig,
    series: Runs,
    inference: InferenceConfig,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Runs {
    warmup: usize,
    repeats: usize,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct HashConfig {
    sizes_bytes: Vec<usize>,
    warmup: usize,
    repeats: usize,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct InferenceConfig {
    warmup: usize,
    repeats: usize,
    threads: usize,
}

impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.hash.sizes_bytes.is_empty() && !self.hash.sizes_bytes.contains(&0),
            "hash sizes must be nonempty and positive"
        );
        ensure!(
            [
                self.hash.warmup,
                self.hash.repeats,
                self.series.warmup,
                self.series.repeats,
                self.inference.warmup,
                self.inference.repeats,
                self.inference.threads,
            ]
            .iter()
            .all(|n| *n > 0),
            "warmup, repeats and threads must be positive"
        );
        ensure!(
            self.inference.threads <= i32::MAX as usize,
            "threads exceed i32::MAX"
        );
        Ok(())
    }
}

fn statistics(values: &[f64]) -> Result<Value> {
    Ok(json!({
        "median": median(values)?, "p5": percentile(values, 0.05)?,
        "p95": percentile(values, 0.95)?,
        "mean": values.iter().map(|v| v / values.len() as f64).sum::<f64>(),
    }))
}

fn seconds_report(values: &[f64]) -> Result<Value> {
    Ok(
        json!({"per_run_seconds": values, "first_run_seconds": values.first(),
        "seconds": statistics(values)?}),
    )
}

fn hash_benchmark(config: &Config) -> Result<Value> {
    check_known_answers()?;
    let mut results = Vec::new();
    for &size in &config.hash.sizes_bytes {
        let buffer = seeded_buffer(config.seed, size);
        for algorithm in ["sha256", "blake3"] {
            for _ in 0..config.hash.warmup {
                black_box(hash_bytes(algorithm, black_box(&buffer))?);
            }
            let mut seconds = Vec::new();
            let mut throughput = Vec::new();
            for _ in 0..config.hash.repeats {
                let begin = Instant::now();
                let digest = hash_bytes(algorithm, black_box(&buffer))?;
                let elapsed = begin.elapsed().as_secs_f64();
                black_box(digest);
                ensure!(elapsed > 0.0, "timer resolution too low for hash input");
                seconds.push(elapsed);
                throughput.push(size as f64 / 1_000_000.0 / elapsed);
            }
            results.push(json!({"algorithm": algorithm, "size_bytes": size,
                "per_run_seconds": seconds, "per_run_mb_per_second": throughput,
                "mb_per_second": statistics(&throughput)?}));
        }
    }
    Ok(
        json!({"hashing_threads": 1, "parallel_hashing": false, "bytes_per_mb": 1_000_000,
        "buffer_generator": "SplitMix64, little-endian u64 stream restarted per size",
        "manifest_hash_algorithm": "sha256", "results": results}),
    )
}

fn timed_command(command: &mut Command) -> Result<(f64, Output)> {
    let begin = Instant::now();
    let output = command.output().context("starting verifier process")?;
    let seconds = begin.elapsed().as_secs_f64();
    ensure!(
        output.status.success(),
        "verifier failed ({:?}): {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok((seconds, output))
}

struct SeriesRun {
    times: [f64; 5],
    codes: [i32; 4],
    manifest_bytes: u64,
}

fn series_run(args: &SeriesArgs) -> Result<SeriesRun> {
    let temp = tempfile::tempdir()?;
    let manifest = temp.path().join("manifest.json");
    let (startup, startup_output) = timed_command(Command::new(&args.verifier).arg("--version"))?;
    let (hash, hash_output) =
        timed_command(Command::new(&args.verifier).arg("hash").arg(&args.series))?;
    let mut sign_command = Command::new(&args.verifier);
    sign_command
        .arg("sign")
        .arg("--key")
        .arg(&args.key)
        .args(["--role", "acquisition"])
        .arg("--out")
        .arg(&manifest);
    if let Some(modality) = &args.modality {
        sign_command.args(["--modality", modality]);
    }
    if let Some(source_ref) = &args.source_ref {
        sign_command.args(["--source-ref", source_ref]);
    }
    let (sign, sign_output) = timed_command(sign_command.arg(&args.series))?;
    let (verify, verify_output) = timed_command(
        Command::new(&args.verifier)
            .arg("verify")
            .arg("--trust-store")
            .arg(&args.trust_store)
            .arg("--manifest")
            .arg(&manifest)
            .arg(&args.series),
    )?;
    let decision: Value = serde_json::from_slice(&verify_output.stdout)?;
    ensure!(
        decision["provenance"] == "Valid",
        "verify must report Valid provenance"
    );
    let begin = Instant::now();
    let digest = dicom_integrity::digest_path(&args.series)?;
    let in_process = begin.elapsed().as_secs_f64();
    black_box(digest);
    let codes = [startup_output, hash_output, sign_output, verify_output].map(|output| {
        output
            .status
            .code()
            .context("verifier terminated without exit code")
    });
    let [startup_code, hash_code, sign_code, verify_code] = codes;
    Ok(SeriesRun {
        times: [startup, hash, sign, verify, in_process],
        codes: [startup_code?, hash_code?, sign_code?, verify_code?],
        manifest_bytes: fs::metadata(manifest)?.len(),
    })
}

fn series_benchmark(config: &Config, args: &SeriesArgs) -> Result<Value> {
    // This discovery read precedes warmups; no claim of cold-cache timing is made.
    let digest = dicom_integrity::digest_path(&args.series)?;
    match &digest {
        dicom_integrity::ContentDigest::DicomSeries(_) => {
            ensure!(
                args.source_ref.is_some(),
                "--source-ref is required for DICOM"
            );
        }
        dicom_integrity::ContentDigest::NiftiSet(_) => {
            ensure!(args.modality.is_some(), "--modality is required for NIfTI");
        }
    }
    let mut total_input_bytes = 0_u64;
    let mut names = Vec::new();
    for instance in digest.instances() {
        let path = if args.series.is_file() {
            args.series.clone()
        } else {
            args.series.join(&instance.file_name)
        };
        total_input_bytes = total_input_bytes
            .checked_add(fs::metadata(&path)?.len())
            .context("input byte count overflow")?;
        names.push(file_name(&path)?);
    }
    for _ in 0..config.series.warmup {
        series_run(args)?;
    }
    let mut timings: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::new());
    let mut exit_codes = Vec::new();
    let mut manifest_sizes = Vec::new();
    for _ in 0..config.series.repeats {
        let run = series_run(args)?;
        for (samples, elapsed) in timings.iter_mut().zip(run.times) {
            samples.push(elapsed);
        }
        exit_codes.push(json!({"startup": run.codes[0], "hash": run.codes[1],
            "sign": run.codes[2], "verify": run.codes[3]}));
        manifest_sizes.push(run.manifest_bytes);
    }
    let mut measurements = serde_json::Map::new();
    for (name, values) in ["startup", "hash", "sign", "verify", "digest_in_process"]
        .iter()
        .zip(&timings)
    {
        measurements.insert((*name).into(), seconds_report(values)?);
    }
    Ok(
        json!({"measurements": measurements, "exit_codes": exit_codes,
        "manifest_size_bytes": manifest_sizes, "object_count": digest.instances().len(),
        "total_input_bytes": total_input_bytes, "object_file_names": names,
        "provenance": "Valid", "signer_role": "acquisition",
        "cache_state": "OS file-cache state is not controlled; discovery and warmups precede the first timed run",
        "timing_method": "CLI wall time includes process startup and captured output; startup baseline is not subtracted"}),
    )
}

fn inference_benchmark(config: &Config, args: &InferenceArgs) -> Result<Value> {
    ensure!(
        args.channels > 0
            && args.height > 0
            && args.width > 0
            && args.height.is_multiple_of(16)
            && args.width.is_multiple_of(16),
        "channels, height and width must be positive; height and width must be multiples of 16"
    );
    let shape = [1, args.channels, args.height, args.width];
    let length = shape
        .iter()
        .try_fold(1_usize, |a, b| a.checked_mul(*b))
        .context("input shape overflow")?;
    let mut rng = SplitMix64::new(config.seed);
    let input: Vec<f32> = (0..length)
        .map(|_| (rng.next_u64() >> 40) as f32 / 16_777_216.0)
        .collect();
    let mut model = OrtLocalizer::load(
        &args.dylib,
        &args.model,
        args.channels,
        config.inference.threads,
    )?;
    let mut latency = Vec::new();
    for run in 0..(config
        .inference
        .warmup
        .checked_add(config.inference.repeats)
        .context("inference run count overflow")?)
    {
        let begin = Instant::now();
        let output = model.infer(black_box(&input), shape)?;
        let milliseconds = begin.elapsed().as_secs_f64() * 1000.0;
        ensure!(
            output
                .pixel_logits
                .iter()
                .chain(&output.slice_logits)
                .all(|v| v.is_finite()),
            "inference output is nonfinite"
        );
        black_box(output);
        if run >= config.inference.warmup {
            latency.push(milliseconds);
        }
    }
    Ok(
        json!({"shape": shape, "intra_op_threads": config.inference.threads,
        "execution_provider": "CPU", "per_run_ms": latency,
        "latency_ms": statistics(&latency)?, "outputs_finite": true,
        "timing_method": "warm batch-1 calls; model load and input generation excluded"}),
    )
}

fn file_name(path: &Path) -> Result<String> {
    Ok(path
        .file_name()
        .context("input path must have a file name")?
        .to_str()
        .context("input file name must be UTF-8")?
        .to_owned())
}

fn ensure_outside_series(out: &Path, series: &Path) -> Result<()> {
    let series = series.canonicalize()?;
    if series.is_dir() {
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        ensure!(
            !parent.canonicalize()?.starts_with(series),
            "--out must be outside --series"
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let config_path = cli.config.context("--config is required")?;
    let out = cli.out.context("--out is required")?;
    ensure!(!out.exists(), "output already exists");
    let bytes = fs::read(&config_path).context("reading benchmark config")?;
    let config: Config = toml::from_str(std::str::from_utf8(&bytes)?)?;
    config.validate()?;
    let mut input_names = json!({"config": file_name(&config_path)?});
    let (subcommand, measurements) = match &cli.command {
        BenchCommand::Hash => ("hash", hash_benchmark(&config)?),
        BenchCommand::Series(args) => {
            let args = &normalized(args)?;
            ensure_outside_series(&out, &args.series)?;
            // Explicit manifest paths keep temporary writes outside the input directory.
            let temp_root = std::env::temp_dir().canonicalize()?;
            if args.series.is_dir() {
                ensure!(
                    !temp_root.starts_with(args.series.canonicalize()?),
                    "temporary directory lies inside --series"
                );
            }
            for (name, path) in [
                ("verifier", &args.verifier),
                ("key", &args.key),
                ("trust_store", &args.trust_store),
                ("series", &args.series),
            ] {
                input_names[name] = json!(file_name(path)?);
            }
            ("series", series_benchmark(&config, args)?)
        }
        BenchCommand::Inference(args) => {
            input_names["dylib"] = json!(file_name(&args.dylib)?);
            input_names["model"] = json!(file_name(&args.model)?);
            ("inference", inference_benchmark(&config, args)?)
        }
    };
    let report = json!({"schema": "medtamper.bench/1", "subcommand": subcommand,
        "config_sha256": hex::encode(Sha256::digest(&bytes)), "config": config,
        "tool_version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
        "available_parallelism": std::thread::available_parallelism()?.get(),
        "processor_identifier": std::env::var("PROCESSOR_IDENTIFIER").ok(),
        "timestamp_utc": chrono::Utc::now().to_rfc3339(), "input_file_names": input_names,
        "interpretation": "These are timings on one machine, not guarantees.",
        "measurements": measurements});
    let mut encoded = serde_json::to_vec_pretty(&report)?;
    encoded.push(b'\n');
    let mut output = OpenOptions::new().write(true).create_new(true).open(&out)?;
    output.write_all(&encoded)?;
    println!("{subcommand}: wrote {}", file_name(&out)?);
    Ok(())
}
