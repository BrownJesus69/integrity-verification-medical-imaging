//! DICOM integrity verification, signing, and trust-policy commands.
#![deny(missing_docs)]
use clap::{Parser, Subcommand, ValueEnum};
mod analyze;
mod commands;
use trust_policy::{decide, ForensicState, PolicyState, ProvenanceState};

#[derive(Parser)]
#[command(
    name = "medtamper-verify",
    version,
    about = "Sign and verify DICOM series and NIfTI volumes and evaluate trust policy"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}
#[derive(Subcommand)]
enum Commands {
    /// Generate an Ed25519 key pair without overwriting existing files.
    Keygen {
        #[arg(long)]
        out_dir: std::path::PathBuf,
        #[arg(long)]
        name: String,
    },
    /// Print canonical series digests.
    Hash { series_dir: std::path::PathBuf },
    /// Check heuristic series consistency, never cryptographic proof.
    Check {
        #[arg(long)]
        consistency: std::path::PathBuf,
        series_dir: std::path::PathBuf,
    },
    /// Sign canonical series content.
    Sign(commands::SignArgs),
    /// Verify content, provenance and local trust policy.
    Verify(commands::VerifyArgs),
    /// Analyze CT pixels for statistical suspicion, never proof.
    Analyze(analyze::AnalyzeArgs),
    /// Create or extend a local trust store.
    TrustStore {
        #[command(subcommand)]
        command: commands::StoreCommand,
    },
    /// Evaluate trust states; this command does not verify image content or signatures.
    Decide {
        #[arg(long, value_enum)]
        provenance: ProvenanceArg,
        #[arg(long, value_enum)]
        policy: PolicyArg,
        #[arg(long, value_enum)]
        forensic: ForensicArg,
    },
}
#[derive(Clone, Copy, ValueEnum)]
enum ProvenanceArg {
    Missing,
    Malformed,
    SignatureInvalid,
    UntrustedSigner,
    Replayed,
    ContentMismatch,
    Valid,
    ValidDerivation,
}
#[derive(Clone, Copy, ValueEnum)]
enum PolicyArg {
    Compliant,
    Violation,
}
#[derive(Clone, Copy, ValueEnum)]
enum ForensicArg {
    NotRun,
    None,
    Suspicious,
    Inconclusive,
}
fn main() -> anyhow::Result<()> {
    let command = Cli::parse().command;
    let command = match command {
        Commands::Decide { .. } => command,
        other => {
            let code = commands::run(other)?;
            std::process::exit(code);
        }
    };
    let Commands::Decide {
        provenance,
        policy,
        forensic,
    } = command
    else {
        anyhow::bail!("decide dispatch error")
    };
    let p = match provenance {
        ProvenanceArg::Missing => ProvenanceState::Missing,
        ProvenanceArg::Malformed => ProvenanceState::Malformed {
            reason: "CLI-supplied state".into(),
        },
        ProvenanceArg::SignatureInvalid => ProvenanceState::SignatureInvalid,
        ProvenanceArg::UntrustedSigner => ProvenanceState::UntrustedSigner {
            key_id: "CLI-supplied state".into(),
        },
        ProvenanceArg::Replayed => ProvenanceState::Replayed {
            reason: "CLI-supplied state".into(),
        },
        ProvenanceArg::ContentMismatch => ProvenanceState::ContentMismatch { mismatches: vec![] },
        ProvenanceArg::Valid => ProvenanceState::Valid,
        ProvenanceArg::ValidDerivation => ProvenanceState::ValidDerivation {
            parent_manifest_id: "CLI-supplied state".into(),
            transform: "CLI-supplied state".into(),
        },
    };
    let pol = match policy {
        PolicyArg::Compliant => PolicyState::Compliant,
        PolicyArg::Violation => PolicyState::Violation {
            rule: "CLI-supplied state".into(),
        },
    };
    // Scores are not CLI inputs; NaN serializes as null rather than fabricating a score.
    let f = match forensic {
        ForensicArg::NotRun => ForensicState::NotRun,
        ForensicArg::None => ForensicState::NoSuspicion { score: f32::NAN },
        ForensicArg::Suspicious => ForensicState::Suspicious {
            score: f32::NAN,
            region_count: 0,
        },
        ForensicArg::Inconclusive => ForensicState::Inconclusive { score: f32::NAN },
    };
    println!("{}", serde_json::to_string(&decide(&p, &pol, &f))?);
    Ok(())
}
