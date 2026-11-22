//! Command-line exercise of the trust-policy decision table.
#![deny(missing_docs)]
use clap::{Parser, Subcommand, ValueEnum};
use trust_policy::{decide, ForensicState, PolicyState, ProvenanceState};

#[derive(Parser)]
#[command(
    name = "medtamper-verify",
    version,
    about = "Evaluate explicitly supplied trust states"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}
#[derive(Subcommand)]
enum Commands {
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
    let Commands::Decide {
        provenance,
        policy,
        forensic,
    } = Cli::parse().command;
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
