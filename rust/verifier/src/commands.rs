use crate::Commands;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, SecondsFormat, Utc};
use clap::{Args, Subcommand};
use dicom_integrity::{digest_path, nifti::object_ref_for, ContentDigest};
use manifest::{
    ManifestBody, ObjectEntry, PublicKeyFile, SecretKeyFile, SignedManifest, Subject, SubjectKind,
};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};
use trust_policy::{
    decide, evaluate_provenance, Action, ContentSummary, ForensicState, TrustStore, TrustedKey,
    TRUST_STORE_VERSION,
};

#[derive(Args)]
pub(crate) struct SignArgs {
    #[arg(long)]
    key: PathBuf,
    #[arg(long)]
    role: String,
    /// Free-text source reference (required for DICOM; NIfTI defaults to the case id).
    #[arg(long)]
    source_ref: Option<String>,
    /// Declared modality (required for NIfTI; must match the header for DICOM).
    #[arg(long)]
    modality: Option<String>,
    #[arg(long, requires = "derivation")]
    parent: Option<PathBuf>,
    #[arg(long, requires = "parent")]
    derivation: Option<String>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// DICOM series directory, NIfTI case directory, or a single .nii/.nii.gz file.
    #[arg(value_name = "PATH")]
    series_dir: PathBuf,
}
#[derive(Args)]
pub(crate) struct VerifyArgs {
    #[arg(long)]
    trust_store: PathBuf,
    #[arg(long)]
    manifest: Option<PathBuf>,
    #[arg(long)]
    parent: Option<PathBuf>,
    #[arg(long)]
    now: Option<String>,
    #[arg(long)]
    audit_log: Option<PathBuf>,
    /// DICOM series directory, NIfTI case directory, or a single .nii/.nii.gz file.
    #[arg(value_name = "PATH")]
    series_dir: PathBuf,
}
#[derive(Subcommand)]
pub(crate) enum StoreCommand {
    /// Create an empty trust store; refuse overwrite.
    Init {
        #[arg(long)]
        out: PathBuf,
    },
    /// Add a public key with explicit roles and modalities.
    AddKey {
        #[arg(long)]
        store: PathBuf,
        #[arg(long = "pub")]
        public: PathBuf,
        #[arg(long, value_delimiter = ',')]
        roles: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        modalities: Vec<String>,
        #[arg(long)]
        not_before: Option<String>,
        #[arg(long)]
        not_after: Option<String>,
    },
}
fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("reading {}", path.display()))
}
fn json<T: serde::Serialize>(path: &Path, value: &T, create: bool) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true);
    if create {
        options.create_new(true);
    } else {
        options.create(true).truncate(true);
    }
    let mut file = options
        .open(path)
        .with_context(|| format!("writing {}", path.display()))?;
    file.write_all(&serde_json::to_vec_pretty(value)?)?;
    file.write_all(b"\n")?;
    Ok(())
}
fn date(value: &str) -> Result<DateTime<Utc>> {
    Ok(DateTime::parse_from_rfc3339(value)?.with_timezone(&Utc))
}
fn summary(d: &ContentDigest) -> ContentSummary {
    let objects = d
        .instances()
        .iter()
        .map(|o| ObjectEntry {
            object_ref: o.object_ref.clone(),
            pixel_sha256: o.pixel_sha256.clone(),
            metadata_sha256: o.metadata_sha256.clone(),
            position_index: o.position_index,
        })
        .collect();
    match d {
        ContentDigest::DicomSeries(s) => ContentSummary {
            canon: s.canon.clone(),
            kind: SubjectKind::DicomSeries,
            study_uid: Some(s.study_uid.clone()),
            series_uid: Some(s.series_uid.clone()),
            case_id: None,
            modality: Some(s.modality.clone()),
            series_structure_sha256: s.series_structure_sha256.clone(),
            objects,
        },
        ContentDigest::NiftiSet(n) => ContentSummary {
            canon: n.canon.clone(),
            kind: SubjectKind::NiftiVolume,
            study_uid: None,
            series_uid: None,
            case_id: Some(n.case_id.clone()),
            modality: None,
            series_structure_sha256: n.series_structure_sha256.clone(),
            objects,
        },
    }
}
/// Default manifest path: `<dir>/medtamper.manifest.json`, or for a single NIfTI file
/// the sibling `<object_ref>.medtamper.json`.
fn default_manifest(path: &Path) -> PathBuf {
    if path.is_file() {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        path.with_file_name(format!("{}.medtamper.json", object_ref_for(name)))
    } else {
        path.join("medtamper.manifest.json")
    }
}
fn sign(args: SignArgs) -> Result<()> {
    let key: SecretKeyFile = serde_json::from_slice(&read(&args.key)?)?;
    let d = digest_path(&args.series_dir)?;
    let content = summary(&d);
    let (subject, modality) = match &d {
        ContentDigest::DicomSeries(s) => {
            if args.modality.as_deref().is_some_and(|m| m != s.modality) {
                bail!(
                    "--modality {:?} does not match the DICOM header ({:?})",
                    args.modality,
                    s.modality
                );
            }
            let Some(source_ref) = args.source_ref else {
                bail!("--source-ref is required for DICOM content");
            };
            (
                Subject {
                    kind: SubjectKind::DicomSeries,
                    study_uid: Some(s.study_uid.clone()),
                    series_uid: Some(s.series_uid.clone()),
                    source_ref,
                },
                s.modality.clone(),
            )
        }
        ContentDigest::NiftiSet(n) => {
            let Some(modality) = args.modality else {
                bail!("--modality is required for NIfTI content (it is not recorded in the file)");
            };
            if args.source_ref.as_deref().is_some_and(|r| r != n.case_id) {
                bail!("--source-ref must equal the NIfTI case id {:?}", n.case_id);
            }
            (
                Subject {
                    kind: SubjectKind::NiftiVolume,
                    study_uid: None,
                    series_uid: None,
                    source_ref: n.case_id.clone(),
                },
                modality,
            )
        }
    };
    let parent = args
        .parent
        .as_ref()
        .map(|p| SignedManifest::from_json(&read(p)?).map_err(anyhow::Error::from))
        .transpose()?;
    let body = ManifestBody {
        schema: manifest::SCHEMA_VERSION.into(),
        manifest_id: manifest::random_manifest_id()?,
        created_utc: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
        signer_key_id: key.key_id.clone(),
        signer_public_key_hex: key.public_key_hex.clone(),
        signer_role: args.role,
        canon: d.canon().into(),
        subject,
        modality,
        series_structure_sha256: d.series_structure_sha256().into(),
        objects: content.objects,
        parent_manifest_id: parent.map(|p| p.body.manifest_id),
        derivation: args.derivation,
    };
    json(
        &args
            .out
            .unwrap_or_else(|| default_manifest(&args.series_dir)),
        &manifest::sign(body, &key)?,
        false,
    )
}
fn optional_read(path: Option<&Path>) -> Result<Option<Vec<u8>>> {
    path.map(read).transpose()
}
fn verify(args: VerifyArgs) -> Result<i32> {
    let d = match digest_path(&args.series_dir) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("{e}");
            return Ok(3);
        }
    };
    let store = TrustStore::from_json(&read(&args.trust_store)?)?;
    let now = args
        .now
        .as_deref()
        .map(date)
        .transpose()?
        .unwrap_or_else(Utc::now);
    let default = default_manifest(&args.series_dir);
    let path = if let Some(p) = args.manifest.as_deref() {
        Some(p)
    } else {
        match fs::metadata(&default) {
            Ok(_) => Some(default.as_path()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        }
    };
    let bytes = optional_read(path)?;
    let parent = optional_read(args.parent.as_deref())?;
    let content = summary(&d);
    let (p, pol) = evaluate_provenance(bytes.as_deref(), parent.as_deref(), &content, &store, now);
    let decision = decide(&p, &pol, &ForensicState::NotRun);
    if let Some(path) = args.audit_log {
        let id = bytes
            .as_deref()
            .and_then(|b| SignedManifest::from_json(b).ok())
            .map(|m| m.body.manifest_id);
        let line = serde_json::json!({"timestamp_utc":now.to_rfc3339_opts(SecondsFormat::Secs,true),"verifier_version":env!("CARGO_PKG_VERSION"),"study_uid":content.study_uid,"series_uid":content.series_uid,"case_id":content.case_id,"manifest_id":id,"action":decision.action,"label":decision.label,"basis":decision.basis,"provenance":decision.provenance,"policy":decision.policy});
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        let mut encoded = serde_json::to_vec(&line)?;
        encoded.push(b'\n');
        f.write_all(&encoded)?;
    }
    println!("{}", serde_json::to_string(&decision)?);
    Ok(match decision.action {
        Action::Accept | Action::AcceptWithAdvisory => 0,
        Action::ReviewRequired => 10,
        Action::Quarantine => 20,
        Action::Reject => 30,
    })
}
fn store(command: StoreCommand) -> Result<()> {
    match command {
        StoreCommand::Init { out } => json(
            &out,
            &TrustStore {
                version: TRUST_STORE_VERSION.into(),
                require_manifest: false,
                allowed_derivations: vec!["lossless-transcode".into()],
                keys: vec![],
            },
            true,
        ),
        StoreCommand::AddKey {
            store,
            public,
            roles,
            modalities,
            not_before,
            not_after,
        } => {
            let mut ts = TrustStore::from_json(&read(&store)?)?;
            let pk: PublicKeyFile = serde_json::from_slice(&read(&public)?)?;
            if pk.algorithm != "ed25519" {
                bail!("unsupported public key algorithm");
            }
            if roles.is_empty()
                || roles
                    .iter()
                    .any(|r| !["acquisition", "archive", "derivation"].contains(&r.as_str()))
                || modalities.is_empty()
            {
                bail!("explicit valid roles and modalities required");
            }
            if ts.keys.iter().any(|k| k.key_id == pk.key_id) {
                bail!("key already exists");
            }
            let start = not_before
                .as_deref()
                .map(date)
                .transpose()?
                .unwrap_or_else(Utc::now);
            let end = not_after.as_deref().map(date).transpose()?;
            if end.is_some_and(|e| e < start) {
                bail!("key validity interval is reversed");
            }
            ts.keys.push(TrustedKey {
                key_id: pk.key_id,
                public_key_hex: pk.public_key_hex,
                roles,
                modalities,
                not_before: start,
                not_after: end,
                revoked: false,
            });
            json(&store, &ts, false)
        }
    }
}
pub(crate) fn run(command: Commands) -> Result<i32> {
    match command {
        Commands::Keygen { out_dir, name } => {
            if name.is_empty()
                || Path::new(&name).file_name().and_then(|s| s.to_str()) != Some(&name)
                || name.contains(['/', '\\'])
            {
                bail!("name must be a file label");
            }
            fs::create_dir_all(&out_dir)?;
            let secret = out_dir.join(format!("{name}.key.json"));
            let public = out_dir.join(format!("{name}.pub.json"));
            if secret.exists() || public.exists() {
                bail!("key files already exist");
            }
            let (sk, pk) = manifest::generate_keypair()?;
            json(&secret, &sk, true)?;
            json(&public, &pk, true)?;
            println!("{}", pk.key_id);
        }
        Commands::Hash { series_dir } => {
            println!("{}", serde_json::to_string(&digest_path(&series_dir)?)?)
        }
        Commands::Sign(args) => sign(args)?,
        Commands::Verify(args) => return verify(args),
        Commands::TrustStore { command } => store(command)?,
        Commands::Decide { .. } => bail!("decide dispatch error"),
    }
    Ok(0)
}
