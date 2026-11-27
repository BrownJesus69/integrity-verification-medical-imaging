"""Run controlled trust scenarios and persist deterministic, auditable results."""

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from medtamper import trust
from medtamper.trust_sim import TrustSimError
from medtamper.trust_sim.localization import LOCALIZATION_COLUMNS, localize
from medtamper.trust_sim.scenarios import (
    SCENARIOS,
    binding_changed,
    expected,
    forge_manifest,
    truncate_manifest,
)
from medtamper.trust_sim.transcode import transcode
from medtamper.trust_sim.verifier import Verifier


def contained(root: Path, relative: str) -> Path:
    """Return a strict descendant, rejecting lexical escapes and escapes through links.

    Only the deepest existing ancestor is resolved (strictly). Non-strict resolution of a
    not-yet-created path is unreliable on Windows while other workers create sibling
    directories: it can return the path with a ``//?/`` prefix, which then fails a correct
    containment check.
    """
    rel = Path(relative)
    if (
        rel.is_absolute()
        or rel.drive
        or not rel.parts
        or ".." in rel.parts
        or "\\" in relative
        or ":" in relative
    ):
        raise TrustSimError(f"Path escapes its root: {relative}")
    base = root.resolve(strict=True)
    path = base.joinpath(*rel.parts)
    existing = path
    while not os.path.lexists(existing):
        existing = existing.parent
    real = existing.resolve(strict=True)
    if path == base or not real.is_relative_to(base):
        raise TrustSimError(f"Path escapes its root: {relative} (resolved {real!r}, root {base!r})")
    return path


def write_json(path: Path, value: Any) -> None:
    """Write strict UTF-8 JSON, creating only explicitly requested parents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    """Stream a file digest without loading the executable into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Simulation:
    """Run-scoped secrets, source manifests, workers and measurements."""

    def __init__(
        self,
        cfg: dict[str, Any],
        data: Path,
        pilot: Path,
        run: Path,
        binary: Path,
        tamper_version: str,
    ) -> None:
        self.cfg, self.data, self.pilot, self.run = cfg, data, pilot, run
        self.verifier = Verifier(binary)
        self.tamper_version = tamper_version
        self.sources: dict[tuple[str, str], tuple[dict[str, Any], Path, Path]] = {}
        self.donors: dict[tuple[str, str], Path] = {}

    def sign(
        self,
        image: Path,
        recipe: dict[str, Any],
        out: Path,
        key: str = "acq",
        parent: Path | None = None,
    ) -> None:
        """Sign content, always directing the manifest into the run directory."""
        out.parent.mkdir(parents=True, exist_ok=True)
        args: list[str | Path] = [
            "sign",
            "--key",
            self.run / "keys" / f"{key}.key.json",
            "--role",
            "derivation" if parent else "acquisition",
            "--out",
            out,
        ]
        if recipe["dataset"] == "lidc":
            args += ["--source-ref", recipe["subject_id"]]
        else:
            args += ["--modality", self.cfg["modality"][recipe["dataset"]]]
        if parent:
            args += ["--parent", parent, "--derivation", "lossless-transcode"]
        self.verifier.call([*args, image], f"{recipe['sample_id']}: sign {key}")

    def setup(self, all_rows: pd.DataFrame, selected: pd.DataFrame) -> None:
        """Create keys/stores and source/donor manifests once before threading."""
        self.setup_keys()
        self.setup_sources(all_rows, selected)

    def setup_keys(self) -> None:
        """Create run-scoped signing keys, stores and temporary directory."""
        for name in ("acq", "deriv", "foreign", "ct_only", "mr_only"):
            self.verifier.call(
                ["keygen", "--out-dir", self.run / "keys", "--name", name], f"setup key {name}"
            )
        stores = self.run / "stores"
        stores.mkdir()
        store = stores / "store.json"
        self.verifier.call(["trust-store", "init", "--out", store], "setup store")
        for name, roles, modalities in (
            ("acq", "acquisition,archive", "CT,MR"),
            ("deriv", "derivation", "CT,MR"),
            ("ct_only", "acquisition,archive", "CT"),
            ("mr_only", "acquisition,archive", "MR"),
        ):
            self.verifier.call(
                [
                    "trust-store",
                    "add-key",
                    "--store",
                    store,
                    "--pub",
                    self.run / "keys" / f"{name}.pub.json",
                    "--roles",
                    roles,
                    "--modalities",
                    modalities,
                    "--not-before",
                    self.cfg["not_before"],
                ],
                f"setup trust {name}",
            )
        base = json.loads(store.read_text())
        base["require_manifest"] = True
        write_json(stores / "store_required.json", base)
        base["require_manifest"] = False
        acq_id = json.loads((self.run / "keys/acq.pub.json").read_text())["key_id"]
        for key in base["keys"]:
            if key["key_id"] == acq_id:
                key["not_after"] = self.cfg["expired_not_after"]
        write_json(stores / "store_expired.json", base)
        (self.run / "tmp").mkdir()

    def setup_sources(
        self,
        all_rows: pd.DataFrame,
        selected: pd.DataFrame,
        recipes: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Sign selected sources and deterministic replay donors, reusing prior manifests."""
        needed = set(zip(selected.dataset, selected.subject_id, strict=True))
        donor_ids = {}
        for dataset, frame in all_rows.groupby("dataset"):
            subjects = sorted(frame.subject_id.unique())
            if len(subjects) < 2 and any(d == dataset for d, _ in needed):
                raise TrustSimError(f"Replay needs two different pilot subjects in {dataset}")
            for i, subject in enumerate(subjects):
                if (dataset, subject) in needed:
                    donor_ids[dataset, subject] = (dataset, subjects[(i + 1) % len(subjects)])
        needed.update(donor_ids.values())
        for dataset, subject in sorted(needed):
            if (dataset, subject) in self.sources:
                continue
            row = all_rows[(all_rows.dataset == dataset) & (all_rows.subject_id == subject)].iloc[0]
            recipe = (
                recipes[row.sample_id]
                if recipes is not None
                else json.loads((contained(self.pilot, row.sample_id) / "recipe.json").read_text())
            )
            source = contained(self.data, recipe["source"]["rel_path"])
            manifest = self.run / "manifests/source" / dataset / f"{subject}.json"
            self.sign(source, recipe, manifest)
            self.sources[dataset, subject] = (recipe, source, manifest)
        self.donors.update({key: self.sources[donor][2] for key, donor in donor_ids.items()})

    def sample(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """Evaluate all eleven scenarios for one sample with local temporary content."""
        sample_id = row["sample_id"]
        try:
            return self._sample(row)
        except TrustSimError:
            raise
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise TrustSimError(f"{sample_id}: sample operation failed: {exc}") from exc

    def _sample(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        sample_id = row["sample_id"]
        sample = contained(self.pilot, sample_id)
        recipe = json.loads((sample / "recipe.json").read_text())
        dataset, subject = row["dataset"], row["subject_id"]
        _, source, original = self.sources[dataset, subject]
        image = sample / "image"
        if dataset == "msd":
            case = recipe["source"]["case_id"]
            image = contained(self.run, f"stage/msd/{subject}/{row['family']}/{case}.nii.gz")
            image.parent.mkdir(parents=True)
            os.link(sample / "image.nii.gz", image)
        default = (
            image / "medtamper.manifest.json"
            if image.is_dir()
            else (image.with_name(image.name.removesuffix(".nii.gz") + ".medtamper.json"))
        )
        if default.exists():
            raise TrustSimError(f"{sample_id}: default manifest exists: {default}")
        manifests = contained(self.run, f"manifests/samples/{sample_id}")
        manifests.mkdir(parents=True)
        raw = original.read_bytes()
        malformed = manifests / "malformed.json"
        malformed.write_bytes(truncate_manifest(raw))
        forged = manifests / "forged.json"
        digest = self.verifier.json(["hash", image], f"{sample_id}: forged_manifest hash")
        clean = row["family"] == "clean"
        rebound = binding_changed(recipe)
        forged.write_bytes(forge_manifest(raw, digest, clean))
        rows = []
        for scenario in self.cfg["scenarios"]:
            manifest: Path | None = original
            store = self.run / "stores/store.json"
            parent = None
            content = image
            with tempfile.TemporaryDirectory(dir=self.run / "tmp", prefix="scenario-") as tmp:
                if scenario in ("stripped", "stripped_required"):
                    manifest = None
                    if scenario == "stripped_required":
                        store = self.run / "stores/store_required.json"
                elif scenario == "malformed":
                    manifest = malformed
                elif scenario == "forged_manifest":
                    manifest = forged
                elif scenario == "expired_signer":
                    store = self.run / "stores/store_expired.json"
                elif scenario == "replayed":
                    manifest = self.donors[dataset, subject]
                elif scenario in (
                    "foreign_signer",
                    "unauthorized_modality",
                    "signed_after_tamper",
                    "lossless_derivation",
                ):
                    manifest = manifests / f"{scenario}.json"
                    key = "acq"
                    if scenario == "foreign_signer":
                        key = "foreign"
                    elif scenario == "unauthorized_modality":
                        key = "mr_only" if dataset == "lidc" else "ct_only"
                    elif scenario == "lossless_derivation":
                        key, parent = "deriv", original
                        content = transcode(image, Path(tmp) / "content")
                    self.sign(content, recipe, manifest, key, parent)
                args: list[str | Path] = [
                    "--trust-store",
                    store,
                    "--audit-log",
                    self.run / "audit.jsonl",
                ]
                if manifest is not None:
                    args += ["--manifest", manifest]
                if parent:
                    args += ["--parent", parent]
                observation = self.verifier.verify([*args, content], f"{sample_id}: {scenario}")
            p, pol, decision = observation.provenance, observation.policy, observation.decision
            exp = expected(clean, scenario, rebound)
            actual = (p.kind.value, pol.rule, decision["label"], observation.exit_code)
            mirror = trust.decide(p, pol, trust.ForensicState(trust.ForensicKind.NOT_RUN))
            result = {
                key: row[key]
                for key in ("sample_id", "dataset", "subject_id", "split", "family", "held_out")
            }
            result.update(dict.fromkeys(LOCALIZATION_COLUMNS))
            result.update(
                is_clean=clean,
                binding_changed=rebound,
                scenario=scenario,
                expected_provenance=exp.provenance,
                expected_policy_rule=exp.policy_rule,
                expected_label=exp.label,
                expected_exit=exp.exit_code,
                observed_provenance=p.kind.value,
                observed_policy_rule=pol.rule,
                observed_label=decision["label"],
                observed_action=decision["action"],
                observed_basis=decision["basis"],
                observed_exit=observation.exit_code,
                match=actual == (exp.provenance, exp.policy_rule, exp.label, exp.exit_code),
                python_mirror_match=mirror.label == decision["label"],
                n_mismatches=len(p.mismatches),
                mismatch_components=",".join(sorted({m.component.value for m in p.mismatches})),
                verify_seconds=observation.seconds,
                manifest_bytes=manifest.stat().st_size if manifest else 0,
                observed_details=json.dumps(decision, sort_keys=True),
            )
            # Localization is scored only where the specification expects a content
            # comparison; a rebound sample fails binding first and has no target.
            if scenario == "source_signed" and exp.provenance == "ContentMismatch":
                result.update(localize(recipe, sample, source, p.mismatches))
            rows.append(result)
        return rows

    def execute(
        self, selected: pd.DataFrame, workers: int, *, persist: bool = True
    ) -> pd.DataFrame:
        """Gather workers in sample order and write results only after all complete."""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(self.sample, selected.to_dict("records")))
        frame = pd.DataFrame([row for batch in batches for row in batch])
        order = {name: i for i, name in enumerate(SCENARIOS)}
        frame = frame.sort_values(
            ["sample_id", "scenario"], key=lambda s: s.map(order) if s.name == "scenario" else s
        )
        frame = frame.reset_index(drop=True).convert_dtypes()
        if persist:
            frame.to_csv(self.run / "trust_states.csv", index=False)
            frame.to_parquet(self.run / "trust_states.parquet", index=False)
        return frame

    def summarize(self, frame: pd.DataFrame) -> dict[str, Any]:
        """Aggregate outcomes, localization, latency and reproducibility metadata."""
        matches = (
            frame.groupby(["scenario", "is_clean"], sort=False)
            .agg(
                rows=("match", "size"),
                matches=("match", "sum"),
                mirror_matches=("python_mirror_match", "sum"),
            )
            .reset_index()
        )
        confusion = frame.groupby(["expected_provenance", "observed_provenance"]).size()
        loc = frame[frame.localization_granularity.notna()]
        localization = []
        for (dataset, family), group in loc.groupby(["dataset", "family"]):
            record = dict(dataset=dataset, family=family, rows=len(group))
            for column in group.columns:
                if column.endswith(("_precision", "_recall", "_exact")):
                    record[column] = float(group[column].mean())
            record["extra_structure"] = group.extra_structure.tolist()
            localization.append(record)
        versions = {
            name: importlib.metadata.version(name)
            for name in ("medtamper", "pydicom", "nibabel", "numpy", "pandas", "pyarrow")
        }
        versions["python"] = platform.python_version()
        versions["verifier"] = self.verifier.call(["--version"], "version")[0].strip()
        config_raw = json.dumps(self.cfg, sort_keys=True, separators=(",", ":")).encode()
        summary = dict(
            rows=len(frame),
            samples=int(frame.sample_id.nunique()),
            matches=int(frame.match.sum()),
            python_mirror_matches=int(frame.python_mirror_match.sum()),
            matches_per_scenario=matches.to_dict("records"),
            provenance_confusion=[
                dict(expected=e, observed=o, rows=int(n)) for (e, o), n in confusion.items()
            ],
            localization=localization,
            verify_latency=[
                dict(
                    dataset=dataset,
                    median=float(g.verify_seconds.median()),
                    p95=float(g.verify_seconds.quantile(0.95)),
                )
                for dataset, g in frame.groupby("dataset")
            ],
            software_versions=versions,
            verifier_sha256=sha256(self.verifier.binary),
            config_sha256=hashlib.sha256(config_raw).hexdigest(),
            config_sha256_encoding="sorted compact parsed TOML JSON, including worker override",
            tamper_version=self.tamper_version,
        )
        write_json(self.run / "summary.json", summary)
        return summary


def run_simulation(
    cfg: dict[str, Any],
    data: Path,
    pilot: Path,
    binary: Path,
    tamper_version: str,
    subjects: list[str] | None = None,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate selection and safely initialize a run, refusing accidental replacement."""
    all_rows = pd.read_csv(pilot / "index.csv", keep_default_na=False)
    all_rows = all_rows[all_rows.status.eq("written")].sort_values("sample_id")
    selected = all_rows
    if subjects:
        unknown = set(subjects) - set(all_rows.subject_id)
        if unknown:
            raise TrustSimError(f"Unknown written pilot subjects: {sorted(unknown)}")
        selected = all_rows[all_rows.subject_id.isin(subjects)]
    if selected.empty:
        raise TrustSimError("No written samples selected")
    if not binary.is_file():
        raise TrustSimError(f"Verifier not found: {binary}; run cargo build --release -p verifier")
    run = contained(data, f"{cfg['out_dir']}/{cfg['version']}")
    raw = (data / "raw").resolve()
    if run == raw or raw in run.parents or run in raw.parents:
        raise TrustSimError("Run directory overlaps raw data")
    if run == pilot.resolve() or run in pilot.resolve().parents or pilot.resolve() in run.parents:
        raise TrustSimError("Run directory overlaps the tampered set")
    if run.exists():
        if not overwrite:
            raise TrustSimError(f"Run directory already exists: {run}")
        shutil.rmtree(run)
    run.mkdir(parents=True)
    simulation = Simulation(cfg, data, pilot, run, binary, tamper_version)
    simulation.setup(all_rows, selected)
    frame = simulation.execute(selected, cfg["workers"])
    return frame, simulation.summarize(frame)


def print_summary(frame: pd.DataFrame, summary: dict[str, Any]) -> None:
    """Print compact counts and complete JSON for every disagreeing observation."""
    print(
        f"Samples: {summary['samples']}; rows: {summary['rows']}; "
        f"matches: {summary['matches']}; mirror matches: {summary['python_mirror_matches']}"
    )
    print("scenario                  clean matches/rows  tampered matches/rows")
    for scenario in SCENARIOS:
        counts = []
        for clean in (True, False):
            group = frame[frame.scenario.eq(scenario) & frame.is_clean.eq(clean)]
            counts.append(f"{int(group.match.sum())}/{len(group)}")
        print(f"{scenario:25} {counts[0]:>18} {counts[1]:>22}")
    failures = frame[~frame.match | ~frame.python_mirror_match]
    print(f"Mismatching rows: {len(failures)}")
    for row in json.loads(failures.to_json(orient="records", double_precision=15)):
        print(json.dumps(row, sort_keys=True, allow_nan=False))
