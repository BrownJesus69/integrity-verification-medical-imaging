"""Subject-bounded full-cohort trust simulation with integrity-checked checkpoints."""

import json
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

from medtamper.delta.format import DeltaError, image_digest, training_image
from medtamper.delta.reader import DeltaCache
from medtamper.tamper.io import read_ct, read_mri
from medtamper.tamper.recipes import canonical, digest, regenerate, write_result
from medtamper.tamper.types import TamperError
from medtamper.trust_sim import TrustSimError
from medtamper.trust_sim.runner import Simulation, contained, sha256, write_json


def checkpoint(path: Path, value: dict[str, Any]) -> None:
    """Publish a checkpoint by atomic replacement on the same filesystem."""
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def cached_recipe(cache: DeltaCache, row: dict[str, Any]) -> dict[str, Any]:
    """Read a recipe only after verifying its authoritative manifest digest and identity."""
    file = contained(cache.root, f"samples/{row['sample_id']}/recipe.json")
    if sha256(file) != row["recipe_sha256"]:
        raise TrustSimError(f"{row['sample_id']}: recipe hash mismatch")
    recipe = json.loads(file.read_bytes())
    if any(
        recipe[k] != row[k]
        for k in ("sample_id", "dataset", "subject_id", "family", "split", "held_out")
    ):
        raise TrustSimError(f"{row['sample_id']}: recipe identity mismatch")
    return recipe


def stage_subject(
    cache: DeltaCache, rows: pd.DataFrame, data: Path, staging: Path, level: int
) -> None:
    """Replay cached recipes through the pilot writer and verify persisted image bytes."""
    source = None
    source_rel = None
    for row in rows.to_dict("records"):
        recipe = cached_recipe(cache, row)
        relative = recipe["source"]["rel_path"]
        if source is None:
            source_rel = relative
            reader = read_ct if row["dataset"] == "lidc" else read_mri
            source = reader(contained(data, relative))
        elif relative != source_rel:
            raise TrustSimError("Subject recipes disagree on source")
        result = regenerate(recipe, source)
        folder = contained(staging, row["sample_id"])
        folder.mkdir(parents=True)
        recipe["outputs"] = write_result(result, folder, level)
        del result
        raw = (json.dumps(recipe, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        (folder / "recipe.json").write_bytes(raw)
        if digest(raw) != row["recipe_sha256"]:
            raise TrustSimError(f"{row['sample_id']}: regenerated recipe hash mismatch")
        reader = read_ct if row["dataset"] == "lidc" else read_mri
        image = reader(folder / ("image" if row["dataset"] == "lidc" else "image.nii.gz"))
        if image_digest(training_image(image)) != row["image_sha256"]:
            raise TrustSimError(f"{row['sample_id']}: image digest mismatch")
        del image


def state_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Count joint states and per-axis precision/recall; undefined ratios remain null."""
    axes = ("provenance", "policy_rule", "label")

    def state(row: dict[str, Any], prefix: str) -> tuple[str | None, ...]:
        return tuple(None if pd.isna(row[f"{prefix}_{a}"]) else row[f"{prefix}_{a}"] for a in axes)

    pairs: dict[tuple[tuple[Any, ...], tuple[Any, ...]], int] = {}
    records = frame.to_dict("records")
    for row in records:
        pair = (state(row, "expected"), state(row, "observed"))
        pairs[pair] = pairs.get(pair, 0) + 1
    confusion = [
        dict(
            expected=dict(zip(axes, e, strict=True)),
            observed=dict(zip(axes, o, strict=True)),
            rows=n,
        )
        for (e, o), n in pairs.items()
    ]
    joint_metrics = []
    states = {s for pair in pairs for s in pair}
    for value in sorted(states, key=lambda s: tuple(str(v) for v in s)):
        support = sum(n for (e, _), n in pairs.items() if e == value)
        predicted = sum(n for (_, o), n in pairs.items() if o == value)
        tp = pairs.get((value, value), 0)
        joint_metrics.append(
            dict(
                state=dict(zip(axes, value, strict=True)),
                support=support,
                predicted=predicted,
                true_positives=tp,
                precision=tp / predicted if predicted else None,
                recall=tp / support if support else None,
            )
        )
    metrics = []
    for axis in axes:
        expected = [
            None if pd.isna(r[f"expected_{axis}"]) else r[f"expected_{axis}"] for r in records
        ]
        observed = [
            None if pd.isna(r[f"observed_{axis}"]) else r[f"observed_{axis}"] for r in records
        ]
        for value in sorted(set(expected) | set(observed), key=lambda v: (v is not None, str(v))):
            support, predicted = expected.count(value), observed.count(value)
            tp = sum(e == value and o == value for e, o in zip(expected, observed, strict=True))
            metrics.append(
                dict(
                    axis=axis,
                    state=value,
                    support=support,
                    predicted=predicted,
                    true_positives=tp,
                    precision=tp / predicted if predicted else None,
                    recall=tp / support if support else None,
                )
            )
    counts = (
        frame.groupby(["scenario", "is_clean"], sort=False)
        .agg(
            rows=("match", "size"),
            matches=("match", "sum"),
            mirror_matches=("python_mirror_match", "sum"),
        )
        .reset_index()
    )
    return dict(
        rows=len(frame),
        samples=int(frame.sample_id.nunique()),
        matches=int(frame.match.sum()),
        python_mirror_matches=int(frame.python_mirror_match.sum()),
        matches_per_scenario=counts.to_dict("records"),
        state_confusion=confusion,
        per_state=metrics,
        joint_state_metrics=joint_metrics,
    )


def run_streaming(
    cfg: dict[str, Any],
    data: Path,
    cache: DeltaCache,
    binary: Path,
    tamper: dict[str, Any],
    subjects: list[str] | None = None,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run exactly the selected manifest test samples, resuming verified subject parts."""
    start = time.monotonic()
    try:
        return _run(
            cfg, data.resolve(strict=True), cache, binary, tamper, subjects, overwrite, start
        )
    except (OSError, ValueError, KeyError, TypeError, DeltaError, TamperError) as exc:
        raise TrustSimError(f"Full trust simulation failed: {exc}") from exc


def _run(
    cfg: dict[str, Any],
    data: Path,
    cache: DeltaCache,
    binary: Path,
    tamper: dict[str, Any],
    subjects: list[str] | None,
    overwrite: bool,
    start: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    all_rows = pd.DataFrame(cache.samples.values()).sort_values("sample_id")
    selected = all_rows[all_rows.split.eq(cfg["split"])]
    if subjects:
        unknown = set(subjects) - set(selected.subject_id)
        if unknown:
            raise TrustSimError(f"Unknown test subjects: {sorted(unknown)}")
        selected = selected[selected.subject_id.isin(subjects)]
    if selected.empty:
        raise TrustSimError("No test samples selected")
    if not binary.is_file():
        raise TrustSimError(f"Verifier not found: {binary}")
    run = contained(data, f"{cfg['out_dir']}/{cfg['version']}").resolve()
    # Never allow cleanup to overlap inputs, including a caller-supplied cache or binary.
    protected = [data / "raw", data / tamper["out_dir"], cache.root.resolve(), binary.resolve()]
    for path in protected:
        path = path.resolve()
        if run == path or run in path.parents or path in run.parents:
            raise TrustSimError(f"Run directory overlaps protected input: {path}")
    identity = dict(
        delta_manifest_sha256=sha256(cache.root / "manifest.json"),
        config_sha256=digest(canonical(cfg)),
        tamper_config_sha256=digest(canonical(tamper)),
        verifier_sha256=sha256(binary),
        sample_ids=selected.sample_id.tolist(),
    )
    progress_file = run / "progress.json"
    if run.exists() and overwrite:
        shutil.rmtree(run)
    if run.exists() and not overwrite and not progress_file.exists() and any(run.iterdir()):
        raise TrustSimError("Run directory has no checkpoint; use --overwrite")
    if (run / "summary.json").exists():
        raise TrustSimError("Finished run already exists; use --overwrite")
    run.mkdir(parents=True, exist_ok=True)
    progress = (
        json.loads(progress_file.read_text())
        if progress_file.exists()
        else dict(inputs=identity, completed={}, wall_time_seconds=0.0, ready=False)
    )
    if progress["inputs"] != identity:
        raise TrustSimError("Resume inputs differ from checkpoint; use --overwrite")
    simulation = Simulation(cfg, data, run / "staging", run, binary, tamper["version"])
    if not progress["ready"]:
        for relative in ("keys", "stores", "tmp"):
            folder = contained(run, relative)
            if folder.exists():
                shutil.rmtree(folder)
        checkpoint(progress_file, progress)
        simulation.setup_keys()
        progress["ready"] = True
        checkpoint(progress_file, progress)
    (run / "parts").mkdir(exist_ok=True)
    parts = []
    elapsed_before = progress["wall_time_seconds"]
    for (dataset, subject), rows in selected.groupby(["dataset", "subject_id"], sort=True):
        key = f"{dataset}/{subject}"
        part = contained(run, f"parts/{dataset}__{subject}.parquet")
        # Remove stale content even when this subject's checkpoint is reusable.
        for relative in ("staging", "stage", "manifests/samples", "tmp"):
            folder = contained(run, relative)
            if folder.exists():
                shutil.rmtree(folder)
        (run / "tmp").mkdir()
        if part.is_file() and progress["completed"].get(key) == sha256(part):
            parts.append(part)
            continue
        try:
            if shutil.disk_usage(run).free < cfg["min_free_gb"] * 1024**3:
                raise TrustSimError(f"{key}: insufficient free disk space")
            staging = run / "staging"
            staging.mkdir()
            stage_subject(cache, rows, data, staging, tamper["write"]["gzip_level"])
            dataset_rows = all_rows[all_rows.dataset.eq(dataset)]
            ids = sorted(dataset_rows.subject_id.unique())
            if len(ids) < 2:
                raise TrustSimError(f"Replay needs two different subjects in {dataset}")
            donor = ids[(ids.index(subject) + 1) % len(ids)]
            source_rows = dataset_rows[dataset_rows.subject_id.isin([subject, donor])]
            recipes = {
                r["sample_id"]: cached_recipe(cache, r)
                for r in source_rows.groupby("subject_id", sort=True)
                .first()
                .reset_index()
                .to_dict("records")
            }
            simulation.setup_sources(all_rows, rows, recipes)
            frame = simulation.execute(rows, cfg["verifier_threads"], persist=False)
            temporary = part.with_suffix(".tmp")
            frame.to_parquet(temporary, index=False)
            temporary.replace(part)
            progress["completed"][key] = sha256(part)
            progress["wall_time_seconds"] = elapsed_before + time.monotonic() - start
            checkpoint(progress_file, progress)
            parts.append(part)
        finally:
            for relative in ("staging", "stage", "manifests/samples", "tmp"):
                folder = contained(run, relative)
                if folder.exists():
                    shutil.rmtree(folder)
            progress["wall_time_seconds"] = elapsed_before + time.monotonic() - start
            checkpoint(progress_file, progress)
    frame = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    frame.to_parquet(run / "observations.parquet", index=False)
    summary = state_summary(frame)
    summary.update(
        inputs=identity,
        config_hash_encoding="SHA256 of sorted compact parsed TOML JSON",
        wall_time_seconds=elapsed_before + time.monotonic() - start,
    )
    checkpoint(run / "summary.json", summary)
    return frame, summary
