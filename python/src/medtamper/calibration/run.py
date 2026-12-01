"""Validation-only fitting and LOSO reporting of statistical suspicion, never proof."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from medtamper.calibration import CalibrationError
from medtamper.calibration.fit import apply_map, fit_band, fit_map, states, topk_mean, vector
from medtamper.data.cache import LocalizerError, external_directory, safe_path, sha256, write_json
from medtamper.evaluation.calibration_metrics import band_metrics, probability_metrics

IDENTITY = ["sample_id", "dataset", "subject_id", "family"]
# The keys the Rust calibration reader accepts; training-only keys stay in the report.
MODEL_KEYS = ("pipeline", "modality", "slab")
TRAINING_KEYS = ("ct_input", "pos_weight")


def load_predictions(run_dir: Path) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Verify manifest identity before joining metadata; never load image cache contents."""
    try:
        return _load_predictions(run_dir)
    except (OSError, ValueError, KeyError, TypeError, LocalizerError) as exc:
        raise CalibrationError(f"Cannot load validation run {run_dir.name}: {exc}") from exc


def _load_predictions(run_dir: Path) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Read only the manifest and scalar validation predictions."""
    resolved = json.loads(safe_path(run_dir, "config.json").read_text())
    manifest_path = safe_path(Path(resolved["cache_path"]), "manifest.json")
    if sha256(manifest_path) != resolved["cache_manifest_sha256"]:
        raise CalibrationError("Cache manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    samples = pd.DataFrame(manifest["samples"])
    required = {*IDENTITY, "split"}
    if not required <= set(samples) or samples.sample_id.duplicated().any():
        raise CalibrationError("Invalid or duplicate manifest identities")
    frame = pd.read_parquet(safe_path(run_dir, "val_predictions.parquet"))
    if not {"sample_id", "family", "z", "label", "score"} <= set(frame) or frame.empty:
        raise CalibrationError("Missing validation prediction columns or rows")
    columns = ["sample_id", "family", "z", "label", "score"]
    if "logit" in frame:
        columns.append("logit")
    # Metadata from predictions is never authoritative, even when columns are present.
    frame = frame[columns].copy()
    if frame[["sample_id", "family", "z", "label", "score"]].isna().any().any():
        raise CalibrationError("Null prediction fields")
    if frame.duplicated(["sample_id", "z"]).any():
        raise CalibrationError("Duplicate validation slices")
    frame = frame.merge(
        samples[list(required)],
        on="sample_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_manifest"),
    )
    if frame[list(required - {"family"})].isna().any().any() or (frame.split != "val").any():
        raise CalibrationError("Every prediction must reference a validation manifest sample")
    if (frame.family != frame.family_manifest).any() or not frame.dataset.isin(
        ["lidc", "msd"]
    ).all():
        raise CalibrationError("Prediction family or dataset disagrees with manifest")
    model = resolved["runs"][resolved["run_name"]]
    if (
        not isinstance(model, dict)
        or not set(MODEL_KEYS) <= set(model)
        or not set(model) <= {*MODEL_KEYS, *TRAINING_KEYS}
        or (model["pipeline"], model["modality"])
        not in (("branch", "ct"), ("branch", "mri"), ("naive", "both"))
        or type(model["slab"]) is not int
        or model["slab"] not in (1, 3, 5)
    ):
        raise CalibrationError("Invalid source model")
    if model.get("ct_input", "hu1000") != "hu1000":
        # Inference (Python and Rust) reproduces only the hu1000 CT input representation.
        raise CalibrationError("Calibration supports only the hu1000 CT input")
    frame["modality"] = frame.dataset.map({"lidc": "ct", "msd": "mri"})
    if model["modality"] != "both" and (frame.modality != model["modality"]).any():
        raise CalibrationError("Prediction modality disagrees with source model")
    vector(frame.score, probability=True)
    if not frame.label.isin([0, 1]).all():
        raise CalibrationError("Invalid slice labels")
    if ((frame.family == "clean") & (frame.label != 0)).any():
        raise CalibrationError("Clean volume contains positive slice labels")
    if not np.isfinite(frame.z).all() or (frame.z < 0).any() or (frame.z % 1 != 0).any():
        raise CalibrationError("Slice indices must be nonnegative integers")
    source = "column" if "logit" in frame else "derived_from_probability"
    if source == "derived_from_probability":
        p = np.clip(frame.score.to_numpy(dtype=float), 1e-7, 1 - 1e-7)
        frame["logit"] = np.log(p) - np.log1p(-p)
    # The model emits fp32 logits and the Rust side consumes fp32; fit on exactly those values.
    frame["logit"] = frame.logit.to_numpy(dtype=np.float32).astype(np.float64)
    vector(frame.logit)
    return frame[[*IDENTITY, "modality", "z", "label", "logit"]], resolved, source


def volumes(frame: pd.DataFrame, methods: list[str], ks: list[int]) -> pd.DataFrame:
    """Aggregate every validation volume with each pre-specified slice top-k mean."""
    rows = []
    for identity, group in frame.groupby([*IDENTITY, "modality"], sort=True):
        row = dict(zip([*IDENTITY, "modality"], identity, strict=True))
        row["label"] = int(row["family"] != "clean")
        for method in methods:
            for k in ks:
                row[f"score_{method}_topk_mean_{k}"] = topk_mean(group[f"p_{method}"], k)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(
    slices: pd.DataFrame, volume: pd.DataFrame, method: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Report overall and stratified counts and metrics, retaining undefined AUROC."""

    def slice_metrics(group: pd.DataFrame) -> dict[str, Any]:
        return probability_metrics(group.label, group[f"p_{method}"], cfg["ece_bins"])

    def volume_metrics(group: pd.DataFrame) -> dict[str, Any]:
        outcomes = band_metrics(group.label, group[f"state_{method}"])
        warnings = [
            f"n_{name}={outcomes[f'n_{name}']}: requested rate {cfg[limit]} cannot be resolved"
            for name, limit in (("clean", "fpr_max"), ("tampered", "fnr_max"))
            if outcomes[f"n_{name}"] < 1 / cfg[limit]
        ]
        return {
            "aggregators": {
                f"topk_mean_{k}": probability_metrics(
                    group.label, group[f"score_{method}_topk_mean_{k}"], cfg["ece_bins"]
                )
                for k in cfg["report_k"]
            },
            "band": outcomes,
            "warnings": warnings,
        }

    return {
        "slice": {
            "overall": slice_metrics(slices),
            "per_modality": {str(m): slice_metrics(g) for m, g in slices.groupby("modality")},
            "per_family": {str(f): slice_metrics(g) for f, g in slices.groupby("family")},
        },
        "volume": {
            "overall": volume_metrics(volume),
            "per_modality": {str(m): volume_metrics(g) for m, g in volume.groupby("modality")},
        },
    }


def fit_apply(
    training: pd.DataFrame, held: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit maps and bands using only training rows, then apply to held rows."""
    training, held = training.copy(), held.copy()
    mappings = {}
    for method in cfg["methods"]:
        bounds = (
            {"slope": cfg["platt_slope_bounds"], "intercept": cfg["platt_intercept_bounds"]}
            if method == "platt"
            else cfg["temperature_bounds"]
        )
        mapping = fit_map(training.logit, training.label, method, bounds)
        mappings[method] = mapping
        training[f"p_{method}"] = apply_map(training.logit, mapping)
        held[f"p_{method}"] = apply_map(held.logit, mapping)
    train_volume = volumes(training, cfg["methods"], cfg["report_k"])
    held_volume = volumes(held, cfg["methods"], cfg["report_k"])
    details = {}
    for method in cfg["methods"]:
        column = f"score_{method}_topk_mean_{cfg['k']}"
        band, warnings = fit_band(
            train_volume[column], train_volume.label, cfg["fpr_max"], cfg["fnr_max"]
        )
        held_volume[f"state_{method}"] = states(held_volume[column], band)
        details[method] = {
            "slice_calibration": mappings[method],
            "band": band,
            "warnings": warnings,
        }
    return held, held_volume, details


def loso(
    frame: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Hold out whole dataset/subject groups; no held subject fits its map or band."""
    subjects = frame[["dataset", "subject_id"]].drop_duplicates()
    if len(subjects) < 2:
        raise CalibrationError("LOSO requires at least two validation subjects")
    slices, volume, folds = [], [], []
    for subject in subjects.itertuples(index=False):
        held = (frame.dataset == subject.dataset) & (frame.subject_id == subject.subject_id)
        s, v, details = fit_apply(frame.loc[~held], frame.loc[held], cfg)
        slices.append(s)
        volume.append(v)
        folds.append(
            {
                "dataset": subject.dataset,
                "subject_id": subject.subject_id,
                "n_training_subjects": len(subjects) - 1,
                "methods": details,
            }
        )
    return pd.concat(slices, ignore_index=True), pd.concat(volume, ignore_index=True), folds


def calibrate_run(
    root: Path,
    experiments_dir: str,
    run_id: str,
    cfg: dict[str, Any],
    config_path: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write versioned validation artifacts outside the repository; refuse overwrites."""
    if "/" in run_id:
        raise CalibrationError("run_id must be one path component")
    experiment = safe_path(root, experiments_dir)
    run_dir = safe_path(experiment, run_id)
    output = external_directory(safe_path(experiment, f"calibration/{cfg['version']}/{run_id}"))
    if output.exists() and not overwrite:
        raise CalibrationError(f"Calibration output already exists: {output}")
    frame, resolved, source = load_predictions(run_dir)
    if resolved["run_id"] != run_id:
        raise CalibrationError("Source run_id differs from directory")
    in_slices, in_volumes, fitted = fit_apply(frame, frame, cfg)
    oof_slices, oof_volumes, folds = loso(frame, cfg)
    identity = {
        "config_sha256": sha256(config_path),
        "source_run_id": run_id,
        "predictions_sha256": sha256(safe_path(run_dir, "val_predictions.parquet")),
        "cache_manifest_sha256": resolved["cache_manifest_sha256"],
        "logit_source": source,
    }
    primary = fitted[cfg["primary"]]
    artifact = {
        "schema": "medtamper.calibration/1",
        "version": cfg["version"],
        **identity,
        "model": {key: resolved["runs"][resolved["run_name"]][key] for key in MODEL_KEYS},
        "slice_calibration": primary["slice_calibration"],
        "volume": {"aggregator": cfg["aggregator"], "k": cfg["k"]},
        "band": primary["band"],
    }
    warnings = [f"in_sample/{m}: {w}" for m, d in fitted.items() for w in d["warnings"]]
    warnings += [
        f"loso/{f['dataset']}/{f['subject_id']}/{m}: {w}"
        for f in folds
        for m, d in f["methods"].items()
        for w in d["warnings"]
    ]
    report = {
        "schema": "medtamper.calibration-report/1",
        "version": cfg["version"],
        **identity,
        "training_model": resolved["runs"][resolved["run_name"]],
        "interpretation": "Statistical suspicion, never cryptographic proof. in_sample is not an "
        "estimate; LOSO is within validation and is not held-out test performance.",
        "counts": {
            "slices": len(frame),
            "volumes": len(in_volumes),
            "subjects": len(folds),
            "n_clean": int((in_volumes.label == 0).sum()),
            "n_tampered": int(in_volumes.label.sum()),
        },
        "warnings": warnings,
        "fitted": fitted,
        "folds": folds,
        "in_sample": {m: evaluate(in_slices, in_volumes, m, cfg) for m in cfg["methods"]},
        "loso": {m: evaluate(oof_slices, oof_volumes, m, cfg) for m in cfg["methods"]},
    }
    output.mkdir(parents=True, exist_ok=overwrite)
    oof_volumes["state"] = oof_volumes[f"state_{cfg['primary']}"]
    for name, table in (
        ("oof_predictions", oof_slices.drop(columns="modality")),
        ("oof_volumes", oof_volumes.drop(columns="modality")),
    ):
        temporary = safe_path(output, name + ".parquet.tmp")
        table.to_parquet(temporary, index=False)
        temporary.replace(safe_path(output, name + ".parquet"))
    write_json(safe_path(output, "report.json"), report)
    write_json(safe_path(output, "calibration.json"), artifact)
    return report
