"""Reproducible pilot training and full-slice validation on a verified cache."""

import copy
import importlib.metadata
import json
import random
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from medtamper.config import data_root, repo_root
from medtamper.data.cache import (
    LocalizerError,
    external_directory,
    load_cache,
    safe_path,
    sha256,
    write_json,
)
from medtamper.data.slabs import SlabDataset, SliceSampler, collate_slices, input_channels
from medtamper.data.sources import load_delta_cache
from medtamper.evaluation.metrics import dice, validation_metrics
from medtamper.models.localizer import Localizer, parameter_count


def localizer_loss(
    pixel_logits: torch.Tensor,
    slice_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    pos_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted BCE and whole-batch soft Dice, evaluated in fp32 outside autocast."""
    pixel_logits, slice_logits = pixel_logits.float(), slice_logits.float()
    target, valid = batch["pixel"].float(), batch["valid"].float()
    bce = (
        F.binary_cross_entropy_with_logits(
            pixel_logits,
            target,
            reduction="none",
            pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=pixel_logits.device),
        )
        * valid
    ).sum()
    bce = bce / valid.sum()
    probability = pixel_logits.sigmoid() * valid
    target = target * valid
    soft_dice = 1 - (2 * (probability * target).sum() + cfg["epsilon"]) / (
        probability.sum() + target.sum() + cfg["epsilon"]
    )
    slice_bce = F.binary_cross_entropy_with_logits(slice_logits, batch["label"].float())
    loss = cfg["pixel_bce"] * bce + cfg["pixel_dice"] * soft_dice + cfg["slice_weight"] * slice_bce
    return loss, {
        "loss": float(loss.detach()),
        "pixel_bce": float(bce.detach()),
        "pixel_dice": float(soft_dice.detach()),
        "slice_bce": float(slice_bce.detach()),
    }


def _validate(
    model: Localizer,
    dataset: SlabDataset,
    device: torch.device,
    workers: int,
    generator: torch.Generator,
    loss_cfg: dict[str, Any] | None = None,
    pos_weight: float = 1.0,
) -> pd.DataFrame:
    model.eval()
    rows = []
    loader = DataLoader(dataset, batch_size=1, num_workers=workers, generator=generator)
    with torch.inference_mode():
        for batch in loader:
            pixel, score = model(batch["image"].to(device))
            pixel_probability = pixel.float().sigmoid().cpu().numpy()[0, 0]
            probability = float(score.float().sigmoid().cpu()[0])
            if not np.isfinite(pixel_probability).all() or not np.isfinite(probability):
                raise LocalizerError("Nonfinite validation prediction")
            target = batch["pixel"].numpy()[0, 0].astype(bool)
            rows.append(
                {
                    "sample_id": batch["sample_id"][0],
                    "family": batch["family"][0],
                    "z": int(batch["z"][0]),
                    "label": int(batch["label"][0]),
                    "score": probability,
                    "logit": float(score.float().cpu()[0]),
                    "changed_pixels": int(target.sum()),
                    "pixel_dice": dice(target, pixel_probability >= 0.5) if target.any() else None,
                }
            )
            if loss_cfg is not None:
                loss_batch = {key: batch[key].to(device) for key in ("pixel", "label")}
                loss_batch["valid"] = torch.ones_like(loss_batch["pixel"])
                _, values = localizer_loss(pixel, score, loss_batch, loss_cfg, pos_weight)
                rows[-1]["loss"] = values["loss"]
    return pd.DataFrame(rows)


def learning_curve_subset(
    samples: list[dict[str, Any]], subjects_per_modality: int, seed: int
) -> list[dict[str, Any]]:
    """Select fixed validation subjects per dataset, retaining all eligible families."""
    rng = np.random.default_rng(seed)
    selected = set()
    for dataset in sorted({row["dataset"] for row in samples}):
        subjects = sorted(
            {
                row["subject_id"]
                for row in samples
                if row["dataset"] == dataset and row["split"] == "val"
            }
        )
        if len(subjects) < subjects_per_modality:
            raise LocalizerError(f"Insufficient validation subjects for {dataset}")
        selected.update(
            (dataset, subject) for subject in rng.permutation(subjects)[:subjects_per_modality]
        )
    return [
        row
        for row in samples
        if row["split"] == "val" and (row["dataset"], row["subject_id"]) in selected
    ]


def _curve_evaluate(
    model: Localizer,
    dataset: SlabDataset,
    device: torch.device,
    workers: int,
    generator: torch.Generator,
    loss_cfg: dict[str, Any],
    pos_weight: float,
) -> dict[str, Any]:
    """Isolate all training random streams and restore model mode even on failure."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state, generator_state = torch.get_rng_state(), generator.get_state()
    cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    was_training = model.training
    try:
        predictions = _validate(model, dataset, device, workers, generator, loss_cfg, pos_weight)
        metrics = validation_metrics(predictions)
        metrics["loss"] = float(predictions["loss"].mean())
        return metrics
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        generator.set_state(generator_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        model.train(was_training)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=repo_root(), capture_output=True, text=True, check=False
    )


def _git_revision() -> tuple[str | None, bool | None, str | None]:
    """HEAD commit and whether tracked or untracked changes make it an incomplete identity."""
    try:
        head, status = _git("rev-parse", "HEAD"), _git("status", "--porcelain")
    except OSError as exc:
        return None, None, str(exc)
    if head.returncode or status.returncode:
        return None, None, (head.stderr or status.stderr).strip()
    return head.stdout.strip(), bool(status.stdout.strip()), None


def _git_bytes(*args: str) -> bytes:
    """Read git output without newline conversion, surfacing command failures."""
    try:
        result = subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, check=False)
    except OSError as exc:
        raise LocalizerError(f"Cannot read code state: {exc}") from exc
    if result.returncode:
        raise LocalizerError(f"Cannot read code state: {result.stderr.decode(errors='replace')}")
    return result.stdout


def _snapshot_code(output: Path) -> dict[str, Any]:
    """Record code identity and a restricted, reproducible snapshot of local changes."""
    root = repo_root().resolve()
    artifact_root = data_root().resolve()
    commit, dirty, reason = _git_revision()
    state: dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_commit_reason": reason,
        "files": {},
    }

    def allowed(relative: str) -> bool:
        path = root / relative
        return (
            relative != "configs/storage.toml"
            and any(
                Path(relative).is_relative_to(directory)
                for directory in ("python/src", "python/scripts", "configs")
            )
            and path.resolve().is_relative_to(root)
            and not path.resolve().is_relative_to(artifact_root)
            and not path.is_symlink()
        )

    def copy_files(names: list[str]) -> None:
        for name in names:
            source = root / name
            destination = safe_path(output, "code_snapshot/untracked/" + name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            state["files"][name] = sha256(destination)

    try:
        if reason is not None:
            names = sorted(
                path.relative_to(root).as_posix()
                for directory in ("python/src", "python/scripts", "configs")
                for path in (root / directory).rglob("*")
                if path.is_file()
                and path.suffix in (".py", ".toml", ".csv", ".json")
                and allowed(path.relative_to(root).as_posix())
            )
            copy_files(names)
        elif dirty:
            tracked = [
                name
                for name in _git_bytes("diff", "HEAD", "--name-only", "--no-renames", "-z")
                .decode()
                .split("\0")
                if name and allowed(name)
            ]
            untracked = [
                name
                for name in _git_bytes("ls-files", "--others", "--exclude-standard", "-z")
                .decode()
                .split("\0")
                if name and allowed(name) and (root / name).is_file()
            ]
            snapshot = output / "code_snapshot"
            snapshot.mkdir(parents=True, exist_ok=True)
            patch = (
                _git_bytes("diff", "HEAD", "--binary", "--no-renames", "--", *tracked)
                if tracked
                else b""
            )
            (snapshot / "tracked.patch").write_bytes(patch)
            for name in tracked:
                source = root / name
                state["files"][name] = sha256(source) if source.is_file() else None
            copy_files(untracked)
        write_json(output / "code_state.json", state)
    except OSError as exc:
        raise LocalizerError(f"Cannot write code snapshot: {exc}") from exc
    return state


def train_localizer(
    cfg: dict[str, Any],
    run_name: str,
    cache: Path,
    artifact_root: Path,
    *,
    iterations: int | None = None,
    device: str = "cpu",
    seed: int | None = None,
) -> dict[str, Any]:
    """Train last-iteration weights and record pilot scores, never cryptographic proof."""
    start = time.monotonic()
    cfg = copy.deepcopy(cfg)
    seed_override = seed
    if seed is not None:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise LocalizerError("seed must be an integer in [0, 2**32)")
        cfg["seed"] = seed
    if run_name not in cfg["runs"]:
        raise LocalizerError(f"Unknown run: {run_name}")
    if iterations is not None:
        if type(iterations) is not int or iterations < 1:
            raise LocalizerError("iterations must be positive")
        cfg["optim"]["iterations"] = iterations
    run = cfg["runs"][run_name]
    target_device = torch.device(device)
    if target_device.type not in ("cpu", "cuda"):
        raise LocalizerError("Only CPU and CUDA devices are supported")
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise LocalizerError("CUDA was requested but is unavailable")
    if target_device.type == "cuda":
        if target_device.index is None:
            target_device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(target_device)
    artifact_root = external_directory(artifact_root)
    backend = cfg.get("cache_backend", "legacy")
    if backend == "delta":
        # The existing command supplies cache_dir/version; explicit delta roots also work.
        legacy_root = safe_path(artifact_root, cfg["cache_dir"])
        if cache.parent.resolve() == legacy_root.resolve():
            cache = safe_path(artifact_root, cfg["delta_dir"] + "/" + cache.name)
        samples, manifest_hash = load_delta_cache(cache)
    elif backend == "legacy":
        manifest, manifest_hash = load_cache(cache)
        samples = manifest["samples"]
    else:
        raise LocalizerError("Unknown cache backend")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = cfg["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = cfg["allow_tf32"]
    generator = torch.Generator().manual_seed(seed)
    dataset_kwargs = {"cache_backend": backend}
    train_set = SlabDataset(
        cache, samples, run, "train", cfg["sampling"]["ct_crop"], **dataset_kwargs
    )
    val_set = SlabDataset(cache, samples, run, "val", cfg["sampling"]["ct_crop"], **dataset_kwargs)
    curve = cfg.get("learning_curve")
    curve_set = None
    if curve is not None:
        subset = learning_curve_subset(samples, curve["subjects_per_modality"], curve["seed"])
        curve_set = SlabDataset(
            cache, subset, run, "val", cfg["sampling"]["ct_crop"], **dataset_kwargs
        )
    optim_cfg = cfg["optim"]
    sampler = SliceSampler(
        train_set,
        optim_cfg["iterations"] * optim_cfg["batch_size"],
        cfg["sampling"]["p_positive"],
        seed,
    )
    loader = DataLoader(
        train_set,
        sampler=sampler,
        batch_size=optim_cfg["batch_size"],
        num_workers=cfg["num_workers"],
        collate_fn=collate_slices,
        generator=generator,
    )
    model = Localizer(input_channels(run), **cfg["model"]).to(target_device)
    params = parameter_count(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optim_cfg["lr"],
        weight_decay=optim_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=optim_cfg["iterations"])
    cuda = target_device.type == "cuda"
    amp_dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and amp_dtype == torch.float16)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + run_name
    if seed_override is not None:
        run_id += f"-seed{seed_override}"
    output = external_directory(safe_path(artifact_root, cfg["experiments_dir"] + "/" + run_id))
    checkpoint_dir = external_directory(
        safe_path(artifact_root, cfg["checkpoints_dir"] + "/" + run_id)
    )
    if (
        output == checkpoint_dir
        or output.is_relative_to(checkpoint_dir)
        or checkpoint_dir.is_relative_to(output)
    ):
        raise LocalizerError("Experiment and checkpoint directories must be disjoint")
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    resolved = {
        **cfg,
        "run_name": run_name,
        "run_id": run_id,
        "cache_backend": backend,
        "cache_manifest_sha256": manifest_hash,
        "cache_path": str(cache.resolve()),
        "artifact_root": str(artifact_root),
        "device": str(target_device),
    }
    if curve_set is not None:
        resolved["learning_curve_samples"] = [row["sample_id"] for row in curve_set.samples]
    write_json(safe_path(output, "config.json"), resolved)
    code_state = _snapshot_code(output)
    if cuda:
        torch.cuda.reset_peak_memory_stats(target_device)
    model.train()
    with safe_path(output, "metrics.jsonl").open("w") as stream:
        for step, batch in enumerate(loader, start=1):
            batch = {k: value.to(target_device) for k, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(target_device.type, dtype=amp_dtype, enabled=cuda):
                pixel_logits, slice_logits = model(batch["image"])
            loss, losses = localizer_loss(
                pixel_logits, slice_logits, batch, cfg["loss"], pos_weight=run["pos_weight"]
            )
            if not torch.isfinite(loss):
                raise LocalizerError(f"Nonfinite training loss at iteration {step}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step == 1 or step % cfg["log"]["every"] == 0 or step == optim_cfg["iterations"]:
                stream.write(
                    json.dumps(
                        {
                            "iteration": step,
                            **losses,
                            "lr": scheduler.get_last_lr()[0],
                            "params": params,
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
                stream.flush()
            if curve_set is not None and step in curve["eval_at"]:
                metrics = _curve_evaluate(
                    model,
                    curve_set,
                    target_device,
                    cfg["num_workers"],
                    generator,
                    cfg["loss"],
                    run["pos_weight"],
                )
                with safe_path(output, "learning_curve.jsonl").open("a") as curve_stream:
                    curve_stream.write(
                        json.dumps(
                            {
                                "iteration": step,
                                "metrics": metrics,
                                "wall_time_seconds": time.monotonic() - start,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
    predictions = _validate(model, val_set, target_device, cfg["num_workers"], generator)
    predictions.to_parquet(safe_path(output, "val_predictions.parquet"), index=False)
    allocated = torch.cuda.max_memory_allocated(target_device) / 2**30 if cuda else None
    reserved = torch.cuda.max_memory_reserved(target_device) / 2**30 if cuda else None
    summary = {
        "run_id": run_id,
        "params": params,
        "peak_allocated_gib": allocated,
        "peak_reserved_gib": reserved,
        "vram_ok": reserved < 10 if cuda else None,
        "vram_reason": None if cuda else "CUDA memory unavailable on CPU",
        "wall_time_seconds": time.monotonic() - start,
        "val_metrics": validation_metrics(predictions),
        "software_versions": {
            p: importlib.metadata.version(p) for p in ("torch", "numpy", "pandas", "medtamper")
        },
        "git_commit": code_state["git_commit"],
        "git_dirty": code_state["git_dirty"],
        "git_commit_reason": code_state["git_commit_reason"],
        "cache_backend": backend,
        "cache_manifest_sha256": manifest_hash,
        "precision": str(amp_dtype) if cuda else "fp32",
    }
    checkpoint = safe_path(checkpoint_dir, "last.pt")
    temporary = safe_path(checkpoint_dir, "last.pt.tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "iteration": optim_cfg["iterations"],
            "config": resolved,
            "random_state": random.getstate(),
            "numpy_state": np.random.get_state(),
            "torch_state": torch.get_rng_state(),
            "cuda_state": torch.cuda.get_rng_state_all() if cuda else None,
        },
        temporary,
    )
    temporary.replace(checkpoint)
    write_json(safe_path(output, "summary.json"), summary)
    return summary
