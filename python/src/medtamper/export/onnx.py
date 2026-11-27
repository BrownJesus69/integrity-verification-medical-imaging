"""Export CPU float32 localizers with measured runtime parity."""

import hashlib
import importlib.metadata
import json
import math
import pickle
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from medtamper.config import ConfigError, data_root, load_toml, repo_root, train_config
from medtamper.data.cache import LocalizerError, external_directory, safe_path, sha256, write_json
from medtamper.data.slabs import input_channels
from medtamper.models.localizer import Localizer


class ExportError(RuntimeError):
    """Invalid checkpoint, export contract, or numerical parity."""


def export_config(root: Path | None = None) -> dict[str, Any]:
    """Load strict export settings independently of training configuration."""
    try:
        cfg = load_toml((root or repo_root()) / "configs" / "export.toml")
        if set(cfg) != {"version", "opset", "parity_atol", "seed", "parity_shapes"}:
            raise ExportError("Export configuration keys differ from the contract")
        if cfg["version"] != "v1":
            raise ExportError("Unsupported export version")
        if (
            type(cfg["opset"]) is not int
            or not 18 <= cfg["opset"] <= onnx.defs.onnx_opset_version()
        ):
            raise ExportError("opset must be a supported integer >= 18")
        atol = cfg["parity_atol"]
        if type(atol) not in (int, float) or not math.isfinite(atol) or not 0 < atol <= 1e-3:
            raise ExportError("parity_atol must be finite in (0, 1e-3]")
        if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
            raise ExportError("seed must be an integer in [0, 2**63)")
        shapes = cfg["parity_shapes"]
        if not isinstance(shapes, list) or not shapes:
            raise ExportError("parity_shapes must be nonempty")
        for shape in shapes:
            if (
                not isinstance(shape, list)
                or len(shape) != 3
                or any(type(d) is not int or d < 1 for d in shape)
                or any(d % 16 for d in shape[1:])
            ):
                raise ExportError("parity_shapes require [N, H, W] with positive multiples of 16")
        return cfg
    except ConfigError as exc:
        raise ExportError(str(exc)) from exc


def load_checkpoint(path: Path) -> tuple[Localizer, dict[str, Any], dict[str, Any], int]:
    """Load only the numpy RNG globals required by the training checkpoint."""
    try:
        # Legacy MT19937 state contains an ndarray with a uint32 dtype.
        with torch.serialization.safe_globals(
            [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
        ):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        run = cfg["runs"][cfg["run_name"]]
        if (
            run["pipeline"] not in ("branch", "naive")
            or run["modality"] not in ("ct", "mri", "both")
            or type(run["slab"]) is not int
            or run["slab"] not in (1, 3, 5)
        ):
            raise ExportError("Invalid checkpoint model identity")
        # The training code's own channel rule, so CT input variants export correctly.
        channels = input_channels(run)
        model = Localizer(channels, cfg["model"]["features"], cfg["model"]["norm"])
        model.load_state_dict(checkpoint["model"], strict=True)
        return model.cpu().float().eval(), cfg, run, channels
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ExportError(f"Cannot load checkpoint {path}: {exc}") from exc


def _fixture(folder: Path, arrays: tuple[np.ndarray, ...], atol: float) -> None:
    folder.mkdir()
    hashes = {}
    names = ("input.f32", "pixel_logits.f32", "slice_logit.f32")
    for name, array in zip(names, arrays, strict=True):
        path = safe_path(folder, name)
        path.write_bytes(array.astype("<f4").tobytes(order="C"))
        hashes[name] = sha256(path)
    write_json(
        safe_path(folder, "meta.json"),
        {
            "schema": "medtamper.onnx-fixture/1",
            "input_shape": list(arrays[0].shape),
            "pixel_shape": list(arrays[1].shape),
            "slice_shape": list(arrays[2].shape),
            "atol": atol,
            "sha256": hashes,
        },
    )


def read_export(folder: Path) -> dict[str, Any]:
    """Re-read export metadata and verify the single model file's identity."""
    try:
        meta = json.loads(safe_path(folder, "export.json").read_text(encoding="utf-8"))
        if sha256(safe_path(folder, "model.onnx")) != meta["onnx_sha256"]:
            raise ExportError("model.onnx hash mismatch")
        return meta
    except (OSError, ValueError, KeyError, TypeError, LocalizerError) as exc:
        raise ExportError(f"Cannot verify export: {exc}") from exc


def export_run(run_id: str, *, overwrite: bool = False, root: Path | None = None) -> Path:
    """Export one checkpoint; config_sha256 identifies canonical export settings JSON."""
    try:
        base = root or repo_root()
        cfg = export_config(base)
        checkpoints = safe_path(data_root(), train_config(base)["checkpoints_dir"])
        run_dir = safe_path(checkpoints, run_id)
        checkpoint = safe_path(run_dir, "last.pt")
        destination = external_directory(safe_path(run_dir, "onnx"))
        if destination.exists() and not overwrite:
            raise ExportError(f"Output exists: {destination}; use --overwrite")
        model, resolved, run, channels = load_checkpoint(checkpoint)
        if resolved["run_id"] != run_id:
            raise ExportError("Checkpoint run_id differs from its directory")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        generator = torch.Generator(device="cpu").manual_seed(cfg["seed"])
        # Trace with N > 1 so export does not specialize the batch dimension to one.
        example = torch.randn((2, channels, 32, 48), generator=generator)
        with tempfile.TemporaryDirectory(prefix="onnx-", dir=run_dir) as temporary:
            stage = Path(temporary)
            model_path = safe_path(stage, "model.onnx")
            torch.onnx.export(
                model,
                (example,),
                model_path,
                input_names=["image"],
                output_names=["pixel_logits", "slice_logit"],
                opset_version=cfg["opset"],
                verbose=False,
                external_data=False,
                dynamic_shapes=(
                    {
                        0: torch.export.Dim("batch", min=1),
                        2: 16 * torch.export.Dim("height_units", min=1),
                        3: 16 * torch.export.Dim("width_units", min=1),
                    },
                ),
            )
            onnx.checker.check_model(str(model_path))
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(
                str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            parity = []
            for index, (n, h, w) in enumerate(cfg["parity_shapes"]):
                image = torch.randn((n, channels, h, w), generator=generator)
                with torch.inference_mode():
                    expected = tuple(t.numpy() for t in model(image))
                actual = session.run(["pixel_logits", "slice_logit"], {"image": image.numpy()})
                diffs = []
                for left, right in zip(expected, actual, strict=True):
                    if left.shape != right.shape or not np.isfinite(right).all():
                        raise ExportError("Runtime output has invalid shape or nonfinite logits")
                    diff = float(np.max(np.abs(left - right)))
                    if not math.isfinite(diff) or diff > cfg["parity_atol"]:
                        raise ExportError(f"Parity failed at {list(image.shape)}: {diff}")
                    diffs.append(diff)
                parity.append(
                    dict(shape=list(image.shape), pixel_max_abs=diffs[0], slice_max_abs=diffs[1])
                )
                if index == 0:
                    _fixture(
                        safe_path(stage, "fixture"), (image.numpy(), *actual), cfg["parity_atol"]
                    )
            del session
            write_json(
                safe_path(stage, "export.json"),
                {
                    "onnx_sha256": sha256(model_path),
                    "run_id": run_id,
                    "checkpoint_sha256": sha256(checkpoint),
                    "config_sha256": hashlib.sha256(
                        json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "input_names": ["image"],
                    "output_names": ["pixel_logits", "slice_logit"],
                    "in_channels": channels,
                    # Older checkpoints predate CT input variants and used HU/1000.
                    "ct_input": run.get("ct_input", "hu1000") if run["modality"] == "ct" else None,
                    "pipeline": run["pipeline"],
                    "modality": run["modality"],
                    "slab": run["slab"],
                    "opset": cfg["opset"],
                    "parity": parity,
                    "software_versions": {
                        p: importlib.metadata.version(p)
                        for p in ("torch", "onnx", "onnxruntime", "onnxscript")
                    },
                },
            )
            destination.mkdir(exist_ok=True)
            # Only replace the fixed export artifacts; never remove a run directory.
            fixture = safe_path(destination, "fixture")
            fixture.mkdir(exist_ok=True)
            for name in ("input.f32", "pixel_logits.f32", "slice_logit.f32", "meta.json"):
                safe_path(stage / "fixture", name).replace(safe_path(fixture, name))
            model_path.replace(safe_path(destination, "model.onnx"))
            safe_path(stage, "export.json").replace(safe_path(destination, "export.json"))
        return destination
    except ExportError:
        raise
    except Exception as exc:
        # Exporter, checker, and runtime extensions expose unrelated exception classes.
        raise ExportError(f"Export failed for {run_id}: {exc}") from exc
