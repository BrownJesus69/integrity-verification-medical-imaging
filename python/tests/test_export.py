"""Synthetic export parity, identity, safety, and CLI checks."""

import importlib.util
import json
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from medtamper.config import repo_root, train_config
from medtamper.data.cache import sha256
from medtamper.data.slabs import input_channels
from medtamper.export import onnx as exporter
from medtamper.models.localizer import Localizer


@pytest.fixture(autouse=True)
def cpu_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_checkpoint(
    folder: Path, run_id: str, *, broken: bool = False, run_name: str = "ct_2d"
) -> Path:
    """Write the training checkpoint structure with real nontrivial BatchNorm state."""
    cfg = train_config()
    seed = exporter.export_config()["seed"]
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        channels = input_channels(cfg["runs"][run_name])
        model = Localizer(channels, [2, 4, 8, 16, 32], "batch")
        for _ in range(3):
            model(torch.randn((2, channels, 32, 48), generator=generator))
        model.eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        cfg.update(run_id=run_id, run_name=run_name)
        cfg["model"] = {"features": [3 if broken else 2, 4, 8, 16, 32], "norm": "batch"}
        path = folder / cfg["checkpoints_dir"] / run_id / "last.pt"
        path.parent.mkdir(parents=True)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "iteration": 3,
                "config": cfg,
                "random_state": random.Random(seed).getstate(),
                "numpy_state": np.random.RandomState(seed).get_state(),
                "torch_state": torch.get_rng_state(),
                "cuda_state": None,
            },
            path,
        )
    return path


@pytest.fixture
def export_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    run_id = "synthetic-ct"
    make_checkpoint(tmp_path, run_id)
    cfg = exporter.export_config()
    cfg["parity_shapes"] = [[1, 32, 48], [2, 48, 32], [1, 240, 240]]
    monkeypatch.setattr(exporter, "data_root", lambda: tmp_path)
    monkeypatch.setattr(exporter, "export_config", lambda _root=None: cfg)
    return tmp_path, run_id


def test_export_and_cli(export_setup: tuple[Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    root, run_id = export_setup
    spec = importlib.util.spec_from_file_location(
        "export_cli", repo_root() / "python" / "scripts" / "export_onnx.py"
    )
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "data_root", lambda: root)
    assert cli.main(["--run-id", run_id]) == 0
    folder = root / train_config()["checkpoints_dir"] / run_id / "onnx"
    onnx.checker.check_model(str(folder / "model.onnx"))
    meta = exporter.read_export(folder)
    assert meta["run_id"] == run_id
    assert max(row[k] for row in meta["parity"] for k in ("pixel_max_abs", "slice_max_abs")) <= 1e-4
    model = onnx.load(folder / "model.onnx")
    assert not any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer)
    fixture = json.loads((folder / "fixture" / "meta.json").read_text())
    for name, key in (
        ("input.f32", "input_shape"),
        ("pixel_logits.f32", "pixel_shape"),
        ("slice_logit.f32", "slice_shape"),
    ):
        path = folder / "fixture" / name
        assert sha256(path) == fixture["sha256"][name]
        assert np.fromfile(path, dtype="<f4").size == np.prod(fixture[key])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    image = np.fromfile(folder / "fixture" / "input.f32", dtype="<f4").reshape(
        fixture["input_shape"]
    )
    actual = session.run(None, {"image": image})
    for output, name in zip(actual, ("pixel_logits.f32", "slice_logit.f32"), strict=True):
        np.testing.assert_array_equal(
            output.ravel(), np.fromfile(folder / "fixture" / name, dtype="<f4")
        )
    del session
    assert cli.main(["--all"]) == 1
    with pytest.raises(exporter.ExportError, match="Output exists"):
        exporter.export_run(run_id)
    assert cli.main(["--all", "--overwrite"]) == 0
    with (folder / "model.onnx").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(exporter.ExportError, match="hash mismatch"):
        exporter.read_export(folder)


def test_bad_checkpoint(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, "broken", broken=True)
    with pytest.raises(exporter.ExportError, match="Cannot load checkpoint"):
        exporter.load_checkpoint(checkpoint)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ('version = "v1"', 'version = "v2"'),
        ("opset = 18", "opset = true"),
        ("opset = 18", "opset = 17"),
        ("parity_atol = 0.0001", "parity_atol = 0.0"),
        ("parity_atol = 0.0001", "parity_atol = 0.002"),
        ("parity_atol = 0.0001", "parity_atol = nan"),
        ("seed = 2026112301", "seed = true"),
        ("seed = 2026112301", "seed = -1"),
        ("[1, 256, 256]", "[1, 255, 256]"),
        ("[1, 256, 256]", "[0, 256, 256]"),
        ("[1, 256, 256]", "[true, 256, 256]"),
        ("[1, 256, 256]", "[1, 256]"),
    ],
)
def test_config_validation(tmp_path: Path, before: str, after: str) -> None:
    text = (repo_root() / "configs" / "export.toml").read_text()
    assert text.count(before) == 1
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "export.toml").write_text(text.replace(before, after))
    with pytest.raises(exporter.ExportError):
        exporter.export_config(tmp_path)


def test_config_unknown_and_empty(tmp_path: Path) -> None:
    text = (repo_root() / "configs" / "export.toml").read_text()
    folder = tmp_path / "configs"
    folder.mkdir()
    path = folder / "export.toml"
    path.write_text(text + "\nunknown = 1\n")
    with pytest.raises(exporter.ExportError, match="keys"):
        exporter.export_config(tmp_path)
    target = "parity_shapes = [[1, 256, 256], [2, 512, 512], [1, 240, 240]]"
    assert text.count(target) == 1
    path.write_text(text.replace(target, "parity_shapes = []"))
    with pytest.raises(exporter.ExportError, match="nonempty"):
        exporter.export_config(tmp_path)


@pytest.mark.parametrize("failure", ["difference", "nonfinite", "shape", "runtime", "checker"])
def test_parity_failure_not_published(
    export_setup: tuple[Path, str], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    root, run_id = export_setup
    real_session = exporter.ort.InferenceSession

    class FaultySession:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.session = real_session(*args, **kwargs)

        def run(self, names: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            result = self.session.run(names, inputs)
            if failure == "runtime":
                raise ort.capi.onnxruntime_pybind11_state.Fail("runtime failed")
            if failure == "difference":
                result[0] = result[0] + 0.01
            elif failure == "nonfinite":
                result[0].flat[0] = np.nan
            elif failure == "shape":
                result[0] = result[0].ravel()
            return result

    monkeypatch.setattr(exporter.ort, "InferenceSession", FaultySession)
    if failure == "checker":

        def invalid_model(*_args: object, **_kwargs: object) -> None:
            raise onnx.checker.ValidationError("invalid model")

        monkeypatch.setattr(exporter.onnx.checker, "check_model", invalid_model)
    with pytest.raises(exporter.ExportError):
        exporter.export_run(run_id)
    assert not (root / train_config()["checkpoints_dir"] / run_id / "onnx").exists()


def test_rust_pipeline_with_synthetic_ct(
    export_setup: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise actual DICOM hashing, CPU inference, binding and trust decisions."""
    import subprocess
    import sys

    from test_tamper import make_ct

    from medtamper.e2e.checks import compare_parity, decision_checks
    from medtamper.e2e.runtime import execute, python_logits

    root, run_id = export_setup
    binary = (
        repo_root()
        / "rust/target/debug"
        / ("medtamper-verify.exe" if sys.platform == "win32" else "medtamper-verify")
    )
    if not binary.is_file():
        pytest.skip("Build the Rust verifier before running CLI integration")
    folder = exporter.export_run(run_id)
    model = folder / "model.onnx"
    dylib = Path(ort.__file__).parent / "capi/onnxruntime.dll"
    if not dylib.is_file():
        pytest.skip("The integration test requires the pinned Windows runtime DLL")
    calibration = {
        "schema": "medtamper.calibration/1",
        "version": "synthetic",
        "config_sha256": "a" * 64,
        "source_run_id": run_id,
        "predictions_sha256": "b" * 64,
        "cache_manifest_sha256": "c" * 64,
        "logit_source": "column",
        "model": {"pipeline": "branch", "modality": "ct", "slab": 1},
        "slice_calibration": {"method": "none"},
        "volume": {"aggregator": "topk_mean", "k": 3},
        "band": {"t_low": 0.0, "t_high": 0.0, "fpr_max": 0.05, "fnr_max": 0.05, "collapsed": True},
    }
    cal = root / "calibration.json"
    cal.write_text(json.dumps(calibration))
    image = root / "series"
    make_ct(image, oblique=True)
    artifact = root / "analysis.json"
    settings = [
        "--consistency",
        repo_root() / "configs/consistency.toml",
        "--model",
        model,
        "--calibration",
        cal,
        "--ort-dylib",
        dylib,
        "--batch",
        "3",
    ]
    code, analysis, wall, rss = execute([binary, "analyze", *settings, "--out", artifact, image])
    assert code == 0 and analysis is not None and wall > 0 and rss > 0
    assert json.loads(artifact.read_text()) == analysis
    assert "never proof" in analysis["interpretation"]
    logits, uids = python_logits(image, model, 1, 3)
    assert all(compare_parity(logits, uids, analysis, calibration)[0].values())
    _, hashed, _, _ = execute([binary, "hash", image])
    assert hashed is not None
    assert analysis["content"]["series_structure_sha256"] == hashed["series_structure_sha256"]
    store = root / "store.json"
    subprocess.run(
        [str(binary), "trust-store", "init", "--out", str(store)], check=True, capture_output=True
    )
    common = ["--consistency", repo_root() / "configs/consistency.toml", "--trust-store", store]
    code, decision, _, _ = execute([binary, "verify", *common, "--analysis", artifact, image])
    assert decision is not None
    assert all(decision_checks({**decision, "exit": code}, "Missing").values())
    inline_code, inline, _, _ = execute(
        [binary, "verify", "--trust-store", store, *settings, image]
    )
    assert inline_code == code and inline == decision
    subprocess.run(
        [str(binary), "keygen", "--out-dir", str(root), "--name", "test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            str(a)
            for a in [
                binary,
                "trust-store",
                "add-key",
                "--store",
                store,
                "--pub",
                root / "test.pub.json",
                "--roles",
                "acquisition",
                "--modalities",
                "CT",
                "--not-before",
                "2020-01-01T00:00:00Z",
            ]
        ],
        check=True,
        capture_output=True,
    )
    manifest = root / "manifest.json"
    subprocess.run(
        [
            str(a)
            for a in [
                binary,
                "sign",
                "--key",
                root / "test.key.json",
                "--role",
                "acquisition",
                "--source-ref",
                "synthetic",
                "--out",
                manifest,
                image,
            ]
        ],
        check=True,
        capture_output=True,
    )
    code, decision, _, _ = execute(
        [binary, "verify", *common, "--manifest", manifest, "--analysis", artifact, image]
    )
    assert decision is not None
    assert all(decision_checks({**decision, "exit": code}, "Valid").values())
    assert decision["action"] == "AcceptWithAdvisory"
    meta_path = folder / "export.json"
    meta = json.loads(meta_path.read_text())
    for changed in (
        {k: v for k, v in meta.items() if k != "run_id"},
        {**meta, "run_id": "other"},
        {**meta, "onnx_sha256": "0" * 64},
        {**meta, "pipeline": "naive"},
        # Rust implements only the HU / 1000 CT input.
        {**meta, "ct_input": "windows"},
    ):
        meta_path.write_text(json.dumps(changed))
        rejected = subprocess.run(
            [str(a) for a in [binary, "analyze", *settings, image]],
            capture_output=True,
            check=False,
        )
        assert rejected.returncode != 0 and not rejected.stdout.strip()
    meta_path.write_text(json.dumps(meta))
    # Run the complete harness on synthetic series through the same release CLI.
    import shutil
    from datetime import UTC, datetime

    import pandas as pd
    import pydicom

    from medtamper.e2e import runner
    from medtamper.e2e.config import E2EError, load_config

    release = binary.parent.parent / "release" / binary.name
    if not release.is_file():
        pytest.skip("Build the release verifier before running the full harness integration")
    pilot = root / "derived/tampered/v2/pilot"
    trust = root / "derived/trust_sim/v1"
    (trust / "stores").mkdir(parents=True)
    shutil.copyfile(store, trust / "stores/store.json")
    source_manifest = trust / "manifests/source/lidc/subject.json"
    source_manifest.parent.mkdir(parents=True)
    shutil.copyfile(manifest, source_manifest)
    sample_rows, expectations = [], []
    for family in ("clean", "noise"):
        sid = f"lidc/subject/{family}"
        target = pilot / sid / "image"
        shutil.copytree(image, target)
        if family == "noise":
            first = next(target.glob("*.dcm"))
            ds = pydicom.dcmread(first)
            pixels = ds.pixel_array.copy()
            pixels[0, 0] += 1
            ds.PixelData = pixels.tobytes()
            ds.save_as(first, enforce_file_format=True)
        signed = trust / "manifests/samples" / sid / "signed_after_tamper.json"
        signed.parent.mkdir(parents=True)
        subprocess.run(
            [
                str(a)
                for a in [
                    binary,
                    "sign",
                    "--key",
                    root / "test.key.json",
                    "--role",
                    "acquisition",
                    "--source-ref",
                    "synthetic",
                    "--out",
                    signed,
                    target,
                ]
            ],
            check=True,
            capture_output=True,
        )
        sample_rows.append(
            {
                "sample_id": sid,
                "subject_id": "subject",
                "dataset": "lidc",
                "family": family,
                "split": "test",
                "status": "written",
                "held_out": False,
            }
        )
        for scenario in ("stripped", "source_signed", "signed_after_tamper"):
            provenance = (
                "Missing"
                if scenario == "stripped"
                else (
                    "ContentMismatch"
                    if family == "noise" and scenario == "source_signed"
                    else "Valid"
                )
            )
            expectations.append(
                {"sample_id": sid, "scenario": scenario, "expected_provenance": provenance}
            )
    pd.DataFrame(sample_rows).to_csv(pilot / "index.csv", index=False)
    pd.DataFrame(expectations).to_parquet(trust / "trust_states.parquet", index=False)
    settings_cfg = load_config()
    settings_cfg.update(run_id=run_id, now=datetime.now(UTC).isoformat())
    train = train_config()
    calibration_target = (
        root / train["experiments_dir"] / "calibration/v2" / run_id / "calibration.json"
    )
    calibration_target.parent.mkdir(parents=True)
    shutil.copyfile(cal, calibration_target)
    monkeypatch.setattr(runner, "data_root", lambda: root)
    monkeypatch.setattr(runner, "load_config", lambda _root: settings_cfg)
    summary = runner.run()
    assert not summary["failures"]
    assert summary["n_series"] == 2 and summary["n_decisions"] == 6
    assert summary["check_counts"]["inline_decision"]["passed"] == 2
    assert summary["check_counts"]["mismatched_analysis_refused"]["passed"] == 1
    assert summary["parity_maxima"]["logit_max_abs"] <= 1e-4
    output = root / train["experiments_dir"] / "e2e" / settings_cfg["version"]
    assert len(pd.read_parquet(output / "results.parquet")) == 6
    assert json.loads((output / "summary.json").read_text()) == summary
    with pytest.raises(E2EError, match="Output exists"):
        runner.run()


def test_ct_input_variant_exports_its_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exports use the training channel rule and declare the CT input variant."""
    cfg = exporter.export_config()
    cfg["parity_shapes"] = [[1, 32, 48]]
    monkeypatch.setattr(exporter, "data_root", lambda: tmp_path)
    monkeypatch.setattr(exporter, "export_config", lambda _root=None: cfg)
    make_checkpoint(tmp_path, "variant", run_name="ct_3_residual")
    make_checkpoint(tmp_path, "default", run_name="ct_2d")
    variant = exporter.read_export(exporter.export_run("variant"))
    default = exporter.read_export(exporter.export_run("default"))
    assert variant["in_channels"] == 6 and variant["ct_input"] == "hu1000_residual"
    assert default["in_channels"] == 1 and default["ct_input"] == "hu1000"
