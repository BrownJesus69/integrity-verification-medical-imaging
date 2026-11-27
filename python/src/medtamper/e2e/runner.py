"""Run the functional held-out CT smoke test and write auditable measurements.

Build first in PowerShell: cd rust; cargo build --release -p verifier
Then: cd ../python; uv run python scripts/e2e_smoke.py
MRI end-to-end analysis is out of scope. Scores are statistical suspicion, never proof.
"""

import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import pandas as pd

from medtamper.config import data_root, repo_root, train_config
from medtamper.data.cache import safe_path
from medtamper.e2e.checks import compare_parity, consistency_equal, decision_checks
from medtamper.e2e.config import E2EError, load_config
from medtamper.e2e.runtime import execute, python_logits

INTERPRETATION = (
    "The analysis is statistical suspicion, never proof. "
    "This is a functional smoke test; MRI end-to-end analysis is out of scope."
)


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write portable JSON, refusing nonfinite results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def distribution(values: list[float]) -> dict[str, float]:
    """Describe a nonempty measured distribution."""
    if not values:
        raise E2EError("Empty measurement distribution")
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


class Checks:
    """Accumulate each check, retaining failed sample identifiers for review."""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, int]] = {}
        self.failures: list[dict[str, str]] = []

    def record(self, flags: dict[str, bool], context: str) -> None:
        """Count every attempted predicate and preserve each failure."""
        for name, passed in flags.items():
            count = self.counts.setdefault(name, {"passed": 0, "failed": 0})
            count["passed" if passed else "failed"] += 1
            if not passed:
                self.failures.append({"context": context, "check": name})


def verify_args(
    cfg: dict[str, Any], trust: Path, sample: dict[str, Any], scenario: str
) -> list[str | Path]:
    """Use the same stores and manifest conventions as the trust simulation."""
    args: list[str | Path] = ["--trust-store", trust / "stores/store.json", "--now", cfg["now"]]
    if scenario == "source_signed":
        args += [
            "--manifest",
            safe_path(trust, f"manifests/source/lidc/{sample['subject_id']}.json"),
        ]
    elif scenario == "signed_after_tamper":
        args += [
            "--manifest",
            safe_path(trust, f"manifests/samples/{sample['sample_id']}/signed_after_tamper.json"),
        ]
    elif scenario != "stripped":
        raise E2EError(f"Unsupported scenario {scenario}")
    return args


def validate_time(trust: Path, now: str) -> None:
    """Require the configured verification time inside active store key validity."""
    store = json.loads((trust / "stores/store.json").read_text())
    moment = datetime.fromisoformat(now)
    active = [key for key in store["keys"] if not key["revoked"]]
    if not active:
        raise E2EError("Trust store has no active keys")
    for key in active:
        if moment < datetime.fromisoformat(key["not_before"]) or (
            key["not_after"] is not None and moment > datetime.fromisoformat(key["not_after"])
        ):
            raise E2EError("Verification time is outside trust-store key validity")


def run(*, overwrite: bool = False, root: Path | None = None) -> dict[str, Any]:
    """Analyze each test series once, verify scenarios, and check numerical parity."""
    repository = root or repo_root()
    cfg = load_config(repository)
    training = train_config(repository)
    storage = data_root()
    output = safe_path(storage, f"{training['experiments_dir']}/e2e/{cfg['version']}")
    if output.exists() and not overwrite:
        raise E2EError(f"Output exists: {output}; use --overwrite")
    binary = (
        repository
        / "rust/target/release"
        / ("medtamper-verify.exe" if platform.system() == "Windows" else "medtamper-verify")
    )
    if not binary.is_file():
        raise E2EError(
            "Build the release verifier first: cd rust; cargo build --release -p verifier"
        )
    model_dir = safe_path(storage, f"{training['checkpoints_dir']}/{cfg['run_id']}/onnx")
    export_path = model_dir / "export.json"
    if not export_path.is_file() or "run_id" not in json.loads(export_path.read_text()):
        from medtamper.export.onnx import export_run

        export_run(cfg["run_id"], overwrite=True)
    export = json.loads(export_path.read_text())
    calibration_path = safe_path(
        storage,
        f"{training['experiments_dir']}/calibration/{cfg['calibration_version']}/{cfg['run_id']}/calibration.json",
    )
    calibration = json.loads(calibration_path.read_text())
    dylib = Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll"
    if not dylib.is_file():
        raise E2EError(f"Pinned runtime DLL missing: {dylib}")
    consistency_args: list[str | Path] = ["--consistency", repository / cfg["consistency_config"]]
    model_args: list[str | Path] = [
        *consistency_args,
        "--model",
        model_dir / "model.onnx",
        "--calibration",
        calibration_path,
        "--ort-dylib",
        dylib,
        "--threads",
        str(cfg["threads"]),
        "--batch",
        str(cfg["batch"]),
        "--pixel-threshold",
        str(cfg["pixel_threshold"]),
    ]
    pilot = safe_path(storage, "derived/tampered/v2/pilot")
    trust = safe_path(storage, "derived/trust_sim/v1")
    validate_time(trust, cfg["now"])
    index = pd.read_csv(pilot / "index.csv", keep_default_na=False)
    samples = (
        index.loc[(index.status == "written") & (index.dataset == "lidc") & (index.split == "test")]
        .sort_values("sample_id")
        .to_dict("records")
    )
    if not samples or len({s["sample_id"] for s in samples}) != len(samples):
        raise E2EError("Require nonempty unique written LIDC test samples")
    subjects = sorted({s["subject_id"] for s in samples})
    if cfg["parity_subjects"] > len(subjects):
        raise E2EError("parity_subjects exceeds available test subjects")
    parity_subjects = set(subjects[: cfg["parity_subjects"]])
    expected = pd.read_parquet(trust / "trust_states.parquet")
    if expected.duplicated(["sample_id", "scenario"]).any():
        raise E2EError("Duplicate trust-simulation expectation")
    expected = expected.set_index(["sample_id", "scenario"])
    for sample in samples:
        for scenario in cfg["scenarios"]:
            if (sample["sample_id"], scenario) not in expected.index:
                raise E2EError("Missing trust-simulation expectation")
    clean = next((s["sample_id"] for s in samples if s["family"] == "clean"), None)
    changed = next(
        (s["sample_id"] for s in samples if s["family"] not in ("clean", "metadata")), None
    )
    if clean is None or changed is None:
        raise E2EError("Require both clean and tampered inline examples")
    output.mkdir(parents=True, exist_ok=True)
    checks = Checks()
    rows: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    parity_errors: list[dict[str, float]] = []
    for number, sample in enumerate(samples, 1):
        sid = sample["sample_id"]
        image = safe_path(pilot, f"{sid}/image")
        artifact = safe_path(output, f"analyses/{sid}.json")
        artifact.parent.mkdir(parents=True, exist_ok=True)
        code, analysis, seconds, rss = execute(
            [binary, "analyze", *model_args, "--out", artifact, image]
        )
        if code != 0 or analysis is None:
            raise E2EError(f"Analysis failed for {sid}")
        n_slices = analysis["content"]["n_slices"]
        if n_slices < 1:
            raise E2EError("Analysis has no slices")
        measurements.append({"seconds": seconds, "rss": rss, "n_slices": n_slices})
        _, hashed, _, _ = execute([binary, "hash", image])
        checks.record(
            {
                "digest_binding": hashed is not None
                and analysis["content"]["series_structure_sha256"]
                == hashed["series_structure_sha256"]
            },
            sid,
        )
        if sample["subject_id"] in parity_subjects:
            logits, uids = python_logits(
                image, model_dir / "model.onnx", export["slab"], cfg["batch"]
            )
            flags, errors = compare_parity(logits, uids, analysis, calibration)
            checks.record(flags, sid)
            parity_errors.append(errors)
        for scenario in cfg["scenarios"]:
            args = verify_args(cfg, trust, sample, scenario)
            code, decision, seconds, verify_rss = execute(
                [binary, "verify", *args, *consistency_args, "--analysis", artifact, image]
            )
            if decision is None:
                raise E2EError(f"No decision for {sid}: {scenario}")
            decision["exit"] = code
            flags = decision_checks(decision, expected.loc[(sid, scenario), "expected_provenance"])
            flags["consistency_recomputed"] = consistency_equal(analysis, decision)
            flags["forensic_preserved"] = decision["forensic"] == analysis["forensic_state"]
            checks.record(flags, f"{sid}:{scenario}")
            rows.append(
                {
                    "sample_id": sid,
                    "scenario": scenario,
                    **{
                        key: json.dumps(decision[key], sort_keys=True)
                        for key in ("provenance", "policy", "forensic")
                    },
                    **{key: decision[key] for key in ("action", "label", "basis", "exit")},
                    **{f"check_{key}": value for key, value in flags.items()},
                    "analyze_seconds": measurements[-1]["seconds"],
                    "analyze_peak_rss_bytes": measurements[-1]["rss"],
                    "verify_peak_rss_bytes": verify_rss,
                    "verify_seconds": seconds,
                    "n_slices": n_slices,
                }
            )
            if sid in (clean, changed) and scenario == cfg["scenarios"][0]:
                inline_code, inline, _, _ = execute([binary, "verify", *args, *model_args, image])
                checks.record(
                    {
                        "inline_decision": inline is not None
                        and inline_code == code
                        and all(inline[k] == decision[k] for k in inline)
                    },
                    sid,
                )
        if number == 1:
            edited = json.loads(artifact.read_text())
            edited["content"]["series_structure_sha256"] = "0" * 64
            bad = output / "refused_analysis.json"
            write_json(bad, edited)
            refused = subprocess.run(
                [
                    str(a)
                    for a in [
                        binary,
                        "verify",
                        *verify_args(cfg, trust, sample, "stripped"),
                        *consistency_args,
                        "--analysis",
                        bad,
                        image,
                    ]
                ],
                capture_output=True,
                check=False,
            )
            checks.record(
                {
                    "mismatched_analysis_refused": refused.returncode != 0
                    and not refused.stdout.strip()
                },
                sid,
            )
            bad.unlink()
        print(f"[{number}/{len(samples)}] {sid}", flush=True)
    pd.DataFrame(rows).to_parquet(output / "results.parquet", index=False)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    summary: dict[str, Any] = {
        "schema": "medtamper.e2e/1",
        "interpretation": INTERPRETATION,
        "check_counts": checks.counts,
        "failures": checks.failures,
        "n_series": len(samples),
        "n_decisions": len(rows),
        "n_slices": distribution([m["n_slices"] for m in measurements]),
        "latency_seconds": {
            "analyze_per_series": distribution([m["seconds"] for m in measurements]),
            "analyze_per_slice": distribution([m["seconds"] / m["n_slices"] for m in measurements]),
            "verify_per_series": distribution([r["verify_seconds"] for r in rows]),
            "verify_per_slice": distribution([r["verify_seconds"] / r["n_slices"] for r in rows]),
        },
        "peak_rss_bytes": {
            "median": float(np.median([m["rss"] for m in measurements])),
            "max": max(m["rss"] for m in measurements),
        },
        "parity_maxima": {
            key: max(e[key] for e in parity_errors) for key in ("logit_max_abs", "volume_score_abs")
        },
        "verify_peak_rss_bytes": {
            "median": float(np.median([r["verify_peak_rss_bytes"] for r in rows])),
            "max": max(r["verify_peak_rss_bytes"] for r in rows),
        },
        "rss_poll_interval_seconds": 0.02,
        "settings": cfg,
        "git": {"commit": commit, "dirty": dirty},
        "versions": {
            "python": platform.python_version(),
            "verifier": subprocess.run(
                [str(binary), "--version"], capture_output=True, text=True, check=True
            ).stdout.strip(),
            **{
                p: importlib.metadata.version(p)
                for p in ("numpy", "torch", "onnx", "onnxruntime", "psutil", "pandas")
            },
        },
    }
    write_json(output / "summary.json", summary)
    return summary
