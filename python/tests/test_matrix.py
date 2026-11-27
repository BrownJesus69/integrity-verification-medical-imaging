"""Matrix validation, reproducible seeds, restricted snapshots and resumable execution."""

import copy
import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import test_localizer

from medtamper.config import ConfigError, repo_root, train_config
from medtamper.data.cache import LocalizerError, sha256, write_json
from medtamper.train import loop

cpu_threads = test_localizer.cpu_threads
synthetic_cache = test_localizer.synthetic_cache


def matrix_config() -> dict[str, Any]:
    """Return a small matrix whose seeds and budgets are explicit configuration values."""
    cfg = train_config()
    cfg["matrix"] = {
        "runs": ["ct_2d", "mri_3", "naive_5"],
        "seeds": [11, 23, 37],
        "iterations": {"ct": 2, "mri": 3, "both": 4},
    }
    return cfg


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("valid", None),
        ("unknown_run", "matrix.runs"),
        ("duplicate_run", "matrix.runs"),
        ("empty_runs", "matrix.runs"),
        ("duplicate_seed", "matrix.seeds"),
        ("empty_seeds", "matrix.seeds"),
        ("boolean_seed", "matrix.seeds"),
        ("negative_seed", "matrix.seeds"),
        ("large_seed", "matrix.seeds"),
        ("curve_seed", "learning_curve.seed"),
        ("missing_budget", "exactly the modalities"),
        ("extra_budget", "exactly the modalities"),
        ("extra_key", "matrix keys"),
        ("zero_budget", "integer >= 1"),
        ("boolean_budget", "integer >= 1"),
    ],
)
def test_matrix_validation(
    change: str, message: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tomllib.loads((repo_root() / "configs/train.toml").read_text())
    cfg["matrix"] = matrix_config()["matrix"]
    matrix = cfg["matrix"]
    if change == "unknown_run":
        matrix["runs"] = ["missing"]
    elif change == "duplicate_run":
        matrix["runs"].append(matrix["runs"][0])
    elif change == "empty_runs":
        matrix["runs"] = []
    elif change == "duplicate_seed":
        matrix["seeds"].append(matrix["seeds"][0])
    elif change == "empty_seeds":
        matrix["seeds"] = []
    elif change in ("boolean_seed", "negative_seed", "large_seed"):
        matrix["seeds"] = [{"boolean_seed": True, "negative_seed": -1, "large_seed": 2**32}[change]]
    elif change == "curve_seed":
        cfg["learning_curve"] = {
            "seed": matrix["seeds"][0],
            "eval_at": [1],
            "subjects_per_modality": 1,
        }
    elif change == "missing_budget":
        del matrix["iterations"]["mri"]
    elif change == "extra_budget":
        matrix["iterations"]["unknown"] = 1
    elif change == "extra_key":
        matrix["extra"] = 1
    elif change in ("zero_budget", "boolean_budget"):
        matrix["iterations"]["ct"] = 0 if change == "zero_budget" else True
    monkeypatch.setattr("medtamper.config.load_toml", lambda _path: copy.deepcopy(cfg))
    if message is None:
        assert train_config()["matrix"] == matrix
    else:
        with pytest.raises(ConfigError, match=re.escape(message)):
            train_config()


def _without_matrix(raw: str) -> str:
    """Drop the shipped [matrix] tables so a test can declare its own."""
    return re.sub(r"(?ms)^\[matrix(?:\.[^\]]*)?\]\n.*?(?=^\[(?!matrix)|\Z)", "", raw)


def test_matrix_toml(tmp_path: Path) -> None:
    directory = tmp_path / "configs"
    directory.mkdir()
    raw = _without_matrix((repo_root() / "configs/train.toml").read_text())
    raw += '\n[matrix]\nruns = ["ct_2d"]\nseeds = [11, 23]\n[matrix.iterations]\nct = 2\n'
    (directory / "train.toml").write_text(raw)
    assert train_config(tmp_path)["matrix"] == {
        "runs": ["ct_2d"],
        "seeds": [11, 23],
        "iterations": {"ct": 2},
    }


def test_seed_override(synthetic_cache: tuple, tmp_path: Path) -> None:
    cfg = matrix_config()
    cfg["cache_backend"] = "legacy"  # the synthetic fixture is a legacy cache
    cfg["model"] = dict(features=[2, 4, 8, 16, 32], norm="group")
    cfg["optim"]["batch_size"] = 2
    cfg["sampling"]["ct_crop"] = 16
    cfg["log"]["every"] = 1
    traces = []
    first, second = cfg["matrix"]["seeds"][:2]
    for i, seed in enumerate((first, first, second, None)):
        root = tmp_path / str(i)
        summary = loop.train_localizer(
            cfg, "ct_2d", synthetic_cache[1], root, iterations=2, seed=seed
        )
        directory = root / cfg["experiments_dir"] / summary["run_id"]
        resolved = json.loads((directory / "config.json").read_text())
        assert resolved["seed"] == (cfg["seed"] if seed is None else seed)
        suffix = "ct_2d" if seed is None else f"ct_2d-seed{seed}"
        assert re.fullmatch(r"\d{8}-\d{6}-" + suffix, summary["run_id"])
        assert (directory / "code_state.json").is_file()
        traces.append((directory / "metrics.jsonl").read_bytes())
    assert traces[0] == traces[1]
    assert traces[0] != traces[2]
    assert cfg["seed"] != first


def git(root: Path, *args: str) -> bytes:
    """Execute a checked git command only in a disposable test repository."""
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    return result.stdout


@pytest.fixture
def code_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an isolated code tree with tracked storage and out-of-scope content."""
    root = tmp_path / "repo"
    root.mkdir()
    for name in (
        "python/src/code.py",
        "python/scripts/train.py",
        "configs/train.toml",
        "configs/storage.toml",
        "outside.txt",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original\n")
    git(root, "init")
    git(root, "add", ".")
    git(
        root,
        "-c",
        "user.name=Snapshot Test",
        "-c",
        "user.email=snapshot@example.invalid",
        "commit",
        "-m",
        "Initial test state",
    )
    monkeypatch.setattr(loop, "repo_root", lambda: root)
    monkeypatch.setattr(loop, "data_root", lambda: root / "configs/data")
    return root


def test_clean_snapshot(code_repo: Path, tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    state = loop._snapshot_code(output)
    assert state["git_dirty"] is False
    assert state["git_commit"] == git(code_repo, "rev-parse", "HEAD").decode().strip()
    assert state["files"] == {}
    assert not (output / "code_snapshot").exists()


def test_dirty_snapshot(code_repo: Path, tmp_path: Path) -> None:
    root = code_repo
    (root / "python/src/code.py").write_text("changed\n")
    (root / "python/src/new.py").write_text("new\n")
    (root / "configs/storage.toml").write_text("private\n")
    (root / "outside.txt").write_text("outside change\n")
    (root / "configs/data").mkdir()
    (root / "configs/data/private.json").write_text("{}")
    output = tmp_path / "output"
    output.mkdir()
    state = loop._snapshot_code(output)
    assert state["git_dirty"] is True
    assert state["files"] == {
        "python/src/code.py": sha256(root / "python/src/code.py"),
        "python/src/new.py": sha256(root / "python/src/new.py"),
    }
    copied = output / "code_snapshot/untracked/python/src/new.py"
    assert sha256(copied) == state["files"]["python/src/new.py"]
    patch = output / "code_snapshot/tracked.patch"
    assert patch.read_bytes() == git(
        root, "diff", "HEAD", "--binary", "--no-renames", "--", "python/src/code.py"
    )
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "--no-hardlinks", str(root), str(clone))
    git(clone, "apply", "--check", str(patch))
    assert not list(output.rglob("storage.toml"))
    assert not list(output.rglob("private.json"))


def test_git_unavailable_snapshot(
    code_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*args: str) -> Any:
        raise FileNotFoundError("git unavailable")

    monkeypatch.setattr(loop, "_git", unavailable)
    output = tmp_path / "output"
    output.mkdir()
    state = loop._snapshot_code(output)
    assert state["git_commit"] is None and state["git_dirty"] is None
    assert "git unavailable" in state["git_commit_reason"]
    assert set(state["files"]) == {
        "python/src/code.py",
        "python/scripts/train.py",
        "configs/train.toml",
    }
    for name, digest in state["files"].items():
        assert sha256(output / "code_snapshot/untracked" / name) == digest
    assert not list(output.rglob("storage.toml"))


def test_staged_binary_and_deleted_snapshot(code_repo: Path, tmp_path: Path) -> None:
    binary = code_repo / "python/src/binary.json"
    binary.write_bytes(b"\x00before\r\n")
    git(code_repo, "add", ".")
    git(
        code_repo,
        "-c",
        "user.name=Snapshot Test",
        "-c",
        "user.email=snapshot@example.invalid",
        "commit",
        "-m",
        "Binary test fixture",
    )
    binary.write_bytes(b"\x00after\r\n")
    (code_repo / "python/src/code.py").unlink()
    git(code_repo, "add", ".")
    output = tmp_path / "output"
    output.mkdir()
    state = loop._snapshot_code(output)
    assert state["files"] == {"python/src/binary.json": sha256(binary), "python/src/code.py": None}
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "--no-hardlinks", str(code_repo), str(clone))
    git(clone, "apply", "--check", str(output / "code_snapshot/tracked.patch"))


def test_snapshot_command_error(
    code_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "_git_revision", lambda: ("head", True, None))
    git(code_repo, "remote", "-v")

    def fail(*args: Any, **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(args, 1, b"", b"read failed")

    monkeypatch.setattr(loop.subprocess, "run", fail)
    with pytest.raises(LocalizerError, match="read failed"):
        loop._snapshot_code(tmp_path)


def script(name: str) -> Any:
    """Load a CLI as a module for dependency substitution."""
    spec = importlib.util.spec_from_file_location(name, repo_root() / f"python/scripts/{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, Any], list]:
    """Wire the driver to isolated configuration, cache identity and recorded runs."""
    module = script("run_matrix")
    cfg = matrix_config()
    cfg["cache_backend"] = "delta"
    calls = []
    monkeypatch.setattr(module, "train_config", lambda: cfg)
    monkeypatch.setattr(module, "tamper_config", lambda: {"version": "v1"})
    monkeypatch.setattr(module, "data_root", lambda: tmp_path)

    delta = tmp_path / cfg["delta_dir"] / "v1"

    def cache(path: Path) -> None:
        assert path == delta

    def digest(path: Path) -> str:
        assert path == delta / "manifest.json"
        return "current"

    monkeypatch.setattr(module, "DeltaCache", cache)
    monkeypatch.setattr(module, "sha256", digest)

    def train(
        config: dict, name: str, cache: Path, root: Path, *, iterations: int, device: str, seed: int
    ) -> dict:
        assert cache == root / config["cache_dir"] / "v1"
        assert device == "cpu"
        calls.append((name, seed, iterations))
        return attempt(config, root, name, seed, iterations, "current", "done")

    monkeypatch.setattr(module, "train_localizer", train)
    return module, cfg, calls


def attempt(
    cfg: dict, root: Path, name: str, seed: int, budget: int, digest: str, state: str
) -> dict:
    """Write the minimum auditable identity and completion markers of one attempt."""
    run_id = f"attempt-{name}-{seed}-{digest}-{state}"
    directory = root / cfg["experiments_dir"] / run_id
    directory.mkdir(parents=True)
    write_json(
        directory / "config.json",
        {
            "run_name": name,
            "seed": seed,
            "optim": {"iterations": budget},
            "cache_backend": "delta",
            "cache_manifest_sha256": digest,
        },
    )
    summary = {"run_id": run_id, "vram_ok": True}
    if state != "failed":
        write_json(directory / "summary.json", summary)
    if state == "done":
        checkpoint = root / cfg["checkpoints_dir"] / run_id / "last.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
    return summary


def test_matrix_status(
    driver: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    module, cfg, _ = driver
    seeds = cfg["matrix"]["seeds"]
    attempt(cfg, tmp_path, "ct_2d", seeds[0], 2, "current", "done")
    attempt(cfg, tmp_path, "ct_2d", seeds[1], 2, "current", "failed")
    attempt(cfg, tmp_path, "ct_2d", seeds[2], 2, "old", "done")
    attempt(cfg, tmp_path, "mri_3", seeds[0], 3, "current", "incomplete")
    monkeypatch.setattr(sys, "argv", ["run_matrix", "--status"])
    assert module.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 9
    assert [line.split("\t")[-1] for line in lines[:4]] == ["done", "failed", "pending", "pending"]
    assert "iterations=3" in lines[3] and "iterations=4" in lines[-1]


def test_matrix_next(driver: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module, cfg, calls = driver
    seeds = cfg["matrix"]["seeds"]
    attempt(cfg, tmp_path, "ct_2d", seeds[0], 2, "current", "done")
    attempt(cfg, tmp_path, "ct_2d", seeds[1], 2, "current", "failed")
    monkeypatch.setattr(sys, "argv", ["run_matrix", "--next", "2", "--device", "cpu"])
    assert module.main() == 0
    assert calls == [("ct_2d", seeds[2], 2), ("mri_3", seeds[0], 3)]
    assert module.main() == 0
    assert calls[2:] == [("mri_3", seeds[1], 3), ("mri_3", seeds[2], 3)]


def test_matrix_retry_failed(
    driver: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, cfg, calls = driver
    seeds = cfg["matrix"]["seeds"]
    attempt(cfg, tmp_path, "ct_2d", seeds[0], 2, "current", "failed")
    monkeypatch.setattr(sys, "argv", ["run_matrix", "--next", "1", "--device", "cpu"])
    assert module.main() == 0
    assert calls == [("ct_2d", seeds[1], 2)]
    monkeypatch.setattr(
        sys, "argv", ["run_matrix", "--next", "1", "--device", "cpu", "--retry-failed"]
    )
    assert module.main() == 0
    assert calls[1:] == [("ct_2d", seeds[0], 2)]


@pytest.mark.parametrize("field", ["seed", "budget", "backend", "name", "hash"])
def test_status_requires_exact_identity(driver: tuple, tmp_path: Path, field: str) -> None:
    module, cfg, _ = driver
    seed = cfg["matrix"]["seeds"][0]
    summary = attempt(cfg, tmp_path, "ct_2d", seed, 2, "current", "done")
    path = tmp_path / cfg["experiments_dir"] / summary["run_id"] / "config.json"
    resolved = json.loads(path.read_text())
    if field == "budget":
        resolved["optim"]["iterations"] += 1
    else:
        key, value = {
            "seed": ("seed", seed + 1),
            "backend": ("cache_backend", "legacy"),
            "name": ("run_name", "ct_3"),
            "hash": ("cache_manifest_sha256", "old"),
        }[field]
        resolved[key] = value
    write_json(path, resolved)
    assert module.job_states(cfg, tmp_path, "current")[0][3] == "pending"


@pytest.mark.parametrize("failure", ["vram", "exception"])
def test_matrix_stops(
    driver: tuple, monkeypatch: pytest.MonkeyPatch, failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    module, _, calls = driver

    def fail(*args: Any, **kwargs: Any) -> dict:
        calls.append(kwargs["seed"])
        if failure == "exception":
            raise LocalizerError("training interrupted")
        return {"vram_ok": False}

    monkeypatch.setattr(module, "train_localizer", fail)
    monkeypatch.setattr(sys, "argv", ["run_matrix", "--next", "2"])
    assert module.main() == 1
    assert len(calls) == 1
    assert ("VRAM limit exceeded" if failure == "vram" else "training interrupted") in caplog.text


@pytest.mark.parametrize("invalid", ["missing", "legacy", "workers", "count"])
def test_matrix_refuses(
    driver: tuple, monkeypatch: pytest.MonkeyPatch, invalid: str, caplog: pytest.LogCaptureFixture
) -> None:
    module, cfg, calls = driver
    if invalid == "missing":
        del cfg["matrix"]
    elif invalid == "legacy":
        cfg["cache_backend"] = "legacy"
    elif invalid == "workers":
        cfg["num_workers"] = 1
    monkeypatch.setattr(sys, "argv", ["run_matrix", "--next", "0" if invalid == "count" else "2"])
    assert module.main() == 1
    assert not calls
    expected = {
        "missing": "Missing [matrix]",
        "legacy": "cache_backend",
        "workers": "num_workers",
        "count": "--next",
    }
    assert expected[invalid] in caplog.text


@pytest.mark.parametrize(
    ("seed", "matrix", "valid"),
    [
        (11, True, True),
        (12, True, False),
        (12, False, True),
        (-1, False, False),
        (2**32, False, False),
    ],
)
def test_single_run_seed(
    seed: int, matrix: bool, valid: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = script("train_localizer")
    cfg = matrix_config()
    if not matrix:
        del cfg["matrix"]
    calls = []
    monkeypatch.setattr(module, "train_config", lambda: cfg)
    monkeypatch.setattr(module, "tamper_config", lambda: {"version": "v1"})
    monkeypatch.setattr(module, "data_root", lambda: tmp_path)

    def train(*args: Any, **kwargs: Any) -> dict:
        calls.append(kwargs["seed"])
        return {"run_id": "test", "params": 1}

    monkeypatch.setattr(module, "train_localizer", train)
    monkeypatch.setattr(sys, "argv", ["train_localizer", "--run", "ct_2d", "--seed", str(seed)])
    assert module.main() == (0 if valid else 1)
    assert calls == ([seed] if valid else [])
