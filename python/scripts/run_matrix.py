"""Inspect or sequentially execute configured training matrix jobs on the delta cache."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from medtamper.config import ConfigError, data_root, tamper_config, train_config
from medtamper.data.cache import LocalizerError, safe_path, sha256
from medtamper.delta.format import DeltaError
from medtamper.delta.reader import DeltaCache
from medtamper.train.loop import train_localizer


def job_states(
    cfg: dict[str, Any], root: Path, manifest_hash: str
) -> list[tuple[str, int, int, str]]:
    """Match persisted identities; a completed matching attempt takes precedence."""
    attempts = []
    experiments = safe_path(root, cfg["experiments_dir"])
    if experiments.exists():
        for directory in sorted(experiments.iterdir()):
            path = directory / "config.json"
            if directory.is_dir() and path.is_file():
                try:
                    resolved = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise LocalizerError(f"Cannot read run configuration {path}: {exc}") from exc
                if not isinstance(resolved, dict):
                    raise LocalizerError(f"Run configuration must be an object: {path}")
                checkpoint = safe_path(root, f"{cfg['checkpoints_dir']}/{directory.name}/last.pt")
                summary = (directory / "summary.json").is_file()
                state = "done" if summary and checkpoint.is_file() else "pending"
                if not summary:
                    state = "failed"
                attempts.append((resolved, state))
    jobs = []
    for name in cfg["matrix"]["runs"]:
        budget = cfg["matrix"]["iterations"][cfg["runs"][name]["modality"]]
        for seed in cfg["matrix"]["seeds"]:
            matching = set()
            for resolved, state in attempts:
                optim = resolved.get("optim")
                if (
                    resolved.get("run_name") == name
                    and type(resolved.get("seed")) is int
                    and resolved["seed"] == seed
                    and isinstance(optim, dict)
                    and type(optim.get("iterations")) is int
                    and optim["iterations"] == budget
                    and resolved.get("cache_backend") == "delta"
                    and resolved.get("cache_manifest_sha256") == manifest_hash
                ):
                    matching.add(state)
            state = (
                "done" if "done" in matching else "failed" if "failed" in matching else "pending"
            )
            jobs.append((name, seed, budget, state))
    return jobs


def main() -> int:
    """Display jobs or run at most N pending jobs, stopping immediately on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--status", action="store_true")
    action.add_argument("--next", type=int, metavar="N")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Also rerun jobs whose only attempts failed (each retry gets a new run_id)",
    )
    args = parser.parse_args()
    try:
        cfg = train_config()
        if "matrix" not in cfg:
            raise ConfigError("Missing [matrix] table; freeze seeds and iteration budgets first")
        if cfg["cache_backend"] != "delta":
            raise ConfigError("The training matrix requires cache_backend = 'delta'")
        if cfg["num_workers"] != 0:
            raise ConfigError("The training matrix requires num_workers = 0")
        if args.next is not None and args.next < 1:
            raise ConfigError("--next must be an integer >= 1")
        tamper, root = tamper_config(), data_root()
        cache = safe_path(root, f"{cfg['cache_dir']}/{tamper['version']}")
        delta = safe_path(root, f"{cfg['delta_dir']}/{tamper['version']}")
        # Status needs only the cache identity; every training run verifies the files itself.
        DeltaCache(delta)
        manifest_hash = sha256(safe_path(delta, "manifest.json"))
        jobs = job_states(cfg, root, manifest_hash)
        if args.status:
            for name, seed, budget, state in jobs:
                print(f"{name}\tseed={seed}\titerations={budget}\t{state}")
            return 0
        runnable = {"pending", "failed"} if args.retry_failed else {"pending"}
        pending = [job for job in jobs if job[3] in runnable]
        for name, seed, budget, _ in pending[: args.next]:
            logging.info("Starting %s seed=%d iterations=%d", name, seed, budget)
            summary = train_localizer(
                cfg, name, cache, root, iterations=budget, device=args.device, seed=seed
            )
            if summary["vram_ok"] is False:
                raise LocalizerError(f"VRAM limit exceeded for {name} seed={seed}: {summary}")
            logging.info("Completed %s", summary["run_id"])
    except (ConfigError, LocalizerError, DeltaError, OSError, ValueError, RuntimeError) as exc:
        logging.error("Matrix stopped: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
