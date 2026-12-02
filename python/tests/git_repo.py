"""A throwaway git repository, so result drivers can record a commit in tests."""

import subprocess
from pathlib import Path


def init_repo(path: Path) -> str:
    """Initialise ``path`` with one empty commit and return its hash."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(path), *args], check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    path.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    identity = ("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid")
    git(*identity, "commit", "-q", "--allow-empty", "-m", "fixture")
    return git("rev-parse", "HEAD")
