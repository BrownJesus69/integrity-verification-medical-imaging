"""Run the held-out CT functional smoke test using the release verifier."""

import argparse
import json
import sys

from medtamper.e2e.config import E2EError
from medtamper.e2e.runner import run


def main(argv: list[str] | None = None) -> int:
    """Run configured checks; any failed predicate or input error exits one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        summary = run(overwrite=args.overwrite)
    except (E2EError, OSError, ValueError, KeyError) as exc:
        print(f"Smoke test failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, allow_nan=False))
    return int(bool(summary["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
