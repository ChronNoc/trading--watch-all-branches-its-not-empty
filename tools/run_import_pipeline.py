"""Drain automatic post-import replay/research/training requests."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run queued offline work under the global background resource limits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--catch-up", action="store_true",
        help="first queue every imported session whose results are missing or out of date")
    args = parser.parse_args(argv)

    from app.runtime.background_limits import apply_background_limits

    apply_background_limits(threads=1)
    from app.research.import_pipeline import enqueue_unprocessed_sessions, run_queued_import_pipelines

    if args.catch_up:
        enqueue_unprocessed_sessions(args.raw_root, launch=False)
    run_queued_import_pipelines(args.raw_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
