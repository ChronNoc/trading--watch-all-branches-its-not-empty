"""Slow rules from the command line: run what is due, or show the status.

    python -m tools.slow_rules run      [--raw-root data/raw]
    python -m tools.slow_rules status   [--raw-root data/raw]
    python -m tools.slow_rules import-bars FILE... [--raw-root data/raw]

``run`` is what the backend's keeper starts in the background (below-normal priority,
one compute thread). It never buys anything; bars are bought only by the user, in the
Databento Import window.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.slow_rules", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "status", "import-bars"))
    parser.add_argument("files", nargs="*", type=Path, help="Databento ohlcv-1m CSV files (import-bars only)")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args(argv)

    if args.command == "run":
        from app.runtime.background_limits import apply_background_limits

        apply_background_limits()
        from app.research.slow_rules.service import Paths, run

        print(json.dumps(run(Paths(args.raw_root)), indent=1, default=str))
        return 0
    if args.command == "status":
        from app.research.slow_rules.service import status

        print(json.dumps(status(args.raw_root), indent=1, default=str))
        return 0
    from app.importers.databento_bars import import_bar_files
    from app.research.slow_rules.service import Paths

    if not args.files:
        parser.error("import-bars needs at least one file")
    from app.runtime.background_limits import apply_background_limits

    apply_background_limits()
    for line in import_bar_files(args.files, Paths(args.raw_root).bar_root):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
