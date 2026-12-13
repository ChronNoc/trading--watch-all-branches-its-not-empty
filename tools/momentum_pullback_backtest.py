"""Momentum pullback strategy: backtest and report on data you already own (paper only).

    python -m tools.momentum_pullback_backtest run                     # full protocol + report on owned data
    python -m tools.momentum_pullback_backtest owned                   # re-download files of jobs you already paid for
    python -m tools.momentum_pullback_backtest import-files <folder>   # use Databento CSV files already on disk
    python -m tools.momentum_pullback_backtest prepare                 # owned data -> per-second arrays
    python -m tools.momentum_pullback_backtest run --synthetic         # pipeline check on seeded synthetic data

This tool CANNOT buy data: it has no pricing or purchase command and never calls Databento's
purchase endpoint. It reads, per day, the best of: a cached Databento file, a file of a job you
already paid for (``owned``, free to re-download until Databento expires the job), or a session
the app already imported into ``data/raw``. ``run`` prepares whatever owned day is not prepared
yet, so the whole backtest is one command. It never places an order and never touches LIVE mode.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

from app.strategy.momentum_pullback.config import DEFAULT_CONFIG_PATH, StrategyConfig, load_config
from app.strategy.momentum_pullback.data import DayData


def _client():
    from app.importers.databento_api import HistoricalClient
    from app.importers.databento_key import load_api_key

    key = load_api_key()
    if not key:
        raise SystemExit("No Databento API key: set DATABENTO_API_KEY (it is never printed or stored in the repository).")
    return HistoricalClient(key)


def _days(config: StrategyConfig) -> list:
    from app.strategy.momentum_pullback.owned import trading_days

    return trading_days(config.data.start, config.data.end)


def prepare(config: StrategyConfig, log=print) -> list[Path]:
    """Build the per-second cache for every owned day in range that is not cached yet.

    Per day the source is a cached Databento CSV if there is one, otherwise a session the app
    already imported into ``data.raw_sessions_dir``. Days whose data does not cover the
    session are left out, with the reason logged.
    """
    from app.strategy.momentum_pullback import raw_sessions
    from app.strategy.momentum_pullback.databento_files import IncompleteDay, build_day
    from app.strategy.momentum_pullback.owned import cached_day_files

    days = set(_days(config))
    out: list[Path] = []
    counts = {"csv": 0, "imported": 0, "left out": 0}

    def target(day) -> Path:
        return config.data.feature_dir / f"{day.isoformat()}.npz"

    def build(day, make) -> None:
        if not target(day).is_file():
            log(f"preparing {day}")
            try:
                make().save(target(day))
            except IncompleteDay as reason:
                counts["left out"] += 1
                log(f"left out {reason}")
                return
        out.append(target(day))

    csv_days = cached_day_files(config.data, sorted(days))
    for files in csv_days:
        build(files.day, lambda files=files: build_day(files, config.session, config.order_flow))
    counts["csv"] = len(csv_days)
    covered = {files.day for files in csv_days}
    sessions = raw_sessions.find_sessions(config.data.raw_sessions_dir, config.data)
    for day, (execution, signal) in raw_sessions.pairs_by_day(sessions, config.data).items():
        if day in days and day not in covered:
            counts["imported"] += 1
            build(day, lambda e=execution, s=signal: raw_sessions.build_day(e, s, config.session, config.order_flow))
    log(f"owned days: {counts['csv']} from Databento files, {counts['imported']} from imported sessions, "
        f"{counts['left out']} left out")
    return sorted(set(out))


SYNTHETIC_SPAN = (date(2026, 5, 1), date(2026, 12, 11))  # fixed: the owned-data range can reach back to 2010


def synthetic_days(config: StrategyConfig, log=print) -> list[DayData]:
    """Seeded synthetic sessions over a fixed seven-month span (cached under data/synthetic)."""
    from app.strategy.momentum_pullback.owned import trading_days
    from app.strategy.momentum_pullback.synthetic import synthetic_day

    folder = Path("data/synthetic/momentum_pullback")
    days: list[DayData] = []
    for index, day in enumerate(trading_days(*SYNTHETIC_SPAN)):
        path = folder / f"{day.isoformat()}.npz"
        if path.is_file():
            days.append(DayData.load(path))
            continue
        if index % 20 == 0:
            log(f"generating synthetic {day}")
        generated = synthetic_day(day, config.session, config.order_flow, seed=1_000 + index, start_price=21_000 + index * 8)
        generated.save(path)
        days.append(generated)
    return days


def run(config: StrategyConfig, *, synthetic: bool, out_dir: Path, command: str, log=print) -> tuple[Path, Path]:
    """The full section-6 protocol for every configured timeframe, then the report."""
    from app.strategy.momentum_pullback.experiments import Runner, finalize, run_timeframe, split_days
    from app.strategy.momentum_pullback.report import ReportMeta, write_report

    if synthetic:
        days = synthetic_days(config, log)
    else:
        paths = prepare(config, log)
        if not paths:
            raise SystemExit(
                "No owned Databento days found. Put the files you already bought where this tool can see them: "
                "run `owned` (with DATABENTO_API_KEY set) to re-download paid jobs, `import-files <folder>` for CSV "
                "files on disk, or point data.raw_sessions_dir at the app's data/raw folder. Nothing is ever bought.")
        from app.strategy.momentum_pullback.data import load_days

        days = load_days(paths)
    days.sort(key=lambda item: item.day)
    split = split_days(days, config.experiments.split)
    log(f"{len(days)} days: train {len(split.train)}, validation {len(split.validation)}, test {split.test.size} (sealed)")
    runner = Runner(list(split.train) + list(split.validation), config, config.experiments.workers)
    try:
        reports = [run_timeframe(runner, split, timeframe, log) for timeframe in config.timeframes]
    finally:
        runner.close()
    finalize(runner, split, reports, log)
    skipped = []
    if not config.data.use_mbo:
        skipped.append("MBO (data.use_mbo is false): large-order / spoof tracking uses the mbp-10 proxy instead")
    if not any(day.has_book for day in days):
        skipped.append("book data: of_liquidity_real could not be evaluated and absorption ran without the refill check")
    from collections import Counter

    flow = Counter(day.signal_source for day in days)
    data_notes = [] if synthetic else [f"order flow from {name}: {count} days" for name, count in sorted(flow.items())]
    meta = ReportMeta(
        source="synthetic" if synthetic else "databento",
        first_day=days[0].day.isoformat(), last_day=days[-1].day.isoformat(), day_count=len(days),
        split_days=(len(split.train), len(split.validation), split.test.size),
        split_spans=(f"{split.train[0].day} to {split.train[-1].day}", f"{split.validation[0].day} to {split.validation[-1].day}",
                     " to ".join(split.test.span)),
        command=command, skipped=skipped, generated=datetime.now().strftime("%Y-%m-%d %H:%M"),
        data_notes=data_notes, mnq_flow_days=0 if synthetic else sum(count for name, count in flow.items() if name != "NQ"),
    )
    stamp = datetime.now().strftime("%Y-%m-%d") + ("_synthetic" if synthetic else "")
    md, page = write_report(reports, meta, config, days, out_dir, stamp)
    log(f"report: {md}\nbrowser page: {page}")
    return md, page


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m tools.momentum_pullback_backtest", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "owned", "import-files", "prepare"))
    parser.add_argument("folder", nargs="?", type=Path, help="import-files: folder holding Databento CSV files")
    parser.add_argument("--symbol", help="import-files: the files' instrument, if they carry no symbol column")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--synthetic", action="store_true", help="run on seeded synthetic data (pipeline test, not evidence)")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--workers", type=int, help="parallel worker processes for the sweeps")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.workers:
        config = config.with_values(**{"experiments.workers": args.workers})
    if args.command == "owned":
        from app.strategy.momentum_pullback.owned import fetch_owned

        found = fetch_owned(_client(), config.data, _days(config))
        print(f"{len(found.downloaded)} paid file(s) downloaded, {found.already_cached} already here, "
              f"{len(found.expired)} paid job(s) expired at Databento. Nothing was bought.")
    elif args.command == "import-files":
        if args.folder is None:
            raise SystemExit("import-files needs the folder that holds your Databento CSV files.")
        from app.strategy.momentum_pullback.owned import import_files

        print(f"{len(import_files(args.folder, config.data, args.symbol))} file(s) added")
    elif args.command == "prepare":
        print(f"{len(prepare(config))} days prepared")
    else:
        command = "python -m tools.momentum_pullback_backtest run" + (" --synthetic" if args.synthetic else "")
        run(config, synthetic=args.synthetic, out_dir=args.out, command=command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
