"""Momentum pullback strategy: data, backtest and report from the command line (paper only).

    python -m tools.momentum_pullback_backtest quote                  # price the Databento files (buys nothing)
    python -m tools.momentum_pullback_backtest download --max-cost 250 # buy + download if the quote is <= $250
    python -m tools.momentum_pullback_backtest prepare                # cached files -> per-second arrays
    python -m tools.momentum_pullback_backtest run                    # full protocol + report (Databento data)
    python -m tools.momentum_pullback_backtest run --synthetic        # same, on seeded synthetic data

``run`` prepares any downloaded day that is not prepared yet, so after ``download`` the whole
backtest is one command. It never places an order and never touches LIVE mode.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from decimal import Decimal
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
    from app.strategy.momentum_pullback.download import trading_days

    return trading_days(config.data.start, config.data.end)


def prepare(config: StrategyConfig, log=print) -> list[Path]:
    """Build the per-second cache for every downloaded day that is not cached yet."""
    from app.strategy.momentum_pullback.databento_files import build_day
    from app.strategy.momentum_pullback.download import cached_day_files

    out: list[Path] = []
    for files in cached_day_files(config.data, _days(config)):
        target = config.data.feature_dir / f"{files.day.isoformat()}.npz"
        if not target.is_file():
            log(f"preparing {files.day}")
            build_day(files, config.session, config.order_flow).save(target)
        out.append(target)
    return out


def synthetic_days(config: StrategyConfig, log=print) -> list[DayData]:
    """Seeded synthetic sessions over the configured dates (cached under data/synthetic)."""
    from app.strategy.momentum_pullback.synthetic import synthetic_day

    folder = Path("data/synthetic/momentum_pullback")
    days: list[DayData] = []
    for index, day in enumerate(_days(config)):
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
            raise SystemExit("No prepared Databento days. Run `quote`, then `download --max-cost <usd>`, then `run` again.")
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
    meta = ReportMeta(
        source="synthetic" if synthetic else "databento",
        first_day=days[0].day.isoformat(), last_day=days[-1].day.isoformat(), day_count=len(days),
        split_days=(len(split.train), len(split.validation), split.test.size),
        split_spans=(f"{split.train[0].day} to {split.train[-1].day}", f"{split.validation[0].day} to {split.validation[-1].day}",
                     " to ".join(split.test.span)),
        command=command, skipped=skipped, generated=datetime.now().strftime("%Y-%m-%d %H:%M"),
    )
    stamp = datetime.now().strftime("%Y-%m-%d") + ("_synthetic" if synthetic else "")
    md, page = write_report(reports, meta, config, days, out_dir, stamp)
    log(f"report: {md}\nbrowser page: {page}")
    return md, page


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="python -m tools.momentum_pullback_backtest", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("quote", "download", "prepare", "run"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--synthetic", action="store_true", help="run on seeded synthetic data (pipeline test, not evidence)")
    parser.add_argument("--max-cost", type=Decimal, help="download: the most you agree to pay, in US dollars")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--workers", type=int, help="parallel worker processes for the sweeps")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.workers:
        config = config.with_values(**{"experiments.workers": args.workers})
    if args.command == "quote":
        from app.strategy.momentum_pullback.download import quote

        quote(_client(), config.data, config.session, _days(config))
    elif args.command == "download":
        if args.max_cost is None:
            raise SystemExit("download needs --max-cost <usd>: run `quote` first and pass the price you agree to.")
        from app.strategy.momentum_pullback.download import buy_and_download

        buy_and_download(_client(), config.data, config.session, _days(config), args.max_cost)
    elif args.command == "prepare":
        print(f"{len(prepare(config))} days prepared")
    else:
        command = "python -m tools.momentum_pullback_backtest run" + (" --synthetic" if args.synthetic else "")
        run(config, synthetic=args.synthetic, out_dir=args.out, command=command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
