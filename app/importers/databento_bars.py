"""One-minute bars from Databento for the slow-rule test: price check, purchase, import.

The pre-registered test (``docs/SLOW_RULES_PREREGISTRATION.md``) needs NQ and ES one-minute
bars from 2010-06-06 on (schema ``ohlcv-1m``, continuous symbols ``NQ.v.0`` / ``ES.v.0``).
This module is used only by the Databento Import window, after the user pressed Check price,
saw the price and confirmed it. A purchase is never repeated: a paid job is kept in a small
ledger and downloaded from there next time, and a later purchase only buys the days after
the bars already stored.

Bars land in ``data/bars/ohlcv-1m/<symbol>.parquet``; the backend notices the new files and
runs the test by itself.
"""

from __future__ import annotations

import json
import os
import time as _time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import numpy as np

from app.importers.databento_api import DatabentoError, DatabentoUnreachable, HistoricalClient, RangeRequest
from app.importers.databento_download import (
    ProgressSink,
    _emit,
    _fetch_as_ready,
    _lost_purchase,
    _patiently,
    _Purchase,
    _stop_if,
    _stop_pricing,
    download_folder,
    latest_available_day,
)
from app.research.slow_rules import prereg
from app.research.slow_rules.bars import DAY_NS, MINUTE_NS, MinuteBars, read_store, write_store

SCHEMA = "ohlcv-1m"
LEDGER_FILE = "bars_ledger.json"
_PRICE_SCALE = 1e-9            # Databento fixed-point prices (pretty_px off)


@dataclass(frozen=True, slots=True)
class BarsRun:
    """One symbol's missing range: to buy (``job`` None) or already paid for (download only)."""

    symbol: str
    start: date
    end: date                   # exclusive
    cost: Decimal
    job: str | None = None

    @property
    def request(self) -> RangeRequest:
        return RangeRequest(self.start, self.end, symbol=self.symbol, schema=SCHEMA, split_duration="month")

    @property
    def label(self) -> str:
        return f"{self.symbol} one-minute bars {self.start} to {self.end - timedelta(days=1)}"


@dataclass(frozen=True, slots=True)
class BarsPlan:
    runs: tuple[BarsRun, ...]
    last_day: date
    up_to_date: tuple[str, ...]          # symbols whose stored bars already reach ``last_day``

    @property
    def total_cost(self) -> Decimal:
        return sum((run.cost for run in self.runs if run.job is None), Decimal("0"))

    @property
    def nothing_to_do(self) -> bool:
        return not self.runs

    @property
    def to_buy(self) -> tuple[BarsRun, ...]:
        return tuple(run for run in self.runs if run.job is None)

    @property
    def paid(self) -> tuple[BarsRun, ...]:
        return tuple(run for run in self.runs if run.job is not None)


def bar_root_for(out_root: Path) -> Path:
    """``data/bars/ohlcv-1m`` beside the recordings (``data/raw``)."""
    return Path(out_root).resolve().parent / "bars" / "ohlcv-1m"


def store_path(bar_root: Path, symbol: str) -> Path:
    return Path(bar_root) / f"{symbol}.parquet"


def _ledger_path(out_root: Path) -> Path:
    return download_folder(out_root) / LEDGER_FILE


def read_bars_ledger(out_root: Path) -> list[dict[str, object]]:
    try:
        value = json.loads(_ledger_path(out_root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [entry for entry in value if isinstance(entry, dict)] if isinstance(value, list) else []


def _write_bars_ledger(out_root: Path, entries: Sequence[dict[str, object]]) -> None:
    path = _ledger_path(out_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(list(entries), indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def stored_last_day(bar_root: Path, symbol: str) -> date | None:
    """The last UTC day the stored bars of ``symbol`` reach, or None without a store."""
    bars = read_store(store_path(bar_root, symbol))
    if not len(bars):
        return None
    return date(1970, 1, 1) + timedelta(days=int(bars.ts_ns[-1] // DAY_NS))


def plan_bars(
    client: HistoricalClient, out_root: Path, *, now: datetime | None = None,
    progress: ProgressSink | None = None, cancel: Callable[[], bool] | None = None,
) -> BarsPlan:
    """What the missing NQ and ES bars would cost. Buys nothing."""
    last = latest_available_day(now)
    bar_root = bar_root_for(out_root)
    paid = {(str(entry.get("symbol")), str(entry.get("start")), str(entry.get("end"))): str(entry.get("job"))
            for entry in read_bars_ledger(out_root) if entry.get("job") and not entry.get("imported")}
    runs: list[BarsRun] = []
    up_to_date: list[str] = []
    for symbol in prereg.SYMBOLS.values():
        _stop_pricing(cancel)
        reached = stored_last_day(bar_root, symbol)
        start = prereg.DATA_START if reached is None else reached + timedelta(days=1)
        if start > last:
            up_to_date.append(symbol)
            continue
        end = last + timedelta(days=1)
        earlier = next((job for (paid_symbol, paid_start, _), job in paid.items()
                        if paid_symbol == symbol and paid_start == start.isoformat()), None)
        if earlier is not None:
            paid_end = next(date.fromisoformat(key[2]) for key, job in paid.items() if job == earlier)
            runs.append(BarsRun(symbol, start, paid_end, Decimal("0"), earlier))
            continue
        run = BarsRun(symbol, start, end, Decimal("0"))
        _emit(progress, "pricing", f"Asking Databento the price of {run.label}", len(runs), 2)
        cost = client.get_cost(run.request)
        runs.append(BarsRun(symbol, start, end, cost))
    return BarsPlan(tuple(runs), last, tuple(up_to_date))


def buy_bars(
    client: HistoricalClient, plan: BarsPlan, out_root: Path, *, confirmed_cost: Decimal,
    progress: ProgressSink | None = None, cancel: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = _time.sleep, poll_seconds: float = 10.0,
    max_wait_seconds: float = 4 * 3600.0,
) -> list[str]:
    """Buy the planned bars (never above ``confirmed_cost``), download and import them.

    Returns one plain line per symbol imported.
    """
    if plan.nothing_to_do:
        return []
    to_buy = plan.to_buy
    if to_buy:
        _emit(progress, "pricing", "Checking the price once more before buying", 0, len(to_buy))
        price = sum((_patiently(lambda run=run: client.get_cost(run.request), "the price", sleep=sleep,
                                progress=progress, cancel=cancel, before_buying=True) for run in to_buy),
                    Decimal("0"))
        limit = Decimal(confirmed_cost).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
        if price > limit:
            raise DatabentoError(
                f"The price went up from ${limit:.2f} to ${price:.2f}. Nothing was bought; check the price again.")
    ledger = read_bars_ledger(out_root)
    waiting: list[tuple[_Purchase, BarsRun]] = [(_Purchase(run.label, str(run.job)), run) for run in plan.paid]
    for run in to_buy:
        _stop_if(cancel, before_buying=True)
        since = datetime.now(UTC) - timedelta(minutes=5)
        _emit(progress, "submitting", f"Buying {run.label}", len(waiting), len(plan.runs))
        try:
            job = client.submit_job(run.request)
        except DatabentoUnreachable:
            job = _lost_purchase(client, run.request, run.label, since, sleep=sleep, progress=progress)
        ledger.append({"symbol": run.symbol, "start": run.start.isoformat(), "end": run.end.isoformat(),
                       "job": job, "paid_utc": datetime.now(UTC).isoformat(), "cost": str(run.cost),
                       "imported": False})
        _write_bars_ledger(out_root, ledger)
        waiting.append((_Purchase(run.label, job), run))
    by_job = {purchase.job: run for purchase, run in waiting}
    folder = download_folder(out_root) / "bars"
    downloaded: dict[str, list[Path]] = {}

    def keep(path: Path) -> None:
        downloaded.setdefault(path.parent.name, []).append(path)

    files, stalled, failed = _fetch_as_ready(
        client, [purchase for purchase, _ in waiting], folder, progress=progress, cancel=cancel, sleep=sleep,
        poll_seconds=poll_seconds, max_wait_seconds=max_wait_seconds, on_file=keep)
    del files
    lines: list[str] = []
    bar_root = bar_root_for(out_root)
    for job, paths in downloaded.items():
        run = by_job.get(job)
        if run is None or not paths:
            continue
        _emit(progress, "downloading", f"Importing {run.label}", 0, 0)
        lines += import_bar_files(paths, bar_root, symbol=run.symbol)
        for entry in ledger:
            if entry.get("job") == job:
                entry["imported"] = True
        _write_bars_ledger(out_root, ledger)
        for path in paths:
            path.unlink(missing_ok=True)
    if stalled or failed:
        raise DatabentoError(" ".join([*failed, *stalled,
                                       "What was paid for is kept: Check price and Buy later download it "
                                       "without paying again."]))
    return lines


# --- import ---------------------------------------------------------------------------------


def _symbol_for(raw: str) -> str | None:
    """NQ.v.0 / ES.v.0 from a symbol column value (the continuous name, or a contract like NQZ5)."""
    text = raw.strip().upper()
    for name, symbol in prereg.SYMBOLS.items():
        if text == symbol.upper() or (text.startswith(name) and not text.startswith("M")):
            return symbol
    return None


def read_bar_file(path: Path) -> tuple[MinuteBars, set[str]]:
    """One Databento ohlcv-1m CSV (.csv, .csv.zst, .csv.gz) as bars, and the symbols it names."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv

    stream = pa.input_stream(str(path), compression="detect")
    table = pacsv.read_csv(stream, convert_options=pacsv.ConvertOptions(
        include_columns=["ts_event", "instrument_id", "open", "high", "low", "close", "volume", "symbol"],
        include_missing_columns=True, strings_can_be_null=True))
    ts_column = table.column("ts_event")
    if pa.types.is_timestamp(ts_column.type):
        ts = pc.cast(ts_column, pa.timestamp("ns", tz="UTC")).cast(pa.int64()).to_numpy()
    elif pa.types.is_string(ts_column.type) or pa.types.is_large_string(ts_column.type):
        ts = pc.cast(pc.strptime(ts_column, format="%Y-%m-%dT%H:%M:%S", unit="ns", error_is_null=True),
                     pa.int64()).to_numpy(zero_copy_only=False)
    else:
        ts = ts_column.to_numpy()
    ts = np.asarray(ts, np.int64) // MINUTE_NS * MINUTE_NS      # a bar is labelled by its minute
    prices = []
    for name in ("open", "high", "low", "close"):
        column = table.column(name)
        values = np.asarray(column.to_numpy(zero_copy_only=False), np.float64)
        prices.append(values * _PRICE_SCALE if pa.types.is_integer(column.type) else values)
    volume = np.asarray(table.column("volume").to_numpy(zero_copy_only=False), np.float64)
    inst = np.asarray(table.column("instrument_id").to_numpy(zero_copy_only=False), np.int64)
    symbols = {str(value) for value in table.column("symbol").to_pylist() if value} \
        if table.column("symbol").null_count < table.num_rows else set()
    return MinuteBars.of(ts, *prices, volume, inst), symbols


def import_bar_files(paths: Iterable[Path], bar_root: Path, *, symbol: str | None = None) -> list[str]:
    """Add bar files to the store of their symbol (``symbol``, or read from the file)."""
    grouped: dict[str, MinuteBars] = {}
    lines: list[str] = []
    for path in sorted(Path(item) for item in paths):
        bars, named = read_bar_file(path)
        target = symbol or next((found for found in (_symbol_for(item) for item in named) if found), None)
        if target is None:
            lines.append(f"{path.name}: not imported (it names no NQ or ES symbol: {sorted(named)[:3]})")
            continue
        grouped[target] = grouped.get(target, MinuteBars.empty()).merged(bars)
    for target, bars in grouped.items():
        destination = store_path(bar_root, target)
        before = read_store(destination)
        merged = before.merged(bars)
        write_store(destination, merged)
        first = datetime.fromtimestamp(int(merged.ts_ns[0]) / 1e9, tz=UTC).date() if len(merged) else None
        last = datetime.fromtimestamp(int(merged.ts_ns[-1]) / 1e9, tz=UTC).date() if len(merged) else None
        lines.append(f"{target}: {len(merged) - len(before):,} new bars; the store now runs {first} to {last} "
                     f"({len(merged):,} bars).")
    return lines
