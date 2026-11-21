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

import hashlib
import json
import os
import re
import time as _time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import numpy as np

from app.importers.databento_api import DatabentoError, DatabentoUnreachable, HistoricalClient, RangeRequest
from app.importers.databento_purchase import recover_submission, submission_lock, submit_once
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
from app.research.slow_rules.calendar import expected_minutes
from app.runtime.heavy_work import heavy_work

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
    partial: tuple[str, ...] = ()        # local fragments without a recorded entitlement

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
    """Read the purchase ledger, refusing to re-price data when its ownership is uncertain."""
    try:
        value = json.loads(_ledger_path(out_root).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as error:
        raise DatabentoError("The bars purchase ledger cannot be read. Restore it before buying again.") from error
    try:
        if not isinstance(value, list) or not all(
            isinstance(entry, dict) and isinstance(entry["job"], str) and re.fullmatch(r"[A-Za-z0-9_-]+", entry["job"])
            and entry["symbol"] in prereg.SYMBOLS.values() and isinstance(entry["imported"], bool)
            and date.fromisoformat(entry["start"]) < date.fromisoformat(entry["end"]) for entry in value
        ):
            raise ValueError("invalid entry")
    except (KeyError, TypeError, ValueError) as error:
        raise DatabentoError("The bars purchase ledger is invalid. Restore it before buying again.") from error
    return value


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


def _record_bars_purchase(out_root: Path, data: dict[str, str], job: str) -> None:
    ledger = read_bars_ledger(out_root)
    if any(entry["job"] == job for entry in ledger):
        return
    ledger.append({"symbol": data["symbol"], "start": data["start"], "end": data["end"],
                   "job": job, "paid_utc": datetime.now(UTC).isoformat(), "cost": data["cost"], "imported": False})
    _write_bars_ledger(out_root, ledger)


def _expected(start: date, end: date) -> list[date]:
    return [day for i in range((end - start).days) if expected_minutes(day := start + timedelta(days=i)) > 0]


def _covered_dates(ts_ns: np.ndarray) -> set[date]:
    """Identify complete RTH days from unique minute starts, respecting the scheduled early close."""
    from app.research.slow_rules.bars import NEW_YORK
    from datetime import time

    covered: set[date] = set()
    for offset in np.unique(ts_ns // DAY_NS):
        day = date(1970, 1, 1) + timedelta(days=int(offset))
        count = expected_minutes(day)
        if count:
            first = int(datetime.combine(day, time(9, 30), NEW_YORK).timestamp()) * 1_000_000_000
            lo, hi = np.searchsorted(ts_ns, [first, first + count * MINUTE_NS])
            if hi - lo == count:
                covered.add(day)
    return covered


def _bar_ranges(out_root: Path, last: date) -> tuple[list[BarsRun], list[str], list[str]]:
    import pyarrow.parquet as pq

    ledger = read_bars_ledger(out_root)
    end = last + timedelta(days=1)
    runs: list[BarsRun] = []
    up_to_date: list[str] = []
    partial: list[str] = []
    for symbol in prereg.SYMBOLS.values():
        destination = store_path(bar_root_for(out_root), symbol)
        if not destination.is_file() and not any(entry["symbol"] == symbol for entry in ledger):
            if any(expected_minutes(prereg.DATA_START + timedelta(days=i))
                   for i in range((end - prereg.DATA_START).days)):
                runs.append(BarsRun(symbol, prereg.DATA_START, end, Decimal("0")))
            else:
                up_to_date.append(symbol)
            continue
        expected = _expected(prereg.DATA_START, end)
        present: set[date] = set()
        recorded_dates: set[date] = set()
        if destination.is_file():
            timestamps = pq.read_table(destination, columns=["ts_ns"], use_threads=False).column(0).to_numpy()
            present = _covered_dates(timestamps)
            recorded_dates = {date(1970, 1, 1) + timedelta(days=int(offset)) for offset in np.unique(timestamps // DAY_NS)}
        missing = set(expected) - present
        # An interrupted paid delivery always resumes by ID, even if the store was published
        # just before the crash. Legacy "imported" jobs remain reusable for interior holes.
        for entry in ledger:
            if entry["symbol"] != symbol:
                continue
            start_paid = date.fromisoformat(str(entry["start"]))
            end_paid = date.fromisoformat(str(entry["end"]))
            covered = {d for d in missing if start_paid <= d < end_paid}
            if covered or not entry.get("imported"):
                runs.append(BarsRun(symbol, start_paid, end_paid, Decimal("0"), str(entry["job"])))
                missing -= covered
        unknown = missing & recorded_dates
        if unknown:
            partial.append(f"{symbol} has {len(unknown)} partial local session(s), beginning {min(unknown)}. "
                           "Recover the original files for these dates; they are excluded from this purchase.")
            missing -= unknown
        if not missing:
            if not unknown and not any(run.symbol == symbol for run in runs):
                up_to_date.append(symbol)
            continue
        # Bridge closed exchange dates, while excluding every session already in the store.
        first: date | None = None
        for day in expected:
            if day in missing:
                if first is None:
                    first = prereg.DATA_START if day == expected[0] else day
            elif first is not None:
                runs.append(BarsRun(symbol, first, previous + timedelta(days=1), Decimal("0")))
                first = None
            previous = day
        if first is not None:
            runs.append(BarsRun(symbol, first, end, Decimal("0")))
    return runs, up_to_date, partial


def plan_bars(
    client: HistoricalClient, out_root: Path, *, now: datetime | None = None,
    progress: ProgressSink | None = None, cancel: Callable[[], bool] | None = None,
) -> BarsPlan:
    """What the missing NQ and ES bars would cost. Buys nothing."""
    last = latest_available_day(now)
    folder = download_folder(out_root)
    intent = folder / "bars_submission.json"
    if intent.is_file():
        with submission_lock(folder):
            recover_submission(intent, client, lambda data, job: _record_bars_purchase(out_root, data, job))
    with heavy_work(out_root, cancelled=cancel) as acquired:
        if not acquired:
            raise DatabentoError("Price check stopped.")
        missing, up_to_date, partial = _bar_ranges(out_root, last)
    runs: list[BarsRun] = []
    for run in missing:
        _stop_pricing(cancel)
        if run.job is not None:
            runs.append(run)
            continue
        _emit(progress, "pricing", f"Asking Databento the price of {run.label}", len(runs), len(missing))
        cost = client.get_cost(run.request)
        runs.append(BarsRun(run.symbol, run.start, run.end, cost))
    return BarsPlan(tuple(runs), last, tuple(up_to_date), tuple(partial))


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
    with submission_lock(download_folder(out_root)):
        recover_submission(download_folder(out_root) / "bars_submission.json", client,
                           lambda data, job: _record_bars_purchase(out_root, data, job))
        with heavy_work(out_root, cancelled=cancel) as acquired:
            if not acquired:
                raise DatabentoError("Purchase stopped before buying.")
            current, _, partial = _bar_ranges(out_root, plan.last_day)
        quoted = [(run.symbol, run.start, run.end, run.job) for run in plan.runs]
        if quoted != [(run.symbol, run.start, run.end, run.job) for run in current] or plan.partial != tuple(partial):
            raise DatabentoError("The stored bars or paid jobs changed after the quote. Check the price again.")
        return _buy_bars(client, plan, out_root, confirmed_cost=confirmed_cost, progress=progress, cancel=cancel,
                         sleep=sleep, poll_seconds=poll_seconds, max_wait_seconds=max_wait_seconds)


def _buy_bars(
    client: HistoricalClient, plan: BarsPlan, out_root: Path, *, confirmed_cost: Decimal,
    progress: ProgressSink | None, cancel: Callable[[], bool] | None,
    sleep: Callable[[float], None], poll_seconds: float, max_wait_seconds: float,
) -> list[str]:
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
    waiting: list[tuple[_Purchase, BarsRun]] = [(_Purchase(run.label, str(run.job)), run) for run in plan.paid]
    for run in to_buy:
        _stop_if(cancel, before_buying=True)
        _emit(progress, "submitting", f"Buying {run.label}", len(waiting), len(plan.runs))
        def submit(since: datetime) -> str:
            try:
                return client.submit_job(run.request)
            except DatabentoUnreachable:
                return _lost_purchase(client, run.request, run.label, since, sleep=sleep, progress=progress)

        job = submit_once(download_folder(out_root) / "bars_submission.json", run.request, str(run.cost), submit,
                          lambda data, job: _record_bars_purchase(out_root, data, job))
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
    ledger = read_bars_ledger(out_root)
    for job, run in by_job.items():
        paths = downloaded.get(job, [])
        if not paths:
            if not stalled and not failed:
                failed.append(f"{job} delivered no bar files for {run.label}.")
            continue
        _emit(progress, "downloading", f"Importing {run.label}", 0, 0)
        with heavy_work(out_root, cancelled=cancel) as acquired:
            if not acquired:
                raise DatabentoError(f"Stopped before validating paid job {job}. Its downloaded files are kept.")
            try:
                batches = _validated_bar_files(paths, run)
                evidence = []
                for path in paths:
                    with path.open("rb") as stream:
                        evidence.append({"name": path.name, "size": path.stat().st_size,
                                         "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
                lines.append(_publish(run.symbol, batches, bar_root))
            except (ValueError, OSError, DatabentoError) as error:
                failed.append(f"{job} could not be validated: {error}. Its staged files are kept.")
                continue
            for entry in ledger:
                if entry.get("job") == job:
                    entry.update({"imported": True, "coverage_version": 1, "schema": SCHEMA,
                                  "study_last_full_day": str(plan.last_day),
                                  "coverage_start": str(run.start), "coverage_end_exclusive": str(run.end),
                                  "coverage_days": len(_expected(run.start, run.end)), "files": evidence})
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
        if text == symbol.upper() or re.fullmatch(rf"{re.escape(name)}[FGHJKMNQUVXZ][0-9]{{1,4}}", text):
            return symbol
    return None


def read_bar_file(path: Path) -> tuple[MinuteBars, set[str]]:
    """One Databento ohlcv-1m CSV (.csv, .csv.zst, .csv.gz) as bars, and the symbols it names."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv

    with pa.input_stream(str(path), compression="detect") as stream:
        table = pacsv.read_csv(stream, read_options=pacsv.ReadOptions(use_threads=False),
                               convert_options=pacsv.ConvertOptions(
            include_columns=["ts_event", "instrument_id", "open", "high", "low", "close", "volume", "symbol"],
            strings_can_be_null=True))
    if not table.num_rows or any(column.null_count for column in table.columns):
        raise DatabentoError(f"{path.name}: empty bars or missing values.")
    ts_column = table.column("ts_event")
    if pa.types.is_timestamp(ts_column.type):
        ts = pc.cast(ts_column, pa.timestamp("ns", tz="UTC")).cast(pa.int64()).to_numpy()
    elif pa.types.is_string(ts_column.type) or pa.types.is_large_string(ts_column.type):
        ts = pc.cast(pc.strptime(ts_column, format="%Y-%m-%dT%H:%M:%S", unit="ns", error_is_null=True),
                     pa.int64()).to_numpy(zero_copy_only=False)
    else:
        ts = ts_column.to_numpy()
    if not np.isfinite(ts).all():
        raise DatabentoError(f"{path.name}: invalid timestamps.")
    ts = np.asarray(ts, np.int64)
    if np.any(ts <= 0) or np.any(ts % MINUTE_NS) or np.unique(ts).size != ts.size:
        raise DatabentoError(f"{path.name}: invalid or duplicated minute timestamps.")
    prices = []
    for name in ("open", "high", "low", "close"):
        column = table.column(name)
        values = np.asarray(column.to_numpy(zero_copy_only=False), np.float64)
        prices.append(values * _PRICE_SCALE if pa.types.is_integer(column.type) else values)
    volume = np.asarray(table.column("volume").to_numpy(zero_copy_only=False), np.float64)
    inst = np.asarray(table.column("instrument_id").to_numpy(zero_copy_only=False), np.int64)
    if not all(np.isfinite(col).all() for col in (*prices, volume)) or np.any(inst <= 0) or np.any(volume < 0):
        raise DatabentoError(f"{path.name}: invalid instrument, volume or prices.")
    open_, high, low, close = prices
    if np.any(low <= 0) or np.any(high < np.maximum(open_, close)) or np.any(low > np.minimum(open_, close)):
        raise DatabentoError(f"{path.name}: inconsistent OHLC prices.")
    symbols = set(table.column("symbol").unique().to_pylist())
    return MinuteBars.of(ts, *prices, volume, inst), symbols


def _validated_bar_files(paths: Sequence[Path], run: BarsRun) -> list[MinuteBars]:
    batches: list[MinuteBars] = []
    epoch = date(1970, 1, 1)
    start = (run.start - epoch).days * DAY_NS
    end = (run.end - epoch).days * DAY_NS
    for path in paths:
        bars, names = read_bar_file(path)
        if {_symbol_for(name) for name in names} != {run.symbol}:
            raise DatabentoError(f"{path.name}: expected only {run.symbol}; received {sorted(names)[:5]}.")
        if bars.ts_ns[0] < start or bars.ts_ns[-1] >= end:
            raise DatabentoError(f"{path.name}: bars outside the paid date range.")
        batches.append(bars)
    timestamps = np.concatenate([batch.ts_ns for batch in batches])
    unique = np.unique(timestamps)
    if unique.size != timestamps.size:
        raise DatabentoError("Delivery files overlap at one or more minutes.")
    missing = sorted(set(_expected(run.start, run.end)) - _covered_dates(unique))
    if missing:
        raise DatabentoError(f"{len(missing)} missing or incomplete scheduled sessions, beginning {missing[0]}")
    return batches


def _publish(symbol: str, batches: Sequence[MinuteBars], bar_root: Path) -> str:
    destination = store_path(bar_root, symbol)
    before = read_store(destination)
    merged = MinuteBars.of(*(np.concatenate(parts) for parts in zip(before.columns(), *(b.columns() for b in batches))))
    write_store(destination, merged)
    first = datetime.fromtimestamp(int(merged.ts_ns[0]) / 1e9, tz=UTC).date()
    last = datetime.fromtimestamp(int(merged.ts_ns[-1]) / 1e9, tz=UTC).date()
    return (f"{symbol}: {len(merged) - len(before):,} new bars; the store now runs {first} to {last} "
            f"({len(merged):,} bars).")


def import_bar_files(paths: Iterable[Path], bar_root: Path, *, symbol: str | None = None) -> list[str]:
    """Add files containing one recognized product apiece to their atomic stores."""
    raw_root = (bar_root.parent.parent if bar_root.name == "ohlcv-1m" else bar_root.parent) / "raw"
    with heavy_work(raw_root):
        return _import_bar_files(paths, bar_root, symbol)


def _import_bar_files(paths: Iterable[Path], bar_root: Path, symbol: str | None) -> list[str]:
    grouped: dict[str, list[MinuteBars]] = {}
    lines: list[str] = []
    for path in sorted(Path(item) for item in paths):
        bars, named = read_bar_file(path)
        targets = {_symbol_for(name) for name in named}
        target = next(iter(targets)) if len(targets) == 1 else None
        if not target or (symbol and target != symbol):
            lines.append(f"{path.name}: not imported (ambiguous or unexpected product: {sorted(named)[:3]})")
            continue
        grouped.setdefault(target, []).append(bars)
    for target, batches in grouped.items():
        lines.append(_publish(target, batches, bar_root))
    return lines
