"""Price, buy and cache the Databento files this backtest needs (regular session only).

All network traffic goes through ``app.importers.databento_api.HistoricalClient`` (the one
module AGENTS.md allows to reach Databento). Nothing is bought without the caller passing a
spending cap that covers the quoted price, a job already recorded in the ledger is never
bought again, and a file already on disk is never downloaded again. The API key is read from
``DATABENTO_API_KEY`` (or the app's key file) and never printed.
"""

from __future__ import annotations

import json
import time as clock
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from app.importers.databento_api import HistoricalClient, RangeRequest
from app.strategy.momentum_pullback.config import DataConfig, SessionConfig
from app.strategy.momentum_pullback.databento_files import DayFiles

Log = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class Need:
    """One file to have: a symbol, a schema and a trading day."""

    symbol: str
    schema: str
    day: date

    def path(self, cache: Path) -> Path:
        """Where the file is cached."""
        return cache / self.symbol.replace(".", "_") / self.schema / f"{self.day.isoformat()}.csv.zst"

    def key(self) -> str:
        """Ledger key."""
        return f"{self.symbol}|{self.schema}|{self.day.isoformat()}"


def trading_days(start: date, end: date) -> list[date]:
    """CME equity-futures trading days from ``start`` to ``end`` inclusive."""
    try:
        import pandas_market_calendars as calendars

        schedule = calendars.get_calendar("CME_Equity").schedule(start_date=start, end_date=end)
        return [stamp.date() for stamp in schedule.index]
    except Exception:  # noqa: BLE001 - fall back to weekdays when the calendar package is missing
        days, day = [], start
        while day <= end:
            if day.weekday() < 5:
                days.append(day)
            day += timedelta(days=1)
        return days


def needs(data: DataConfig, days: list[date]) -> list[Need]:
    """Every file the configured run needs."""
    wanted = [(data.execution_symbol, data.execution_schema), (data.signal_symbol, data.signal_schema)]
    if data.use_mbo:
        wanted.append((data.signal_symbol, "mbo"))
    return [Need(symbol, schema, day) for day in days for symbol, schema in wanted]


def request_for(need: Need, data: DataConfig, session: SessionConfig) -> RangeRequest:
    """A one-day, regular-session-only request (costs far less than the whole day)."""
    return RangeRequest(
        start=need.day, end=need.day + timedelta(days=1), symbol=need.symbol, dataset=data.dataset,
        schema=need.schema, window=(session.start, session.end),
    )


def _ledger_path(cache: Path) -> Path:
    return cache / "purchases.json"


def read_ledger(cache: Path) -> dict[str, str]:
    """Jobs already bought: need key -> job id."""
    try:
        return dict(json.loads(_ledger_path(cache).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def _write_ledger(cache: Path, ledger: dict[str, str]) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    temporary = _ledger_path(cache).with_suffix(".tmp")
    temporary.write_text(json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(_ledger_path(cache))


def missing(data: DataConfig, days: list[date]) -> list[Need]:
    """Needs whose file is not cached yet."""
    return [need for need in needs(data, days) if not need.path(data.cache_dir).is_file()]


def quote(client: HistoricalClient, data: DataConfig, session: SessionConfig, days: list[date], log: Log = print) -> dict[str, Decimal]:
    """Price every missing file; returns dollars per (symbol, schema) and the total."""
    ledger = read_ledger(data.cache_dir)
    totals: dict[str, Decimal] = {}
    for need in missing(data, days):
        if need.key() in ledger:
            continue  # bought already, only the download is outstanding
        cost = client.get_cost(request_for(need, data, session))
        label = f"{need.symbol} {need.schema}"
        totals[label] = totals.get(label, Decimal("0")) + cost
    totals["total"] = sum((value for name, value in totals.items() if name != "total"), Decimal("0"))
    for name, value in totals.items():
        log(f"{name}: ${value:.2f}")
    return totals


def buy_and_download(
    client: HistoricalClient, data: DataConfig, session: SessionConfig, days: list[date], max_cost: Decimal,
    log: Log = print, poll_seconds: float = 10.0,
) -> list[Path]:
    """Buy the missing files if the quoted total is within ``max_cost``, then download them."""
    priced = quote(client, data, session, days, log)
    if priced["total"] > max_cost:
        raise RuntimeError(f"quoted ${priced['total']:.2f} is above your cap of ${max_cost:.2f}; nothing was bought")
    ledger = read_ledger(data.cache_dir)
    todo = missing(data, days)
    for need in todo:
        if need.key() not in ledger:
            asked = datetime.now(UTC)
            request = request_for(need, data, session)
            try:
                ledger[need.key()] = client.submit_job(request)
            except Exception:
                found = client.find_job(request, asked - timedelta(minutes=5))
                if not found:
                    raise
                ledger[need.key()] = found
            _write_ledger(data.cache_dir, ledger)
            log(f"bought {need.key()}")
    saved: list[Path] = []
    pending = list(todo)
    while pending:
        still: list[Need] = []
        for need in pending:
            job = ledger[need.key()]
            state = client.job_state(job)
            if state == "expired":
                raise RuntimeError(f"job {job} for {need.key()} expired before it was downloaded")
            if state != "done":
                still.append(need)
                continue
            files = [item for item in client.list_files(job) if item.filename.endswith((".csv.zst", ".csv"))]
            if len(files) != 1:
                raise RuntimeError(f"job {job} returned {len(files)} data files, expected 1")
            saved.append(client.download(files[0], need.path(data.cache_dir)))
            log(f"downloaded {need.key()}")
        pending = still
        if pending:
            clock.sleep(poll_seconds)
    return saved


def cached_day_files(data: DataConfig, days: list[date]) -> list[DayFiles]:
    """The days whose execution and signal files are both cached."""
    out: list[DayFiles] = []
    for day in days:
        execution = Need(data.execution_symbol, data.execution_schema, day).path(data.cache_dir)
        signal = Need(data.signal_symbol, data.signal_schema, day).path(data.cache_dir)
        mbo = Need(data.signal_symbol, "mbo", day).path(data.cache_dir)
        if not (execution.is_file() and signal.is_file()):
            continue
        book = signal if data.signal_schema.startswith("mbp") else None
        trades = signal if book is None else None
        out.append(DayFiles(day, execution, book, trades, mbo if data.use_mbo and mbo.is_file() else None))
    return out
