"""Find and use ONLY the Databento data the user already paid for. Nothing here can buy.

Three places hold data that is already paid for:

1. **Finished Databento batch jobs** of the user's account. Their files can be downloaded
   again at no charge until Databento expires the job. :func:`fetch_owned` lists the jobs
   (``batch.list_jobs``), keeps those for the symbols and schemas this backtest reads, and
   downloads only their files. It never prices a request and never starts a job, so it cannot
   start a purchase; ``tests/test_momentum_pullback_owned.py`` checks that, and checks that no
   module of this package even names the client's pricing or purchase method.
2. **Databento CSV files already on disk** (for example the app's own
   ``data/.databento_downloads`` folder): :func:`import_files` links them into the cache.
3. **Sessions the app already imported** into ``data/raw`` (``trades.parquet`` +
   ``depth.parquet``; the app deletes the CSV after import): :mod:`.raw_sessions` reads them.

When no NQ data was ever bought, the order flow is taken from MNQ itself (``data.
signal_fallback``), and the report says how many days used which source.

The API key is read from ``DATABENTO_API_KEY`` (or the app's key file) and never printed.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from app.strategy.momentum_pullback.config import DataConfig
from app.strategy.momentum_pullback.databento_files import DayFiles

Log = Callable[[str], None]

# Databento names each daily file of a batch job like ``glbx-mdp3-20260501.mbp-10.csv.zst``.
FILE_NAME = re.compile(r"^glbx-mdp3-(\d{8})\.([a-z0-9-]+)\.csv(?:\.zst)?$")
OLDEST_JOB = datetime(2010, 1, 1, tzinfo=UTC)
_MONTH_CODES = "FGHJKMNQUVXZ"


@dataclass(frozen=True, slots=True)
class Need:
    """One cached file: a symbol, a schema and a trading day."""

    symbol: str
    schema: str
    day: date

    def path(self, cache: Path, suffix: str = ".csv.zst") -> Path:
        """Where the file is cached (``.csv.zst``, or ``.csv`` for an uncompressed file)."""
        return cache / self.symbol.replace(".", "_") / self.schema / f"{self.day.isoformat()}{suffix}"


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


def root_of(symbol: str) -> str:
    """The product root: ``MNQ.v.0`` -> ``MNQ``, ``MNQZ6`` -> ``MNQ``, ``NQH27`` -> ``NQ``."""
    text = symbol.strip().upper()
    if "." in text:
        return text.split(".", 1)[0]
    match = re.fullmatch(rf"([A-Z]+?)[{_MONTH_CODES}]\d{{1,2}}", text)
    return match.group(1) if match else text


def execution_sources(data: DataConfig) -> list[tuple[str, str]]:
    """(symbol, schema) pairs that can supply the execution prices, best first.

    MNQ ``mbp-10`` carries every MNQ trade, so the app's usual purchase serves as well as a
    ``trades`` file.
    """
    pairs = [(data.execution_symbol, data.execution_schema), (data.execution_symbol, "mbp-10"), (data.execution_symbol, "trades")]
    return list(dict.fromkeys(pairs))


def signal_sources(data: DataConfig) -> list[tuple[str, str]]:
    """(symbol, schema) pairs that can supply the order flow, best first.

    NQ first; with ``signal_fallback`` the execution instrument's own trades and book come last.
    """
    pairs = [(data.signal_symbol, data.signal_schema), (data.signal_symbol, "mbp-10"), (data.signal_symbol, "trades")]
    if data.signal_fallback:
        pairs += [(data.execution_symbol, "mbp-10"), (data.execution_symbol, "trades")]
    return list(dict.fromkeys(pairs))


def useful(data: DataConfig) -> set[tuple[str, str]]:
    """Every (symbol, schema) this backtest can read."""
    pairs = set(execution_sources(data)) | set(signal_sources(data))
    if data.use_mbo:
        pairs.add((data.signal_symbol, "mbo"))
    return pairs


def _cached(data: DataConfig, pair: tuple[str, str], day: date) -> Path | None:
    need = Need(pair[0], pair[1], day)
    return next((path for suffix in (".csv.zst", ".csv") if (path := need.path(data.cache_dir, suffix)).is_file()), None)


def cached_day_files(data: DataConfig, days: Iterable[date]) -> list[DayFiles]:
    """For each day, the best cached execution and signal files (days missing either are left out)."""
    out: list[DayFiles] = []
    for day in days:
        execution = next((path for pair in execution_sources(data) if (path := _cached(data, pair, day))), None)
        signal_pair, signal = next(((pair, path) for pair in signal_sources(data) if (path := _cached(data, pair, day))), (None, None))
        if execution is None or signal is None or signal_pair is None:
            continue
        mbo = _cached(data, (data.signal_symbol, "mbo"), day) if data.use_mbo and signal_pair[0] == data.signal_symbol else None
        book = signal if signal_pair[1].startswith("mbp") else None
        out.append(DayFiles(
            day, execution, book, None if book is not None else signal, mbo,
            signal_symbol=root_of(signal_pair[0]),
        ))
    return out


# -- 1. finished Databento jobs ------------------------------------------------------------------


@dataclass(slots=True)
class OwnedReport:
    """What :func:`fetch_owned` found and did."""

    downloaded: list[Path] = field(default_factory=list)
    already_cached: int = 0
    expired: list[str] = field(default_factory=list)      # paid jobs Databento no longer serves
    other_jobs: int = 0                                     # jobs for other symbols / schemas


def _job_symbol(job: Mapping[str, object]) -> str | None:
    symbols = job.get("symbols")
    if isinstance(symbols, str):
        parts = [part for part in symbols.split(",") if part]
    elif isinstance(symbols, list):
        parts = [str(part) for part in symbols]
    else:
        return None
    return parts[0] if len(parts) == 1 else None


def _match(job: Mapping[str, object], data: DataConfig) -> tuple[str, str] | None:
    """The configured (symbol, schema) a job delivers, or None when the backtest cannot use it."""
    if str(job.get("dataset")) != data.dataset:
        return None
    symbol, schema = _job_symbol(job), str(job.get("schema") or "")
    if symbol is None:
        return None
    for wanted_symbol, wanted_schema in useful(data):
        if schema == wanted_schema and root_of(symbol) == root_of(wanted_symbol) and symbol.endswith(".v.0") == wanted_symbol.endswith(".v.0"):
            return wanted_symbol, wanted_schema
    return None


def fetch_owned(client: object, data: DataConfig, days: Iterable[date], log: Log = print) -> OwnedReport:
    """Download the files of jobs the account already paid for; never starts a new job.

    ``client`` needs only ``list_jobs``, ``list_files`` and ``download`` (all read-only).
    """
    wanted_days = set(days)
    report = OwnedReport()
    for job in client.list_jobs(OLDEST_JOB, ("done", "expired")):  # type: ignore[attr-defined]
        pair = _match(job, data)
        job_id = str(job.get("id") or "")
        if pair is None or not job_id:
            report.other_jobs += 1
            continue
        if str(job.get("state")) == "expired":
            report.expired.append(f"{job_id} ({pair[0]} {pair[1]}, {job.get('start')} to {job.get('end')})")
            continue
        for remote in client.list_files(job_id):  # type: ignore[attr-defined]
            stamp = FILE_NAME.match(remote.filename)
            if not stamp or stamp.group(2) != pair[1]:
                continue
            day = datetime.strptime(stamp.group(1), "%Y%m%d").date()
            if day not in wanted_days:
                continue
            if _cached(data, pair, day) is not None:
                report.already_cached += 1
                continue
            suffix = ".csv.zst" if remote.filename.endswith(".zst") else ".csv"
            target = Need(pair[0], pair[1], day).path(data.cache_dir, suffix)
            report.downloaded.append(client.download(remote, target))  # type: ignore[attr-defined]
            log(f"downloaded {pair[0]} {pair[1]} {day} (already paid, job {job_id})")
    if report.expired:
        log(f"{len(report.expired)} paid job(s) have expired at Databento; their days are only in your own files "
            "(use import-files or import-sessions).")
    return report


# -- 2. CSV files already on disk -----------------------------------------------------------------


def _symbol_in_file(path: Path) -> str | None:
    import pandas as pd

    try:
        head = pd.read_csv(path, nrows=50, usecols=lambda column: column == "symbol")
    except (OSError, ValueError):
        return None
    if "symbol" not in head.columns or head.empty:
        return None
    outright = [str(value) for value in head["symbol"] if "-" not in str(value)]
    return outright[0] if outright else None


def import_files(folder: Path, data: DataConfig, symbol: str | None = None, log: Log = print) -> list[Path]:
    """Link Databento daily CSV files found under ``folder`` into the cache (nothing is bought).

    The schema and day come from Databento's file name; the instrument from ``symbol`` or, if
    not given, from the file's own ``symbol`` column. Files for other instruments are left alone.
    """
    roots = {root_of(name): name for name, _ in useful(data)}
    linked: list[Path] = []
    for path in sorted(Path(folder).rglob("glbx-mdp3-*.csv*")):
        stamp = FILE_NAME.match(path.name)
        if not stamp:
            continue
        found = symbol or _symbol_in_file(path)
        configured = roots.get(root_of(found)) if found else None
        schema = stamp.group(2)
        if configured is None or (configured, schema) not in useful(data):
            log(f"skipped {path.name}: {found or 'unknown instrument'} {schema} is not used by this backtest")
            continue
        day = datetime.strptime(stamp.group(1), "%Y%m%d").date()
        if _cached(data, (configured, schema), day) is not None:
            continue
        target = Need(configured, schema, day).path(data.cache_dir, ".csv.zst" if path.name.endswith(".zst") else ".csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)  # no second copy on disk
        except OSError:
            shutil.copy2(path, target)
        linked.append(target)
        log(f"using {path.name} as {configured} {schema} {day}")
    return linked
