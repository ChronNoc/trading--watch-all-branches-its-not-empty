"""One-minute bars: the on-disk store, New York regular-hours sessions, bars from trades.

A bar is labelled by the UTC nanosecond its minute STARTS. A :class:`Session` holds one
New York trading date's 390 regular-hours minutes (bar starts 09:30 .. 15:59) as dense
arrays, NaN (or instrument -1) where no bar exists, so the rules can index by minute.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

NEW_YORK = ZoneInfo("America/New_York")
NS = 1_000_000_000
MINUTE_NS = 60 * NS
DAY_NS = 86_400 * NS
RTH_START_MINUTE = 9 * 60 + 30
RTH_MINUTES = 390
AMBIGUOUS_CONTRACT = -2
_EPOCH = date(1970, 1, 1)


@dataclass(frozen=True, slots=True)
class MinuteBars:
    """Bars of one instrument series, sorted by start time, one bar per minute."""

    ts_ns: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    instrument_id: np.ndarray

    def __len__(self) -> int:
        return int(self.ts_ns.size)

    @classmethod
    def empty(cls) -> MinuteBars:
        floats = np.zeros(0, np.float64)
        return cls(np.zeros(0, np.int64), floats, floats, floats, floats, floats, np.zeros(0, np.int64))

    @classmethod
    def of(cls, ts_ns: object, open_: object, high: object, low: object, close: object,
           volume: object, instrument_id: object) -> MinuteBars:
        """Build from columns, sorted, keeping the LAST row of a repeated minute."""
        ts = np.asarray(ts_ns, np.int64)
        columns = [np.asarray(column, np.float64) for column in (open_, high, low, close, volume)]
        inst = np.asarray(instrument_id, np.int64)
        if ts.size == 0:
            return cls.empty()
        order = np.argsort(ts, kind="stable")
        ts, inst = ts[order], inst[order]
        starts = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1]])
        if np.any(np.minimum.reduceat(inst, starts) != np.maximum.reduceat(inst, starts)):
            raise ValueError("A one-minute bar has conflicting instrument IDs at the same timestamp")
        columns = [column[order] for column in columns]
        last = np.ones(ts.size, bool)
        last[:-1] = ts[1:] != ts[:-1]
        return cls(ts[last], *(column[last] for column in columns), inst[last])

    def merged(self, newer: MinuteBars) -> MinuteBars:
        """Both series together; where both have a minute, ``newer`` wins."""
        if not len(self):
            return newer
        if not len(newer):
            return self
        return MinuteBars.of(*(np.concatenate((mine, theirs)) for mine, theirs in zip(self.columns(), newer.columns())))

    def columns(self) -> tuple[np.ndarray, ...]:
        return (self.ts_ns, self.open, self.high, self.low, self.close, self.volume, self.instrument_id)


@dataclass(frozen=True, slots=True)
class Session:
    """One New York trading date's regular hours, minute by minute (index 0 = 09:30)."""

    day: date
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    instrument: np.ndarray

    @property
    def minutes_present(self) -> int:
        return int(np.count_nonzero(self.instrument >= 0))


def _ny_offset_ns(utc_day: int) -> int:
    """New York's UTC offset during regular hours of a UTC date (DST switches at 2 a.m. local)."""
    moment = datetime.combine(_EPOCH + timedelta(days=utc_day), datetime.min.time(), tzinfo=UTC) + timedelta(hours=16)
    offset = moment.astimezone(NEW_YORK).utcoffset()
    return int(offset.total_seconds()) * NS if offset is not None else 0


def sessions(bars: MinuteBars, *, exclude: Iterable[date] = ()) -> list[Session]:
    """Split bars into New York regular-hours sessions, oldest first; ``exclude`` dates dropped."""
    if not len(bars):
        return []
    utc_day = bars.ts_ns // DAY_NS
    days, inverse = np.unique(utc_day, return_inverse=True)
    offsets = np.array([_ny_offset_ns(int(day)) for day in days], np.int64)
    local = bars.ts_ns + offsets[inverse]
    minute = (local // MINUTE_NS) % 1440 - RTH_START_MINUTE
    keep = (minute >= 0) & (minute < RTH_MINUTES)
    if not keep.any():
        return []
    local_day = (local // DAY_NS)[keep]
    minute = minute[keep]
    picked = [column[keep] for column in (bars.open, bars.high, bars.low, bars.close, bars.volume)]
    inst = bars.instrument_id[keep]
    excluded = set(exclude)
    out: list[Session] = []
    starts = np.flatnonzero(np.r_[True, local_day[1:] != local_day[:-1]])
    ends = np.r_[starts[1:], local_day.size]
    for start, end in zip(starts, ends):
        day = _EPOCH + timedelta(days=int(local_day[start]))
        if day in excluded:
            continue
        index = minute[start:end]
        arrays = []
        for column in picked:
            dense = np.full(RTH_MINUTES, np.nan)
            dense[index] = column[start:end]
            arrays.append(dense)
        dense_inst = np.full(RTH_MINUTES, -1, np.int64)
        dense_inst[index] = inst[start:end]
        out.append(Session(day, *arrays, dense_inst))
    return out


def bars_from_trades(ts_ns: object, price: object, size: object, instrument_id: object) -> MinuteBars:
    """One-minute bars (open/high/low/close/volume) from individual trade prints."""
    ts = np.asarray(ts_ns, np.int64)
    if ts.size == 0:
        return MinuteBars.empty()
    px = np.asarray(price, np.float64)
    qty = np.asarray(size, np.float64)
    inst = np.asarray(instrument_id, np.int64)
    order = np.argsort(ts, kind="stable")
    ts, px, qty, inst = ts[order], px[order], qty[order], inst[order]
    minute = ts // MINUTE_NS * MINUTE_NS
    starts = np.flatnonzero(np.r_[True, minute[1:] != minute[:-1]])
    ends = np.r_[starts[1:], ts.size] - 1
    codes = inst[ends].copy()
    conflicting = np.minimum.reduceat(inst, starts) != np.maximum.reduceat(inst, starts)
    codes[conflicting] = AMBIGUOUS_CONTRACT
    return MinuteBars(
        minute[starts], px[starts], np.maximum.reduceat(px, starts), np.minimum.reduceat(px, starts),
        px[ends], np.add.reduceat(qty, starts), codes)


# --- the store -------------------------------------------------------------------------------

STORE_COLUMNS = ("ts_ns", "open", "high", "low", "close", "volume", "instrument_id")


def read_store(path: Path, *, exclude: Iterable[date] = ()) -> MinuteBars:
    """Load stored bars, excluding reserved session dates at the Parquet reader."""
    if not Path(path).is_file():
        return MinuteBars.empty()
    import pyarrow.parquet as pq

    import pyarrow.dataset as ds

    predicate = None
    for day in sorted(exclude):
        # The New York regular hours are on the same UTC date in both summer and winter.
        start = (day - _EPOCH).days * DAY_NS
        keep = (ds.field("ts_ns") < start) | (ds.field("ts_ns") >= start + DAY_NS)
        predicate = keep if predicate is None else predicate & keep
    table = pq.read_table(path, columns=list(STORE_COLUMNS), filters=predicate, use_threads=False)
    columns = tuple(table.column(name).to_numpy() for name in STORE_COLUMNS)
    timestamps = columns[0]
    if not np.issubdtype(timestamps.dtype, np.integer) or not np.issubdtype(columns[-1].dtype, np.integer):
        raise ValueError("Stored timestamps and contract IDs must be non-null integers")
    if not all(np.issubdtype(column.dtype, np.number) for column in columns[1:-1]):
        raise ValueError("Stored prices and volume must be numeric")
    if np.any(timestamps % MINUTE_NS) or np.any(timestamps[1:] <= timestamps[:-1]):
        raise ValueError("Stored minute starts must be strictly increasing and aligned to the minute")
    return MinuteBars(*columns)


def write_store(path: Path, bars: MinuteBars) -> Path:
    """Save bars atomically (a temporary file, then a rename)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({name: column for name, column in zip(STORE_COLUMNS, bars.columns())})
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    os.replace(temporary, path)
    return path


# --- contract identity across sources ----------------------------------------------------------

_MONTH_CODES = {"H": 3, "M": 6, "U": 9, "Z": 12}
_QUARTERS = (3, 6, 9, 12)
ROLL_DAYS_BEFORE_EXPIRY = 8      # CME equity-index roll date: the Thursday 8 days before expiry


def _third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(4 - first.weekday()) % 7 + 14)


def front_contract_code(day: date) -> int:
    """``YYYYMM`` of the quarterly equity-index contract that is front on ``day``.

    Calendar convention only. Volume-ranked provider series keep their observed IDs.
    """
    year, month = day.year, day.month
    for _ in range(6):
        quarter = next(q for q in _QUARTERS if q >= month)
        expiry = _third_friday(year, quarter)
        if day < expiry - timedelta(days=ROLL_DAYS_BEFORE_EXPIRY):
            return year * 100 + quarter
        month = quarter + 1
        if month > 12:
            year, month = year + 1, 1
    raise ValueError(f"no front contract found for {day}")    # pragma: no cover - always found above


def contract_code(name: str, day: date) -> int:
    """Expiry of an explicit contract, or -2 for a continuous or unrecognized name."""
    import re

    match = re.fullmatch(r"M?(?:NQ|ES)([HMUZ])(\d{1,2})(?:[.@][^\s]*)?", name.strip().upper())
    if not match:
        return AMBIGUOUS_CONTRACT
    month = _MONTH_CODES[match.group(1)]
    digits = match.group(2)
    decade = day.year - day.year % (10 ** len(digits))
    year = decade + int(digits)
    if year < day.year - 1:
        year += 10 ** len(digits)
    return year * 100 + month
