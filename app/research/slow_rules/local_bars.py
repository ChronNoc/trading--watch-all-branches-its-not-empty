"""One-minute bars of a trading date, built from the project's own recordings.

Two kinds of recording hold MNQ trades:

* a Databento day (``import_source`` in its manifest): exchange time, complete;
* a live Bookmap recording: stamped on ARRIVAL. On the free delayed feed that is 15
  minutes after the trade happened, so its trades are shifted back by the session's feed
  delay (the catalog also knows the delay of sessions labelled before the rotation fix).

A Databento day is preferred to a live recording of the same day. Only trade prints are
read, never the order book, so a whole day is a few seconds of work.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np

from app.research.session_catalog import (
    PROVENANCE_REAL_DELAYED,
    PROVENANCE_REAL_REALTIME,
    PROVENANCE_REAL_REPLAY,
    SessionEntry,
    build_catalog,
)
from app.research.slow_rules.bars import NEW_YORK, NS, MinuteBars, Session, bars_from_trades, contract_code, sessions

_RTH = (time(9, 30), time(16, 0))


@dataclass(frozen=True, slots=True)
class Recording:
    """A session folder that can hold trades of some trading dates."""

    folder: Path
    databento: bool
    delay_ns: int
    start_ns: int          # recorded clock
    end_ns: int | None     # recorded clock; None while it is still being written


def rth_window_ns(day: date) -> tuple[int, int]:
    """[09:30, 16:00) New York on ``day``, as UTC nanoseconds."""
    start = datetime.combine(day, _RTH[0], tzinfo=NEW_YORK).astimezone(UTC)
    end = datetime.combine(day, _RTH[1], tzinfo=NEW_YORK).astimezone(UTC)
    return int(start.timestamp()) * NS, int(end.timestamp()) * NS


def _parse_ns(text: str | None) -> int | None:
    if not text:
        return None
    try:
        return int(datetime.fromisoformat(text).timestamp() * NS)
    except ValueError:
        return None


def recordings(raw_root: Path, catalog: Iterable[SessionEntry] | None = None) -> list[Recording]:
    """Every real (never synthetic) recording, Databento or live, with its feed delay."""
    found: list[Recording] = []
    for entry in catalog if catalog is not None else build_catalog(Path(raw_root)):
        if entry.provenance not in (PROVENANCE_REAL_DELAYED, PROVENANCE_REAL_REALTIME, PROVENANCE_REAL_REPLAY):
            continue
        try:
            manifest = json.loads(entry.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        databento = isinstance(manifest.get("import_source"), dict)
        if entry.provenance == PROVENANCE_REAL_REPLAY and not databento:
            continue    # a Bookmap replay of old data: its clock is not the market's
        start = _parse_ns(entry.utc_start)
        if start is None:
            continue
        found.append(Recording(
            folder=entry.manifest_path.parent,
            databento=databento,
            delay_ns=0 if databento else int(entry.feed_delay_minutes) * 60 * NS,
            start_ns=start,
            end_ns=_parse_ns(entry.utc_end),
        ))
    return found


def _covers(recording: Recording, window: tuple[int, int], now_ns: int) -> bool:
    start, end = window[0] + recording.delay_ns, window[1] + recording.delay_ns
    recorded_end = recording.end_ns if recording.end_ns is not None else now_ns
    return recording.start_ns < end and recorded_end > start


def _trade_files(folder: Path) -> list[Path]:
    single = folder / "trades.parquet"
    if single.is_file():
        return [single]
    return sorted((folder / "trade_parts").glob("*.parquet"))


def _read_trades(recording: Recording, window: tuple[int, int]) -> tuple[np.ndarray, ...]:
    """(market-time ns, price, size, instrument code) of the trades inside ``window``."""
    import pyarrow.dataset as ds

    files = _trade_files(recording.folder)
    if not files:
        return (np.zeros(0, np.int64),) * 1 + (np.zeros(0),) * 2 + (np.zeros(0, np.int64),)
    low, high = window[0] + recording.delay_ns, window[1] + recording.delay_ns
    dataset = ds.dataset([str(path) for path in files], format="parquet")
    field = ds.field("timestamp_ns")
    table = dataset.to_table(columns=["timestamp_ns", "price", "size", "instrument"],
                             filter=(field >= low) & (field < high))
    ts = table.column("timestamp_ns").to_numpy().astype(np.int64) - recording.delay_ns
    price = np.asarray(table.column("price").cast("float64").to_numpy(), np.float64)
    size = np.asarray(table.column("size").cast("float64").to_numpy(), np.float64)
    names = table.column("instrument").to_pylist()
    # The contract MONTH, the same on every source: a live MNQZ6, a Databento MNQ.v.0 (named by
    # the date's front contract) and bought NQ bars all agree, so the roll guard can compare them.
    day = datetime.fromtimestamp(window[0] / NS, tz=NEW_YORK).date()
    codes = {name: contract_code(str(name), day) for name in set(names)}
    return ts, price, size, np.asarray([codes[name] for name in names], np.int64)


def day_bars(raw_root: Path, day: date, *, found: list[Recording] | None = None,
             now_ns: int | None = None) -> tuple[MinuteBars, str]:
    """The regular-hours bars of ``day`` and where they came from ('' when there are none)."""
    window = rth_window_ns(day)
    now_ns = now_ns if now_ns is not None else int(datetime.now(UTC).timestamp() * NS)
    candidates = [recording for recording in (found if found is not None else recordings(raw_root))
                  if _covers(recording, window, now_ns)]
    chosen = [recording for recording in candidates if recording.databento] or candidates
    if not chosen:
        return MinuteBars.empty(), ""
    parts = [_read_trades(recording, window) for recording in chosen]
    columns = [np.concatenate([part[index] for part in parts]) for index in range(4)]
    source = "databento" if chosen[0].databento else (
        f"live recording, shifted back {chosen[0].delay_ns // (60 * NS)} min" if chosen[0].delay_ns else "live recording")
    return bars_from_trades(*columns), source


def recorded_days(found: Iterable[Recording], now_ns: int | None = None) -> list[date]:
    """Weekdays whose regular hours some recording overlaps, oldest first."""
    now_ns = now_ns if now_ns is not None else int(datetime.now(UTC).timestamp() * NS)
    days: set[date] = set()
    for recording in found:
        first = datetime.fromtimestamp((recording.start_ns - recording.delay_ns) / NS, tz=NEW_YORK).date()
        last_ns = (recording.end_ns if recording.end_ns is not None else now_ns) - recording.delay_ns
        last = datetime.fromtimestamp(last_ns / NS, tz=NEW_YORK).date()
        day = first
        while day <= last:
            if day.weekday() < 5 and _covers(recording, rth_window_ns(day), now_ns):
                days.add(day)
            day += timedelta(days=1)
    return sorted(days)


def local_session(raw_root: Path, day: date, **kwargs: object) -> tuple[Session | None, str]:
    """``day`` as a :class:`Session` (None when nothing was recorded) and its source."""
    bars, source = day_bars(raw_root, day, **kwargs)  # type: ignore[arg-type]
    found = [session for session in sessions(bars) if session.day == day]
    return (found[0] if found else None), source


class LocalDays:
    """Local sessions by date, built once: a finished day is kept in a small bar cache.

    A day is cached only when every recording that overlaps it has finished, so a day
    still being recorded is rebuilt next time instead of being frozen half-done.
    """

    def __init__(self, raw_root: Path, cache_path: Path | None, *, found: list[Recording] | None = None,
                 now_ns: int | None = None) -> None:
        self.raw_root = Path(raw_root)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.found = found if found is not None else recordings(self.raw_root)
        self.now_ns = now_ns if now_ns is not None else int(datetime.now(UTC).timestamp() * NS)
        self._index: dict[str, dict[str, object]] = {}
        self._cached: dict[date, Session] = {}
        self._fresh: dict[date, tuple[Session | None, str]] = {}
        self._dirty = False
        if self.cache_path is not None:
            from app.research.slow_rules.bars import read_store

            index_path = self._index_path()
            if index_path.is_file():
                try:
                    self._index = dict(json.loads(index_path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    self._index = {}
            wanted = {date.fromisoformat(day) for day in self._index}
            self._cached = {session.day: session for session in sessions(read_store(self.cache_path))
                            if session.day in wanted}

    def _index_path(self) -> Path:
        assert self.cache_path is not None
        return self.cache_path.with_name(self.cache_path.stem + ".days.json")

    def days(self) -> list[date]:
        return recorded_days(self.found, self.now_ns)

    def get(self, day: date) -> tuple[Session | None, str]:
        key = day.isoformat()
        if day in self._cached:
            return self._cached[day], str(self._index.get(key, {}).get("source", ""))
        if day in self._fresh:
            return self._fresh[day]
        session, source = local_session(self.raw_root, day, found=self.found, now_ns=self.now_ns)
        self._fresh[day] = (session, source)
        window = rth_window_ns(day)
        finished = all(recording.end_ns is not None for recording in self.found
                       if _covers(recording, window, self.now_ns))
        if finished and session is not None and self.cache_path is not None:
            self._cached[day] = session
            self._index[key] = {"source": source, "minutes": session.minutes_present}
            self._dirty = True
        return session, source

    def save(self) -> None:
        """Write newly finished days to the cache (one small parquet and its index)."""
        if not self._dirty or self.cache_path is None:
            return
        from app.research.slow_rules.bars import write_store

        write_store(self.cache_path, _sessions_to_bars(list(self._cached.values())))
        self._index_path().write_text(json.dumps(self._index, indent=1, sort_keys=True), encoding="utf-8")
        self._dirty = False


def _sessions_to_bars(days: list[Session]) -> MinuteBars:
    """Back from dense sessions to bars (for the cache)."""
    from app.research.slow_rules.bars import MINUTE_NS

    if not days:
        return MinuteBars.empty()
    columns: list[list[np.ndarray]] = [[] for _ in range(7)]
    for session in days:
        # Daylight saving never changes inside regular hours, so minute k is 09:30 + k.
        opening_ns = int(datetime.combine(session.day, time(9, 30), tzinfo=NEW_YORK).timestamp()) * NS
        present = np.flatnonzero(session.instrument >= 0)
        columns[0].append(opening_ns + present.astype(np.int64) * MINUTE_NS)
        for slot, array in enumerate((session.open, session.high, session.low, session.close, session.volume), 1):
            columns[slot].append(array[present])
        columns[6].append(session.instrument[present])
    return MinuteBars.of(*(np.concatenate(parts) for parts in columns))
