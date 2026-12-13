"""Turn cached Databento CSV files into per-second :class:`DayData`.

Reads the files the batch downloader saves (CSV, zstd, fixed-point prices, nanosecond
timestamps). Events are ordered by ``ts_event`` (the exchange matching time), never by
receive time. The order book file is read in chunks and reduced to one book per second, so a
multi-gigabyte NQ ``mbp-10`` day fits in memory.

No network access happens here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from app.strategy.momentum_pullback.config import OrderFlowConfig, SessionConfig
from app.strategy.momentum_pullback.data import (
    LEVELS,
    NS,
    TICK_FIXED,
    DayData,
    _pulled_arrays,
    assemble_day,
    book_seconds,
    execution_seconds,
    pulled_orders_from_book,
    session_start_ns,
    signal_trade_seconds,
)

CHUNK_ROWS = 500_000
_SIDE = {"B": 1, "A": -1}  # Databento: B = buy aggressor / bid order, A = sell aggressor / ask order


@dataclass(frozen=True, slots=True)
class DayFiles:
    """The cached raw files for one day (``None`` when not downloaded)."""

    day: date
    execution_trades: Path
    signal_book: Path | None
    signal_trades: Path | None = None
    signal_mbo: Path | None = None
    signal_symbol: str = "NQ"        # product the order flow came from ("MNQ" when no NQ data is owned)


def _ticks(values: pd.Series) -> np.ndarray:
    """Fixed-point prices to whole ticks; missing / undefined prices become 0."""
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    numbers = np.where(np.isfinite(numbers) & (numbers > 0) & (numbers < 1e18), numbers, 0.0)
    return np.rint(numbers / TICK_FIXED).astype(np.int64)


def _main_instrument(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the outright contract a continuous symbol maps to (drop spreads / other legs)."""
    if "symbol" in frame.columns:
        frame = frame[~frame["symbol"].astype(str).str.contains("-", regex=False)]
    if "instrument_id" in frame.columns and frame["instrument_id"].nunique() > 1:
        main = frame["instrument_id"].value_counts().idxmax()
        frame = frame[frame["instrument_id"] == main]
    return frame


def read_trades(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(ts_event, price ticks, size, aggressor side)`` of a ``trades`` file."""
    frame = pd.read_csv(path, usecols=lambda c: c in {"ts_event", "price", "size", "side", "instrument_id", "symbol", "action", "sequence"})
    frame = _main_instrument(frame)
    if "action" in frame.columns:
        frame = frame[frame["action"] == "T"]
    frame = frame.sort_values(["ts_event", "sequence"] if "sequence" in frame.columns else ["ts_event"], kind="stable")
    return (
        frame["ts_event"].to_numpy(np.int64),
        _ticks(frame["price"]),
        frame["size"].to_numpy(np.int64),
        frame["side"].map(_SIDE).fillna(0).to_numpy(np.int64),
    )


def read_book(path: Path, start_ns: int, length: int) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, ...]]:
    """Per-second 10-level book and the trades from an ``mbp-10`` file."""
    book_cols = [f"{name}_{level:02d}" for level in range(LEVELS) for name in ("bid_px", "ask_px", "bid_sz", "ask_sz")]
    wanted = {"ts_event", "action", "side", "price", "size", "instrument_id", "symbol", "sequence", *book_cols}
    snapshots: list[pd.DataFrame] = []
    trades: list[pd.DataFrame] = []
    main_id: int | None = None
    for chunk in pd.read_csv(path, usecols=lambda c: c in wanted, chunksize=CHUNK_ROWS):
        if "symbol" in chunk.columns:
            chunk = chunk[~chunk["symbol"].astype(str).str.contains("-", regex=False)]
        if main_id is None and len(chunk) and "instrument_id" in chunk.columns:
            main_id = int(chunk["instrument_id"].value_counts().idxmax())
        if main_id is not None and "instrument_id" in chunk.columns:
            chunk = chunk[chunk["instrument_id"] == main_id]
        chunk = chunk.sort_values(["ts_event", "sequence"] if "sequence" in chunk.columns else ["ts_event"], kind="stable")
        trades.append(chunk.loc[chunk["action"] == "T", ["ts_event", "price", "size", "side"]])
        second = (chunk["ts_event"].to_numpy(np.int64) - start_ns) // NS
        chunk = chunk.assign(_second=second)
        snapshots.append(chunk.groupby("_second", sort=True).tail(1)[["_second", "ts_event", *book_cols]])
    snap = pd.concat(snapshots).sort_values("ts_event", kind="stable").groupby("_second").tail(1)
    ts = snap["ts_event"].to_numpy(np.int64)
    matrices = {}
    for name in ("bid_px", "ask_px", "bid_sz", "ask_sz"):
        columns = [f"{name}_{level:02d}" for level in range(LEVELS)]
        if name.endswith("_px"):
            matrices[name] = np.column_stack([_ticks(snap[column]) for column in columns])
        else:
            matrices[name] = snap[columns].fillna(0).to_numpy(np.int64)
    book = book_seconds(ts, matrices, start_ns, length)
    trade_frame = pd.concat(trades).sort_values("ts_event", kind="stable")
    trade_arrays = (
        trade_frame["ts_event"].to_numpy(np.int64),
        _ticks(trade_frame["price"]),
        trade_frame["size"].to_numpy(np.int64),
        trade_frame["side"].map(_SIDE).fillna(0).to_numpy(np.int64),
    )
    return book, trade_arrays


def traded_by_price(ts: np.ndarray, px: np.ndarray, size: np.ndarray, start_ns: int, length: int) -> list[dict[int, int]]:
    """Volume traded at each price, per second (used to explain book size drops)."""
    out: list[dict[int, int]] = [dict() for _ in range(length)]
    sec = (ts - start_ns) // NS
    for s, p, z in zip(sec.tolist(), px.tolist(), size.tolist()):
        if 0 <= s < length:
            out[s][p] = out[s].get(p, 0) + z
    return out


def pulled_orders_from_mbo(path: Path, start_ns: int, length: int, last_px: np.ndarray, flow: OrderFlowConfig) -> dict[str, np.ndarray]:
    """Large individual orders cancelled before price came within ``spoof_touch_ticks`` (MBO)."""
    frame = pd.read_csv(path, usecols=lambda c: c in {"ts_event", "action", "side", "price", "size", "order_id", "instrument_id", "symbol"})
    frame = _main_instrument(frame).sort_values("ts_event", kind="stable")
    seconds, sides, prices, sizes = [], [], [], []
    live: dict[int, tuple[int, int, int, int]] = {}  # order_id -> (side, price, size, added second)
    second = ((frame["ts_event"].to_numpy(np.int64) - start_ns) // NS).tolist()
    price = _ticks(frame["price"]).tolist()
    for s, action, side, p, size, order in zip(second, frame["action"], frame["side"], price, frame["size"], frame["order_id"]):
        if not 0 <= s < length:
            continue
        sign = _SIDE.get(side, 0)
        if action == "A" and size >= flow.large_order_min_size and sign:
            live[int(order)] = (-sign, p, int(size), s)  # B (bid order) -> -1 bid, A (ask order) -> +1 ask
        elif action in ("C", "F", "M") and int(order) in live:
            o_side, o_px, o_size, added = live.pop(int(order))
            if action != "C":
                continue
            window = last_px[added : s + 1]
            closest = int(np.min(np.abs(window - o_px))) if window.size else 10**9
            if closest > flow.spoof_touch_ticks:
                seconds.append(s); sides.append(o_side); prices.append(o_px); sizes.append(o_size)
    return _pulled_arrays(seconds, sides, prices, sizes)


def build_day(files: DayFiles, session: SessionConfig, flow: OrderFlowConfig, *, require_full_session: bool = True) -> DayData:
    """Prepare one day from its cached Databento files (a day that does not cover the session is refused)."""
    start = session_start_ns(files.day, session)
    length = session.length_sec
    book = None
    if files.signal_book is not None:
        book, (s_ts, s_px, s_size, s_side) = read_book(files.signal_book, start, length)
    elif files.signal_trades is not None:
        s_ts, s_px, s_size, s_side = read_trades(files.signal_trades)
    else:
        raise ValueError(f"{files.day}: no signal file")
    if files.execution_trades in (files.signal_book, files.signal_trades):
        ts, px = s_ts, s_px  # one MNQ file serves as both sources: read it once
    else:
        ts, px, _size, _side = read_trades(files.execution_trades)
    if require_full_session:
        check_coverage(files.day, ts, start, length)
    execution = execution_seconds(ts, px, start, length)
    signal = signal_trade_seconds(s_ts, s_px, s_size, s_side, start, length)
    pulled = None
    source = "none"
    if files.signal_mbo is not None:
        pulled = pulled_orders_from_mbo(files.signal_mbo, start, length, signal["sig_close"], flow)
        source = "mbo"
    elif book is not None:
        pulled = pulled_orders_from_book(
            book["bid_px"], book["ask_px"], book["bid_sz"], book["ask_sz"],
            traded_by_price(s_ts, s_px, s_size, start, length), signal["sig_close"], flow,
        )
        source = "mbp-10"
    return assemble_day(files.day, start, length, execution, signal, book, pulled, source, files.signal_symbol)


class IncompleteDay(ValueError):
    """A day whose execution data does not cover the session (a partial or wrong-hours file)."""


def check_coverage(day: date, ts: np.ndarray, start_ns: int, length: int, slack_sec: int = 300) -> None:
    """Refuse a day whose execution trades start late or stop early (more than ``slack_sec``)."""
    inside = ts[(ts >= start_ns) & (ts < start_ns + length * NS)]
    if inside.size == 0:
        raise IncompleteDay(f"{day}: no execution trades inside the session")
    first = (int(inside[0]) - start_ns) // NS
    last = (int(inside[-1]) - start_ns) // NS
    if first > slack_sec or last < length - slack_sec:
        raise IncompleteDay(f"{day}: execution trades cover only seconds {first} to {last} of {length}")
