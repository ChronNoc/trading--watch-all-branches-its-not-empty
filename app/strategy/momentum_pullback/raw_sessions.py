"""Read the Databento days the app already imported into ``data/raw`` (no download, no purchase).

The app's importer (``app/importers/databento.py``) turns each bought ``mbp-10`` CSV into a
session folder and then deletes the CSV, so for most bought days these folders are the only
copy left:

    data/raw/<YYYY-MM-DD>/<session id>/session_manifest.json
                                       trades.parquet   timestamp_ns, price, size, aggressor_side
                                       depth.parquet    timestamp, side, price, previous_size, new_size,
                                                        receive_sequence (one row per changed level)

The 10-level book is rebuilt by replaying the level changes in ``receive_sequence`` order and
keeping the book as it stood at the end of each second. The importer's clock is Databento's
``ts_recv`` (the exchange-to-Databento delay is microseconds, far below the 1-second grid);
the report lists this as an assumption.

Only folders whose manifest says ``vendor: databento`` are read, and only for products the
backtest uses (MNQ, and NQ if the app ever imported NQ).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from app.strategy.momentum_pullback.config import DataConfig, OrderFlowConfig, SessionConfig
from app.strategy.momentum_pullback.data import (
    LEVELS,
    NS,
    DayData,
    assemble_day,
    book_seconds,
    execution_seconds,
    pulled_orders_from_book,
    session_start_ns,
    signal_trade_seconds,
)
from app.strategy.momentum_pullback.databento_files import check_coverage, traded_by_price
from app.strategy.momentum_pullback.owned import root_of

Log = Callable[[str], None]
TICKS_PER_POINT = 4  # MNQ / NQ tick = 0.25 point


@dataclass(frozen=True, slots=True)
class RawSession:
    """One imported session folder."""

    day: date
    root: str            # product root, "MNQ" or "NQ"
    folder: Path


def find_sessions(raw_root: Path, data: DataConfig) -> list[RawSession]:
    """Imported Databento sessions under ``raw_root`` for the products this backtest reads."""
    roots = {root_of(data.execution_symbol), root_of(data.signal_symbol)}
    found: dict[tuple[date, str], RawSession] = {}
    for manifest_path in sorted(Path(raw_root).glob("*/*/session_manifest.json")):
        folder = manifest_path.parent
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            day = date.fromisoformat(folder.parent.name)
        except (OSError, ValueError):
            continue
        source = manifest.get("import_source") or {}
        if source.get("vendor") != "databento" or manifest.get("synthetic"):
            continue
        if not (folder / "trades.parquet").is_file() or not (folder / "depth.parquet").is_file():
            continue
        root = root_of(str(manifest.get("symbol") or ""))
        if root not in roots:
            continue
        found.setdefault((day, root), RawSession(day, root, folder))  # one session per product and day
    return sorted(found.values(), key=lambda item: (item.day, item.root))


def _ticks(prices: object) -> np.ndarray:
    """'29500.25' strings to whole ticks (each distinct string parsed once)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    column = prices if isinstance(prices, (pa.Array, pa.ChunkedArray)) else pa.array(prices)
    encoded = pc.dictionary_encode(column)
    if isinstance(encoded, pa.ChunkedArray):
        encoded = encoded.combine_chunks()
    values = np.asarray([float(text) for text in encoded.dictionary.to_pylist()], dtype=np.float64)
    return np.rint(values * TICKS_PER_POINT).astype(np.int64)[encoded.indices.to_numpy(zero_copy_only=False)]


def read_trades(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(time ns, price ticks, size, aggressor side +1/-1)`` of an imported session."""
    import pyarrow.parquet as pq

    table = pq.read_table(folder / "trades.parquet", columns=["timestamp_ns", "price", "size", "aggressor_side", "receive_sequence"])
    table = table.sort_by([("timestamp_ns", "ascending"), ("receive_sequence", "ascending")])
    ts = table.column("timestamp_ns").to_numpy()
    px = _ticks(table.column("price"))
    size = np.asarray(table.column("size").to_pylist(), dtype=np.int64)
    side = np.where(np.asarray(table.column("aggressor_side").to_pylist(), dtype=object) == "buy", 1, -1).astype(np.int64)
    return ts.astype(np.int64), px, size, side


def read_book(folder: Path, start_ns: int, length: int) -> dict[str, np.ndarray]:
    """The 10-level book at the end of each second, rebuilt from the level changes."""
    import pyarrow.parquet as pq

    table = pq.read_table(folder / "depth.parquet", columns=["timestamp", "side", "price", "new_size", "receive_sequence"])
    table = table.sort_by([("receive_sequence", "ascending")])
    ts = table.column("timestamp").to_numpy().astype(np.int64)
    keep = ts < start_ns + length * NS
    second = np.maximum((ts[keep] - start_ns) // NS, -1)  # everything before the open builds the opening book
    is_bid = np.asarray(table.column("side").to_pylist(), dtype=object)[keep] == "bid"
    price = _ticks(table.column("price"))[keep]
    size = np.asarray(table.column("new_size").to_pylist(), dtype=np.int64)[keep]

    # Only the last change of each level within a second matters for the end-of-second book.
    order = np.lexsort((np.arange(second.size), price, is_bid, second))
    second, is_bid, price, size = second[order], is_bid[order], price[order], size[order]
    last = np.ones(second.size, dtype=bool)
    if second.size > 1:
        last[:-1] = (second[1:] != second[:-1]) | (is_bid[1:] != is_bid[:-1]) | (price[1:] != price[:-1])
    second, is_bid, price, size = second[last], is_bid[last], price[last], size[last]

    bids: dict[int, int] = {}
    asks: dict[int, int] = {}
    stamps: list[int] = []
    rows = {name: [] for name in ("bid_px", "ask_px", "bid_sz", "ask_sz")}
    bounds = np.flatnonzero(np.diff(second)) + 1
    for chunk in np.split(np.arange(second.size), bounds):
        if chunk.size == 0:
            continue
        for index in chunk.tolist():
            book = bids if is_bid[index] else asks
            if size[index] > 0:
                book[int(price[index])] = int(size[index])
            else:
                book.pop(int(price[index]), None)
        best_bids = sorted(bids, reverse=True)[:LEVELS]
        best_asks = sorted(asks)[:LEVELS]
        pad = [0] * LEVELS
        rows["bid_px"].append((best_bids + pad)[:LEVELS])
        rows["bid_sz"].append(([bids[p] for p in best_bids] + pad)[:LEVELS])
        rows["ask_px"].append((best_asks + pad)[:LEVELS])
        rows["ask_sz"].append(([asks[p] for p in best_asks] + pad)[:LEVELS])
        stamps.append(start_ns + int(second[chunk[0]]) * NS)
    if not stamps:
        raise ValueError(f"{folder}: no order-book changes inside the session")
    matrices = {name: np.asarray(values, dtype=np.int64) for name, values in rows.items()}
    return book_seconds(np.asarray(stamps, dtype=np.int64), matrices, start_ns, length)


def build_day(
    execution: RawSession, signal: RawSession, session: SessionConfig, flow: OrderFlowConfig, *, require_full_session: bool = True,
) -> DayData:
    """One :class:`DayData` from imported sessions (the same session may serve both roles)."""
    start = session_start_ns(execution.day, session)
    length = session.length_sec
    s_ts, s_px, s_size, s_side = read_trades(signal.folder)
    ts, px = (s_ts, s_px) if signal.folder == execution.folder else read_trades(execution.folder)[:2]
    if require_full_session:
        check_coverage(execution.day, ts, start, length)
    book = read_book(signal.folder, start, length)
    signal_arrays = signal_trade_seconds(s_ts, s_px, s_size, s_side, start, length)
    pulled = pulled_orders_from_book(
        book["bid_px"], book["ask_px"], book["bid_sz"], book["ask_sz"],
        traded_by_price(s_ts, s_px, s_size, start, length), signal_arrays["sig_close"], flow,
    )
    return assemble_day(
        execution.day, start, length, execution_seconds(ts, px, start, length), signal_arrays,
        book, pulled, "mbp-10", signal.root,
    )


def pairs_by_day(sessions: Iterable[RawSession], data: DataConfig) -> dict[date, tuple[RawSession, RawSession]]:
    """For each day with an execution session: (execution, signal), NQ preferred for the signal."""
    by_day: dict[date, dict[str, RawSession]] = {}
    for item in sessions:
        by_day.setdefault(item.day, {})[item.root] = item
    execution_root, signal_root = root_of(data.execution_symbol), root_of(data.signal_symbol)
    out: dict[date, tuple[RawSession, RawSession]] = {}
    for day, roots in by_day.items():
        if execution_root not in roots:
            continue
        if signal_root in roots:
            out[day] = (roots[execution_root], roots[signal_root])
        elif data.signal_fallback:
            out[day] = (roots[execution_root], roots[execution_root])
    return dict(sorted(out.items()))
