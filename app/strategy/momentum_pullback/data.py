"""Per-second market data for one trading day, built from Databento files.

The backtest never walks raw order-book events: a one-time *prepare* step turns each day's
Databento files into a compact :class:`DayData` (numpy arrays indexed by the second since the
session open) and caches it. Prices are stored as whole **tick counts** (price / 0.25), which
is exact, and only become ``Decimal`` dollars at the money boundary.

Index convention (this is what keeps the backtest causal): entry ``s`` of every per-second
array describes the interval ``[open + s, open + s + 1)`` and is therefore *known only at time
``s + 1``*. A decision taken at time ``t`` may read entries ``< t`` and nothing else.

Sources (``GLBX.MDP3``, continuous ``.v.0`` symbols, every event ordered by ``ts_event``):

* execution instrument (MNQ) ``trades``: every fill price, for candles, stops and fills;
* signal instrument (NQ) ``mbp-10``: every NQ trade (aggressor side -> delta, CVD, sweeps,
  absorption) and the 10-level book after each event (imbalance, heatmap, pulled orders);
* optional NQ ``mbo``: individual large orders added and cancelled (spoof tracking).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from app.strategy.momentum_pullback.config import OrderFlowConfig, SessionConfig

NS = 1_000_000_000
PRICE_SCALE = 1_000_000_000      # Databento fixed-point prices: 1 unit = 1e-9
TICK_FIXED = 250_000_000         # 0.25 point in fixed-point units
LEVELS = 10
UNDEF_PRICE = 9_223_372_036_854_775_807


@dataclass(frozen=True)
class DayData:
    """One session of per-second arrays (see the module docstring for the index rule)."""

    day: date
    session_start_ns: int
    length_sec: int
    # execution instrument (MNQ), ticks, forward-filled through seconds without trades
    exe_open: np.ndarray
    exe_high: np.ndarray
    exe_low: np.ndarray
    exe_close: np.ndarray
    exe_tick_ts: np.ndarray          # every MNQ trade time (ns), sorted
    exe_tick_px: np.ndarray          # every MNQ trade price (ticks)
    exe_second_index: np.ndarray     # first tick index of each second (length_sec + 1 entries)
    # signal instrument (NQ)
    sig_high: np.ndarray
    sig_low: np.ndarray
    sig_close: np.ndarray
    buy_vol: np.ndarray              # aggressive buy volume
    sell_vol: np.ndarray             # aggressive sell volume
    buy_vol_at_high: np.ndarray      # aggressive buy volume traded at that second's high
    sell_vol_at_low: np.ndarray      # aggressive sell volume traded at that second's low
    sweep_up_levels: np.ndarray      # most price levels one aggressive buy event took
    sweep_down_levels: np.ndarray    # most price levels one aggressive sell event took
    has_book: bool
    bid_px: np.ndarray               # (length_sec, 10) book after the last event of the second
    ask_px: np.ndarray
    bid_sz: np.ndarray
    ask_sz: np.ndarray
    pulled_second: np.ndarray        # large resting orders pulled before price reached them
    pulled_side: np.ndarray          # +1 ask, -1 bid
    pulled_px: np.ndarray            # ticks
    pulled_size: np.ndarray
    pulled_source: str = "none"      # "mbp-10", "mbo" or "none"
    signal_source: str = "NQ"        # product of the sig_* / volume / book arrays ("MNQ" when no NQ data is owned)

    @property
    def basis(self) -> np.ndarray:
        """Signal minus execution price per second (ticks), to map levels between them."""
        return self.sig_close - self.exe_close

    def time_ns(self, second: int) -> int:
        """Exchange time (ns) of ``second`` seconds after the open."""
        return self.session_start_ns + second * NS

    def truncated(self, t: int) -> DayData:
        """A copy whose data at and after second ``t`` is replaced by poison values.

        Used by the no-look-ahead test: any feature evaluated at time ``t`` must give the same
        answer on this copy as on the real day.
        """
        poison = 10**12
        values: dict[str, object] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if not isinstance(value, np.ndarray):
                values[item.name] = value
                continue
            copy = value.copy()
            if item.name == "exe_tick_ts" or item.name == "exe_tick_px":
                cut = int(self.exe_second_index[t])
                copy[cut:] = poison if item.name == "exe_tick_px" else copy[cut:]
            elif item.name == "exe_second_index":
                pass
            elif item.name.startswith("pulled_"):
                pass  # filtered by second below
            elif copy.shape and copy.shape[0] == self.length_sec:
                copy[t:] = poison
            values[item.name] = copy
        keep = self.pulled_second < t
        for name in ("pulled_second", "pulled_side", "pulled_px", "pulled_size"):
            values[name] = getattr(self, name)[keep]
        return DayData(**values)  # type: ignore[arg-type]

    def save(self, path: Path) -> None:
        """Cache this day as a compressed ``.npz`` file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {item.name: getattr(self, item.name) for item in fields(self) if isinstance(getattr(self, item.name), np.ndarray)}
        meta = np.array([self.day.isoformat(), str(self.session_start_ns), str(self.length_sec),
                         str(int(self.has_book)), self.pulled_source, self.signal_source])
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(temporary, _meta=meta, **arrays)
        temporary.replace(path)

    @staticmethod
    def load(path: Path) -> DayData:
        """Load a day cached by :meth:`save`."""
        with np.load(path, allow_pickle=False) as archive:
            meta = archive["_meta"]
            arrays = {name: archive[name] for name in archive.files if name != "_meta"}
        return DayData(
            day=date.fromisoformat(str(meta[0])),
            session_start_ns=int(meta[1]),
            length_sec=int(meta[2]),
            has_book=bool(int(meta[3])),
            pulled_source=str(meta[4]),
            signal_source=str(meta[5]) if len(meta) > 5 else "NQ",
            **arrays,
        )


def session_start_ns(day: date, session: SessionConfig) -> int:
    """UTC nanoseconds of the session open on ``day`` (daylight saving handled)."""
    opened = datetime.combine(day, session.start, tzinfo=ZoneInfo(session.timezone))
    return int(opened.timestamp()) * NS


def _ffill(values: np.ndarray, valid: np.ndarray, first: int) -> np.ndarray:
    """Forward-fill ``values`` where ``valid`` is false; leading gaps take ``first``."""
    index = np.where(valid, np.arange(values.size), -1)
    np.maximum.accumulate(index, out=index)
    out = np.where(index >= 0, values[np.clip(index, 0, None)], first)
    return out.astype(np.int64)


def execution_seconds(ts: np.ndarray, px: np.ndarray, start_ns: int, length: int) -> dict[str, np.ndarray]:
    """Per-second OHLC (ticks) of the execution instrument plus the tick index per second."""
    order = np.argsort(ts, kind="stable")
    ts, px = ts[order].astype(np.int64), px[order].astype(np.int64)
    sec = (ts - start_ns) // NS
    inside = (sec >= 0) & (sec < length)
    ts, px, sec = ts[inside], px[inside], sec[inside]
    if px.size == 0:
        raise ValueError("no execution trades inside the session")
    second_index = np.searchsorted(sec, np.arange(length + 1), side="left").astype(np.int64)
    traded = second_index[1:] > second_index[:-1]
    high = np.full(length, np.iinfo(np.int64).min, dtype=np.int64)
    low = np.full(length, np.iinfo(np.int64).max, dtype=np.int64)
    np.maximum.at(high, sec, px)
    np.minimum.at(low, sec, px)
    first = np.where(traded, px[np.clip(second_index[:-1], 0, px.size - 1)], 0)
    last = np.where(traded, px[np.clip(second_index[1:] - 1, 0, px.size - 1)], 0)
    close = _ffill(last, traded, int(px[0]))
    prev_close = np.concatenate(([int(px[0])], close[:-1]))
    open_ = np.where(traded, first, prev_close)
    high = np.where(traded, high, close)
    low = np.where(traded, low, close)
    return {
        "exe_open": open_.astype(np.int64), "exe_high": high, "exe_low": low, "exe_close": close,
        "exe_tick_ts": ts, "exe_tick_px": px, "exe_second_index": second_index,
    }


def signal_trade_seconds(
    ts: np.ndarray, px: np.ndarray, size: np.ndarray, side: np.ndarray, start_ns: int, length: int,
) -> dict[str, np.ndarray]:
    """Per-second NQ trade features. ``side`` is +1 buy aggressor, -1 sell aggressor, 0 unknown."""
    order = np.argsort(ts, kind="stable")
    ts, px, size, side = ts[order], px[order].astype(np.int64), size[order].astype(np.int64), side[order]
    sec = (ts - start_ns) // NS
    inside = (sec >= 0) & (sec < length)
    ts, px, size, side, sec = ts[inside], px[inside], size[inside], side[inside], sec[inside]
    traded = np.bincount(sec, minlength=length) > 0
    high = np.full(length, np.iinfo(np.int64).min, dtype=np.int64)
    low = np.full(length, np.iinfo(np.int64).max, dtype=np.int64)
    np.maximum.at(high, sec, px)
    np.minimum.at(low, sec, px)
    last = np.zeros(length, dtype=np.int64)
    last[sec] = px  # later writes win, trades are time ordered
    first_px = int(px[0]) if px.size else 0
    close = _ffill(last, traded, first_px)
    high = np.where(traded, high, close)
    low = np.where(traded, low, close)
    buy = np.bincount(sec, weights=size * (side > 0), minlength=length).astype(np.int64)
    sell = np.bincount(sec, weights=size * (side < 0), minlength=length).astype(np.int64)
    at_high = (px == high[sec]) & (side > 0)
    at_low = (px == low[sec]) & (side < 0)
    buy_high = np.bincount(sec, weights=size * at_high, minlength=length).astype(np.int64)
    sell_low = np.bincount(sec, weights=size * at_low, minlength=length).astype(np.int64)
    sweep_up = np.zeros(length, dtype=np.int64)
    sweep_down = np.zeros(length, dtype=np.int64)
    if ts.size:
        # one aggressive order that walks the book prints several fills with the same ts_event
        key_change = np.concatenate(([True], (ts[1:] != ts[:-1]) | (side[1:] != side[:-1])))
        group = np.cumsum(key_change) - 1
        groups = int(group[-1]) + 1
        g_hi = np.full(groups, np.iinfo(np.int64).min, dtype=np.int64)
        g_lo = np.full(groups, np.iinfo(np.int64).max, dtype=np.int64)
        np.maximum.at(g_hi, group, px)
        np.minimum.at(g_lo, group, px)
        levels = g_hi - g_lo + 1
        starts = np.flatnonzero(key_change)
        g_sec, g_side = sec[starts], side[starts]
        np.maximum.at(sweep_up, g_sec[g_side > 0], levels[g_side > 0])
        np.maximum.at(sweep_down, g_sec[g_side < 0], levels[g_side < 0])
    return {
        "sig_high": high, "sig_low": low, "sig_close": close, "buy_vol": buy, "sell_vol": sell,
        "buy_vol_at_high": buy_high, "sell_vol_at_low": sell_low,
        "sweep_up_levels": sweep_up, "sweep_down_levels": sweep_down,
    }


def book_seconds(ts: np.ndarray, books: dict[str, np.ndarray], start_ns: int, length: int) -> dict[str, np.ndarray]:
    """The 10-level book as it stood after the last event of each second (forward-filled)."""
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    sec = (ts - start_ns) // NS
    # last event at or before the end of each second
    last = np.searchsorted(sec, np.arange(length), side="right") - 1
    valid = last >= 0
    out: dict[str, np.ndarray] = {}
    for name, matrix in books.items():
        matrix = matrix[order]
        picked = np.zeros((length, LEVELS), dtype=np.int64)
        picked[valid] = matrix[last[valid]]
        out[name] = picked
    return out


def pulled_orders_from_book(
    bid_px: np.ndarray, ask_px: np.ndarray, bid_sz: np.ndarray, ask_sz: np.ndarray,
    traded_at: list[dict[int, int]], last_px: np.ndarray, flow: OrderFlowConfig,
) -> dict[str, np.ndarray]:
    """Large resting size that appeared and was pulled before price came near it (mbp-10 proxy).

    A level whose size jumps by at least ``large_order_min_size`` and later drops by most of
    that jump without the drop being explained by trades at that price, while the last trade
    never came within ``spoof_touch_ticks`` of it, is recorded as a likely spoof.
    """
    seconds, sides, prices, sizes = [], [], [], []
    large = flow.large_order_min_size
    touch = flow.spoof_touch_ticks
    for side, px_matrix, sz_matrix in ((1, ask_px, ask_sz), (-1, bid_px, bid_sz)):
        previous: dict[int, int] = {}
        open_orders: dict[int, tuple[int, int, int]] = {}  # price -> (added second, size, closest distance)
        for s in range(px_matrix.shape[0]):
            current = {int(p): int(z) for p, z in zip(px_matrix[s], sz_matrix[s]) if p > 0}
            if not current:
                continue
            inner, outer = min(current), max(current)
            price_now = int(last_px[s])
            for price, (added, size, closest) in list(open_orders.items()):
                distance = abs(price - price_now)
                closest = min(closest, distance)
                open_orders[price] = (added, size, closest)
                if not inner <= price <= outer:
                    if closest <= touch:
                        del open_orders[price]
                    continue
                drop = previous.get(price, 0) - current.get(price, 0)
                unexplained = drop - traded_at[s].get(price, 0)
                if unexplained >= size * 0.8:
                    if closest > touch:
                        seconds.append(s); sides.append(side); prices.append(price); sizes.append(size)
                    del open_orders[price]
                elif closest <= touch:
                    del open_orders[price]
            for price, size in current.items():
                jump = size - previous.get(price, 0)
                if jump >= large and price not in open_orders and previous:
                    if inner <= price <= outer:
                        open_orders[price] = (s, jump, abs(price - price_now))
            previous = current
    return _pulled_arrays(seconds, sides, prices, sizes)


def _pulled_arrays(seconds: list[int], sides: list[int], prices: list[int], sizes: list[int]) -> dict[str, np.ndarray]:
    order = np.argsort(np.asarray(seconds, dtype=np.int64), kind="stable")
    return {
        "pulled_second": np.asarray(seconds, dtype=np.int64)[order],
        "pulled_side": np.asarray(sides, dtype=np.int64)[order],
        "pulled_px": np.asarray(prices, dtype=np.int64)[order],
        "pulled_size": np.asarray(sizes, dtype=np.int64)[order],
    }


def empty_book(length: int) -> dict[str, np.ndarray]:
    """Book arrays for a day without book data (filters that need the book report unavailable)."""
    zeros = np.zeros((length, LEVELS), dtype=np.int64)
    return {"bid_px": zeros, "ask_px": zeros.copy(), "bid_sz": zeros.copy(), "ask_sz": zeros.copy()}


def assemble_day(
    day: date, start_ns: int, length: int, execution: dict[str, np.ndarray], signal: dict[str, np.ndarray],
    book: dict[str, np.ndarray] | None, pulled: dict[str, np.ndarray] | None, pulled_source: str,
    signal_source: str = "NQ",
) -> DayData:
    """Combine the prepared parts into a :class:`DayData`."""
    return DayData(
        day=day, session_start_ns=start_ns, length_sec=length,
        has_book=book is not None,
        **execution, **signal, **(book or empty_book(length)),
        **(pulled or _pulled_arrays([], [], [], [])),
        pulled_source=pulled_source if pulled else "none",
        signal_source=signal_source,
    )


def load_days(paths: Iterable[Path]) -> list[DayData]:
    """Load cached days in date order."""
    return sorted((DayData.load(path) for path in paths), key=lambda item: item.day)
