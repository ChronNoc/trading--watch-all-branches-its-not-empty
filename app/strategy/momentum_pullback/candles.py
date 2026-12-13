"""Fixed-length candles (1-minute, 3-minute, ...) built from the per-second arrays.

Price (OHLC) comes from the execution instrument (MNQ), so stops and levels sit on the prices
that actually fill; volume and delta come from the signal instrument (NQ). Candle ``k`` covers
seconds ``[k * length, (k + 1) * length)`` and is complete at time ``(k + 1) * length``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.strategy.momentum_pullback.data import DayData


@dataclass(frozen=True, slots=True)
class Candles:
    """All candles of one day at one timeframe (arrays of equal length)."""

    length_sec: int
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    delta: np.ndarray
    cvd_close: np.ndarray   # cumulative NQ delta at each candle's close

    @property
    def count(self) -> int:
        """Number of candles in the day."""
        return int(self.open.size)

    def start(self, index: int) -> int:
        """Second (since the open) at which candle ``index`` opens."""
        return index * self.length_sec

    def index_at(self, second: int) -> int:
        """Index of the candle containing ``second``."""
        return second // self.length_sec


def build_candles(day: DayData, length_sec: int) -> Candles:
    """Aggregate the day's seconds into ``length_sec`` candles."""
    if day.length_sec % length_sec:
        raise ValueError("the candle length must divide the session length")
    count = day.length_sec // length_sec
    shape = (count, length_sec)
    delta_sec = day.buy_vol - day.sell_vol
    delta = delta_sec.reshape(shape).sum(axis=1)
    return Candles(
        length_sec=length_sec,
        open=day.exe_open.reshape(shape)[:, 0].copy(),
        high=day.exe_high.reshape(shape).max(axis=1),
        low=day.exe_low.reshape(shape).min(axis=1),
        close=day.exe_close.reshape(shape)[:, -1].copy(),
        volume=(day.buy_vol + day.sell_vol).reshape(shape).sum(axis=1),
        delta=delta,
        cvd_close=np.cumsum(delta),
    )


def partial_candle(day: DayData, start: int, now: int) -> tuple[int, int, int, int]:
    """OHLC (ticks) of the forming candle from ``start`` up to (not including) second ``now``."""
    if now <= start:
        price = int(day.exe_open[start])
        return price, price, price, price
    return (
        int(day.exe_open[start]),
        int(day.exe_high[start:now].max()),
        int(day.exe_low[start:now].min()),
        int(day.exe_close[now - 1]),
    )
