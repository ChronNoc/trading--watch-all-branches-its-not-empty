"""Hand-built sessions for the momentum pullback tests (deterministic, no randomness)."""

from __future__ import annotations

from datetime import date

import numpy as np

from app.strategy.momentum_pullback.config import SessionConfig, StrategyConfig
from app.strategy.momentum_pullback.data import NS, DayData, assemble_day, execution_seconds, session_start_ns, signal_trade_seconds

DAY = date(2026, 6, 2)
SESSION = SessionConfig()
LENGTH = SESSION.length_sec


def candle_path(o: int, h: int, l: int, c: int, seconds: int = 60) -> list[int]:
    """Per-second prices of one candle: open -> first extreme -> second extreme -> close."""
    first, second = (h, l) if c < o else (l, h)
    a, b = seconds // 4, seconds // 2
    path = list(np.rint(np.linspace(o, first, a)).astype(int))
    path += list(np.rint(np.linspace(first, second, b)).astype(int))
    path += list(np.rint(np.linspace(second, c, seconds - a - b)).astype(int))
    return path


def day_from_prices(prices: list[int], deltas: list[int] | None = None) -> DayData:
    """A session with one MNQ and one NQ trade per second at ``prices`` (padded flat to the close).

    ``deltas`` gives each second's NQ aggressive delta (buy volume = 50 + max(d, 0),
    sell volume = 50 + max(-d, 0)); default zero delta.
    """
    prices = list(prices) + [prices[-1]] * (LENGTH - len(prices))
    deltas = list(deltas or []) + [0] * (LENGTH - len(deltas or []))
    start = session_start_ns(DAY, SESSION)
    sec = np.arange(LENGTH)
    ts = start + sec * NS + 1_000
    px = np.asarray(prices, dtype=np.int64)
    execution = execution_seconds(ts, px, start, LENGTH)
    d = np.asarray(deltas, dtype=np.int64)
    sig_ts = np.concatenate([ts, ts + 10])
    sig_px = np.concatenate([px, px])
    sig_size = np.concatenate([50 + np.maximum(d, 0), 50 + np.maximum(-d, 0)])
    sig_side = np.concatenate([np.ones(LENGTH, dtype=np.int64), -np.ones(LENGTH, dtype=np.int64)])
    signal = signal_trade_seconds(sig_ts, sig_px, sig_size, sig_side, start, LENGTH)
    return assemble_day(DAY, start, LENGTH, execution, signal, None, None, "none")


# A clean short setup on 1-minute candles (ticks):
#   candles 0-3 trend down, candle 3 is the reference (high 84044, low 84004, range 40),
#   candle 4 pulls back to 84032 (fills 70% of the range), candle 5 is the trigger candle.
SHORT_CANDLES = [
    (84100, 84104, 84080, 84082),
    (84082, 84085, 84060, 84062),
    (84062, 84064, 84040, 84042),
    (84042, 84044, 84004, 84006),
    (84006, 84032, 84005, 84030),
]
REF_HIGH, REF_LOW = 84044, 84004


def short_setup_prices(trigger_candle: list[int], after: list[int]) -> list[int]:
    """The five setup candles, then the trigger candle's seconds, then ``after``."""
    prices: list[int] = []
    for candle in SHORT_CANDLES:
        prices += candle_path(*candle)
    return prices + trigger_candle + after


def falling_trigger_candle(move_at: int = 10, open_px: int = 84030) -> list[int]:
    """Trigger candle that sits at its open, then steps 4 ticks down at ``move_at`` seconds and holds."""
    return [open_px] * move_at + [open_px - 4] * (60 - move_at)


def selling_deltas(seconds: int) -> list[int]:
    """Steady aggressive selling (negative delta) for the first ``seconds`` seconds."""
    return [-20] * seconds


def make_config(**overrides: object) -> StrategyConfig:
    """Default config with the experiment grids filled (so it validates) plus ``overrides``."""
    return StrategyConfig().with_values(**overrides) if overrides else StrategyConfig()
