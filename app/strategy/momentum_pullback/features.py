"""Order-flow features from the signal instrument (NQ), evaluated causally.

Every function takes the decision time ``t`` (seconds since the open) and reads per-second
entries ``< t`` only (see :mod:`app.strategy.momentum_pullback.data`). The no-look-ahead test
re-runs each of them on a day whose future is poisoned and requires identical answers.

Each feature returns an explainable result: the observed values beside the verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.strategy.momentum_pullback.config import OrderFlowConfig
from app.strategy.momentum_pullback.data import DayData


@dataclass(frozen=True, slots=True)
class FeatureResult:
    """A feature verdict with the numbers behind it. ``available`` is false without data."""

    passed: bool
    observed: str
    available: bool = True


def delta(day: DayData, start: int, end: int) -> int:
    """Aggressive buy minus aggressive sell volume over seconds ``[start, end)``."""
    start, end = max(start, 0), max(end, 0)
    return int(day.buy_vol[start:end].sum() - day.sell_vol[start:end].sum())


def volume(day: DayData, start: int, end: int) -> int:
    """Aggressive volume over seconds ``[start, end)``."""
    start, end = max(start, 0), max(end, 0)
    return int(day.buy_vol[start:end].sum() + day.sell_vol[start:end].sum())


def cvd(day: DayData, t: int) -> int:
    """Cumulative delta from the open up to time ``t``."""
    return delta(day, 0, t)


def cvd_slope(cvd_values: np.ndarray) -> float:
    """Least-squares slope of a CVD series (delta per sample)."""
    if cvd_values.size < 2:
        return 0.0
    x = np.arange(cvd_values.size, dtype=np.float64)
    return float(np.polyfit(x, cvd_values.astype(np.float64), 1)[0])


def book_imbalance(day: DayData, t: int, levels: int) -> float | None:
    """(bid size - ask size) / total over the top ``levels``, from the book at time ``t``."""
    if not day.has_book or t <= 0:
        return None
    bid = int(day.bid_sz[t - 1, :levels].sum())
    ask = int(day.ask_sz[t - 1, :levels].sum())
    return (bid - ask) / (bid + ask) if bid + ask else 0.0


def heatmap_grid(day: DayData, start: int, end: int) -> tuple[np.ndarray, int, int]:
    """Resting size by (price, second) over ``[start, end)``: ``(grid, lowest tick, highest tick)``.

    Row 0 is the highest price. Used numerically by :func:`liquidity_real` and drawn in the
    trade review plots.
    """
    end = max(end, start + 1)
    px = np.concatenate([day.bid_px[start:end], day.ask_px[start:end]], axis=1)
    sz = np.concatenate([day.bid_sz[start:end], day.ask_sz[start:end]], axis=1)
    valid = px > 0
    if not valid.any():
        return np.zeros((1, end - start), dtype=np.int64), 0, 0
    low, high = int(px[valid].min()), int(px[valid].max())
    grid = np.zeros((high - low + 1, end - start), dtype=np.int64)
    cols = np.broadcast_to(np.arange(end - start)[:, None], px.shape)
    np.add.at(grid, (high - px[valid], cols[valid]), sz[valid])
    return grid, low, high


def resting_size(day: DayData, t: int, side: int, low: int, high: int) -> int:
    """Size resting on ``side`` (+1 ask, -1 bid) at prices ``[low, high]`` in the book at ``t``."""
    if not day.has_book or t <= 0:
        return 0
    px = day.ask_px[t - 1] if side > 0 else day.bid_px[t - 1]
    sz = day.ask_sz[t - 1] if side > 0 else day.bid_sz[t - 1]
    mask = (px >= low) & (px <= high) & (px > 0)
    return int(sz[mask].sum())


def absorption(day: DayData, t: int, passive_side: int, flow: OrderFlowConfig) -> FeatureResult:
    """Aggressive volume into one level that held, over the last ``absorption_window_sec``.

    ``passive_side`` +1: sellers absorb buyers at a top (buy aggression at the window high,
    nothing traded above it). ``-1``: buyers absorb sellers at a bottom. With book data the
    resting size at the level must also have refilled to ``absorption_refill_ratio`` of its
    size at the start of the window (iceberg-like).
    """
    start = max(0, t - flow.absorption_window_sec)
    if t - start < 2:
        return FeatureResult(False, "window too short")
    if passive_side > 0:
        extremes, hit = day.sig_high[start:t], day.buy_vol_at_high[start:t]
        level = int(extremes.max())
    else:
        extremes, hit = day.sig_low[start:t], day.sell_vol_at_low[start:t]
        level = int(extremes.min())
    absorbed = int(hit[extremes == level].sum())
    if absorbed < flow.absorption_min_volume:
        return FeatureResult(False, f"{absorbed} contracts into {level} < {flow.absorption_min_volume}")
    if day.has_book:
        before = resting_size(day, start, passive_side, level, level) if start > 0 else 0
        after = resting_size(day, t, passive_side, level, level)
        if before and after < float(flow.absorption_refill_ratio) * before:
            return FeatureResult(False, f"level {level} did not refill ({after} < {flow.absorption_refill_ratio} x {before})")
    return FeatureResult(True, f"{absorbed} contracts absorbed at {level}")


def sweep(day: DayData, t: int, direction: int, lookback: int, min_levels: int) -> FeatureResult:
    """An aggressive event in ``direction`` that took at least ``min_levels`` price levels."""
    start = max(0, t - lookback)
    levels = day.sweep_up_levels[start:t] if direction > 0 else day.sweep_down_levels[start:t]
    most = int(levels.max()) if levels.size else 0
    return FeatureResult(most >= min_levels, f"largest {'up' if direction > 0 else 'down'} sweep {most} levels (need {min_levels})")


def liquidity_real(day: DayData, t: int, side: int, level_sig: int, flow: OrderFlowConfig) -> FeatureResult:
    """Real resting liquidity beyond a level, with spoof-like pulled orders excluded.

    ``side`` +1 checks asks at ``[level, level + band]`` (a short's liquidity high); ``-1``
    checks bids at ``[level - band, level]``. The level is not trusted when a large order in
    that band was pulled before price reached it within ``spoof_lookback_sec``.
    """
    if not day.has_book:
        return FeatureResult(False, "no book data", available=False)
    band = flow.liquidity_band_ticks
    low, high = (level_sig, level_sig + band) if side > 0 else (level_sig - band, level_sig)
    recent = (day.pulled_second >= t - flow.spoof_lookback_sec) & (day.pulled_second < t)
    spoofed = recent & (day.pulled_side == side) & (day.pulled_px >= low) & (day.pulled_px <= high)
    if spoofed.any():
        return FeatureResult(False, f"{int(spoofed.sum())} large order(s) pulled in band {low}-{high}: likely spoof")
    seen = last_visible_second(day, t, side, low, high, flow.spoof_lookback_sec)
    if seen is None:
        return FeatureResult(False, f"band {low}-{high} not inside the 10-level book in the last {flow.spoof_lookback_sec}s")
    size = resting_size(day, seen + 1, side, low, high)
    return FeatureResult(size >= flow.liquidity_min_size,
                         f"{size} resting in {low}-{high} {t - seen - 1}s ago (need {flow.liquidity_min_size})")


def last_visible_second(day: DayData, t: int, side: int, low: int, high: int, lookback: int) -> int | None:
    """Latest second before ``t`` whose 10-level book fully showed prices ``[low, high]`` on ``side``.

    mbp-10 shows only the ten nearest prices, so a level several ticks away is judged by the
    book as it stood the last time price was close enough to see it.
    """
    start = max(0, t - lookback)
    px = day.ask_px[start:t] if side > 0 else day.bid_px[start:t]
    if px.size == 0:
        return None
    inner, outer = px[:, 0], px[:, -1]
    if side > 0:
        visible = (inner > 0) & (inner <= low) & (outer >= high)
    else:
        visible = (inner > 0) & (inner >= high) & (outer <= low) & (outer > 0)
    hits = np.flatnonzero(visible)
    return int(start + hits[-1]) if hits.size else None


def delta_flip(day: DayData, t: int, position_direction: int, flow: OrderFlowConfig) -> FeatureResult:
    """Sharp delta against an open position over the last ``flip_window_sec``."""
    recent = delta(day, t - flow.flip_window_sec, t)
    against = -recent * position_direction
    return FeatureResult(against >= flow.flip_min_delta, f"delta {recent} over {flow.flip_window_sec}s")
