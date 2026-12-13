"""Seeded synthetic MNQ/NQ sessions for pipeline tests (NOT market evidence).

Generates tick-level trades and a 10-level book with a regime-switching random walk, then
feeds them through the same per-second builders the Databento path uses. Results on this
data say nothing about the strategy's edge; they only prove the pipeline runs end to end.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from app.strategy.momentum_pullback.config import OrderFlowConfig, SessionConfig
from app.strategy.momentum_pullback.data import (
    LEVELS,
    NS,
    DayData,
    assemble_day,
    execution_seconds,
    pulled_orders_from_book,
    session_start_ns,
    signal_trade_seconds,
)
from app.strategy.momentum_pullback.databento_files import traded_by_price


def synthetic_day(day: date, session: SessionConfig, flow: OrderFlowConfig, seed: int, start_price: float = 21_000.0) -> DayData:
    """One synthetic session; the same ``seed`` always yields the same day."""
    rng = np.random.default_rng(seed)
    length = session.length_sec
    start = session_start_ns(day, session)
    # regime-switching drift (ticks / second) with heavier volatility after the open
    drift = np.zeros(length)
    s = 0
    while s < length:
        span = int(rng.exponential(420)) + 60
        drift[s : s + span] = rng.choice([-0.35, 0.0, 0.35], p=[0.3, 0.4, 0.3])
        s += span
    vol = np.where(np.arange(length) < 3600, 3.2, 2.2)
    steps = np.rint(drift + rng.standard_normal(length) * vol).astype(np.int64)
    close = int(start_price / 0.25) + np.cumsum(steps)
    # trades: Poisson count per second, prices walk from the previous close to this close
    counts = rng.poisson(np.where(np.arange(length) < 3600, 14, 8)) + 1
    sec = np.repeat(np.arange(length), counts)
    prev = np.concatenate(([close[0]], close[:-1]))
    frac = (np.arange(sec.size) - np.repeat(np.cumsum(counts) - counts, counts) + 1) / np.repeat(counts, counts)
    noise = np.rint(rng.standard_normal(sec.size) * 0.8).astype(np.int64)
    px = np.rint(prev[sec] + (close[sec] - prev[sec]) * frac).astype(np.int64) + np.where(frac < 1, noise, 0)
    # sorted sub-second offsets within each second keep the ticks in time order
    within = np.sort(rng.integers(0, NS - 1, size=sec.size) + sec * NS)
    ts = start + within
    move = np.diff(np.concatenate(([px[0]], px)))
    p_buy = np.clip(0.5 + 0.18 * np.sign(move) + 0.1 * drift[sec] / 0.35, 0.05, 0.95)
    side = np.where(rng.random(sec.size) < p_buy, 1, -1)
    size = rng.geometric(0.35, size=sec.size)
    # occasional sweeps: a burst of fills with one timestamp walking several levels
    sweep_at = rng.random(sec.size) < 0.004
    extra_ts, extra_px, extra_sz, extra_side = [], [], [], []
    for i in np.flatnonzero(sweep_at):
        levels = int(rng.integers(3, 7))
        for level in range(1, levels):
            extra_ts.append(ts[i]); extra_px.append(px[i] + side[i] * level)
            extra_sz.append(int(rng.integers(2, 12))); extra_side.append(side[i])
    if extra_ts:
        ts = np.concatenate([ts, np.asarray(extra_ts)])
        px = np.concatenate([px, np.asarray(extra_px)])
        size = np.concatenate([size, np.asarray(extra_sz)])
        side = np.concatenate([side, np.asarray(extra_side)])
    order = np.argsort(ts, kind="stable")
    ts, px, size, side = ts[order], px[order], size[order], side[order]
    execution = execution_seconds(ts, px, start, length)
    signal = signal_trade_seconds(ts, px, size * 3, side, start, length)
    # book: 10 levels each side around the last NQ price, with occasional large orders
    last = signal["sig_close"]
    level_idx = np.arange(LEVELS)
    bid_px = last[:, None] - 1 - level_idx[None, :]
    ask_px = last[:, None] + 1 + level_idx[None, :]
    bid_sz = rng.integers(5, 35, size=(length, LEVELS))
    ask_sz = rng.integers(5, 35, size=(length, LEVELS))
    for book_px, book_sz in ((bid_px, bid_sz), (ask_px, ask_sz)):
        for begin in np.flatnonzero(rng.random(length) < 0.01):
            lvl = int(rng.integers(4, LEVELS))
            price = int(book_px[begin, lvl])
            hold = int(rng.integers(5, 90))
            for t in range(begin, min(begin + hold, length)):
                hit = np.flatnonzero(book_px[t] == price)
                if hit.size:
                    book_sz[t, hit[0]] += 80
    book = {"bid_px": bid_px.astype(np.int64), "ask_px": ask_px.astype(np.int64),
            "bid_sz": bid_sz.astype(np.int64), "ask_sz": ask_sz.astype(np.int64)}
    pulled = pulled_orders_from_book(
        book["bid_px"], book["ask_px"], book["bid_sz"], book["ask_sz"],
        traded_by_price(ts, px, size * 3, start, length), last, flow,
    )
    return assemble_day(day, start, length, execution, signal, book, pulled, "mbp-10")
