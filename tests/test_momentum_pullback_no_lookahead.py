"""No look-ahead: every feature and rule gives the same answer when the future is poisoned.

``DayData.truncated(t)`` replaces every value at or after second ``t`` with absurd numbers.
A feature evaluated at decision time ``t`` that reads even one future value returns a
different answer on that copy, and these tests fail.
"""

from __future__ import annotations

from collections import Counter
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from app.strategy.momentum_pullback import features
from app.strategy.momentum_pullback.candles import build_candles
from app.strategy.momentum_pullback.config import ORDER_FLOW_FLAGS, StrategyConfig
from app.strategy.momentum_pullback.data import DayData
from app.strategy.momentum_pullback.engine import run_day
from app.strategy.momentum_pullback.rules import evaluate_trigger, find_setup, momentum
from app.strategy.momentum_pullback.synthetic import synthetic_day

ALL_ON = StrategyConfig().with_values(**{f"order_flow.{flag}": True for flag in ORDER_FLOW_FLAGS})
# loose thresholds so a single synthetic day produces setups, triggers and trades to compare
LOOSE = ALL_ON.with_values(**{
    "momentum.min_net_ticks": 4, "setup.pullback_fill_min": Decimal("0.1"), "setup.pullback_fill_max": Decimal("1.0"),
    "setup.premium_zone_min": Decimal("0.1"), "setup.require_pullback_hold": False, "order_flow.liquidity_min_size": 0,
    "order_flow.absorption_min_volume": 1, "trigger.against_cancel_ticks": 40,
})


@pytest.fixture(scope="module")
def day() -> DayData:
    """One seeded synthetic session with trades, book and pulled orders."""
    return synthetic_day(date(2026, 6, 3), ALL_ON.session, ALL_ON.order_flow, seed=7)


def _feature_values(day: DayData, t: int) -> list[object]:
    flow = ALL_ON.order_flow
    level = int(day.sig_close[t - 1])
    return [
        features.delta(day, t - 60, t), features.volume(day, t - 60, t), features.cvd(day, t),
        features.book_imbalance(day, t, 5),
        features.absorption(day, t, 1, flow), features.absorption(day, t, -1, flow),
        features.sweep(day, t, 1, 60, 3), features.sweep(day, t, -1, 60, 3),
        features.liquidity_real(day, t, 1, level + 2, flow), features.liquidity_real(day, t, -1, level - 2, flow),
        features.delta_flip(day, t, 1, flow), features.delta_flip(day, t, -1, flow),
        features.resting_size(day, t, 1, level, level + 10),
        features.heatmap_grid(day, t - 120, t)[0].tolist(),
    ]


@pytest.mark.parametrize("t", [120, 1801, 9000, 15377, 23000])
def test_order_flow_features_never_read_the_future(day: DayData, t: int) -> None:
    """Each feature at time t is identical on the real day and on the future-poisoned copy."""
    assert _feature_values(day, t) == _feature_values(day.truncated(t), t)


@pytest.mark.parametrize("timeframe", [60, 180])
def test_momentum_setup_and_trigger_never_read_the_future(day: DayData, timeframe: int) -> None:
    """Rules evaluated at a candle open / inside the candle ignore everything after the decision time."""
    candles = build_candles(day, timeframe)
    checked = 0
    for index in range(5, candles.count - 1):
        t0 = index * timeframe
        poisoned = day.truncated(t0)
        p_candles = build_candles(poisoned, timeframe)
        assert momentum(candles, index, LOOSE) == momentum(p_candles, index, LOOSE)
        for config in (ALL_ON, LOOSE):
            for direction in (-1, 1):
                real, real_result = find_setup(day, candles, index, direction, config)
                fake, fake_result = find_setup(poisoned, p_candles, index, direction, config)
                assert real_result == fake_result
                if real is None:
                    continue
                for t in (t0 + 10, t0 + 25, t0 + 45):
                    assert evaluate_trigger(day, real, t0, t, config) == evaluate_trigger(day.truncated(t), fake, t0, t, config)
                    checked += 1
    assert checked > 0, "the synthetic day produced no setup to check"


@pytest.mark.parametrize("timeframe", [60, 180])
def test_trades_closed_before_the_cut_are_identical(day: DayData, timeframe: int) -> None:
    """The whole engine: trades that finished before second T do not change when data after T is poisoned."""
    cut = 20_000
    compared = 0
    # management-side filters on (early tighten, pullback delta); entry filters that make trades
    # rare on one synthetic session are covered by the feature- and rule-level tests above
    config = LOOSE.with_values(**{"order_flow.of_liquidity_real": False, "order_flow.of_sweep_confirm": False,
                                  "order_flow.of_trigger_delta": False, "order_flow.of_entry_absorption": False,
                                  "trigger.min_move_ticks": 2})
    for seed in (7, 8, 9, 10, 11):
        session = day if seed == 7 else synthetic_day(date(2026, 6, 3), config.session, config.order_flow, seed=seed)
        full, _ = run_day(session, timeframe, config, Decimal("50000"), Counter())
        early = [t for t in full if t.exit_second < cut - 1]
        poisoned, _ = run_day(session.truncated(cut), timeframe, config, Decimal("50000"), Counter())
        assert [vars_of(t) for t in early] == [vars_of(t) for t in poisoned[: len(early)]]
        compared += len(early)
    assert compared, "need at least one trade before the cut"


def vars_of(trade: object) -> dict[str, object]:
    """A trade's fields as a dict (slots dataclass)."""
    return {name: getattr(trade, name) for name in trade.__slots__}  # type: ignore[attr-defined]


def test_the_poison_check_detects_a_leaky_feature(day: DayData) -> None:
    """Sanity check of the method: a feature that peeks one second ahead is caught."""

    def leaky(d: DayData, t: int) -> int:
        return int(d.buy_vol[t])  # reads the second that is not finished yet

    t = 5000
    assert leaky(day, t) != leaky(day.truncated(t), t)
    assert np.all(day.truncated(t).buy_vol[:t] == day.buy_vol[:t])
