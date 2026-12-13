"""Rules, entry timing and trade management of the momentum pullback engine on hand-built sessions."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal

from app.strategy.momentum_pullback.candles import build_candles
from app.strategy.momentum_pullback.engine import run_backtest, run_day
from app.strategy.momentum_pullback.rules import CANCEL, FIRE, WAIT, evaluate_trigger, find_setup, momentum
from tests.momentum_pullback_fixtures import (
    REF_HIGH,
    REF_LOW,
    candle_path,
    day_from_prices,
    falling_trigger_candle,
    make_config,
    selling_deltas,
    short_setup_prices,
)

T0 = 5 * 60  # the trigger candle opens after the five setup candles


def _run_down_then_up() -> list[int]:
    """After the trigger: fall 60 ticks over 3 candles, then rally back up through the trail."""
    after = candle_path(84026, 84027, 84000, 84002) + candle_path(84002, 84003, 83980, 83982) + candle_path(83982, 83983, 83966, 83970)
    after += candle_path(83970, 84010, 83968, 84008) + candle_path(84008, 84040, 84006, 84038)
    return after


def _setup_day(trigger: list[int] | None = None, after: list[int] | None = None):
    prices = short_setup_prices(trigger or falling_trigger_candle(), after if after is not None else _run_down_then_up())
    return day_from_prices(prices, selling_deltas(T0))


def test_momentum_is_down_before_the_trigger_candle() -> None:
    """Five falling candles with selling delta -> momentum down; every sub-condition reported."""
    day = _setup_day()
    result = momentum(build_candles(day, 60), 5, make_config())
    assert result.direction == -1
    assert [c.key for c in result.short.conditions] == ["net_move", "direction_candles", "structure", "cvd_slope"]
    assert result.long.accepted is False


def test_setup_finds_the_reference_candle_and_pullback() -> None:
    """Candle 3 is the reference; the pullback filled 70% of its range."""
    day = _setup_day()
    setup, result = find_setup(day, build_candles(day, 60), 5, -1, make_config())
    assert result.accepted, result.failed()
    assert setup is not None
    assert (setup.ref_index, setup.liquidity_level, setup.far_level) == (3, REF_HIGH, REF_LOW)
    assert setup.fill == Decimal("0.7000")


def test_pullback_outside_the_fill_range_is_rejected() -> None:
    """Requiring at least an 80% fill rejects the 70% pullback, and says why."""
    config = make_config(**{"setup.pullback_fill_min": Decimal("0.8"), "setup.pullback_fill_max": Decimal("0.9")})
    day = _setup_day()
    setup, result = find_setup(day, build_candles(day, 60), 5, -1, config)
    assert setup is None and "pullback_fill" in result.failed()


def test_no_entry_before_the_minimum_wait_even_when_everything_else_passes() -> None:
    """Price moves 4 ticks down at second 2; the trigger still waits for 10 seconds."""
    day = _setup_day(trigger=falling_trigger_candle(move_at=2))
    config = make_config()
    setup, _ = find_setup(day, build_candles(day, 60), 5, -1, config)
    assert setup is not None
    for t in range(T0 + 3, T0 + 10):
        state = evaluate_trigger(day, setup, T0, t, config)
        assert state.status == WAIT
        assert state.result.failed() == ("min_wait",)
    assert evaluate_trigger(day, setup, T0, T0 + 10, config).status == FIRE


def test_the_trade_is_entered_at_ten_seconds_not_earlier() -> None:
    """End to end: the signal second is exactly open + min_wait_sec when the move came earlier."""
    day = _setup_day(trigger=falling_trigger_candle(move_at=2))
    trades, _ = run_day(day, 60, make_config(), Decimal("50000"), Counter())
    assert trades and trades[0].signal_second == T0 + 10
    assert trades[0].entry_second >= T0 + 10


def test_min_wait_parameter_is_respected() -> None:
    """With min_wait_sec = 20 the same move enters at 20 seconds."""
    day = _setup_day(trigger=falling_trigger_candle(move_at=2))
    trades, _ = run_day(day, 60, make_config(**{"trigger.min_wait_sec": 20}), Decimal("50000"), Counter())
    assert trades[0].signal_second == T0 + 20


def test_candle_that_moves_against_momentum_first_gets_no_entry() -> None:
    """Up 9 ticks first (against_cancel_ticks = 8), then down: the candle is cancelled."""
    trigger = [84030] * 3 + [84039] * 5 + [84024] * 52
    day = _setup_day(trigger=trigger)
    config = make_config()
    setup, _ = find_setup(day, build_candles(day, 60), 5, -1, config)
    assert evaluate_trigger(day, setup, T0, T0 + 12, config).status == CANCEL


def test_price_back_at_the_open_blocks_the_entry() -> None:
    """Down 4, back to the open, down again: 'not returned to open' fails."""
    trigger = [84030] * 3 + [84026] * 3 + [84030] * 2 + [84026] * 52
    day = _setup_day(trigger=trigger)
    config = make_config()
    setup, _ = find_setup(day, build_candles(day, 60), 5, -1, config)
    state = evaluate_trigger(day, setup, T0, T0 + 12, config)
    assert "no_return_to_open" in state.result.failed()


def test_short_trade_sizes_stops_trails_and_settles_in_decimal() -> None:
    """The full trade: stop above the reference high, trailing after +1R, exit on the trail."""
    day = _setup_day()
    trades, summary = run_day(day, 60, make_config(), Decimal("50000"), Counter())
    trade = trades[0]
    assert trade.direction == -1
    assert trade.initial_stop == REF_HIGH + 2
    # trigger price 84026 -> 20 ticks = 5 points -> $10 per contract -> floor(166.50 / 10) = 16
    assert trade.contracts == 16
    assert trade.entry_px == 84026 - 1  # next trade price minus one tick of slippage
    assert trade.trail_active_second is not None
    assert trade.exit_reason in ("trail_stop", "trail_through_price")
    stops = [stop for _, stop in trade.stop_path]
    assert stops == sorted(stops, reverse=True), "a short's stop may only move down"
    assert trade.net > 0 and isinstance(trade.net, Decimal)
    assert trade.fees == Decimal("1.24") * 16
    assert summary.trades == len(trades)


def test_no_trailing_before_plus_one_r() -> None:
    """A trade that never reaches +1R keeps its initial stop until it is hit."""
    after = candle_path(84026, 84027, 84016, 84020) + [84020 + i for i in range(0, 40)]
    day = _setup_day(after=after)
    trades, _ = run_day(day, 60, make_config(), Decimal("50000"), Counter())
    trade = trades[0]
    assert trade.trail_active_second is None
    assert [stop for _, stop in trade.stop_path] == [trade.initial_stop]
    assert trade.exit_reason == "initial_stop"
    # filled at the stop plus one tick of slippage
    assert trade.exit_px == trade.initial_stop + 1


def test_stop_too_wide_is_skipped_and_counted() -> None:
    """A tiny account cannot afford the 5-point stop: no trade, one logged skip."""
    config = make_config(**{"account.starting_equity": Decimal("2000")})
    counters: Counter = Counter()
    trades, _ = run_day(_setup_day(), 60, config, Decimal("2000"), counters)
    assert trades == []
    assert counters["skip_stop_too_wide"] >= 1


def test_decisions_are_logged_with_reasons() -> None:
    """Accepted and rejected candles are both in the decision log."""
    result = run_backtest([_setup_day()], 60, make_config(), record_decisions=True)
    stages = {record["stage"] for record in result.decisions}
    assert "trade" in stages and ("momentum_none" in stages or "no_setup" in stages)


def test_three_minute_candles_run_through_the_same_engine() -> None:
    """The engine accepts 3-minute candles (the trigger window is inside each 180 s candle)."""
    result = run_backtest([_setup_day()], 180, make_config())
    assert result.timeframe == 180
    assert result.counters["candles_evaluated"] > 0
