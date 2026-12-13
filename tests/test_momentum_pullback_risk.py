"""Sizing, daily rules, trailing direction and tick rounding for the momentum pullback strategy."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.strategy.momentum_pullback.config import AccountConfig, DailyConfig
from app.strategy.momentum_pullback.risk import (
    DayRiskState,
    round_stop,
    round_to_tick,
    size_position,
    stop_through_price,
    tighten_stop,
    trade_permission,
    trail_target,
)

ACCOUNT = AccountConfig()
DAILY = DailyConfig()
D = Decimal


# --------------------------------------------------------------------------- sizing


def test_contracts_are_risk_over_stop_distance_times_two_dollars() -> None:
    """$166.50 risk with a 5-point stop: floor(166.5 / 10) = 16 contracts."""
    decision = size_position(D("166.50"), D("5"), ACCOUNT)
    assert decision.contracts == 16
    assert decision.skipped is False
    assert decision.risk_per_contract == D("10")


def test_exactly_one_contract_when_the_budget_just_covers_it() -> None:
    """A stop that costs exactly the budget per contract gives one contract."""
    assert size_position(D("166.50"), D("83.25"), ACCOUNT).contracts == 1


def test_trade_is_skipped_when_contracts_round_below_one() -> None:
    """A stop too wide for 0.333% of equity is skipped, with the reason logged."""
    decision = size_position(D("166.50"), D("100"), ACCOUNT)
    assert decision.contracts == 0
    assert decision.skipped is True
    assert "stop too wide" in decision.reason


def test_zero_distance_stop_is_skipped() -> None:
    """A stop that is not beyond the entry is never sized."""
    assert size_position(D("166.50"), D("0"), ACCOUNT).skipped is True


def test_capped_sizing_includes_costs_so_the_loss_stays_inside_the_cap() -> None:
    """Including round-turn fees and one tick of slippage keeps the worst loss under the cap."""
    decision = size_position(D("120"), D("5"), ACCOUNT, include_costs=True)
    assert decision.risk_per_contract == D("10") + D("1.24") + D("0.50")
    assert decision.contracts == 10
    assert decision.contracts * decision.risk_per_contract <= D("120")


def test_sizing_uses_decimal_money() -> None:
    """Every money value the sizer returns is a Decimal."""
    decision = size_position(D("166.50"), D("5"), ACCOUNT)
    assert isinstance(decision.risk_budget, Decimal) and isinstance(decision.risk_per_contract, Decimal)


# --------------------------------------------------------------------------- daily rules


def _state(*results: str) -> DayRiskState:
    state = DayRiskState(D("50000"))
    for result in results:
        state.record(D(result), capped=False)
    return state


def test_first_trade_uses_normal_risk() -> None:
    """0.333% of $50,000 = $166.50."""
    permission = trade_permission(_state(), DAILY, ACCOUNT)
    assert permission.allowed and permission.risk_budget == D("166.50") and not permission.capped


def test_loss_loss_allows_a_normal_third_trade() -> None:
    """LL -> third trade at normal 0.333% of current equity."""
    permission = trade_permission(_state("-166.50", "-166.50"), DAILY, ACCOUNT)
    assert permission.allowed and not permission.capped
    assert permission.risk_budget == ((D("50000") - D("333")) * D("0.333") / 100).quantize(D("0.01"))


@pytest.mark.parametrize("results", [("-150", "300"), ("300", "-150")])
def test_win_and_loss_in_either_order_allow_a_normal_third_trade(results: tuple[str, str]) -> None:
    """LW and WL -> third trade at normal risk."""
    permission = trade_permission(_state(*results), DAILY, ACCOUNT)
    assert permission.allowed and not permission.capped


def test_two_wins_cap_the_third_trade_at_the_smaller_win() -> None:
    """WW -> third trade risk = smaller win."""
    permission = trade_permission(_state("300", "120"), DAILY, ACCOUNT)
    assert permission.allowed and permission.capped and permission.risk_budget == D("120")


def test_two_big_wins_never_raise_the_third_trade_above_normal_risk() -> None:
    """The cap is the smaller of the two wins AND the normal 0.333%."""
    permission = trade_permission(_state("900", "800"), DAILY, ACCOUNT)
    normal = ((D("50000") + D("1700")) * D("0.333") / 100).quantize(D("0.01"))
    assert permission.capped and permission.risk_budget == normal


@pytest.mark.parametrize("results", [("-1", "-1", "-1"), ("1", "-1", "1"), ("-1", "1", "-1")])
def test_no_fourth_trade(results: tuple[str, ...]) -> None:
    """At most three trades a day."""
    assert trade_permission(_state(*results), DAILY, ACCOUNT).allowed is False


def test_day_ends_after_the_capped_trade_even_if_more_trades_are_configured() -> None:
    """WW -> capped third -> the day ends regardless of outcome."""
    state = _state("300", "120")
    state.record(D("50"), capped=True)
    permission = trade_permission(state, DailyConfig(max_trades=5), ACCOUNT)
    assert permission.allowed is False


def test_daily_loss_limit_stops_the_day() -> None:
    """Realized loss reaching 1% of start-of-day equity ($500) stops trading."""
    permission = trade_permission(_state("-300", "-250"), DailyConfig(max_trades=5), ACCOUNT)
    assert permission.allowed is False
    assert "daily loss limit" in permission.reason


def test_ww_capped_third_cannot_finish_below_one_win() -> None:
    """With the capped size the worst planned outcome keeps at least the larger win."""
    state = _state("300", "120")
    permission = trade_permission(state, DAILY, ACCOUNT)
    sizing = size_position(permission.risk_budget, D("5"), ACCOUNT, include_costs=True)
    worst = state.realized - sizing.contracts * sizing.risk_per_contract
    assert worst >= D("300")


# --------------------------------------------------------------------------- trailing


def test_trail_target_sits_beyond_the_previous_candle() -> None:
    """Short: previous high + buffer. Long: previous low - buffer."""
    assert trail_target(-1, 100, 80, 2) == 102
    assert trail_target(1, 100, 80, 2) == 78


@pytest.mark.parametrize(("direction", "current", "target", "expected"), [
    (-1, 100, 105, 100),   # short: a higher target would widen -> ignored
    (-1, 100, 95, 95),     # short: lower = tighter -> taken
    (1, 100, 95, 100),     # long: a lower target would widen -> ignored
    (1, 100, 105, 105),    # long: higher = tighter -> taken
])
def test_stop_only_moves_in_the_profit_direction(direction: int, current: int, target: int, expected: int) -> None:
    """The trailing stop never gets wider."""
    assert tighten_stop(direction, current, target) == expected


def test_a_sequence_of_trail_updates_is_monotonic() -> None:
    """Whatever targets arrive, a short's stop only steps down."""
    stop = 200
    path = [stop]
    for target in (210, 190, 195, 180, 185, 170, 250):
        stop = tighten_stop(-1, stop, target)
        path.append(stop)
    assert path == sorted(path, reverse=True)


def test_stop_through_price_means_exit_at_market() -> None:
    """A computed stop already at or past the price is an immediate exit."""
    assert stop_through_price(-1, 100, 100) and stop_through_price(-1, 99, 100)
    assert not stop_through_price(-1, 101, 100)
    assert stop_through_price(1, 100, 100) and not stop_through_price(1, 99, 100)


# --------------------------------------------------------------------------- tick rounding


@pytest.mark.parametrize(("price", "expected"), [
    ("21000.13", "21000.25"), ("21000.12", "21000.00"), ("21000.125", "21000.25"), ("21000.50", "21000.50"), ("-3.10", "-3.00"),
])
def test_round_to_tick_goes_to_the_nearest_quarter(price: str, expected: str) -> None:
    """Prices round to the 0.25 grid."""
    assert round_to_tick(D(price)) == D(expected)


def test_stops_round_away_from_the_position() -> None:
    """A short's stop rounds up, a long's rounds down, so the stop stays beyond its level."""
    assert round_stop(D("21000.01"), -1) == D("21000.25")
    assert round_stop(D("21000.24"), 1) == D("21000.00")
    assert round_stop(D("21000.25"), -1) == D("21000.25")
