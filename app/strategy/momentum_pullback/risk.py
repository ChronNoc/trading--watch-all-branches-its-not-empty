"""Position sizing, the daily trade rules and the trailing stop, all in ``Decimal``.

Kept separate from the protected ``app/risk/sizing.py`` (which this strategy does not modify):
this module implements only the sizing formula the momentum pullback task specifies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal

from app.strategy.momentum_pullback.config import AccountConfig, DailyConfig

HUNDRED = Decimal("100")


# --------------------------------------------------------------------------- ticks


def round_to_tick(price: Decimal, tick: Decimal = Decimal("0.25")) -> Decimal:
    """Round ``price`` to the nearest tick (half up)."""
    return ((price / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * tick).quantize(tick)


def round_stop(price: Decimal, direction: int, tick: Decimal = Decimal("0.25")) -> Decimal:
    """Round a stop to the tick *away* from the position (up for a short, down for a long).

    Rounding away keeps the stop beyond the level it protects instead of inside it.
    """
    mode = ROUND_CEILING if direction < 0 else ROUND_FLOOR
    return ((price / tick).quantize(Decimal("1"), rounding=mode) * tick).quantize(tick)


def ticks_to_price(ticks: int, tick: Decimal = Decimal("0.25")) -> Decimal:
    """Whole ticks to a price."""
    return Decimal(ticks) * tick


# --------------------------------------------------------------------------- sizing (3.4)


@dataclass(frozen=True, slots=True)
class SizingDecision:
    """How many contracts, or why none."""

    contracts: int
    risk_budget: Decimal
    risk_per_contract: Decimal
    skipped: bool
    reason: str


def size_position(
    risk_budget: Decimal, stop_distance_points: Decimal, account: AccountConfig, *, include_costs: bool = False,
) -> SizingDecision:
    """``contracts = floor(risk_$ / (stop_distance_points x $ per point))``; skip when below 1.

    ``include_costs`` adds round-turn commission and stop slippage to the per-contract risk
    (used for the capped third trade, whose loss must never exceed the smaller win).
    """
    if stop_distance_points <= 0:
        return SizingDecision(0, risk_budget, Decimal("0"), True, "stop is not beyond the entry")
    per_contract = stop_distance_points * account.point_value
    if include_costs:
        per_contract += 2 * account.commission_per_side + account.slippage_ticks * account.tick_value
    contracts = int((risk_budget / per_contract).to_integral_value(rounding=ROUND_FLOOR))
    if contracts < 1:
        return SizingDecision(0, risk_budget, per_contract, True,
                              f"stop too wide: ${per_contract} per contract > ${risk_budget.quantize(Decimal('0.01'))} budget")
    return SizingDecision(contracts, risk_budget, per_contract, False, f"{contracts} contract(s)")


# --------------------------------------------------------------------------- daily rules (3.6)


@dataclass(frozen=True, slots=True)
class TradePermission:
    """Whether another trade is allowed today, and its risk budget."""

    allowed: bool
    risk_budget: Decimal
    capped: bool
    reason: str


@dataclass(slots=True)
class DayRiskState:
    """Realized results of the current day (net P&L per closed trade, in dollars)."""

    start_equity: Decimal
    results: list[Decimal] = field(default_factory=list)
    capped_taken: bool = False

    @property
    def realized(self) -> Decimal:
        """Net P&L realized today."""
        return sum(self.results, Decimal("0"))

    def record(self, net_pnl: Decimal, capped: bool) -> None:
        """Record a closed trade."""
        self.results.append(net_pnl)
        self.capped_taken = self.capped_taken or capped


def trade_permission(state: DayRiskState, daily: DailyConfig, account: AccountConfig) -> TradePermission:
    """Apply the daily rules to decide whether (and at what risk) the next trade may be taken.

    * at most ``max_trades`` per day;
    * stop for the day once the realized loss reaches ``daily_loss_limit_pct`` of start-of-day equity;
    * after two wins, a third trade risks at most the smaller win (never above the normal risk),
      and the day ends after it whatever its result;
    * loss-loss or a win and a loss: the third trade uses the normal risk, then the day ends.
    """
    taken = len(state.results)
    normal = ((state.start_equity + state.realized) * account.risk_per_trade_pct / HUNDRED).quantize(Decimal("0.01"))
    if taken >= daily.max_trades:
        return TradePermission(False, Decimal("0"), False, f"max {daily.max_trades} trades reached")
    limit = state.start_equity * daily.daily_loss_limit_pct / HUNDRED
    if state.realized <= -limit:
        return TradePermission(False, Decimal("0"), False, f"daily loss limit hit ({state.realized} <= -{limit})")
    if state.capped_taken:
        return TradePermission(False, Decimal("0"), False, "capped trade after two wins already taken")
    if daily.stop_after_third and taken >= 3:
        return TradePermission(False, Decimal("0"), False, "day ends after the third trade")
    if daily.cap_third_after_two_wins and taken == 2 and all(result > 0 for result in state.results):
        cap = min(min(state.results), normal)
        return TradePermission(True, cap, True, f"two wins: third trade capped at ${cap}")
    return TradePermission(True, normal, False, "normal risk")


# --------------------------------------------------------------------------- trailing stop (3.5)


def trail_target(direction: int, previous_candle_high: int, previous_candle_low: int, buffer_ticks: int) -> int:
    """Stop target beyond the previous completed candle (ticks): high + buffer for a short."""
    return previous_candle_high + buffer_ticks if direction < 0 else previous_candle_low - buffer_ticks


def tighten_stop(direction: int, current_stop: int, target: int) -> int:
    """Move the stop to ``target`` only in the profit direction; never wider."""
    return min(current_stop, target) if direction < 0 else max(current_stop, target)


def stop_through_price(direction: int, stop: int, price: int) -> bool:
    """Whether a stop is already at or through the current price (exit at market)."""
    return stop <= price if direction < 0 else stop >= price
