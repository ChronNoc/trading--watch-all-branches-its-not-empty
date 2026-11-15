"""Pure PAPER exit-policy rules shared by streaming and historical replay."""

from __future__ import annotations

from decimal import Decimal


def widen_target(
    *,
    is_long: bool,
    entry_reference: Decimal,
    stop: Decimal,
    structural_target: Decimal,
    target_reward_risk: Decimal,
) -> Decimal:
    """Return the farther of the structural target and a configured R multiple."""
    if target_reward_risk <= 0:
        return structural_target
    risk = abs(entry_reference - stop)
    if risk <= 0:
        return structural_target
    reach = target_reward_risk * risk
    reward_target = entry_reference + reach if is_long else entry_reference - reach
    return max(structural_target, reward_target) if is_long else min(structural_target, reward_target)


def tighten_dynamic_stop(
    *,
    is_long: bool,
    entry: Decimal,
    current_stop: Decimal,
    maximum_favorable_points: Decimal,
    tick_size: Decimal,
    break_even_trigger_ticks: Decimal,
    break_even_lock_ticks: Decimal,
    trail_activation_ticks: Decimal,
    trail_distance_ticks: Decimal,
) -> Decimal:
    """Tighten a stop from break-even/trailing rules without ever widening risk."""
    sign = Decimal("1") if is_long else Decimal("-1")
    favorable_ticks = maximum_favorable_points / tick_size
    new_stop = current_stop
    if break_even_trigger_ticks > 0 and favorable_ticks >= break_even_trigger_ticks:
        break_even = entry + sign * break_even_lock_ticks * tick_size
        new_stop = max(new_stop, break_even) if is_long else min(new_stop, break_even)
    if trail_activation_ticks > 0 and favorable_ticks >= trail_activation_ticks:
        best_price = entry + sign * maximum_favorable_points
        trailed = best_price - sign * trail_distance_ticks * tick_size
        new_stop = max(new_stop, trailed) if is_long else min(new_stop, trailed)
    return new_stop
