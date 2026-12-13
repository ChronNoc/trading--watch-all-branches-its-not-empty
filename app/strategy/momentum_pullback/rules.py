"""The momentum pullback rules, each returning which sub-conditions passed and why.

* :func:`momentum` - section 3.1, direction filter decided before a candle opens.
* :func:`find_setup` - section 3.2, reference candle (liquidity level) + pullback.
* :func:`evaluate_trigger` - section 3.3, "the candle takes its own shape" entry trigger.

Directions: ``-1`` short, ``+1`` long, ``0`` none. The long side mirrors the short side by
negating prices, so both share one implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np

from app.strategy.momentum_pullback import features
from app.strategy.momentum_pullback.candles import Candles
from app.strategy.momentum_pullback.config import StrategyConfig
from app.strategy.momentum_pullback.data import DayData


@dataclass(frozen=True, slots=True)
class Condition:
    """One explainable sub-condition."""

    key: str
    passed: bool
    observed: str


@dataclass(frozen=True, slots=True)
class RuleResult:
    """A rule verdict with every sub-condition."""

    accepted: bool
    conditions: tuple[Condition, ...]

    def failed(self) -> tuple[str, ...]:
        """Keys of the sub-conditions that failed."""
        return tuple(condition.key for condition in self.conditions if not condition.passed)


def _result(conditions: list[Condition]) -> RuleResult:
    return RuleResult(all(condition.passed for condition in conditions), tuple(conditions))


# --------------------------------------------------------------------------- momentum (3.1)


@dataclass(frozen=True, slots=True)
class MomentumResult:
    """Prevailing momentum before candle ``index`` opens, with both sides' reasons."""

    direction: int
    short: RuleResult
    long: RuleResult


def momentum_side(candles: Candles, index: int, direction: int, config: StrategyConfig) -> RuleResult:
    """Whether momentum points in ``direction`` using the ``lookback_candles`` before ``index``."""
    m = config.momentum
    n = m.lookback_candles
    if index < n:
        return _result([Condition("enough_candles", False, f"{index} completed candles < {n}")])
    window = slice(index - n, index)
    opens, closes = candles.open[window], candles.close[window]
    highs, lows = candles.high[window], candles.low[window]
    net = int(closes[-1] - opens[0]) * direction
    in_direction = int(np.sum((closes - opens) * direction > 0))
    conditions = [
        Condition("net_move", net >= m.min_net_ticks, f"{net} ticks (need {m.min_net_ticks})"),
        Condition("direction_candles", in_direction >= m.min_direction_candles, f"{in_direction}/{n} (need {m.min_direction_candles})"),
    ]
    if m.require_structure:
        half = n // 2
        first_h, last_h = int(highs[:half].max()), int(highs[n - half:].max())
        first_l, last_l = int(lows[:half].min()), int(lows[n - half:].min())
        if direction < 0:
            ok = last_h < first_h and last_l < first_l
            text = f"highs {first_h}->{last_h}, lows {first_l}->{last_l} (lower highs and lows)"
        else:
            ok = last_h > first_h and last_l > first_l
            text = f"highs {first_h}->{last_h}, lows {first_l}->{last_l} (higher highs and lows)"
        conditions.append(Condition("structure", ok, text))
    if m.use_cvd_slope:
        slope = features.cvd_slope(candles.cvd_close[window])
        conditions.append(Condition("cvd_slope", slope * direction > 0, f"NQ CVD slope {slope:.1f}/candle"))
    return _result(conditions)


def momentum(candles: Candles, index: int, config: StrategyConfig) -> MomentumResult:
    """Decide momentum (down / up / none) before candle ``index`` opens."""
    short = momentum_side(candles, index, -1, config)
    long = momentum_side(candles, index, 1, config)
    direction = -1 if short.accepted and not long.accepted else 1 if long.accepted and not short.accepted else 0
    return MomentumResult(direction, short, long)


# --------------------------------------------------------------------------- setup (3.2)


@dataclass(frozen=True, slots=True)
class Setup:
    """An active setup for the candle that is about to open."""

    direction: int
    ref_index: int
    liquidity_level: int   # ref high (short) / ref low (long), ticks
    far_level: int         # ref low (short) / ref high (long)
    fill: Decimal          # share of the reference range the pullback filled
    result: RuleResult = field(compare=False)

    @property
    def range_ticks(self) -> int:
        """Reference candle range in ticks."""
        return abs(self.liquidity_level - self.far_level)

    def premium_floor(self, premium: Decimal) -> Decimal:
        """Least favourable entry price (ticks) still inside the premium zone."""
        return Decimal(self.far_level) + Decimal(self.direction * -1) * premium * Decimal(self.range_ticks)


def find_setup(
    day: DayData, candles: Candles, index: int, direction: int, config: StrategyConfig,
) -> tuple[Setup | None, RuleResult]:
    """Find the reference candle and validate the pullback before candle ``index`` opens."""
    s = config.setup
    sign = -direction  # +1 for short: work in "short space" where the liquidity is a high
    ref = None
    for j in range(index - 1 - s.min_pullback_candles, max(index - 1 - s.max_pullback_candles, index - s.max_ref_lookback) - 1, -1):
        if j < 0:
            break
        body = int(candles.close[j] - candles.open[j]) * direction
        rng = int(candles.high[j] - candles.low[j])
        if body > 0 and rng >= s.min_ref_range_ticks:
            ref = j
            break
    if ref is None:
        result = _result([Condition("reference_candle", False, "no candle in the momentum direction with enough range in the lookback")])
        return None, result
    if direction < 0:
        level, far = int(candles.high[ref]), int(candles.low[ref])
        pb_extreme = int(candles.high[ref + 1 : index].max())
        pb_hold = int(candles.low[ref + 1 : index].min()) >= far
    else:
        level, far = int(candles.low[ref]), int(candles.high[ref])
        pb_extreme = int(candles.low[ref + 1 : index].min())
        pb_hold = int(candles.high[ref + 1 : index].max()) <= far
    rng = abs(level - far)
    fill = (Decimal(abs(pb_extreme - far)) / Decimal(rng)).quantize(Decimal("0.0001"))
    beyond = (pb_extreme - level) * sign > 0
    conditions = [
        Condition("reference_candle", True, f"candle {ref} range {rng} ticks, level {level}"),
        Condition("pullback_fill", s.pullback_fill_min <= fill <= s.pullback_fill_max and not beyond,
                  f"filled {fill} of range (need {s.pullback_fill_min}-{s.pullback_fill_max})"),
    ]
    if s.require_pullback_hold:
        conditions.append(Condition("pullback_holds_far_side", pb_hold, "pullback did not trade past the reference candle's far side"))
    flow = config.order_flow
    if flow.of_pullback_delta:
        pb_delta = int(candles.delta[ref + 1 : index].sum())
        pb_volume = int(candles.volume[ref + 1 : index].sum())
        opposite = max(0, -pb_delta * direction)
        ratio = Decimal(opposite) / Decimal(pb_volume) if pb_volume else Decimal("0")
        conditions.append(Condition(
            "of_pullback_delta", ratio <= s.pullback_max_opposite_delta_ratio,
            f"opposite delta {opposite}/{pb_volume} = {ratio:.3f} (max {s.pullback_max_opposite_delta_ratio})",
        ))
    if flow.of_liquidity_real:
        t0 = candles.start(index)
        basis = int(day.basis[t0 - 1]) if t0 > 0 else 0
        real = features.liquidity_real(day, t0, sign, level + basis, flow)
        conditions.append(Condition("of_liquidity_real", real.passed, real.observed))
    result = _result(conditions)
    if not result.accepted:
        return None, result
    return Setup(direction, ref, level, far, fill, result), result


# --------------------------------------------------------------------------- trigger (3.3)

WAIT, FIRE, CANCEL = "wait", "fire", "cancel"


@dataclass(frozen=True, slots=True)
class TriggerResult:
    """The trigger state at one decision second."""

    status: str           # wait | fire | cancel
    price: int            # last execution price at the decision time (ticks)
    result: RuleResult


def evaluate_trigger(
    day: DayData, setup: Setup, candle_start: int, t: int, config: StrategyConfig,
) -> TriggerResult:
    """Evaluate the entry trigger at decision time ``t`` inside the candle opened at ``candle_start``.

    Reads seconds ``[candle_start, t)`` only. ``cancel`` ends this candle: it moved against
    momentum first, or it ran out of time.
    """
    trig = config.trigger
    d = setup.direction
    elapsed = t - candle_start
    open_px = int(day.exe_open[candle_start])
    price = int(day.exe_close[t - 1]) if t > candle_start else open_px
    if elapsed < trig.min_wait_sec:
        return TriggerResult(WAIT, price, _result([Condition("min_wait", False, f"{elapsed}s < {trig.min_wait_sec}s")]))
    highs, lows = day.exe_high[candle_start:t], day.exe_low[candle_start:t]
    against_extreme = int(highs.max()) if d < 0 else int(lows.min())
    against = (against_extreme - open_px) * -d
    if against >= trig.against_cancel_ticks:
        return TriggerResult(CANCEL, price, _result([Condition("not_against", False, f"moved {against} ticks against momentum first")]))
    moved = (price - open_px) * d
    # seconds after the first one that traded beyond the open in the momentum direction
    beyond = (lows < open_px) if d < 0 else (highs > open_px)
    started = int(np.argmax(beyond)) if beyond.any() else -1
    returned = False
    if started >= 0:
        later = highs[started + 1 :] if d < 0 else lows[started + 1 :]
        returned = bool(((later >= open_px) if d < 0 else (later <= open_px)).any())
    floor = setup.premium_floor(config.setup.premium_zone_min)
    in_premium = (Decimal(price) >= floor) if d < 0 else (Decimal(price) <= floor)
    inside = (price - setup.liquidity_level) * d > 0 or price == setup.liquidity_level
    conditions = [
        Condition("min_wait", True, f"{elapsed}s >= {trig.min_wait_sec}s"),
        Condition("moved_min_ticks", moved >= trig.min_move_ticks, f"moved {moved} ticks from open (need {trig.min_move_ticks})"),
        Condition("no_return_to_open", started >= 0 and not returned, "price has not traded back to the open since it moved"),
        Condition("premium_zone", in_premium and inside, f"price {price} vs premium floor {floor:.2f}, level {setup.liquidity_level}"),
    ]
    flow = config.order_flow
    if flow.of_trigger_delta:
        so_far = features.delta(day, candle_start, t)
        conditions.append(Condition("of_trigger_delta", so_far * d > trig.min_trigger_delta, f"candle delta {so_far}"))
    if flow.of_entry_absorption:
        absorbed = features.absorption(day, t, -d, flow)
        recent = absorbed.passed
        if not recent:
            # look back over the confirmation window, one absorption window at a time
            for back in range(flow.absorption_window_sec, flow.absorption_lookback_sec + 1, flow.absorption_window_sec):
                earlier = features.absorption(day, t - back, -d, flow)
                if earlier.passed:
                    absorbed, recent = earlier, True
                    break
        conditions.append(Condition("of_entry_absorption", recent, absorbed.observed))
    if flow.of_sweep_confirm:
        swept = features.sweep(day, t, d, trig.sweep_lookback_sec, trig.sweep_min_levels)
        conditions.append(Condition("of_sweep_confirm", swept.passed, swept.observed))
    result = _result(conditions)
    if result.accepted:
        return TriggerResult(FIRE, price, result)
    if elapsed >= trig.max_wait_sec:
        return TriggerResult(CANCEL, price, result)
    return TriggerResult(WAIT, price, result)
