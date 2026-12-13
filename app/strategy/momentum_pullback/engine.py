"""Event-by-second backtest of the momentum pullback strategy (paper only, no orders).

For each candle of the session: decide momentum, look for a setup, scan the new candle's
seconds for the trigger, size the position, fill it on the next execution trade, then manage
it second by second on tick data (stops are checked against every trade, trailing updates run
on their interval). One position at a time; the daily rules gate every new trade.

Every evaluated candle is counted by outcome, and with ``record_decisions`` each decision is
logged with the sub-conditions that passed or failed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np

from app.strategy.momentum_pullback import features
from app.strategy.momentum_pullback.candles import Candles, build_candles, partial_candle
from app.strategy.momentum_pullback.config import StrategyConfig
from app.strategy.momentum_pullback.data import NS, DayData
from app.strategy.momentum_pullback.risk import (
    DayRiskState,
    size_position,
    stop_through_price,
    tighten_stop,
    trade_permission,
    trail_target,
)
from app.strategy.momentum_pullback.rules import CANCEL, FIRE, evaluate_trigger, find_setup, momentum


@dataclass(slots=True)
class Trade:
    """One simulated round trip on the execution instrument."""

    day: str
    timeframe: int
    direction: int
    sub_session: str
    number_in_day: int
    capped: bool
    candle_index: int
    ref_index: int
    liquidity_level: int
    signal_second: int
    entry_second: int
    entry_px: int
    initial_stop: int
    contracts: int
    risk_budget: Decimal
    planned_risk: Decimal
    exit_second: int = 0
    exit_px: int = 0
    exit_reason: str = ""
    gross: Decimal = Decimal("0")
    fees: Decimal = Decimal("0")
    net: Decimal = Decimal("0")
    r_multiple: Decimal = Decimal("0")
    mfe_ticks: int = 0
    trail_active_second: int | None = None
    stop_path: list[tuple[int, int]] = field(default_factory=list)
    entry_conditions: tuple[str, ...] = ()

    @property
    def side(self) -> str:
        """``short`` or ``long``."""
        return "short" if self.direction < 0 else "long"


@dataclass(slots=True)
class DaySummary:
    """One day's outcome."""

    day: str
    start_equity: Decimal
    net: Decimal
    trades: int
    hit_loss_limit: bool
    capped_triggered: bool
    capped_net: Decimal | None


@dataclass(slots=True)
class BacktestResult:
    """Trades, per-day summaries and decision counters of one run."""

    timeframe: int
    trades: list[Trade]
    days: list[DaySummary]
    counters: Counter
    decisions: list[dict[str, object]]
    end_equity: Decimal


def _first_tick_at(day: DayData, second: int) -> int:
    """Index of the first execution trade at or after ``second`` since the open."""
    return int(np.searchsorted(day.exe_tick_ts, day.time_ns(second), side="left"))


def _market_exit(day: DayData, second: int, direction: int, slip: int) -> tuple[int, int]:
    """Fill a market exit decided at ``second``: next trade, plus slippage against us."""
    index = _first_tick_at(day, second)
    if index < day.exe_tick_px.size:
        filled_at = int((day.exe_tick_ts[index] - day.session_start_ns) // NS)
        return int(day.exe_tick_px[index]) - direction * slip, min(filled_at, day.length_sec - 1)
    return int(day.exe_close[-1]) - direction * slip, day.length_sec - 1


def _manage(day: DayData, candles: Candles, config: StrategyConfig, trade: Trade, fill_index: int) -> None:
    """Run the open position until it exits; fills in the trade's exit fields."""
    d = trade.direction
    tf = candles.length_sec
    stops = config.stops
    flow = config.order_flow
    slip = config.account.slippage_ticks
    risk_ticks = abs(trade.entry_px - trade.initial_stop)
    stop = trade.initial_stop
    activated = False
    next_trail = 0
    entry_candle = candles.index_at(trade.entry_second)
    trade.stop_path.append((trade.entry_second, stop))
    for s in range(trade.entry_second, day.length_sec):
        first = fill_index + 1 if s == trade.entry_second else int(day.exe_second_index[s])
        prices = day.exe_tick_px[first : int(day.exe_second_index[s + 1])]
        if prices.size:
            hit = prices >= stop if d < 0 else prices <= stop
            if hit.any():
                through = int(prices[int(np.argmax(hit))])
                worst = max(through, stop) if d < 0 else min(through, stop)
                trade.exit_px, trade.exit_second = worst - d * slip, s
                trade.exit_reason = "trail_stop" if stop != trade.initial_stop else "initial_stop"
                return
            best = int(prices.min()) if d < 0 else int(prices.max())
            trade.mfe_ticks = max(trade.mfe_ticks, (best - trade.entry_px) * d)
        now = s + 1
        if now >= day.length_sec:
            trade.exit_px, trade.exit_second = int(day.exe_close[-1]) - d * slip, day.length_sec - 1
            trade.exit_reason = "session_end"
            return
        if not activated and Decimal(trade.mfe_ticks) >= stops.trail_activation_r * Decimal(risk_ticks):
            activated, next_trail = True, now
            trade.trail_active_second = now
        exit_reason = ""
        boundary = now % tf == 0
        if stops.exit_mode == "candle_renew" and boundary:
            closed = now // tf - 1
            if closed >= entry_candle and (int(candles.close[closed]) - int(candles.open[closed])) * d < 0:
                exit_reason = "candle_renew"
        if activated:
            due = now >= next_trail if stops.trail_interval_sec > 0 else boundary
            if due:
                previous = now // tf - 1
                if previous >= 0:
                    target = trail_target(d, int(candles.high[previous]), int(candles.low[previous]), stops.trail_buffer_ticks)
                    stop = tighten_stop(d, stop, target)
                if stops.trail_interval_sec > 0:
                    next_trail = now + stops.trail_interval_sec
            if flow.of_early_tighten:
                against = features.absorption(day, now, d, flow).passed or features.delta_flip(day, now, d, flow).passed
                if against:
                    start = (now // tf) * tf
                    _, high, low, _ = partial_candle(day, start, now)
                    target = trail_target(d, high, low, stops.trail_buffer_ticks)
                    stop = tighten_stop(d, stop, target)
        if stop != trade.stop_path[-1][1]:
            trade.stop_path.append((now, stop))
        if not exit_reason and stop_through_price(d, stop, int(day.exe_close[now - 1])):
            exit_reason = "trail_through_price"
        if exit_reason:
            trade.exit_px, trade.exit_second = _market_exit(day, now, d, slip)
            trade.exit_reason = exit_reason
            return


def _settle(trade: Trade, config: StrategyConfig) -> None:
    """Dollar P&L and R-multiple of a closed trade (Decimal)."""
    account = config.account
    trade.gross = Decimal((trade.exit_px - trade.entry_px) * trade.direction) * account.tick_value * trade.contracts
    trade.fees = 2 * account.commission_per_side * trade.contracts
    trade.net = trade.gross - trade.fees
    trade.r_multiple = (trade.net / trade.planned_risk).quantize(Decimal("0.0001")) if trade.planned_risk else Decimal("0")


def run_day(
    day: DayData, timeframe: int, config: StrategyConfig, start_equity: Decimal,
    counters: Counter, decisions: list[dict[str, object]] | None = None,
) -> tuple[list[Trade], DaySummary]:
    """Simulate one session at one candle timeframe."""
    candles = build_candles(day, timeframe)
    state = DayRiskState(start_equity)
    trades: list[Trade] = []
    last_entry = config.session.offset(config.session.no_entry_after)
    trig = config.trigger
    k = config.momentum.lookback_candles
    capped_net: Decimal | None = None

    def log(stage: str, index: int, **extra: object) -> None:
        counters[stage] += 1
        if decisions is not None:
            decisions.append({"day": day.day.isoformat(), "timeframe": timeframe, "candle": index, "stage": stage, **extra})

    while k < candles.count:
        t0 = candles.start(k)
        if t0 >= last_entry:
            break
        permission = trade_permission(state, config.daily, config.account)
        if not permission.allowed:
            log("blocked_daily_rules", k, reason=permission.reason)
            break
        counters["candles_evaluated"] += 1
        trend = momentum(candles, k, config)
        if trend.direction == 0:
            log("momentum_none", k, short_failed=trend.short.failed(), long_failed=trend.long.failed())
            k += 1
            continue
        setup, setup_result = find_setup(day, candles, k, trend.direction, config)
        if setup is None:
            for key in setup_result.failed():
                counters[f"setup_failed:{key}"] += 1
            log("no_setup", k, direction=trend.direction, failed=setup_result.failed(),
                observed=[c.observed for c in setup_result.conditions if not c.passed])
            k += 1
            continue
        fired = None
        last = None
        for t in range(t0 + trig.min_wait_sec, min(t0 + trig.max_wait_sec, day.length_sec) + 1):
            last = evaluate_trigger(day, setup, t0, t, config)
            if last.status == FIRE:
                fired = (t, last)
                break
            if last.status == CANCEL:
                break
        if fired is None:
            failed = last.result.failed() if last else ()
            for key in failed:
                counters[f"trigger_failed:{key}"] += 1
            log("no_trigger", k, direction=setup.direction, failed=failed)
            k += 1
            continue
        t, trigger = fired
        d = setup.direction
        stop = setup.liquidity_level - d * config.stops.stop_buffer_ticks
        distance = Decimal(abs(stop - trigger.price)) * config.account.tick_size
        sizing = size_position(permission.risk_budget, distance, config.account, include_costs=permission.capped)
        if sizing.skipped:
            log("skip_stop_too_wide", k, direction=d, reason=sizing.reason)
            k += 1
            continue
        fill_index = _first_tick_at(day, t)
        if fill_index >= day.exe_tick_px.size:
            break
        entry_px = int(day.exe_tick_px[fill_index]) + d * config.account.slippage_ticks
        if (stop - entry_px) * -d <= 0:
            log("skip_filled_beyond_stop", k, direction=d)
            k += 1
            continue
        entry_second = int((day.exe_tick_ts[fill_index] - day.session_start_ns) // NS)
        risk_ticks = abs(entry_px - stop)
        trade = Trade(
            day=day.day.isoformat(), timeframe=timeframe, direction=d,
            sub_session=config.session.sub_session_at(entry_second),
            number_in_day=len(trades) + 1, capped=permission.capped, candle_index=k,
            ref_index=setup.ref_index, liquidity_level=setup.liquidity_level,
            signal_second=t, entry_second=entry_second, entry_px=entry_px, initial_stop=stop,
            contracts=sizing.contracts, risk_budget=permission.risk_budget,
            planned_risk=Decimal(risk_ticks) * config.account.tick_value * sizing.contracts,
            entry_conditions=tuple(c.key for c in trigger.result.conditions),
        )
        _manage(day, candles, config, trade, fill_index)
        _settle(trade, config)
        state.record(trade.net, trade.capped)
        if trade.capped:
            capped_net = trade.net
        trades.append(trade)
        log("trade", k, direction=d, entry=entry_px, stop=stop, contracts=sizing.contracts,
            exit=trade.exit_px, exit_reason=trade.exit_reason, net=str(trade.net), capped=trade.capped)
        k = candles.index_at(trade.exit_second) + 1
    limit = start_equity * config.daily.daily_loss_limit_pct / Decimal("100")
    summary = DaySummary(
        day=day.day.isoformat(), start_equity=start_equity, net=state.realized, trades=len(trades),
        hit_loss_limit=state.realized <= -limit, capped_triggered=capped_net is not None, capped_net=capped_net,
    )
    return trades, summary


def run_backtest(
    days: Sequence[DayData], timeframe: int, config: StrategyConfig, *, record_decisions: bool = False,
) -> BacktestResult:
    """Simulate ``days`` in order, carrying equity from day to day."""
    equity = config.account.starting_equity
    counters: Counter = Counter()
    decisions: list[dict[str, object]] | None = [] if record_decisions else None
    trades: list[Trade] = []
    summaries: list[DaySummary] = []
    for day in days:
        day_trades, summary = run_day(day, timeframe, config, equity, counters, decisions)
        trades.extend(day_trades)
        summaries.append(summary)
        equity += summary.net
    return BacktestResult(timeframe, trades, summaries, counters, decisions or [], equity)
