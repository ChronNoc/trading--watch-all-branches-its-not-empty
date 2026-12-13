"""Report metrics for a backtest run (Decimal), ranked with the project's composite score.

Ranking uses ``app.discovery.metrics.composite_score`` (expectancy, Sortino, profit factor and
drawdown in R), never win rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal

from app.discovery.metrics import TradeResult, composite_score
from app.strategy.momentum_pullback.engine import BacktestResult, DaySummary, Trade

ZERO = Decimal("0")
CENT = Decimal("0.01")
BP = Decimal("0.0001")


@dataclass(frozen=True, slots=True)
class Metrics:
    """Every number the report shows for one set of trades."""

    trades: int
    wins: int
    win_rate: Decimal
    avg_win: Decimal
    avg_loss: Decimal
    expectancy_usd: Decimal
    expectancy_r: Decimal
    profit_factor: Decimal
    net_pnl: Decimal
    max_drawdown_usd: Decimal
    max_drawdown_r: Decimal
    sortino: Decimal
    longest_losing_streak: int
    days: int
    pct_days_positive: Decimal
    pct_traded_days_positive: Decimal
    pct_days_loss_limit: Decimal
    composite: Decimal

    def as_dict(self) -> dict[str, str | int]:
        """JSON-safe values."""
        return {key: (str(value) if isinstance(value, Decimal) else value) for key, value in asdict(self).items()}


def _streak(trades: Sequence[Trade]) -> int:
    longest = current = 0
    for trade in trades:
        current = current + 1 if trade.net <= 0 else 0
        longest = max(longest, current)
    return longest


def _drawdown(values: Sequence[Decimal]) -> Decimal:
    peak = equity = worst = ZERO
    for value in values:
        equity += value
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return worst


def _pct(part: int, whole: int) -> Decimal:
    return (Decimal(part) * 100 / Decimal(whole)).quantize(CENT) if whole else ZERO


def compute_metrics(trades: Sequence[Trade], days: Sequence[DaySummary] = ()) -> Metrics:
    """Metrics for ``trades``; the day-based ones use ``days`` (empty for trade subsets)."""
    nets = [trade.net for trade in trades]
    wins = [value for value in nets if value > 0]
    losses = [value for value in nets if value <= 0]
    gross_win, gross_loss = sum(wins, ZERO), -sum(losses, ZERO)
    score = composite_score([TradeResult(t.r_multiple, t.sub_session, t.side, t.day) for t in trades])
    traded_days = [day for day in days if day.trades]
    return Metrics(
        trades=len(trades),
        wins=len(wins),
        win_rate=score.win_rate,
        avg_win=(gross_win / len(wins)).quantize(CENT) if wins else ZERO,
        avg_loss=(-gross_loss / len(losses)).quantize(CENT) if losses else ZERO,
        expectancy_usd=(sum(nets, ZERO) / len(nets)).quantize(CENT) if nets else ZERO,
        expectancy_r=score.expectancy_r,
        profit_factor=(gross_win / gross_loss).quantize(BP) if gross_loss else (Decimal("99.9999") if gross_win else ZERO),
        net_pnl=sum(nets, ZERO).quantize(CENT),
        max_drawdown_usd=_drawdown(nets).quantize(CENT),
        max_drawdown_r=score.max_drawdown_r,
        sortino=score.sortino,
        longest_losing_streak=_streak(trades),
        days=len(days),
        pct_days_positive=_pct(sum(1 for day in days if day.net > 0), len(days)),
        pct_traded_days_positive=_pct(sum(1 for day in traded_days if day.net > 0), len(traded_days)),
        pct_days_loss_limit=_pct(sum(1 for day in days if day.hit_loss_limit), len(days)),
        composite=score.composite,
    )


def result_metrics(result: BacktestResult) -> Metrics:
    """Metrics of a whole run."""
    return compute_metrics(result.trades, result.days)


def breakdown(trades: Sequence[Trade], key: str) -> dict[str, Metrics]:
    """Metrics per value of a trade attribute (``sub_session`` or ``side``)."""
    groups: dict[str, list[Trade]] = {}
    for trade in trades:
        groups.setdefault(str(getattr(trade, key)), []).append(trade)
    return {name: compute_metrics(group) for name, group in sorted(groups.items())}


@dataclass(frozen=True, slots=True)
class CappedRuleStats:
    """How the "two wins -> capped third trade" rule played out."""

    triggered: int
    capped_net: Decimal
    capped_losses: int
    days_below_one_win: int


def capped_rule_stats(result: BacktestResult) -> CappedRuleStats:
    """Count capped third trades and check the day never finished below the smaller win."""
    capped_days = [day for day in result.days if day.capped_triggered]
    by_day: dict[str, list[Trade]] = {}
    for trade in result.trades:
        by_day.setdefault(trade.day, []).append(trade)
    below = 0
    for day in capped_days:
        first_two = by_day[day.day][:2]
        if day.net < min(trade.net for trade in first_two):
            below += 1
    return CappedRuleStats(
        triggered=len(capped_days),
        capped_net=sum((day.capped_net or ZERO for day in capped_days), ZERO),
        capped_losses=sum(1 for day in capped_days if (day.capped_net or ZERO) <= 0),
        days_below_one_win=below,
    )
