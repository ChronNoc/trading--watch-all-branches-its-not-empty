"""Run the six rules over years of sessions and give the pre-registered verdict.

:func:`run_rules` walks the sessions oldest first, building each day's
:class:`~.rules.DayContext` from earlier days only, and collects every rule's trades.
:func:`verdict` applies the pass bar of the pre-registration (section 4) to NQ, with ES
as the agreement check, and says per rule PASS, FAIL (with the reasons) or
INSUFFICIENT_DATA.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from app.research.slow_rules import prereg
from app.research.slow_rules.bars import Session
from app.research.slow_rules.calendar import expected_minutes
from app.research.slow_rules.integrity import check_session
from app.research.slow_rules.rules import (
    RULE_FUNCTIONS,
    DayContext,
    Price,
    Trade,
    day_close,
    m1_size,
    m2_moves,
    r1t_strength,
)


@dataclass(frozen=True, slots=True)
class DayTrades:
    day: date
    trades: tuple[Trade, ...]


@dataclass(slots=True)
class RuleRun:
    """Every day a rule traded, for one instrument series."""

    rule: str
    days: list[DayTrades] = field(default_factory=list)


def previous_session(sessions: Sequence[Session], index: int) -> Session | None:
    if index == 0:
        return None
    before = sessions[index - 1]
    return before if (sessions[index].day - before.day).days <= prereg.MAX_SESSION_GAP_DAYS else None


def run_rules(sessions: Sequence[Session], rules: Sequence[str] = prereg.RULES) -> dict[str, RuleRun]:
    """Every rule's trades over ``sessions`` (sorted oldest first), each day seeing only its past."""
    runs = {rule: RuleRun(rule) for rule in rules}
    r1t_history: list[float] = []
    m1_history: list[float] = []
    m2_history: list[np.ndarray] = []
    for index, session in enumerate(sessions):
        previous = previous_session(sessions, index)
        prev_close: Price | None = day_close(previous) if previous is not None else None
        context = DayContext(prev_close, r1t_history, m1_history, m2_history)
        for rule in rules:
            trades = RULE_FUNCTIONS[rule](session, context)
            if trades:
                runs[rule].days.append(DayTrades(session.day, tuple(trades)))
        # Only now does today join the history the next days look back on.
        strength = r1t_strength(session, context)
        if strength is not None:
            r1t_history.append(strength)
            del r1t_history[:-prereg.R1T_HISTORY]
        size = m1_size(session)
        if size is not None:
            m1_history.append(size)
            del m1_history[:-prereg.M1_HISTORY]
        moves = m2_moves(session)
        if moves is not None:
            m2_history.append(moves)
            del m2_history[:-prereg.M2_HISTORY]
    return runs


def cost_fraction(sessions: Sequence[Session], cost_points: float) -> float:
    """The round-trip cost at today's price level: points / median close of the last 250 days."""
    closes = [close.value for close in (day_close(session) for session in sessions[-prereg.COST_PRICE_SESSIONS:])
              if close is not None]
    if not closes:
        raise ValueError("no session has a close; the price level is unknown")
    return cost_points / float(np.median(closes))


# --- statistics ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Stats:
    days: int
    trades: int
    mean: float
    sd: float
    t: float
    p_one_sided: float
    hit_rate: float
    mean_points: float

    def to_json(self) -> dict[str, object]:
        return {key: _finite(getattr(self, key)) for key in self.__slots__}


def _finite(value: float | int) -> float | int | None:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _p_one_sided(t: float, df: int) -> float:
    if not math.isfinite(t) or df < 1:
        return float("nan")
    from scipy.stats import t as student_t

    return float(student_t.sf(t, df))


def day_nets(run: RuleRun, cost: float, start: date, end: date) -> tuple[np.ndarray, int, float]:
    """(net fraction per trading day, number of trades, mean net points per day) in [start, end]."""
    nets: list[float] = []
    points: list[float] = []
    trades = 0
    for day in run.days:
        if start <= day.day <= end:
            nets.append(sum(trade.gross for trade in day.trades) - cost * len(day.trades))
            points.append(sum(trade.points for trade in day.trades))
            trades += len(day.trades)
    return np.asarray(nets), trades, float(np.mean(points)) if points else float("nan")


def stats(run: RuleRun, cost: float, cost_points: float, start: date, end: date) -> Stats:
    nets, trades, mean_points = day_nets(run, cost, start, end)
    n = int(nets.size)
    mean = float(nets.mean()) if n else float("nan")
    sd = float(nets.std(ddof=1)) if n > 1 else float("nan")
    t = mean / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    per_day_cost_points = cost_points * trades / n if n else 0.0
    return Stats(n, trades, mean, sd, t, _p_one_sided(t, n - 1), float((nets > 0).mean()) if n else float("nan"),
                 mean_points - per_day_cost_points if n else float("nan"))


def sign_flip_percentile(run: RuleRun, cost: float, start: date, end: date, *,
                         draws: int = prereg.NULL_DRAWS, seed: int = prereg.SEED) -> tuple[float, float]:
    """(observed total net, the null's 95th percentile) with each trade's direction a fair coin."""
    gross, flipped = [], []
    for day in run.days:
        if start <= day.day <= end:
            for trade in day.trades:
                gross.append(trade.gross)
                flipped.append(trade.flipped_gross)
    if not gross:
        return float("nan"), float("nan")
    kept, other = np.asarray(gross), np.asarray(flipped)
    total_cost = cost * kept.size
    observed = float(kept.sum() - total_cost)
    rng = np.random.default_rng(seed)
    totals = np.empty(draws)
    chunk = max(1, 2_000_000 // kept.size)
    for first in range(0, draws, chunk):
        count = min(chunk, draws - first)
        coin = rng.random((count, kept.size)) < 0.5
        totals[first:first + count] = np.where(coin, kept, other).sum(axis=1) - total_cost
    return observed, float(np.percentile(totals, prereg.NULL_PERCENTILE))


# --- the verdict -------------------------------------------------------------------------------


def coverage(sessions: Sequence[Session]) -> dict[str, object]:
    """Count distinct, complete, scheduled sessions within the registered sample."""
    dates = set()
    for session in sessions:
        if session.day < prereg.DATA_START or session.day in prereg.HOLDOUT_DATES:
            continue
        expected = expected_minutes(session.day)
        if expected and session.minutes_present == expected and check_session(session, expected) is None:
            dates.add(session.day)
    before = sum(day < prereg.AFTER for day in dates)
    after = len(dates) - before
    return {
        "sessions": len(dates),
        "first": min(dates).isoformat() if dates else None,
        "last": max(dates).isoformat() if dates else None,
        "before_2018": before,
        "from_2018": after,
        "enough": before >= prereg.MIN_SESSIONS_EACH_SIDE and after >= prereg.MIN_SESSIONS_EACH_SIDE,
    }


def verdict(nq: Sequence[Session], es: Sequence[Session]) -> dict[str, object]:
    """The pre-registered verdict for every rule (pre-registration section 4)."""
    end = date(9999, 12, 31)
    nq_cover, es_cover = coverage(nq), coverage(es)
    enough = bool(nq_cover["enough"]) and bool(es_cover["enough"])
    result: dict[str, object] = {
        "coverage": {"NQ": nq_cover, "ES": es_cover, "enough": enough},
        "rules": {},
        "passed": [],
    }
    if not nq:
        return result
    nq_runs = run_rules(nq)
    es_runs = run_rules(es) if es else {rule: RuleRun(rule) for rule in prereg.RULES}
    nq_cost = cost_fraction(nq, prereg.COST_POINTS["NQ"])
    es_cost = cost_fraction(es, prereg.COST_POINTS["ES"]) if es else float("nan")
    result["cost_fraction"] = {"NQ": nq_cost, "ES": _finite(es_cost)}
    passed: list[str] = []
    for rule in prereg.RULES:
        after = stats(nq_runs[rule], nq_cost, prereg.COST_POINTS["NQ"], prereg.AFTER, end)
        whole = stats(nq_runs[rule], nq_cost, prereg.COST_POINTS["NQ"], prereg.DATA_START, end)
        periods = {name: stats(nq_runs[rule], nq_cost, prereg.COST_POINTS["NQ"], start, stop)
                   for name, start, stop in prereg.PERIODS}
        es_after = stats(es_runs[rule], es_cost, prereg.COST_POINTS["ES"], prereg.AFTER, end) if es else None
        observed, null95 = sign_flip_percentile(nq_runs[rule], nq_cost, prereg.AFTER, end)
        positive_periods = sum(1 for value in periods.values() if value.days and value.mean > 0)
        checks = {
            "enough_trade_days_after_2018": after.days >= prereg.MIN_TRADE_DAYS_AFTER,
            "t_after_2018": math.isfinite(after.t) and after.t >= prereg.T_MIN,
            "bonferroni": math.isfinite(after.p_one_sided)
            and after.p_one_sided * prereg.FAMILY_SIZE <= prereg.ALPHA,
            "positive_in_3_of_4_periods": positive_periods >= prereg.MIN_PERIODS_POSITIVE,
            "es_agrees": es_after is not None and es_after.days > 1 and es_after.mean > 0
            and math.isfinite(es_after.t) and es_after.t >= prereg.ES_T_MIN,
            "beats_coin_flips": math.isfinite(observed) and math.isfinite(null95) and observed > null95,
        }
        if not enough or not checks["enough_trade_days_after_2018"]:
            status = "INSUFFICIENT_DATA"
        elif all(checks.values()):
            status = "PASS"
            passed.append(rule)
        else:
            status = "FAIL"
        result["rules"][rule] = {  # type: ignore[index]
            "status": status,
            "checks": checks,
            "failed": [name for name, ok in checks.items() if not ok],
            "nq_after_2018": after.to_json(),
            "nq_whole": whole.to_json(),
            "nq_periods": {name: value.to_json() for name, value in periods.items()},
            "es_after_2018": es_after.to_json() if es_after is not None else None,
            "null": {"observed_total": _finite(observed), "coin_flip_95th": _finite(null95)},
        }
    result["passed"] = passed
    return result


def plain_summary(result: dict[str, object]) -> str:
    """A few plain lines a person can read."""
    cover = result["coverage"]  # type: ignore[index]
    lines = []
    if not cover["enough"]:  # type: ignore[index]
        nq = cover["NQ"]  # type: ignore[index]
        lines.append(
            f"Not enough history yet: NQ has {nq['before_2018']} sessions before 2018 and {nq['from_2018']} after "
            f"(the test needs {prereg.MIN_SESSIONS_EACH_SIDE} of each, in NQ and ES). Nothing can pass or fail.")
    for rule, entry in dict(result.get("rules", {})).items():  # type: ignore[arg-type]
        if "nq_after_2018" not in entry:
            continue
        after = entry["nq_after_2018"]
        mean = after["mean"]
        mean_text = f"{mean * 10_000:+.2f} bp" if isinstance(mean, float) else "n/a"
        t_text = f"{after['t']:+.2f}" if isinstance(after["t"], float) else "n/a"
        reason = "" if entry["status"] == "PASS" else f" (failed: {', '.join(entry['failed'])})" if entry["failed"] else ""
        lines.append(f"{rule}: {entry['status']} - {after['days']} trading days after 2018, "
                     f"mean net {mean_text} a day, t {t_text}{reason}")
    passed = result.get("passed") or []
    if cover["enough"]:  # type: ignore[index]
        lines.append(f"Passed: {', '.join(passed)}." if passed else "No rule passed.")  # type: ignore[arg-type]
    return "\n".join(lines)


__all__ = ["DayTrades", "RuleRun", "Stats", "cost_fraction", "coverage", "day_nets", "plain_summary",
           "previous_session", "run_rules", "sign_flip_percentile", "stats", "verdict"]
