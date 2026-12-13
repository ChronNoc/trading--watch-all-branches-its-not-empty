"""The experiment protocol of section 6: baseline, ablation, sweep, walk-forward, final test.

* Days are split chronologically 60 / 20 / 20 (train / validation / test).
* The test days are sealed in :class:`SealedTestSet` and can be read exactly once.
* Parameters are chosen on train only and judged on validation; a stable region of the grid
  (median composite of a configuration and its one-step neighbours) beats a single sharp peak.
* Configurations are ranked by the project's composite score, never by win rate.
"""

from __future__ import annotations

import itertools
import multiprocessing
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.discovery.splits import HoldoutAlreadyConsumedError
from app.strategy.momentum_pullback.config import ORDER_FLOW_FLAGS, StrategyConfig
from app.strategy.momentum_pullback.data import DayData
from app.strategy.momentum_pullback.engine import BacktestResult, run_backtest
from app.strategy.momentum_pullback.metrics import Metrics, compute_metrics, result_metrics

Overrides = tuple[tuple[str, Any], ...]
Log = Callable[[str], None]
MIN_TRADES = 20

_DAYS: list[DayData] = []
_BASE: StrategyConfig | None = None


class SealedTestSet:
    """The test days; :meth:`consume` works once, any second read raises."""

    def __init__(self, days: Sequence[DayData]) -> None:
        """Seal the test days."""
        self._days = tuple(days)
        self.consumed = False

    @property
    def size(self) -> int:
        """Number of sealed days (safe to read)."""
        return len(self._days)

    @property
    def span(self) -> tuple[str, str]:
        """First and last sealed day (safe to read)."""
        return (self._days[0].day.isoformat(), self._days[-1].day.isoformat()) if self._days else ("", "")

    def consume(self) -> tuple[DayData, ...]:
        """Return the test days once."""
        if self.consumed:
            raise HoldoutAlreadyConsumedError("the test set was already evaluated once; it must never be reused")
        self.consumed = True
        return self._days


@dataclass(frozen=True, slots=True)
class Split:
    """Chronological split of the available days."""

    train: tuple[DayData, ...]
    validation: tuple[DayData, ...]
    test: SealedTestSet


def split_days(days: Sequence[DayData], fractions: Sequence[Decimal]) -> Split:
    """Split ``days`` (sorted by date) into train / validation / sealed test."""
    ordered = sorted(days, key=lambda item: item.day)
    n = len(ordered)
    n_train = int(Decimal(n) * fractions[0])
    n_val = int(Decimal(n) * fractions[1])
    if min(n_train, n_val, n - n_train - n_val) < 1:
        raise ValueError(f"{n} days are too few for a train / validation / test split")
    return Split(tuple(ordered[:n_train]), tuple(ordered[n_train : n_train + n_val]), SealedTestSet(ordered[n_train + n_val :]))


# --------------------------------------------------------------------------- parallel runs


def _init(days: list[DayData], base: StrategyConfig) -> None:
    global _DAYS, _BASE
    _DAYS, _BASE = days, base


def _task(job: tuple[int, Overrides, tuple[int, int]]) -> tuple[int, Overrides, tuple[int, int], Metrics]:
    timeframe, overrides, (first, last) = job
    assert _BASE is not None
    config = _BASE.with_values(**dict(overrides))
    result = run_backtest(_DAYS[first:last], timeframe, config)
    return timeframe, overrides, (first, last), result_metrics(result)


class Runner:
    """Runs many (timeframe, overrides, day range) backtests in parallel worker processes."""

    def __init__(self, days: Sequence[DayData], base: StrategyConfig, workers: int) -> None:
        """Share ``days`` with the workers (copy-on-write after fork)."""
        self.days = list(days)
        self.base = base
        self.index = {day.day: i for i, day in enumerate(self.days)}
        self.workers = max(1, workers)
        self._pool = None
        if self.workers > 1:
            context = multiprocessing.get_context("fork")
            self._pool = context.Pool(self.workers, initializer=_init, initargs=(self.days, base))
        else:
            _init(self.days, base)
        self.cache: dict[tuple[int, Overrides, tuple[int, int]], Metrics] = {}

    def span(self, days: Sequence[DayData]) -> tuple[int, int]:
        """Index range of a contiguous run of days."""
        return self.index[days[0].day], self.index[days[-1].day] + 1

    def metrics(self, jobs: Sequence[tuple[int, Overrides, tuple[int, int]]]) -> list[Metrics]:
        """Metrics of each job (cached)."""
        todo = [job for job in dict.fromkeys(jobs) if job not in self.cache]
        results = self._pool.imap_unordered(_task, todo, chunksize=1) if self._pool else map(_task, todo)
        for timeframe, overrides, span, metrics in results:
            self.cache[(timeframe, overrides, span)] = metrics
        return [self.cache[job] for job in jobs]

    def close(self) -> None:
        """Stop the worker processes."""
        if self._pool is not None:
            self._pool.close()
            self._pool.join()


def _key(overrides: dict[str, Any]) -> Overrides:
    return tuple(sorted((name, tuple(value) if isinstance(value, list) else value) for name, value in overrides.items()))


# --------------------------------------------------------------------------- grids and stability


def entry_grid(config: StrategyConfig) -> tuple[list[str], list[list[Any]]]:
    """Parameter names and value lists of the entry sweep."""
    raw = config.experiments.sweep_entry
    names = ["trigger.min_wait_sec", "trigger.max_wait_sec", "trigger.min_move_ticks", "pullback_fill"]
    values = [list(raw["min_wait_sec"]), list(raw["max_wait_sec"]), list(raw["min_move_ticks"]), [tuple(v) for v in raw["pullback_fill"]]]
    return names, values


def exit_grid(config: StrategyConfig) -> tuple[list[str], list[list[Any]]]:
    """Parameter names and value lists of the exit sweep."""
    raw = config.experiments.sweep_exit
    names = ["stops.trail_activation_r", "stops.trail_interval_sec", "stops.trail_buffer_ticks", "stops.exit_mode"]
    values = [[Decimal(str(v)) for v in raw["trail_activation_r"]], [int(v) for v in raw["trail_interval_sec"]],
              [int(v) for v in raw["trail_buffer_ticks"]], list(raw["exit_mode"])]
    return names, values


def expand(names: list[str], point: Sequence[Any]) -> dict[str, Any]:
    """Grid point -> dotted overrides (``pullback_fill`` sets min and max)."""
    out: dict[str, Any] = {}
    for name, value in zip(names, point):
        if name == "pullback_fill":
            out["setup.pullback_fill_min"], out["setup.pullback_fill_max"] = Decimal(value[0]), Decimal(value[1])
        else:
            out[name] = value
    return out


def _valid(config: StrategyConfig, overrides: dict[str, Any]) -> bool:
    try:
        config.with_values(**overrides)
    except ValueError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class SweepRow:
    """One grid point's train result and its neighbourhood stability."""

    overrides: dict[str, Any]
    train: Metrics
    stability: Decimal
    neighbours: int


def _eligible(metrics: Metrics) -> Decimal:
    return metrics.composite if metrics.trades >= MIN_TRADES else Decimal("-99")


def sweep(
    runner: Runner, timeframe: int, base: dict[str, Any], names: list[str], values: list[list[Any]], days: Sequence[DayData],
) -> list[SweepRow]:
    """Run the grid on ``days`` and score each point by the median composite of its neighbourhood."""
    span = runner.span(days)
    points = [point for point in itertools.product(*[range(len(v)) for v in values])
              if _valid(runner.base, {**base, **expand(names, [values[i][j] for i, j in enumerate(point)])})]
    jobs = [(timeframe, _key({**base, **expand(names, [values[i][j] for i, j in enumerate(p)])}), span) for p in points]
    results = dict(zip(points, runner.metrics(jobs)))
    rows: list[SweepRow] = []
    for point, metrics in results.items():
        around = [metrics]
        for axis in range(len(point)):
            for step in (-1, 1):
                other = list(point)
                other[axis] += step
                if tuple(other) in results:
                    around.append(results[tuple(other)])
        stability = Decimal(str(statistics.median([float(_eligible(m)) for m in around]))).quantize(Decimal("0.0001"))
        rows.append(SweepRow(expand(names, [values[i][j] for i, j in enumerate(point)]), metrics, stability, len(around) - 1))
    rows.sort(key=lambda row: (row.stability, _eligible(row.train), row.train.trades), reverse=True)
    return rows


# --------------------------------------------------------------------------- the protocol


@dataclass(slots=True)
class Evaluated:
    """A named configuration with its train and validation metrics."""

    name: str
    overrides: dict[str, Any]
    train: Metrics
    validation: Metrics
    overfit: bool = False


@dataclass(slots=True)
class TimeframeReport:
    """Everything the report needs for one candle timeframe."""

    timeframe: int
    baseline: Evaluated
    ablation: list[Evaluated]
    best_flags: tuple[str, ...]
    combined: Evaluated
    entry_sweep: list[SweepRow]
    exit_sweep: list[SweepRow]
    sweep_checked: list[Evaluated]
    chosen: Evaluated
    walk_forward: list[dict[str, Any]]
    walk_forward_oos: Metrics | None
    sensitivity: list[Evaluated]
    final_train: BacktestResult | None = None
    final_validation: BacktestResult | None = None
    final_test: BacktestResult | None = None
    final_test_metrics: Metrics | None = None
    no_cap_train_val: Metrics | None = None
    with_cap_train_val: Metrics | None = None
    verdict: str = ""
    verdict_reason: str = ""


def is_overfit(train: Metrics, validation: Metrics, ratio: Decimal) -> bool:
    """Validation much worse than train: composite below ``ratio`` x train, or a sign flip."""
    if train.composite <= 0:
        return False
    return validation.composite < train.composite * ratio or (train.expectancy_r > 0 >= validation.expectancy_r)


def _evaluate(runner: Runner, split: Split, timeframe: int, name: str, overrides: dict[str, Any]) -> Evaluated:
    key = _key(overrides)
    train, validation = runner.metrics([(timeframe, key, runner.span(split.train)), (timeframe, key, runner.span(split.validation))])
    return Evaluated(name, overrides, train, validation, is_overfit(train, validation, runner.base.experiments.overfit_ratio))


def run_timeframe(runner: Runner, split: Split, timeframe: int, log: Log) -> TimeframeReport:
    """Baseline, ablation, sweeps and walk-forward for one timeframe (test set untouched)."""
    config = runner.base
    off = {f"order_flow.{flag}": False for flag in ORDER_FLOW_FLAGS}
    log(f"[{timeframe}s] baseline and ablation")
    baseline = _evaluate(runner, split, timeframe, "baseline (all order-flow filters off)", off)
    ablation = [_evaluate(runner, split, timeframe, f"+ {flag}", {**off, f"order_flow.{flag}": True}) for flag in ORDER_FLOW_FLAGS]
    best = tuple(row.name[2:] for row in ablation
                 if row.train.trades >= MIN_TRADES and row.train.composite > baseline.train.composite)
    flags = {**off, **{f"order_flow.{flag}": True for flag in best}}
    combined = _evaluate(runner, split, timeframe, "best combination: " + (", ".join(best) or "none (no single filter helped on train)"), flags)
    log(f"[{timeframe}s] entry sweep")
    e_names, e_values = entry_grid(config)
    entry_rows = sweep(runner, timeframe, flags, e_names, e_values, split.train)
    entry_pick = entry_rows[0].overrides
    log(f"[{timeframe}s] exit sweep")
    x_names, x_values = exit_grid(config)
    exit_rows = sweep(runner, timeframe, {**flags, **entry_pick}, x_names, x_values, split.train)
    chosen_overrides = {**flags, **entry_pick, **exit_rows[0].overrides}
    checked = [_evaluate(runner, split, timeframe, "chosen (most stable region)", chosen_overrides)]
    by_raw = sorted(entry_rows, key=lambda row: _eligible(row.train), reverse=True)[:3]
    for rank, row in enumerate(by_raw, 1):
        checked.append(_evaluate(runner, split, timeframe, f"entry sweep peak #{rank} (by train composite)", {**flags, **row.overrides, **exit_rows[0].overrides}))
    log(f"[{timeframe}s] walk-forward")
    windows, oos = walk_forward(runner, split, timeframe, flags, entry_pick, exit_rows[0].overrides, log)
    log(f"[{timeframe}s] rule sensitivity")
    sensitivity = rule_sensitivity(runner, split, timeframe, off)
    return TimeframeReport(
        timeframe=timeframe, baseline=baseline, ablation=ablation, best_flags=best, combined=combined,
        entry_sweep=entry_rows, exit_sweep=exit_rows, sweep_checked=checked, chosen=checked[0],
        walk_forward=windows, walk_forward_oos=oos, sensitivity=sensitivity,
    )


def rule_sensitivity(runner: Runner, split: Split, timeframe: int, off: dict[str, Any]) -> list[Evaluated]:
    """How much each strict price-action rule costs: the baseline with one rule relaxed at a time.

    Shown for information only (train and validation); nothing here feeds the chosen configuration.
    """
    base = runner.base
    zero = Decimal("0")
    variants: list[tuple[str, dict[str, Any]]] = [
        ("baseline as configured", {}),
        (f"premium zone {base.setup.premium_zone_min} -> 0.30 of the range", {"setup.premium_zone_min": Decimal("0.30")}),
        ("premium zone off (entry anywhere inside the range)", {"setup.premium_zone_min": zero}),
        (f"against-move cancel {base.trigger.against_cancel_ticks} -> {base.trigger.against_cancel_ticks * 2} ticks",
         {"trigger.against_cancel_ticks": base.trigger.against_cancel_ticks * 2}),
        ("pullback may trade past the reference candle's far side", {"setup.require_pullback_hold": False}),
        ("momentum without the CVD slope", {"momentum.use_cvd_slope": False}),
    ]
    return [_evaluate(runner, split, timeframe, name, {**off, **extra}) for name, extra in variants]


def walk_forward(
    runner: Runner, split: Split, timeframe: int, flags: dict[str, Any], entry_pick: dict[str, Any],
    exit_pick: dict[str, Any], log: Log,
) -> tuple[list[dict[str, Any]], Metrics | None]:
    """Rolling train -> next-period test over train + validation, re-choosing entry timing each window.

    The window grid is ``min_wait_sec x min_move_ticks`` around the chosen configuration (the
    other entry and exit values stay at the chosen ones) to keep the run affordable.
    """
    config = runner.base
    days = list(split.train) + list(split.validation)
    train_n, test_n = config.experiments.walk_forward_train_days, config.experiments.walk_forward_test_days
    names = ["trigger.min_wait_sec", "trigger.min_move_ticks"]
    values = [list(config.experiments.sweep_entry["min_wait_sec"]), list(config.experiments.sweep_entry["min_move_ticks"])]
    fixed = {**flags, **{k: v for k, v in entry_pick.items() if k not in names}, **exit_pick}
    windows: list[dict[str, Any]] = []
    oos_trades, oos_days = [], []
    start = 0
    while start + train_n + test_n <= len(days):
        train_days = days[start : start + train_n]
        test_days = days[start + train_n : start + train_n + test_n]
        rows = sweep(runner, timeframe, fixed, names, values, train_days)
        pick = {**fixed, **rows[0].overrides}
        result = run_backtest(test_days, timeframe, config.with_values(**pick))
        metrics = result_metrics(result)
        oos_trades.extend(result.trades)
        oos_days.extend(result.days)
        windows.append({
            "train": f"{train_days[0].day} to {train_days[-1].day}",
            "test_span": f"{test_days[0].day} to {test_days[-1].day}",
            "picked": {k: rows[0].overrides[k] for k in names},
            "train_composite": rows[0].train.composite, "test_metrics": metrics,
        })
        start += test_n
    if not windows:
        log(f"[{timeframe}s] not enough days for a walk-forward window")
        return windows, None
    return windows, compute_metrics(oos_trades, oos_days)


def finalize(runner: Runner, split: Split, reports: list[TimeframeReport], log: Log) -> None:
    """Run each timeframe's chosen configuration on train and validation, then the test set once."""
    config = runner.base
    for report in reports:
        chosen = config.with_values(**report.chosen.overrides)
        report.final_train = run_backtest(split.train, report.timeframe, chosen, record_decisions=True)
        report.final_validation = run_backtest(split.validation, report.timeframe, chosen, record_decisions=True)
        both = list(split.train) + list(split.validation)
        report.with_cap_train_val = result_metrics(run_backtest(both, report.timeframe, chosen))
        no_cap = chosen.with_values(**{"daily.cap_third_after_two_wins": False})
        report.no_cap_train_val = result_metrics(run_backtest(both, report.timeframe, no_cap))
    log("opening the sealed test set (once)")
    test_days = split.test.consume()
    for report in reports:
        chosen = config.with_values(**report.chosen.overrides)
        report.final_test = run_backtest(test_days, report.timeframe, chosen, record_decisions=True)
        report.final_test_metrics = result_metrics(report.final_test)
        report.verdict, report.verdict_reason = verdict(report)


def verdict(report: TimeframeReport) -> tuple[str, str]:
    """Plain-language verdict from validation, walk-forward and test evidence."""
    test = report.final_test_metrics
    val = report.chosen.validation
    oos = report.walk_forward_oos
    if test is None:
        return "inconclusive", "the test set was not run"
    reasons = [
        f"test: {test.trades} trades, expectancy {test.expectancy_r}R, PF {test.profit_factor}",
        f"validation: expectancy {val.expectancy_r}R, PF {val.profit_factor}",
    ]
    if oos is not None:
        reasons.append(f"walk-forward out-of-sample: {oos.trades} trades, expectancy {oos.expectancy_r}R")
    if test.trades < 30 or val.trades < 20:
        return "inconclusive", "too few trades to tell; " + "; ".join(reasons)
    positives = [test.expectancy_r > 0 and test.profit_factor > Decimal("1.1"), val.expectancy_r > 0]
    if oos is not None:
        positives.append(oos.expectancy_r > 0)
    if all(positives) and not report.chosen.overfit:
        return "edge", "positive on every out-of-sample check; " + "; ".join(reasons)
    if not any(positives):
        return "no edge", "negative on every out-of-sample check; " + "; ".join(reasons)
    return "inconclusive", "out-of-sample checks disagree; " + "; ".join(reasons)
