"""End to end on a few synthetic days: protocol, sealed test set, Markdown and HTML report."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from app.discovery.splits import HoldoutAlreadyConsumedError
from app.strategy.momentum_pullback.config import StrategyConfig
from app.strategy.momentum_pullback.experiments import Runner, finalize, run_timeframe, split_days
from app.strategy.momentum_pullback.report import ReportMeta, write_report
from app.strategy.momentum_pullback.synthetic import synthetic_day

TINY = StrategyConfig().with_values(**{
    "experiments.walk_forward_train_days": 4, "experiments.walk_forward_test_days": 2, "experiments.workers": 1,
    "experiments.sweep_entry": {"min_wait_sec": [8, 10], "max_wait_sec": [45], "min_move_ticks": [2, 4], "pullback_fill": [["0.30", "0.70"]]},
    "experiments.sweep_exit": {"trail_activation_r": ["1.0"], "trail_interval_sec": [5, 0], "trail_buffer_ticks": [2], "exit_mode": ["trail", "candle_renew"]},
    "setup.premium_zone_min": Decimal("0.2"), "report.sample_trades": 4,
})


def test_full_protocol_writes_every_report_section(tmp_path: Path) -> None:
    """Baseline, ablation, sweeps, walk-forward, sensitivity, one test-set read, and both report files."""
    days = [synthetic_day(date(2026, 6, 1) + timedelta(days=i), TINY.session, TINY.order_flow, seed=50 + i) for i in range(10)]
    split = split_days(days, TINY.experiments.split)
    runner = Runner(list(split.train) + list(split.validation), TINY, workers=1)
    reports = [run_timeframe(runner, split, tf, log=lambda _: None) for tf in TINY.timeframes]
    finalize(runner, split, reports, log=lambda _: None)
    with pytest.raises(HoldoutAlreadyConsumedError):
        split.test.consume()
    for report in reports:
        assert report.final_test is not None and report.verdict in ("edge", "no edge", "inconclusive")
        assert len(report.ablation) == 6 and report.sensitivity
        assert report.walk_forward, "at least one walk-forward window"
    meta = ReportMeta(source="synthetic", first_day="2026-06-01", last_day="2026-06-10", day_count=10,
                      split_days=(6, 2, 2), split_spans=("a", "b", "c"), command="python -m tools.momentum_pullback_backtest run --synthetic")
    md, page = write_report(reports, meta, TINY, days, tmp_path, "test")
    text = md.read_text(encoding="utf-8")
    for heading in ("Data and method", "1-minute candles: verdict", "3-minute candles: verdict", "baseline and order-flow ablation",
                    "what each strict rule costs", "by sub-session and by side", "skips, daily rules", "parameter sweep",
                    "walk-forward", "sample trades", "Assumptions not fixed by the task"):
        assert heading in text, heading
    assert "Synthetic data" in text and "python -m tools.momentum_pullback_backtest run" in text
    html = page.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "<svg" in html and 'name="claude:search"' in html
    assert (tmp_path / "momentum_pullback_test" / "60s_equity.svg").is_file()
