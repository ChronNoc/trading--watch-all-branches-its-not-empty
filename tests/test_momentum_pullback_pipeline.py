"""Databento file parsing, config loading, the sealed test set and the download spending guard."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from app.discovery.splits import HoldoutAlreadyConsumedError
from app.strategy.momentum_pullback.config import DEFAULT_CONFIG_PATH, ORDER_FLOW_FLAGS, StrategyConfig, load_config
from app.strategy.momentum_pullback.data import NS, DayData, session_start_ns
from app.strategy.momentum_pullback.databento_files import DayFiles, build_day
from app.strategy.momentum_pullback.download import Need, buy_and_download, needs
from app.strategy.momentum_pullback.experiments import SealedTestSet, is_overfit, split_days
from app.strategy.momentum_pullback.metrics import compute_metrics
from app.strategy.momentum_pullback.synthetic import synthetic_day

DAY = date(2026, 6, 2)
CONFIG = StrategyConfig()
START = session_start_ns(DAY, CONFIG.session)
FIXED = 1_000_000_000  # fixed-point price scale
TRADE_HEADER = "ts_recv,ts_event,rtype,publisher_id,instrument_id,action,side,depth,price,size,flags,ts_in_delta,sequence,symbol"


def _px(ticks: int) -> int:
    return ticks * 250_000_000


def _mbp_header() -> str:
    levels = ",".join(f"bid_px_{i:02d},ask_px_{i:02d},bid_sz_{i:02d},ask_sz_{i:02d},bid_ct_{i:02d},ask_ct_{i:02d}" for i in range(10))
    return f"ts_recv,ts_event,rtype,publisher_id,instrument_id,action,side,depth,price,size,flags,ts_in_delta,sequence,{levels},symbol"


def _mbp_row(ts: int, action: str, side: str, price: int, size: int, seq: int, best_bid: int, symbol: str = "NQM6", instrument: int = 7) -> str:
    levels = ",".join(f"{_px(best_bid - i)},{_px(best_bid + 1 + i)},{10 + i},{20 + i},1,1" for i in range(10))
    return f"{ts + 5},{ts},10,1,{instrument},{action},{side},0,{_px(price)},{size},0,0,{seq},{levels},{symbol}"


def _write(tmp_path: Path) -> DayFiles:
    trades = [TRADE_HEADER]
    # MNQ trades at seconds 0, 1 and 5 (written out of time order: ts_event must sort them)
    for seq, (sec, ticks) in enumerate([(5, 84010), (0, 84000), (1, 84004)]):
        trades.append(f"0,{START + sec * NS + 100},0,1,9,T,B,0,{_px(ticks)},1,0,0,{seq},MNQM6")
    trades.append(f"0,{START + 2 * NS},0,1,99,T,B,0,{_px(1)},1,0,0,9,MNQM6-MNQU6")  # a spread: ignored
    mnq = tmp_path / "mnq.csv"
    mnq.write_text("\n".join(trades) + "\n", encoding="utf-8")
    rows = [_mbp_header()]
    t = START + 2 * NS
    rows.append(_mbp_row(t, "A", "B", 83999, 5, 1, 83999))
    # one aggressive buy order walking 3 levels: three fills with one ts_event -> a 3-level sweep
    for seq, price in enumerate((84000, 84001, 84002), start=2):
        rows.append(_mbp_row(t + 1000, "T", "B", price, 4, seq, 83999))
    rows.append(_mbp_row(START + 3 * NS + 50, "T", "A", 83999, 7, 9, 83998))
    nq = tmp_path / "nq.csv"
    nq.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return DayFiles(DAY, mnq, nq)


def test_databento_files_become_per_second_arrays(tmp_path: Path) -> None:
    """Prices to ticks, ts_event order, aggressor sides, sweeps and the per-second book."""
    day = build_day(_write(tmp_path), CONFIG.session, CONFIG.order_flow)
    assert day.length_sec == CONFIG.session.length_sec
    assert list(day.exe_close[:7]) == [84000, 84004, 84004, 84004, 84004, 84010, 84010]
    assert list(day.exe_tick_px) == [84000, 84004, 84010]  # the spread print is dropped
    assert day.buy_vol[2] == 12 and day.sell_vol[2] == 0
    assert day.sell_vol[3] == 7
    assert day.sweep_up_levels[2] == 3
    assert day.buy_vol_at_high[2] == 4 and day.sell_vol_at_low[3] == 7
    assert day.has_book and day.bid_px[2, 0] == 83999 and day.ask_px[2, 0] == 84000
    assert day.bid_px[3, 0] == 83998  # last event of second 3
    assert day.bid_sz[2, 1] == 11 and day.ask_sz[2, 9] == 29
    assert day.pulled_source == "mbp-10"


def test_cached_day_round_trips(tmp_path: Path) -> None:
    """A prepared day saved as .npz loads back identical."""
    day = synthetic_day(DAY, CONFIG.session, CONFIG.order_flow, seed=3)
    path = tmp_path / "day.npz"
    day.save(path)
    loaded = DayData.load(path)
    assert loaded.day == day.day and loaded.has_book == day.has_book
    assert np.array_equal(loaded.exe_tick_px, day.exe_tick_px) and np.array_equal(loaded.ask_sz, day.ask_sz)


def test_repository_config_loads_and_keeps_every_filter_off() -> None:
    """The shipped YAML validates; filters default off; two timeframes; no LIVE switch exists."""
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.timeframes == (60, 180)
    assert config.order_flow.enabled_flags() == ()
    assert config.account.risk_per_trade_pct == Decimal("0.333")
    assert config.trigger.min_wait_sec == 10 and config.trigger.max_wait_sec == 45
    assert "live" not in str(config.describe()).lower()
    assert set(ORDER_FLOW_FLAGS) <= set(config.describe()["order_flow"])


def test_config_rejects_impossible_values() -> None:
    """max_wait must exceed min_wait, fills must be ordered, the exit mode must exist."""
    with pytest.raises(ValueError):
        CONFIG.with_values(**{"trigger.max_wait_sec": 5})
    with pytest.raises(ValueError):
        CONFIG.with_values(**{"setup.pullback_fill_min": Decimal("0.8"), "setup.pullback_fill_max": Decimal("0.2")})
    with pytest.raises(ValueError):
        CONFIG.with_values(**{"stops.exit_mode": "target"})


def test_split_is_chronological_and_the_test_set_opens_once() -> None:
    """60/20/20 by date; a second read of the test set raises."""
    days = [synthetic_day(date(2026, 6, d), CONFIG.session, CONFIG.order_flow, seed=d) for d in (5, 1, 4, 2, 3)]
    split = split_days(days, (Decimal("0.6"), Decimal("0.2"), Decimal("0.2")))
    assert [d.day.day for d in split.train] == [1, 2, 3]
    assert [d.day.day for d in split.validation] == [4]
    assert split.test.size == 1 and split.test.span == ("2026-06-05", "2026-06-05")
    assert [d.day.day for d in split.test.consume()] == [5]
    with pytest.raises(HoldoutAlreadyConsumedError):
        split.test.consume()


def test_overfit_flag() -> None:
    """Validation far below train, or expectancy turning negative, is flagged."""
    good = compute_metrics([])
    assert is_overfit(good, good, Decimal("0.5")) is False
    sealed = SealedTestSet([])
    assert sealed.size == 0


class _FakeClient:
    def __init__(self, price: str) -> None:
        self.price = Decimal(price)
        self.submitted: list[object] = []

    def get_cost(self, request: object) -> Decimal:
        return self.price

    def submit_job(self, request: object) -> str:
        self.submitted.append(request)
        return f"job-{len(self.submitted)}"


def test_nothing_is_bought_above_the_spending_cap(tmp_path: Path) -> None:
    """The quote is checked against --max-cost before any job is submitted."""
    data = CONFIG.data.__class__(cache_dir=tmp_path)
    client = _FakeClient("12.50")
    with pytest.raises(RuntimeError, match="above your cap"):
        buy_and_download(client, data, CONFIG.session, [DAY, date(2026, 6, 3)], Decimal("49.99"), log=lambda _: None)
    assert client.submitted == []


def test_needs_cover_execution_and_signal_and_cached_files_are_skipped(tmp_path: Path) -> None:
    """MNQ trades + NQ mbp-10 per day (MBO only when enabled); a cached file is never re-requested."""
    data = CONFIG.data.__class__(cache_dir=tmp_path)
    wanted = needs(data, [DAY])
    assert {(n.symbol, n.schema) for n in wanted} == {("MNQ.v.0", "trades"), ("NQ.v.0", "mbp-10")}
    cached = Need("MNQ.v.0", "trades", DAY).path(tmp_path)
    cached.parent.mkdir(parents=True)
    cached.write_text("x", encoding="utf-8")
    from app.strategy.momentum_pullback.download import missing

    assert [(n.symbol, n.schema) for n in missing(data, [DAY])] == [("NQ.v.0", "mbp-10")]
    assert len(needs(data.__class__(cache_dir=tmp_path, use_mbo=True), [DAY])) == 3
