"""The pre-registered slow rules: the frozen text, the bars, each rule, and the verdict.

Every rule is checked on hand-built sessions whose answer is known; the verdict is checked
end to end on synthetic years with a planted edge (it must pass) and without one (nothing
may pass). The pre-registration file itself is pinned by hash.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from app.research.slow_rules import evaluate, prereg
from app.research.slow_rules.bars import (
    NEW_YORK,
    NS,
    RTH_MINUTES,
    MinuteBars,
    Session,
    bars_from_trades,
    sessions,
)
from app.research.slow_rules.rules import DayContext, Price, rule_m1, rule_m2, rule_r1t, rule_r2

# --- helpers -------------------------------------------------------------------------------


def session(day: date, closes: object, *, opens: object = None, highs: object = None, lows: object = None,
            inst: int = 7, missing: tuple[int, ...] = ()) -> Session:
    close = np.asarray(closes, np.float64).copy()
    open_ = np.r_[close[0], close[:-1]] if opens is None else np.asarray(opens, np.float64).copy()
    high = np.maximum(open_, close) if highs is None else np.asarray(highs, np.float64).copy()
    low = np.minimum(open_, close) if lows is None else np.asarray(lows, np.float64).copy()
    instrument = np.full(RTH_MINUTES, inst, np.int64)
    for k in missing:
        instrument[k] = -1
        open_[k] = high[k] = low[k] = close[k] = np.nan
    return Session(day, open_, high, low, close, np.full(RTH_MINUTES, 10.0), instrument)


def flat(value: float) -> np.ndarray:
    return np.full(RTH_MINUTES, float(value))


def context(prev_close: float | None = 100.0, *, inst: int = 7, r1t: list[float] | None = None,
            m1: list[float] | None = None, m2: list[np.ndarray] | None = None) -> DayContext:
    prev = None if prev_close is None else Price(prev_close, RTH_MINUTES - 1, inst)
    return DayContext(prev, r1t or [], m1 or [], m2 or [])


MON, TUE = date(2026, 3, 2), date(2026, 3, 3)


# --- the frozen text -------------------------------------------------------------------------


def test_the_preregistration_is_the_frozen_version() -> None:
    assert prereg.prereg_sha256() == prereg.PINNED_SHA256
    assert prereg.verify() == prereg.PINNED_SHA256


def test_an_edited_preregistration_gives_no_verdict(tmp_path) -> None:  # noqa: ANN001
    copy = tmp_path / "prereg.md"
    copy.write_bytes(prereg.PREREGISTRATION_PATH.read_bytes() + b"\nOne more rule.\n")
    with pytest.raises(prereg.PreregistrationChanged):
        prereg.verify(copy)
    crlf = tmp_path / "crlf.md"
    crlf.write_bytes(prereg.PREREGISTRATION_PATH.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert prereg.verify(crlf) == prereg.PINNED_SHA256          # a Windows checkout is not a change


def test_the_text_names_every_rule_and_number_the_code_uses() -> None:
    text = prereg.PREREGISTRATION_PATH.read_text(encoding="utf-8")
    for needle in ("**R1,", "**R1b,", "**R1t,", "**R2,", "**M1,", "**M2,", "2026-11-04", "2026-11-17",
                   "4.48 MNQ ticks", "0.748 points", "t >= 2.5", "p x 6 <= 0.05", "20,000", "20261116",
                   "1,500 sessions", "370 of the 390", "70th", "10 R", "previous 14 days", "previous 20 days"):
        assert needle in text, needle


# --- bars and sessions -----------------------------------------------------------------------


def _utc_ns(day: date, hour: int, minute: int) -> int:
    return int(datetime(day.year, day.month, day.day, hour, minute, tzinfo=NEW_YORK).astimezone(UTC).timestamp()) * NS


@pytest.mark.parametrize("day", [date(2026, 7, 14), date(2026, 1, 14)])   # summer and winter time
def test_sessions_hold_the_new_york_regular_hours_minute_by_minute(day: date) -> None:
    stamps = [_utc_ns(day, 9, 29), _utc_ns(day, 9, 30), _utc_ns(day, 15, 59), _utc_ns(day, 16, 0)]
    bars = MinuteBars.of(stamps, [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1], [5, 5, 5, 5])
    (only,) = sessions(bars)
    assert only.day == day and only.minutes_present == 2
    assert only.close[0] == 2 and only.close[RTH_MINUTES - 1] == 3


def test_held_back_days_are_dropped_before_anything_is_computed() -> None:
    day = date(2026, 11, 5)
    bars = MinuteBars.of([_utc_ns(day, 10, 0)], [1], [1], [1], [1], [1], [5])
    assert sessions(bars, exclude=prereg.HOLDOUT_DATES) == []


def test_bars_from_trades_are_open_high_low_close_and_volume_per_minute() -> None:
    base = _utc_ns(MON, 10, 0)
    bars = bars_from_trades([base + 5 * NS, base + 1 * NS, base + 30 * NS, base + 61 * NS],
                            [101.0, 100.0, 99.0, 103.0], [1, 2, 3, 4], [9, 9, 9, 9])
    assert list(bars.ts_ns) == [base, base + 60 * NS]
    assert (bars.open[0], bars.high[0], bars.low[0], bars.close[0], bars.volume[0]) == (100.0, 101.0, 99.0, 99.0, 6.0)
    assert bars.close[1] == 103.0


# --- R1, R1b, R1t ------------------------------------------------------------------------------


def _momentum_day() -> Session:
    closes = flat(100.0)
    closes[20:] = 105.0          # by 10:00 the day is up
    closes[355:] = 110.0         # and still up at 15:30
    closes[370:] = 120.0         # the last half hour keeps going
    return session(TUE, closes)


def test_r1_follows_the_day_into_the_last_half_hour() -> None:
    runs = evaluate.run_rules([session(MON, flat(100.0)), _momentum_day()], ("R1", "R1b"))
    (trade,) = runs["R1"].days[0].trades
    assert trade.direction == 1 and trade.entry == 110.0 and trade.exit == 120.0
    assert trade.entry_index == 360 and trade.exit_index == 389
    assert runs["R1b"].days[0].trades[0].direction == 1


def test_r1_takes_no_trade_across_a_contract_roll() -> None:
    today = _momentum_day()
    rolled = Session(today.day, today.open, today.high, today.low, today.close, today.volume,
                     np.full(RTH_MINUTES, 8, np.int64))
    runs = evaluate.run_rules([session(MON, flat(100.0)), rolled], ("R1",))
    assert runs["R1"].days == []


def test_r1_needs_the_previous_session_to_be_recent() -> None:
    runs = evaluate.run_rules([session(MON - timedelta(days=7), flat(100.0)), _momentum_day()], ("R1",))
    assert runs["R1"].days == []


def test_r1t_trades_only_strong_signals_and_only_with_a_years_history() -> None:
    today = _momentum_day()                     # |s| / prev_close = 10%
    weak = [0.001] * prereg.R1T_HISTORY
    assert rule_r1t(today, context(r1t=weak))
    assert not rule_r1t(today, context(r1t=[0.5] * prereg.R1T_HISTORY))
    assert not rule_r1t(today, context(r1t=weak[:-1]))


# --- R2 ----------------------------------------------------------------------------------------


def _orb(after: list[float], *, opens_after: list[float] | None = None) -> Session:
    closes = flat(after[-1])
    closes[:5] = [100, 101, 102, 103, 104]      # a green opening candle: low 100, close 104
    closes[5:5 + len(after)] = after
    opens = np.r_[100.0, closes[:-1]]
    if opens_after is not None:
        opens[5:5 + len(opens_after)] = opens_after
    return session(TUE, closes, opens=opens)


def test_r2_stops_at_the_opening_low() -> None:
    (trade,) = rule_r2(_orb([104, 103, 102, 101, 101, 99, 99]), context())
    assert trade.direction == 1 and trade.entry == 104.0 and trade.exit == 100.0      # R = 4


def test_r2_takes_a_gap_through_the_stop_at_the_worse_open() -> None:
    (trade,) = rule_r2(_orb([104, 103, 95, 95], opens_after=[104, 104, 98, 95]), context())
    assert trade.exit == 98.0


def test_r2_takes_profit_at_ten_r() -> None:
    (trade,) = rule_r2(_orb([104, 120, 150, 150]), context())
    assert trade.exit == 144.0


def test_r2_counts_a_bar_reaching_both_as_the_stop() -> None:
    closes = _orb([104, 104]).close.copy()
    highs, lows = np.maximum(closes, np.r_[100.0, closes[:-1]]), np.minimum(closes, np.r_[100.0, closes[:-1]])
    highs[6], lows[6] = 150.0, 99.0
    (trade,) = rule_r2(session(TUE, closes, opens=np.r_[100.0, closes[:-1]], highs=highs, lows=lows), context())
    assert trade.exit == 100.0


def test_r2_flipped_trade_keeps_the_same_risk_distances() -> None:
    (trade,) = rule_r2(_orb([104, 110, 110]), context())            # long; flipped short stop 108
    assert trade.flipped_exit == 108.0 and trade.flipped_gross == pytest.approx(-(108.0 - 104.0) / 104.0)


# --- M1 and M2 ---------------------------------------------------------------------------------


def test_m1_fades_a_large_opening_move_only() -> None:
    closes = flat(100.0)
    closes[10:] = 101.0          # +1% by 09:45
    closes[120:] = 100.0         # back by 11:45
    today = session(TUE, closes)
    (trade,) = rule_m1(today, context(m1=[0.001] * prereg.M1_HISTORY))
    assert trade.direction == -1 and trade.entry == 101.0 and trade.exit == 100.0
    assert not rule_m1(today, context(m1=[0.02] * prereg.M1_HISTORY))
    assert not rule_m1(today, context(m1=[0.001] * (prereg.M1_HISTORY - 1)))


def test_m2_enters_above_the_noise_band_and_rides_to_the_close() -> None:
    closes = flat(100.0)
    closes[20:] = 101.0
    closes[200:] = 102.0
    history = [np.full(RTH_MINUTES, 0.001)] * prereg.M2_HISTORY
    trades = rule_m2(session(TUE, closes), context(m2=history))
    assert len(trades) == 1 and trades[0].direction == 1
    assert trades[0].entry_index == 30 and trades[0].entry == 101.0 and trades[0].exit == 102.0


def test_m2_exits_when_the_price_falls_back_under_its_guard() -> None:
    closes = flat(100.0)
    closes[20:] = 101.0
    closes[50:] = 100.05         # inside the band again by 10:30
    history = [np.full(RTH_MINUTES, 0.001)] * prereg.M2_HISTORY
    trades = rule_m2(session(TUE, closes), context(m2=history))
    assert len(trades) == 1 and trades[0].exit_index == 60 and trades[0].exit == pytest.approx(100.05)


def test_m2_needs_two_weeks_of_history() -> None:
    history = [np.full(RTH_MINUTES, 0.001)] * (prereg.M2_HISTORY - 1)
    assert rule_m2(session(TUE, flat(101.0)), context(m2=history)) == []


# --- the verdict -------------------------------------------------------------------------------


def _weekdays(first: date, count: int) -> list[date]:
    days, day = [], first
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def synthetic_years(seed: int, *, edge: float) -> list[Session]:
    """Random-walk days; with ``edge`` the last half hour follows the day's sign (planted R1)."""
    rng = np.random.default_rng(seed)
    out: list[Session] = []
    level = 1000.0
    for day in _weekdays(date(2016, 1, 4), 1000):
        steps = rng.normal(0.0, 0.0006, RTH_MINUTES)
        path = level * np.exp(np.cumsum(steps))
        if edge:
            sign = 1.0 if path[359] > level else -1.0
            path[360:] = path[359] * np.exp(np.cumsum(rng.normal(sign * edge, 0.0004, 30)))
        out.append(session(day, path))
        level = float(path[-1])
    return out


@pytest.fixture()
def short_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pass bar unchanged, on four synthetic years: 2016..2019 stand in for 2010..2026."""
    monkeypatch.setattr(prereg, "PERIODS", (
        ("P1", date(2016, 1, 1), date(2016, 12, 31)), ("P2", date(2017, 1, 1), date(2017, 12, 31)),
        ("P3", date(2018, 1, 1), date(2018, 12, 31)), ("P4", date(2019, 1, 1), date(9999, 12, 31))))
    monkeypatch.setattr(prereg, "MIN_SESSIONS_EACH_SIDE", 400)
    monkeypatch.setattr(prereg, "NULL_DRAWS", 2000)


def test_a_planted_edge_passes_the_preregistered_bar(short_history: None) -> None:
    result = evaluate.verdict(synthetic_years(1, edge=0.0004), synthetic_years(2, edge=0.0004))
    assert result["coverage"]["enough"]
    assert "R1" in result["passed"]
    r1 = result["rules"]["R1"]
    assert r1["status"] == "PASS" and all(r1["checks"].values())
    assert r1["nq_after_2018"]["t"] >= prereg.T_MIN


def test_a_random_walk_passes_nothing(short_history: None) -> None:
    result = evaluate.verdict(synthetic_years(3, edge=0.0), synthetic_years(4, edge=0.0))
    assert result["passed"] == []
    assert {entry["status"] for entry in result["rules"].values()} <= {"FAIL", "INSUFFICIENT_DATA"}


def test_without_enough_history_there_is_no_verdict_at_all() -> None:
    few = synthetic_years(5, edge=0.0004)[:300]
    result = evaluate.verdict(few, few)
    assert not result["coverage"]["enough"] and result["passed"] == []
    assert {entry["status"] for entry in result["rules"].values()} == {"INSUFFICIENT_DATA"}
    assert "Not enough history yet" in evaluate.plain_summary(result)


def test_the_cost_is_charged_at_todays_price_level() -> None:
    days = [session(day, flat(2000.0 if day.year < 2020 else 20000.0)) for day in _weekdays(date(2019, 6, 3), 400)]
    assert evaluate.cost_fraction(days, 1.12) == pytest.approx(1.12 / 20000.0)


def test_the_coin_flip_null_of_a_random_walk_centres_on_minus_the_cost() -> None:
    days = synthetic_years(6, edge=0.0)
    run = evaluate.run_rules(days, ("R1",))["R1"]
    observed, null95 = evaluate.sign_flip_percentile(run, 0.0, date(2016, 1, 1), date(9999, 12, 31), draws=2000)
    assert observed < null95


# --- contract identity across sources ----------------------------------------------------------


def test_the_front_contract_rolls_eight_days_before_the_third_friday() -> None:
    from app.research.slow_rules.bars import front_contract_code

    assert front_contract_code(date(2026, 12, 9)) == 202612      # Dec expires Fri 12-18; roll Thu 12-10
    assert front_contract_code(date(2026, 12, 10)) == 202703
    assert front_contract_code(date(2026, 11, 17)) == 202612
    assert front_contract_code(date(2026, 12, 31)) == 202703


def test_a_live_contract_name_and_a_continuous_label_name_the_same_month() -> None:
    from app.research.slow_rules.bars import contract_code

    day = date(2026, 11, 17)
    assert contract_code("MNQZ6", day) == contract_code("MNQ.v.0", day) == contract_code("NQZ6.CME@BMD", day) == 202612
    assert contract_code("MNQH7", day) == 202703
    assert contract_code("NQH0", date(2029, 12, 20)) == 203003
