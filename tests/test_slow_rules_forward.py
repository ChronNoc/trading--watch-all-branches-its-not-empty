"""The slow rules running by themselves: recordings to bars, the forward ledger, the service.

Recordings are written as the real recorder lays them out (a manifest, trades in parquet).
A live delayed recording is stamped 15 minutes late and must come out at market time; a
Databento day is preferred to a live one; the official verdict is written once.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app.research.slow_rules import forward, prereg, service
from app.research.slow_rules.bars import NEW_YORK, NS, MinuteBars, write_store
from app.research.slow_rules.local_bars import LocalDays, local_session
from app.research.slow_rules.calendar import expected_minutes

DELAY_NS = 900 * NS


def _minute_ns(day: date, minute: int) -> int:
    opening = datetime(day.year, day.month, day.day, 9, 30, tzinfo=NEW_YORK).astimezone(UTC)
    return int(opening.timestamp()) * NS + minute * 60 * NS


def write_recording(raw: Path, day: date, prices: object, *, live: bool = False, minutes: int = 390,
                    name: str | None = None, finished: bool = True) -> Path:
    """One session folder holding a trade at second 10 of each of the first ``minutes`` RTH minutes."""
    values = np.asarray(prices, np.float64)
    shift = DELAY_NS if live else 0
    stamps = [_minute_ns(day, minute) + 10 * NS + shift for minute in range(minutes)]
    folder = raw / day.isoformat() / (name or (f"session_{day:%Y%m%d}T143000Z" + ("" if live else "__databento")))
    folder.mkdir(parents=True)
    pq.write_table(pa.table({
        "timestamp_ns": pa.array(stamps, pa.int64()),
        "price": [f"{values[minute]:.2f}" for minute in range(minutes)],
        "size": ["1"] * minutes,
        "aggressor_side": ["buy"] * minutes,
        "instrument": ["MNQZ6"] * minutes,
        "sequence_id": list(range(minutes)),
    }), folder / "trades.parquet")
    start = datetime.fromtimestamp((stamps[0] - 60 * NS) / NS, tz=UTC)
    end = datetime.fromtimestamp((stamps[-1] + 60 * NS) / NS, tz=UTC)
    manifest: dict[str, object] = {
        "session_id": folder.name, "synthetic": False, "clean_shutdown": True,
        "continuity_status": "continuous", "utc_start": start.isoformat(),
        "utc_end": end.isoformat() if finished else None,
        "event_counts": {"depth_updates": 10, "trades": minutes},
    }
    if live:
        manifest.update({"provenance": "REAL_DELAYED", "is_delayed": True, "data_delay_minutes": 15,
                         "source_mode": "delayed"})
    else:
        manifest.update({"provenance": "REAL_REPLAY", "source_mode": "replay", "data_delay_minutes": 0,
                         "import_source": {"file": "glbx-mdp3.mbp-10.csv.zst", "quality_verified": True}})
    (folder / "session_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def up_day(level: float = 100.0) -> np.ndarray:
    """Up from the previous close (100) by 15:30, then up again at 15:45."""
    prices = np.full(390, level + 5.0)
    prices[375:] = level + 10.0
    return prices


AFTER_CLOSE = datetime(2026, 11, 19, 3, 0, tzinfo=UTC)


# --- recordings to bars ----------------------------------------------------------------------


def test_a_delayed_live_recording_comes_out_at_market_time(tmp_path: Path) -> None:
    day = date(2026, 11, 17)
    write_recording(tmp_path, day, up_day(), live=True)
    session, source = local_session(tmp_path, day, now_ns=int(AFTER_CLOSE.timestamp()) * NS)
    assert session is not None and session.minutes_present == 390        # unshifted, 09:30-09:44 would be empty
    assert session.close[375] == 110.0 and session.close[374] == 105.0     # 15:45 is 15:45, not 16:00
    assert "shifted back 15 min" in source


def test_a_databento_day_is_preferred_to_a_live_recording_of_it(tmp_path: Path) -> None:
    day = date(2026, 11, 17)
    write_recording(tmp_path, day, np.full(390, 50.0), live=True)
    write_recording(tmp_path, day, up_day())
    session, source = local_session(tmp_path, day, now_ns=int(AFTER_CLOSE.timestamp()) * NS)
    assert source == "databento" and session is not None and session.close[0] == 105.0


def test_finished_days_are_cached_and_a_day_still_recording_is_not(tmp_path: Path) -> None:
    raw, cache = tmp_path / "raw", tmp_path / "cache" / "MNQ.local.parquet"
    write_recording(raw, date(2026, 11, 16), np.full(390, 100.0))
    write_recording(raw, date(2026, 11, 17), up_day(), live=True, finished=False)
    now = int(AFTER_CLOSE.timestamp()) * NS
    first = LocalDays(raw, cache, now_ns=now)
    for day in first.days():
        first.get(day)
    first.save()
    index = json.loads(cache.with_name("MNQ.local.days.json").read_text(encoding="utf-8"))
    assert list(index) == ["2026-11-16"]
    again = LocalDays(raw, cache, now_ns=now)
    assert date(2026, 11, 16) in again._cached


# --- the forward ledger ----------------------------------------------------------------------


def test_each_settled_forward_day_gets_one_row_per_rule_once(tmp_path: Path) -> None:
    raw, ledger = tmp_path / "raw", tmp_path / "forward.jsonl"
    write_recording(raw, date(2026, 11, 16), np.full(390, 100.0))         # before the record starts: history
    write_recording(raw, date(2026, 11, 17), up_day(), live=True)
    rows = forward.update(raw, ledger, now=AFTER_CLOSE)
    assert [row["rule"] for row in rows] == list(prereg.RULES)
    assert {row["day"] for row in rows} == {"2026-11-17"}
    r1 = next(row for row in rows if row["rule"] == "R1")
    assert r1["status"] == "traded" and r1["trades"][0]["direction"] == "long"
    assert r1["trades"][0]["entry_time"] == "15:30" and r1["trades"][0]["exit_time"] == "15:59"
    assert r1["net_points"] == pytest.approx(5.0 - prereg.COST_POINTS["NQ"])
    assert r1["net_usd_per_mnq"] == pytest.approx((5.0 - 1.12) * 2.0)
    assert r1["approved"] is False                                      # no official verdict yet
    assert forward.update(raw, ledger, now=AFTER_CLOSE) == []           # never twice
    summary = forward.summary(ledger)
    assert summary["R1"]["days"] == 1 and summary["R1"]["traded"] == 1


def test_a_day_is_not_judged_before_its_delayed_close_has_arrived(tmp_path: Path) -> None:
    raw, ledger = tmp_path / "raw", tmp_path / "forward.jsonl"
    write_recording(raw, date(2026, 11, 17), up_day(), live=True)
    too_soon = datetime(2026, 11, 17, 21, 20, tzinfo=UTC)              # 16:20 New York: delayed close not settled
    assert forward.update(raw, ledger, now=too_soon) == []
    assert forward.due_days(raw, ledger, now=too_soon) == []
    assert forward.due_days(raw, ledger, now=AFTER_CLOSE) == [date(2026, 11, 17)]


def test_an_incomplete_recording_is_recorded_as_such_not_traded(tmp_path: Path) -> None:
    raw, ledger = tmp_path / "raw", tmp_path / "forward.jsonl"
    write_recording(raw, date(2026, 11, 17), up_day(), live=True, minutes=200)
    (row,) = forward.update(raw, ledger, now=AFTER_CLOSE)
    assert row["status"] == "incomplete_recording" and row["minutes"] == 200


def test_days_before_the_preregistration_are_history_not_forward_days(tmp_path: Path) -> None:
    raw, ledger = tmp_path / "raw", tmp_path / "forward.jsonl"
    write_recording(raw, date(2026, 11, 13), np.full(390, 100.0))
    write_recording(raw, date(2026, 11, 16), up_day())
    assert forward.update(raw, ledger, now=AFTER_CLOSE) == []


# --- the service -----------------------------------------------------------------------------


def _store(path: Path, days: int, *, start: date = date(2016, 1, 4)) -> None:
    rng = np.random.default_rng(len(str(path)))
    stamps, closes = [], []
    day, made, level = start, 0, 1000.0
    while made < days:
        minutes = expected_minutes(day)
        if minutes:
            path_ = level * np.exp(np.cumsum(rng.normal(0, 0.0006, minutes)))
            stamps += [_minute_ns(day, minute) for minute in range(minutes)]
            closes += list(path_)
            level = float(path_[-1])
            made += 1
        day += timedelta(days=1)
    closes_array = np.asarray(closes)
    write_store(path, MinuteBars.of(stamps, closes_array, closes_array, closes_array, closes_array,
                                    np.full(closes_array.size, 10.0), np.full(closes_array.size, 3)))


def test_the_test_runs_when_bars_change_and_says_when_history_is_short(tmp_path: Path) -> None:
    paths = service.Paths(tmp_path / "data" / "raw")
    assert service.run_test(paths) is None and not service.test_due(paths)
    _store(paths.store("NQ"), 60)
    _store(paths.store("ES"), 60)
    assert service.test_due(paths)
    result = service.run_test(paths)
    assert result is not None and not result["coverage"]["enough"]
    assert not paths.official.exists() and not service.test_due(paths)
    last = json.loads(paths.last_test.read_text(encoding="utf-8"))
    assert last["coverage_enough"] is False and "Not enough history yet" in last["summary"]


def test_the_first_run_with_enough_history_is_official_and_never_overwritten(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prereg, "MIN_SESSIONS_EACH_SIDE", 100)
    monkeypatch.setattr(prereg, "DATA_START", date(2017, 6, 1))
    monkeypatch.setattr(prereg, "NULL_DRAWS", 500)
    paths = service.Paths(tmp_path / "data" / "raw")
    _store(paths.store("NQ"), 600, start=date(2017, 6, 1))
    _store(paths.store("ES"), 600, start=date(2017, 6, 1))
    from app.importers import databento_bars
    from app.research.slow_rules.bars import read_store, sessions
    end = sessions(read_store(paths.store("NQ")))[-1].day + timedelta(days=1)
    evidence = [{"symbol": symbol, "start": "2017-06-01", "end": end.isoformat(), "coverage_version": 1, "imported": True,
                 "coverage_start": "2017-06-01", "coverage_end_exclusive": end.isoformat(), "schema": "ohlcv-1m",
                 "study_last_full_day": (end - timedelta(days=1)).isoformat(), "files": [{"sha256": "a" * 64}]}
                for symbol in prereg.SYMBOLS.values()]
    monkeypatch.setattr(databento_bars, "read_bars_ledger", lambda root: evidence)
    first = service.run_test(paths, now=datetime(2026, 11, 20, tzinfo=UTC))
    assert first is not None and first["coverage"]["enough"] and paths.official.exists()
    official = json.loads(paths.official.read_text(encoding="utf-8"))
    assert official["official"] is True and official["prereg_sha256"] == prereg.PINNED_SHA256
    _store(paths.store("NQ"), 610, start=date(2017, 6, 1))                # new bars: a monitoring run
    service.run_test(paths, now=datetime(2026, 11, 21, tzinfo=UTC))
    assert json.loads(paths.official.read_text(encoding="utf-8"))["generated_utc"] == official["generated_utc"]
    assert service.approved_rules(paths) == official["passed"]


def test_the_worker_does_what_is_due_and_the_status_says_it(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    write_recording(raw, date(2026, 11, 16), np.full(390, 100.0))
    write_recording(raw, date(2026, 11, 17), up_day(), live=True)
    paths = service.Paths(raw)
    assert service.work_due(paths, now=AFTER_CLOSE)
    done = service.run(paths, now=AFTER_CLOSE)
    assert done["forward_rows"] == len(prereg.RULES) and "test" not in done
    status = service.status(raw)
    assert status["bars"] == {"NQ": False, "ES": False} and status["official"] is None
    assert status["forward"]["R1"]["traded"] == 1


def test_ensure_never_starts_beside_the_import_pipeline_runner(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "data" / "raw"
    write_recording(raw, date(2026, 11, 17), up_day(), live=True)
    launched: list[object] = []
    monkeypatch.setattr(service, "_launch", launched.append)
    monkeypatch.setattr(service, "work_due", lambda paths, now=None: True)
    import app.research.import_pipeline as pipeline

    monkeypatch.setattr(pipeline, "runner_is_alive", lambda root: True)
    assert service.ensure(raw) is False and launched == []
    monkeypatch.setattr(pipeline, "runner_is_alive", lambda root: False)
    assert service.ensure(raw) is True and len(launched) == 1


# --- forward days from bought Databento bars (no Bookmap) ------------------------------------


def _bars_store(path: Path, days: dict[date, np.ndarray]) -> None:
    stamps, prices = [], []
    for day, values in sorted(days.items()):
        stamps += [_minute_ns(day, minute) for minute in range(390)]
        prices += list(values)
    array = np.asarray(prices, np.float64)
    write_store(path, MinuteBars.of(stamps, array, array, array, array, np.full(array.size, 5.0),
                                    np.full(array.size, 4242)))


def test_forward_days_come_from_bought_bars_without_any_recording(tmp_path: Path) -> None:
    raw, ledger, store = tmp_path / "raw", tmp_path / "forward.jsonl", tmp_path / "NQ.v.0.parquet"
    raw.mkdir()
    _bars_store(store, {date(2026, 11, 16): np.full(390, 100.0), date(2026, 11, 17): up_day(),
                        date(2026, 11, 18): np.full(390, 120.0)})
    rows = forward.update(raw, ledger, bar_store=store, now=AFTER_CLOSE)
    assert {row["day"] for row in rows} == {"2026-11-17", "2026-11-18"}
    r1 = next(row for row in rows if row["rule"] == "R1" and row["day"] == "2026-11-17")
    assert r1["source"] == "databento one-minute bars" and r1["status"] == "traded"
    assert r1["net_points"] == pytest.approx(5.0 - prereg.COST_POINTS["NQ"])
    assert forward.update(raw, ledger, bar_store=store, now=AFTER_CLOSE) == []


def test_the_window_can_open_with_the_bars_already_chosen(qtbot) -> None:  # noqa: ANN001
    from tools.databento_import_app import parse_args

    assert parse_args(["--bars"]).bars and not parse_args([]).bars
