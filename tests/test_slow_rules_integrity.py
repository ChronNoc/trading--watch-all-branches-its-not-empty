"""Synthetic regressions for historical integrity, roll guards and independent paper evidence."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from app.gui.slow_rules_view import build_slow_rules_view
from app.research.slow_rules import evaluate, forward, prereg, service
from app.research.slow_rules.bars import AMBIGUOUS_CONTRACT, MinuteBars, bars_from_trades, read_store, write_store
from app.research.slow_rules.calendar import expected_minutes
from app.research.slow_rules.integrity import check_history
from app.research.slow_rules.rules import m2_moves, rule_r2
from tests.test_slow_rules import _orb, context, flat, session
from tests.test_slow_rules_forward import AFTER_CLOSE, _bars_store, _minute_ns, up_day, write_recording


def _delivery(symbol: str, start: str, end: str, last: str) -> dict[str, object]:
    return {"job": "synthetic-" + symbol.split(".")[0], "symbol": symbol, "schema": "ohlcv-1m", "imported": True,
            "coverage_version": 1, "start": start, "end": end, "coverage_start": start,
            "coverage_end_exclusive": end, "study_last_full_day": last, "files": [{"sha256": "c" * 64}]}


def test_a_middle_repair_uses_the_full_request_cutoff_and_schedules_metadata_only_updates(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.importers import databento_bars

    day, trailing = date(2026, 11, 16), date(2026, 11, 17)
    monkeypatch.setattr(prereg, "DATA_START", day)
    paths = service.Paths(tmp_path / "data" / "raw")
    for name in prereg.SYMBOLS:
        _bars_store(paths.store(name), {day: up_day()})
    result = service.run_test(paths, now=AFTER_CLOSE)
    assert result and not result["input_integrity"]["NQ"]["verified_download_endpoint"]
    assert not service.test_due(paths)
    ledger = [_delivery(symbol, str(day), str(trailing), str(trailing)) for symbol in prereg.SYMBOLS.values()]
    databento_bars._write_bars_ledger(paths.raw_root, ledger)
    assert service.test_due(paths)
    result = service.run_test(paths, now=AFTER_CLOSE)
    assert result["historical_cutoffs"] == {"NQ": str(trailing), "ES": str(trailing)}
    assert result["input_integrity"]["NQ"]["missing_sessions"] == 1
    assert not paths.official.exists()


def test_corrupt_parquet_remains_diagnostic_and_retryable_without_an_official_write(tmp_path: Path) -> None:
    paths = service.Paths(tmp_path / "data" / "raw")
    paths.bar_root.mkdir(parents=True)
    paths.store("NQ").write_bytes(b"truncated")
    result = service.run_test(paths, now=AFTER_CLOSE)
    assert result and result["input_errors"]["NQ"] and result["state"] == "awaiting_evidence"
    assert not service.test_due(paths) and not paths.official.exists()
    assert service.run_forward(paths, now=AFTER_CLOSE) == []
    _bars_store(paths.store("NQ"), {date(2026, 11, 17): up_day()})
    assert service.test_due(paths)


def test_r2_and_m2_reject_a_roll_inside_the_prices_they_use() -> None:
    sample = _orb([104, 104, 104, 104])
    ids = sample.instrument.copy()
    ids[6:] = 8
    sample = replace(sample, instrument=ids)
    assert rule_r2(sample, context()) == []
    assert m2_moves(sample) is None


def test_one_minute_with_two_contracts_cannot_be_used_as_a_price() -> None:
    bars = bars_from_trades([0, 1], [100, 200], [1, 1], [7, 8])
    assert bars.instrument_id.tolist() == [AMBIGUOUS_CONTRACT]
    with pytest.raises(ValueError, match="conflicting instrument IDs"):
        MinuteBars.of([0, 0], [100, 200], [100, 200], [100, 200], [100, 200], [1, 1], [7, 8])


def test_calendar_accounts_for_early_closes_and_pre_rth_only_holidays() -> None:
    assert expected_minutes(date(2026, 4, 3)) == expected_minutes(date(2026, 4, 4)) == 0
    assert expected_minutes(date(2026, 11, 25)) == 390
    assert expected_minutes(date(2026, 11, 26)) == 210


def test_calendar_counts_a_complete_short_day_and_finds_a_missing_day(monkeypatch: pytest.MonkeyPatch) -> None:
    start, short = date(2026, 11, 25), date(2026, 11, 26)
    monkeypatch.setattr(prereg, "DATA_START", start)
    days = [session(start, flat(100)), session(short, flat(100), missing=tuple(range(210, 390)))]
    assert check_history(days)["ready"] and evaluate.coverage(days)["sessions"] == 2
    assert check_history(days[1:])["missing_sessions"] == 1


def test_fragments_on_both_sides_of_cutoff_cannot_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    days = [date(2017, 12, 29), date(2018, 1, 2)]
    monkeypatch.setattr(prereg, "MIN_SESSIONS_EACH_SIDE", 1)
    monkeypatch.setattr(prereg, "DATA_START", days[0])
    paths = service.Paths(tmp_path / "data" / "raw")
    for name in prereg.SYMBOLS:
        write_store(paths.store(name), MinuteBars.of([_minute_ns(d, 0) for d in days],
                    *([100, 100] for _ in range(4)), [1, 1], [7, 7]))
    result = service.run_test(paths, now=AFTER_CLOSE)
    assert result and not result["coverage"]["enough"] and not paths.official.exists()
    assert result["input_integrity"]["NQ"]["invalid_sessions"] == 2


def test_partial_ledger_retries_and_only_complete_disjoint_dates_are_certified(tmp_path: Path) -> None:
    raw, ledger, store = tmp_path / "raw", tmp_path / "ledger.jsonl", tmp_path / "NQ.v.0.parquet"
    raw.mkdir()
    first, second = date(2026, 11, 17), date(2026, 11, 18)
    _bars_store(store, {first: up_day(), second: up_day()})
    rows = forward.update(raw, ledger, bar_store=store, now=AFTER_CLOSE)
    digest = str(rows[0]["evaluator_sha256"])
    assert forward.summary(ledger, certified_after=first, evaluator_sha256=digest)["R1"]["days"] == 1
    assert forward.summary(ledger, certified_after=second, evaluator_sha256=digest)["R1"]["days"] == 0
    # Simulate a process killed in the middle of writing the last day's records.
    ledger.write_text("\n".join(json.dumps(row) for row in rows[:-2]) + "\n{", encoding="utf-8")
    assert forward.summary(ledger, certified_after=first, evaluator_sha256=digest)["R1"]["days"] == 0
    rebuilt = forward.update(raw, ledger, bar_store=store, now=AFTER_CLOSE)
    assert {row["day"] for row in rebuilt} == {second.isoformat()}
    assert forward.summary(ledger, certified_after=first, evaluator_sha256=digest)["R1"]["days"] == 1
    assert not forward.update(raw, ledger, bar_store=store, now=AFTER_CLOSE)


def test_revised_incomplete_recording_is_retried_and_bought_ids_survive(tmp_path: Path) -> None:
    raw, ledger, store = tmp_path / "raw", tmp_path / "ledger.jsonl", tmp_path / "NQ.v.0.parquet"
    day = date(2026, 11, 17)
    write_recording(raw, day, up_day(), minutes=10, live=True)
    assert forward.update(raw, ledger, now=AFTER_CLOSE)[0]["status"] == "incomplete_recording"
    _bars_store(store, {day: up_day()})
    assert forward.bought_sessions(store)[0].instrument[0] == 4242
    assert len(forward.update(raw, ledger, bar_store=store, now=AFTER_CLOSE)) == len(prereg.RULES)
    assert forward.summary(ledger)["R1"]["days"] == 1


def test_reader_excludes_sealed_parquet_dates_before_building_sessions(tmp_path: Path) -> None:
    store = tmp_path / "NQ.parquet"
    reserved = min(prereg.HOLDOUT_DATES)
    _bars_store(store, {reserved: up_day(), date(2026, 11, 17): up_day()})
    assert len(read_store(store, exclude=prereg.HOLDOUT_DATES)) == 390


def test_the_tab_displays_each_official_rules_actual_state() -> None:
    view = build_slow_rules_view({"official": {"passed": ["R1"], "rules": {
        "R1": {"status": "PASS"}, "R1b": {"status": "INSUFFICIENT_DATA"}, "M2": {"status": "FAIL"}}},
        "forward_certified": {}, "forward_cutoff": "2026-11-17"})
    status = {row.rule: row.verdict for row in view.rows}
    assert status["R1"] == "PASS" and status["R1b"] == "INSUFFICIENT DATA" and status["M2"] == "FAIL"
    assert "after 2026-11-17" in view.headline
