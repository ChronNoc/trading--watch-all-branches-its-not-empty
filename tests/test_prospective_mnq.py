"""Prospective research enrollment and calculations using only artificial minute bars."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from app.research.slow_rules import prereg, prospective, service
from tests.test_slow_rules import flat, session


def test_study_waits_for_a_pass_and_uses_new_scheduled_dates(tmp_path: Path) -> None:
    paths = service.Paths(tmp_path / "data" / "raw")
    now = datetime(2026, 11, 25, tzinfo=UTC)
    assert prospective.update(paths, now) == "awaiting official verdict"
    service._write_json(paths.official, {"passed": [], "historical_cutoffs": {}})
    assert prospective.update(paths, now) == "closed"
    service._write_json(paths.official, {"passed": ["R1"], "generated_utc": now.isoformat(),
                        "historical_cutoffs": {"NQ": "2026-11-23", "ES": "2026-11-24"}})
    assert prospective.update(paths, now) == "collecting"
    enrollment = service._read_json(paths.research_root / "prospective_mnq" / "enrollment.json")
    assert len(enrollment["dates"]) == len(set(enrollment["dates"])) == prospective.SESSIONS
    assert enrollment["dates"][0] > "2026-11-24"
    assert not (paths.report_root / "prospective_mnq" / "final.json").exists()


def test_break_needs_a_completed_minute_and_uses_next_open() -> None:
    prices = np.full(390, 102.)
    prices[0:5] = [100, 100, 101, 101, 102]
    sample = session(date(2026, 12, 1), prices)
    assert prospective._confirmed_break(sample) == []
    prices[15:] = 104
    sample = session(sample.day, prices)
    trade, = prospective._confirmed_break(sample)
    assert trade.entry_index == 16 and trade.direction == 1


def test_each_variant_has_all_days_and_keeps_unknown_announcements_visible() -> None:
    days = [date(2026, 12, 1), date(2026, 12, 2)]
    data = [session(days[0], flat(100)), session(days[1], np.linspace(100, 102, 390))]
    with pytest.raises(ValueError, match="incomplete cohort"):
        prospective.score(data[:1], days, {})
    result = prospective.score(data, days, {str(days[1]): {"scheduled": True, "known_at": "2026-12-02T16:00:00Z"}})
    assert set(result) == set(prospective.VARIANTS)
    for row in result.values():
        assert [d["day"] for d in row["daily"]] == list(map(str, days))
        assert Decimal(row["stressed_net_usd"]) == Decimal(row["net_usd"]) - row["trades"]
        assert "announcement_unknown" in row["group_net_usd"]
    with pytest.raises(ValueError, match="sealed"):
        prospective.score([session(min(prereg.HOLDOUT_DATES), flat(100)), *data], days, {})
