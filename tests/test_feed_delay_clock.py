"""Bookmap's free delayed feed: every time-of-day rule runs on the market's clock.

The feed stamps each event when it ARRIVES, 15 minutes after it happened (the CME
daily halt sits 900 s late in every live recording; the 09:30 volume jump shows up
at a stamped 09:45). These tests pin that the open, the levels, the trading day and
the governor's window all subtract the delay, that a session opened by rotation
keeps the delayed label, and that the catalog relabels the sessions recorded before
that fix.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path

from app.research.causal_context import CausalLevelTracker, NEW_YORK, trading_day_for_timestamp
from app.research.session_catalog import build_catalog
from app.risk.account_profile import lucid_flex_25k
from app.risk.lucid_governor import EntryRequest, GovernorBook, LucidGovernor, PositionAction
from app.runtime.session_rotation import RotatingRecorder

NS = 1_000_000_000
DELAY = 900 * NS


def stamp(hour: int, minute: int, second: int = 0, day: int = 9) -> int:
    """New York wall-clock time on 2026-11-09 (EST), as nanoseconds."""
    moment = datetime(2026, 11, day, hour, minute, second, tzinfo=NEW_YORK).astimezone(UTC)
    return int(moment.timestamp()) * NS


# --- the level tracker ----------------------------------------------------------------------


def test_the_open_arrives_fifteen_minutes_late_on_the_delayed_feed() -> None:
    tracker = CausalLevelTracker(feed_delay_ns=DELAY)
    assert tracker.session_open_timestamp_ns(stamp(10, 0)) == stamp(9, 45)
    assert CausalLevelTracker().session_open_timestamp_ns(stamp(10, 0)) == stamp(9, 30)


def test_prices_stamped_before_0945_are_still_overnight_on_the_delayed_feed() -> None:
    tracker = CausalLevelTracker(feed_delay_ns=DELAY)
    tracker.observe(stamp(9, 40), D("100"))      # market 09:25: overnight
    tracker.observe(stamp(9, 50), D("90"))       # market 09:35: first RTH print
    tracker.observe(stamp(11, 0), D("95"))
    levels = tracker.levels_at(stamp(11, 0))
    assert levels.overnight_high == D("100") and levels.overnight_low == D("100")
    assert levels.ib_high == D("90") and levels.ib_low == D("90")   # 09:35-10:30 market only


def test_the_first_hour_closes_at_1045_stamped_time() -> None:
    tracker = CausalLevelTracker(feed_delay_ns=DELAY)
    tracker.observe(stamp(9, 50), D("90"))
    assert tracker.levels_at(stamp(10, 40)).ib_high is None          # market 10:25: still forming
    assert tracker.levels_at(stamp(10, 45)).ib_high == D("90")       # market 10:30


def test_the_trading_day_rolls_at_1815_stamped_time() -> None:
    assert trading_day_for_timestamp(stamp(18, 10), DELAY) == "2026-11-09"   # market 17:55
    assert trading_day_for_timestamp(stamp(18, 10)) == "2026-11-10"
    assert trading_day_for_timestamp(stamp(18, 15), DELAY) == "2026-11-10"


# --- the governor ---------------------------------------------------------------------------


def _governor(offset: int) -> tuple[LucidGovernor, GovernorBook]:
    profile = lucid_flex_25k()
    governor = LucidGovernor(profile, clock_offset_ns=offset)
    book = GovernorBook(profile, governor.policy)
    book.roll_day("2026-11-09")
    return governor, book


def _request() -> EntryRequest:
    return EntryRequest(D(57), D(114), D("0.50"), D("1.24"), D(2), 20)


def test_the_governors_entry_window_opens_at_0935_market_time() -> None:
    governor, book = _governor(DELAY)
    assert not governor.check_entry(book.snapshot(stamp(9, 40), D(0)), _request()).allowed   # market 09:25
    assert governor.check_entry(book.snapshot(stamp(9, 50), D(0)), _request()).allowed       # market 09:35


def test_the_governors_flat_time_is_market_time() -> None:
    governor, book = _governor(DELAY)
    assert governor.check_position(book.snapshot(stamp(16, 50))).action is PositionAction.HOLD     # 16:35
    assert governor.check_position(book.snapshot(stamp(16, 55))).action is PositionAction.FLATTEN  # 16:40


def test_the_live_engine_hands_the_delay_to_its_clocks() -> None:
    from app.paper.streaming_engine import DelayedPaperEngine
    from app.risk.lucid_governor import GovernorPolicy

    engine = DelayedPaperEngine(feed_delay_seconds=900, governor_policy=GovernorPolicy())
    assert engine._tracker.feed_delay_ns == DELAY
    assert engine._governor is not None and engine._governor.clock_offset_ns == DELAY
    assert DelayedPaperEngine()._tracker.feed_delay_ns == 0


# --- rotation keeps the label ----------------------------------------------------------------


class _Recorder:
    count = 0

    def __init__(self) -> None:
        type(self).count += 1
        self.session_id = f"session_{type(self).count}"
        self.dropped_message_count = 0
        self.lost_events = 0
        self.is_delayed = False
        self.data_delay_minutes: int | None = None
        self.control: list[dict] = []

    def record(self, event: dict) -> None:
        pass

    def record_control_event(self, event: dict) -> None:
        self.control.append(dict(event))
        if event.get("type") == "delayed_mode":
            self.is_delayed = True
            self.data_delay_minutes = event.get("delay_minutes")  # type: ignore[assignment]
        if "dropped_message_count" in event:
            self.dropped_message_count = int(event["dropped_message_count"])

    def finalize(self, *, clean_shutdown: bool, reason: str | None = None) -> None:
        pass


class _Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def _rotate(first_delayed: bool) -> _Recorder:
    clock = _Clock()
    wrapper = RotatingRecorder(_Recorder, clock=clock, healthy_seconds=30, min_session_seconds=120)
    if first_delayed:
        wrapper.record_control_event({"type": "delayed_mode", "delay_minutes": 15, "source_mode": "delayed"})
    wrapper.record_control_event({"type": "connected", "dropped_message_count": 0})
    wrapper.record_control_event({"type": "heartbeat", "dropped_message_count": 5})   # damage
    clock.now += 200
    wrapper.record({"type": "trade"})                                                 # rotates
    assert wrapper.rotations == 1
    return wrapper._inner  # type: ignore[return-value]


def test_a_session_opened_by_rotation_keeps_the_delayed_feed() -> None:
    new = _rotate(first_delayed=True)
    assert new.is_delayed and new.data_delay_minutes == 15
    carried = [event for event in new.control if event["type"] == "delayed_mode"]
    assert len(carried) == 1 and "carried over from rotated session" in str(carried[0]["reason"])


def test_rotation_never_invents_a_delay() -> None:
    new = _rotate(first_delayed=False)
    assert not new.is_delayed and new.control == []


# --- the catalog relabels sessions recorded before the fix -----------------------------------


def _manifest(root: Path, name: str, *, provenance: str, delay: int | None, first: int, last: int,
              start: str, end: str) -> None:
    folder = root / start[:10] / name
    folder.mkdir(parents=True)
    (folder / "session_manifest.json").write_text(json.dumps({
        "session_id": name, "provenance": provenance, "data_delay_minutes": delay,
        "is_delayed": delay is not None, "source_mode": "delayed" if delay else "live",
        "synthetic": False, "clean_shutdown": True, "continuity_status": "continuous",
        "utc_start": start, "utc_end": end,
        "event_counts": {"depth_updates": 10, "trades": 5},
        "bridge_provenance": {"first_stream_sequence": first, "last_stream_sequence": last},
    }), encoding="utf-8")


def test_a_live_label_that_continues_a_delayed_stream_is_read_as_delayed(tmp_path: Path) -> None:
    _manifest(tmp_path, "a_delayed", provenance="REAL_DELAYED", delay=15, first=1, last=100,
              start="2026-08-06T10:00:00+00:00", end="2026-08-06T14:43:35+00:00")
    _manifest(tmp_path, "b_rotated", provenance="REAL_REALTIME", delay=None, first=101, last=200,
              start="2026-08-06T14:43:35+00:00", end="2026-08-06T14:45:38+00:00")
    _manifest(tmp_path, "c_rotated_again", provenance="REAL_REALTIME", delay=None, first=201, last=300,
              start="2026-08-06T14:45:38+00:00", end="2026-08-06T20:35:51+00:00")
    _manifest(tmp_path, "d_new_stream", provenance="REAL_REALTIME", delay=None, first=1, last=50,
              start="2026-08-06T20:36:00+00:00", end="2026-08-06T21:00:00+00:00")
    entries = {entry.session_id: entry for entry in build_catalog(tmp_path)}
    for name in ("b_rotated", "c_rotated_again"):
        assert entries[name].provenance == "REAL_DELAYED" and entries[name].is_delayed
        assert entries[name].feed_delay_minutes == 15 and not entries[name].valid_for_live_decisions
        assert entries[name].notes and not any("REAL_REALTIME" in reason for reason in entries[name].reasons)
    assert entries["d_new_stream"].provenance == "REAL_REALTIME" and not entries["d_new_stream"].notes
    assert entries["a_delayed"].feed_delay_minutes == 15


def test_a_stream_gap_or_a_long_pause_is_not_read_as_the_same_feed(tmp_path: Path) -> None:
    _manifest(tmp_path, "a_delayed", provenance="REAL_DELAYED", delay=15, first=1, last=100,
              start="2026-08-06T10:00:00+00:00", end="2026-08-06T11:00:00+00:00")
    _manifest(tmp_path, "b_far_later", provenance="REAL_REALTIME", delay=None, first=101, last=200,
              start="2026-08-06T12:00:00+00:00", end="2026-08-06T13:00:00+00:00")
    entries = {entry.session_id: entry for entry in build_catalog(tmp_path)}
    assert entries["b_far_later"].provenance == "REAL_REALTIME"
