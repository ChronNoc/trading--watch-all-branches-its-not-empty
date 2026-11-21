"""Scheduled CME equity-futures minutes inside the study's New York regular hours."""

from datetime import date, datetime, time
from functools import lru_cache

from app.research.slow_rules.bars import NEW_YORK


@lru_cache(maxsize=32)
def _year(year: int) -> dict[date, int]:
    import pandas_market_calendars as calendars

    schedule = calendars.get_calendar("CME_Equity").schedule(
        start_date=date(year, 1, 1), end_date=date(year, 12, 31), tz=NEW_YORK.key)
    counts: dict[date, int] = {}
    for label, row in schedule.iterrows():
        day = label.date()
        opening = datetime.combine(day, time(9, 30), NEW_YORK)
        closing = datetime.combine(day, time(16), NEW_YORK)
        start = max(opening, row.market_open)
        end = min(closing, row.market_close)
        minutes = max(0, int((end - start).total_seconds() // 60))
        # The CME equity break is outside the regular hours analyzed here.
        if minutes and (start != opening or min(end, row.break_end) > max(start, row.break_start)):
            raise ValueError(f"CME regular hours on {day} do not form a contiguous interval from 09:30")
        counts[day] = minutes
    return counts


def expected_minutes(day: date) -> int:
    """Return the scheduled one-minute slots from 09:30 New York, zero on closed dates."""
    return _year(day.year).get(day, 0)
