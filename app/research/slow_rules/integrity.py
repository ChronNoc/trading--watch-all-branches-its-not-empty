"""Validate the input to an official verdict independently of its statistical pass bar."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import date, timedelta
from importlib import metadata
from pathlib import Path

import numpy as np

from app.research.slow_rules import prereg
from app.research.slow_rules.bars import Session
from app.research.slow_rules.calendar import expected_minutes


def evaluator_identity() -> dict[str, object]:
    """Exact source and library revisions used to evaluate or certify a study."""
    sources = {name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
               for name in ("bars", "calendar", "evaluate", "forward", "integrity", "local_bars", "prereg", "rules", "service")}
    libraries = {}
    for name in ("numpy", "pandas-market-calendars", "pandas", "pyarrow", "scipy", "tzdata"):
        try:
            libraries[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libraries[name] = "unavailable"
    return {"source_sha256": sources, "libraries": libraries}


def check_session(session: Session, count: int, *, allow_missing: bool = False) -> str | None:
    """Explain missing, malformed or cross-contract evidence in a scheduled session."""
    if count == 0:
        return "unscheduled regular hours"
    ids = session.instrument[:count]
    present = ids >= 0
    covered = int(np.count_nonzero(present))
    if np.any(ids < -1):
        return "unknown or conflicting contract identity"
    if covered == 0 or (not allow_missing and covered < count):
        return f"{count - covered} of {count} scheduled minute bars absent or unidentified"
    if np.any(session.instrument[count:] != -1):
        return "bars after the scheduled close"
    if np.any(ids[present] != ids[present][0]):
        return "multiple contracts during the same regular session"
    o, h, l, c, v = (vector[:count][present] for vector in (session.open, session.high, session.low, session.close, session.volume))
    if (not all(np.all(np.isfinite(vector)) for vector in (o, h, l, c, v)) or
            np.any(l <= 0) or np.any(v < 0) or np.any(l > np.minimum(o, c)) or np.any(h < np.maximum(o, c))):
        return "invalid OHLC or volume"
    return None


def check_history(days: Sequence[Session], *, end: date | None = None) -> dict[str, object]:
    """Check calendar coverage from the registered start, excluding sealed days before validation."""
    by_day = {s.day: s for s in days if s.day >= prereg.DATA_START and s.day not in prereg.HOLDOUT_DATES}
    last = max(by_day, default=None)
    cutoff = end if end is not None else last
    issues: list[dict[str, str]] = []
    missing = invalid = scheduled = verified = 0
    day = prereg.DATA_START
    while cutoff and day <= cutoff:
        if day not in prereg.HOLDOUT_DATES:
            minutes = expected_minutes(day)
            session = by_day.get(day)
            reason = None
            if minutes:
                scheduled += 1
            if session is not None:
                reason = check_session(session, minutes)
                if reason:
                    invalid += 1
                else:
                    verified += 1
            elif minutes:
                missing += 1
                reason = f"all {minutes} scheduled minute bars absent"
            if reason and len(issues) < 12:
                issues.append({"day": day.isoformat(), "reason": reason})
        day += timedelta(days=1)
    beyond = bool(end and last and last > end)
    return {"ready": bool(verified and not missing and not invalid and not beyond), "cutoff": cutoff.isoformat() if cutoff else None,
            "data_after_declared_endpoint": beyond,
            "scheduled_sessions": scheduled, "verified_sessions": verified, "missing_sessions": missing,
            "invalid_sessions": invalid, "examples": issues, "calendar": "CME_Equity",
            "validation": "Every scheduled RTH minute requires a valid bar; unverified gaps block publication."}
