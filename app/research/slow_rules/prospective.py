"""Separate, one-look MNQ follow-up with a fixed cohort and an immutable descriptive report."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Sequence

import numpy as np

from app.research.slow_rules import prereg, rules
from app.research.slow_rules.bars import NEW_YORK, Session
from app.research.slow_rules.calendar import expected_minutes
from app.research.slow_rules.evaluate import previous_session, run_rules
from app.research.slow_rules.forward import _session_hash
from app.research.slow_rules.integrity import check_session, evaluator_identity
from app.research.slow_rules.local_bars import LocalDays
from app.research.slow_rules.service import Paths, _publish_official, _read_json, _write_json

REGISTERED = date(2026, 11, 19)
SESSIONS = 250
PROTOCOL_SHA256 = "b9b68df027131906e0e757225beba36a5d3741791333f7e58f725cc92b5af2d0"
PROTOCOL = prereg.PREREGISTRATION_PATH.with_name("SLOW_RULES_FOLLOWUP_2026-11-19.md")
VARIANTS = (*prereg.RULES, "R1_gap", "R1_intraday", "R1b_1000", "R2_confirmed", "M2_7", "M2_28")


def enrolled_dates(after: date, count: int = SESSIONS) -> list[date]:
    """Fix dates from the exchange schedule independently of available recordings."""
    dates = []
    day = max(REGISTERED, after)
    while len(dates) < count:
        day += timedelta(days=1)
        if day not in prereg.HOLDOUT_DATES and expected_minutes(day):
            dates.append(day)
    return dates


def _confirmed_break(session: Session) -> list[rules.Trade]:
    first, last = rules.day_open(session), rules.before(session, 5)
    if first is None or last is None or rules.day_close(session) is None:
        return []
    direction = rules._sign(last.value - first.value)
    high, low = float(np.max(session.high[:5])), float(np.min(session.low[:5]))
    for k in range(5, 389):
        price = session.close[k]
        if not ((direction == 1 and price > high) or (direction == -1 and price < low)):
            continue
        entry = rules.at(session, k + 1)
        if entry is None:
            return []
        stop = low if direction == 1 else high
        risk = direction * (entry.value - stop)
        if risk <= 0:
            return []
        exit_ = rules._scan(session, entry.index, direction, stop, entry.value + direction * 10 * risk)
        if exit_ is None:
            return []
        px, index = exit_
        return [rules.Trade(direction, entry.value, px, px, entry.index, index)]
    return []


def _announcement(day: date, schedule: dict[str, object]) -> str:
    entry = schedule.get(day.isoformat())
    if isinstance(entry, dict) and isinstance(entry.get("scheduled"), bool):
        try:
            stamp = datetime.fromisoformat(str(entry["known_at"]))
            if stamp.tzinfo and stamp < datetime.combine(day, time(9, 30), NEW_YORK):
                return "scheduled" if entry["scheduled"] else "ordinary"
        except (ValueError, KeyError):
            pass
    return "unknown"


def score(days: Sequence[Session], cohort: Sequence[date], schedule: dict[str, object]) -> dict[str, object]:
    """Calculate registered paired variants on a complete, fixed sample."""
    if not cohort or sorted(set(cohort)) != list(cohort) or len({s.day for s in days}) != len(days):
        raise ValueError("expected an ordered unique cohort and one session per date")
    days = sorted(days, key=lambda s: s.day)
    selected = set(cohort)
    if not selected.issubset({s.day for s in days}) or any(s.day in prereg.HOLDOUT_DATES for s in days):
        raise ValueError("incomplete cohort or sealed date")
    for session in days:
        reason = check_session(session, expected_minutes(session.day))
        if reason:
            raise ValueError(f"{session.day} {reason}")
    original = {name: {day.day: day.trades for day in run.days} for name, run in run_rules(days).items()}
    output: dict[str, list[dict[str, object]]] = {name: [] for name in VARIANTS}
    profiles, ranges = [], []
    for i, session in enumerate(days):
        previous = previous_session(days, i)
        prev = rules.day_close(previous) if previous else None
        context = rules.DayContext(prev, [], [], profiles)
        opening = rules.day_open(session)
        if session.day in selected:
            trades = {name: list(original[name].get(session.day, ())) for name in prereg.RULES}
            mark = rules.before(session, rules.T_1530)
            gap = opening.value - prev.value if rules._one_contract(opening, prev) else None
            intraday = mark.value - opening.value if rules._one_contract(opening, mark) else None
            trades["R1_gap"] = rules._last_half_hour(session, context, gap)
            trades["R1_intraday"] = rules._last_half_hour(session, context, intraday)
            signal = rules.momentum_signal(session, context, 30)
            entry, close = rules.at(session, 30), rules.day_close(session)
            trades["R1b_1000"] = ([rules._time_exit(rules._sign(signal), entry, close)]
                                  if signal and rules._one_contract(entry, close, prev) else [])
            trades["R2_confirmed"] = _confirmed_break(session)
            for n in (7, 28):
                trades[f"M2_{n}"] = rules.noise_band_trades(session, context, n)
            volatility = "unknown" if len(ranges) < 21 else (
                "jump" if ranges[-1] > 2 * float(np.mean(ranges[-21:-1])) else "ordinary")
            for name, fills in trades.items():
                gross = [(Decimal(str(t.exit)) - Decimal(str(t.entry))) * t.direction * 2 for t in fills]
                net = [v - Decimal("2.24") for v in gross]
                output[name].append({"day": session.day.isoformat(), "net_usd": str(sum(net, Decimal(0))),
                                     "fills_net_usd": [str(v) for v in net], "volatility": volatility,
                                     "announcement": _announcement(session.day, schedule)})
        profile = rules.m2_moves(session)
        if profile is not None:
            profiles.append(profile)
            profiles = profiles[-28:]
        ranges.append(float((np.nanmax(session.high) - np.nanmin(session.low)) / opening.value))
    return {name: _metrics(rows) for name, rows in output.items()}


def _metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    equity = peak = drawdown = Decimal(0)
    n = 0
    groups: dict[str, Decimal] = {}
    for row in rows:
        for value in row["fills_net_usd"]:
            n += 1
            equity += Decimal(value)
            peak = max(peak, equity)
            drawdown = max(drawdown, peak - equity)
        for field in ("volatility", "announcement"):
            key = f"{field}_{row[field]}"
            groups[key] = groups.get(key, Decimal(0)) + Decimal(str(row["net_usd"]))
    return {"daily": rows, "trades": n, "traded_days": sum(bool(r["fills_net_usd"]) for r in rows),
            "net_usd": str(equity), "stressed_net_usd": str(equity - n),
            "max_closed_drawdown_usd": str(drawdown),
            "net_excluding_best_day_usd": str(equity - max(Decimal(str(r["net_usd"])) for r in rows)),
            "group_net_usd": {key: str(value) for key, value in groups.items()}}


def update(paths: Paths, now: datetime) -> str:
    """Publish progress or the first completed follow-up under the normal slow-study worker lease."""
    root = paths.research_root / "prospective_mnq"
    final = paths.report_root / "prospective_mnq" / "final.json"
    if final.is_file():
        return "complete"
    official = _read_json(paths.official) or {}
    if not official.get("passed") or not official.get("historical_cutoffs"):
        return "closed" if official and not official.get("passed") else "awaiting official verdict"
    start = max(datetime.fromisoformat(str(official["generated_utc"])).astimezone(NEW_YORK).date(),
                *(date.fromisoformat(value) for value in official["historical_cutoffs"].values()))
    cohort = enrolled_dates(start)
    registration = {"dates": [d.isoformat() for d in cohort], "official_sha256": hashlib.sha256(paths.official.read_bytes()).hexdigest(),
                    "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                    "evaluator": evaluator_identity(), "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if registration["protocol_sha256"] != PROTOCOL_SHA256:
        _write_json(root / "status.json", {"state": "blocked", "reason": "follow-up protocol hash mismatch"})
        return "blocked"
    enrollment = root / "enrollment.json"
    if not enrollment.exists():
        _publish_official(enrollment, registration)
    if _read_json(enrollment) != registration:
        _write_json(root / "status.json", {"state": "blocked", "reason": "registered evaluator or inputs changed"})
        return "blocked"
    today = now.astimezone(NEW_YORK).date()
    if today <= cohort[-1]:
        _write_json(root / "status.json", {"state": "collecting", "last_scheduled_date": str(cohort[-1])})
        return "collecting"
    local = LocalDays(paths.raw_root, paths.local_cache, now_ns=int(now.timestamp() * 1_000_000_000))
    history = [d for d in local.days() if d < cohort[0] and d not in prereg.HOLDOUT_DATES][-260:]
    days, missing = [], []
    for day in [*history, *cohort]:
        session, _ = local.get(day)
        if session is not None and not check_session(session, expected_minutes(day)):
            days.append(session)
        elif day in cohort:
            missing.append(str(day))
    local.save()
    if missing:
        _write_json(root / "status.json", {"state": "missing MNQ sessions", "dates": missing})
        return "missing MNQ sessions"
    schedule = _read_json(paths.research_root / "announcement_calendar.json") or {}
    report = {**registration, "inputs": {str(s.day): _session_hash(s) for s in days},
              "announcement_schedule": schedule, "base_cost_ticks": "4.48", "stress_cost_ticks": "6.48",
              "variants": score(days, cohort, schedule), "generated_utc": now.astimezone(UTC).isoformat()}
    _publish_official(final, report)
    _write_json(root / "status.json", {"state": "complete", "report": str(final)})
    return "complete"
