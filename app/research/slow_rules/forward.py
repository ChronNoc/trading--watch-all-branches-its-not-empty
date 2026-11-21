"""The forward record: every rule, every day from the pre-registration on, paper only.

After a trading date's regular hours are over (and its delayed recording has arrived),
the day is evaluated with exactly the code the strict test uses (:func:`.evaluate.run_rules`)
on that day plus the sessions before it, and one line per rule is appended to an
append-only JSONL ledger. These are the true out-of-sample days. A rule marked
``approved`` is one the official verdict passed; the others are recorded all the same,
so a rule that failed the test keeps being watched. Nothing here can place an order.
"""

from __future__ import annotations

import hashlib
import json
import os
from decimal import Decimal
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from app.research.slow_rules import prereg
import numpy as np

from app.research.slow_rules.bars import AMBIGUOUS_CONTRACT, NEW_YORK, NS, Session, read_store, sessions
from app.research.slow_rules.evaluate import run_rules
from app.research.slow_rules.integrity import check_session, evaluator_identity
from app.research.slow_rules.calendar import expected_minutes
from app.research.slow_rules.local_bars import LocalDays, recorded_days, recordings, recording_versions

HISTORY_SESSIONS = prereg.R1T_HISTORY + 10
# A day is evaluated once its 16:00 close is this long past (plus the feed delay).
SETTLE_SECONDS = 20 * 60
NQ_POINT_VALUE_MNQ = Decimal("2")


def read_ledger(path: Path) -> list[dict[str, object]]:
    if not Path(path).is_file():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                row = json.loads(line)
                if isinstance(row, dict) and row.get("day") and row.get("rule"):
                    rows.append(row)
            except json.JSONDecodeError:
                continue
    return rows


def _clock(index: int) -> str:
    minutes = 9 * 60 + 30 + index
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _settled(day: date, delay_ns: int, now: datetime) -> bool:
    close = datetime.combine(day, time(16, 0), tzinfo=NEW_YORK).astimezone(UTC)
    return now >= close + timedelta(seconds=SETTLE_SECONDS) + timedelta(seconds=delay_ns / NS)


def history_sessions(bought: Sequence[Session], local: Sequence[Session], before: date, *,
                     prefer_bought: bool = False) -> list[Session]:
    """The sessions before ``before``, from bought bars and the project's recordings.

    Where both have a day, the forward day's own kind of source wins, so its previous close comes
    from the same kind of data. Cross-source price comparisons require matching contract identity.
    """
    first, second = (local, bought) if prefer_bought else (bought, local)
    by_day: dict[date, Session] = {session.day: session for session in first if session.day < before}
    by_day.update({session.day: session for session in second if session.day < before})
    for holdout in prereg.HOLDOUT_DATES:
        by_day.pop(holdout, None)
    return [by_day[day] for day in sorted(by_day)][-HISTORY_SESSIONS:]


def bought_sessions(bar_store: Path | None) -> list[Session]:
    """The bought NQ sessions with the provider's actual instrument IDs, excluding sealed dates."""
    if bar_store is None or not Path(bar_store).is_file():
        return []
    return sessions(read_store(bar_store, exclude=prereg.HOLDOUT_DATES))


def evaluate_day(day_session: Session, history: Sequence[Session], approved: Sequence[str],
                 source: str) -> list[dict[str, object]]:
    """One ledger row per rule for ``day_session``."""
    runs = run_rules([*history, day_session])
    rows = []
    for rule in prereg.RULES:
        trades = [day.trades for day in runs[rule].days if day.day == day_session.day]
        listed = [
            {
                "direction": "long" if trade.direction > 0 else "short",
                "entry_time": _clock(trade.entry_index),
                "exit_time": _clock(trade.exit_index),
                "entry": trade.entry,
                "exit": trade.exit,
                "points": round(trade.points, 4),
                "net_points": round(trade.points - prereg.COST_POINTS["NQ"], 4),
            }
            for trade in (trades[0] if trades else ())
        ]
        net_points = sum((Decimal(str(item["net_points"])) for item in listed), Decimal("0"))
        rows.append({
            "day": day_session.day.isoformat(),
            "rule": rule,
            "status": "traded" if listed else "no_trade",
            "trades": listed,
            "net_points": float(net_points),
            "net_usd_per_mnq": float((net_points * NQ_POINT_VALUE_MNQ).quantize(Decimal("0.01"))),
            "approved": rule in approved,
            "source": source,
            "history_sessions": len(history),
            "prereg_sha256": prereg.PINNED_SHA256,
        })
    return rows


def _ledger_index(rows: Sequence[dict[str, object]]) -> dict[str, dict[str, dict[str, object]]]:
    """Rows of the latest input revision for each day, with each rule counted once."""
    grouped: dict[str, dict[str, dict[str, object]]] = {}
    for row in rows:
        day = str(row["day"])
        current = grouped.setdefault(day, {})
        if current and next(iter(current.values())).get("revision") != row.get("revision"):
            current.clear()
        current[str(row["rule"])] = row
    return grouped


def _session_hash(session: Session) -> str:
    digest = hashlib.sha256(session.day.isoformat().encode())
    for array in (session.open, session.high, session.low, session.close, session.volume, session.instrument):
        digest.update(array.tobytes())
    return digest.hexdigest()


def _append(path: Path, rows: list[dict[str, object]]) -> None:
    """Append a complete day and isolate any torn final line left by an earlier process."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    with path.open("a+b") as handle:
        if handle.tell():
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.write(b"\n")
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def source_stamp(raw_root: Path, bar_store: Path | None, now: datetime) -> str | None:
    """Lightweight change detector, including source replacement, partial ledger and settling."""
    found = recordings(raw_root)
    days = recorded_days(found, int(now.timestamp() * NS))
    delay = max((r.delay_ns for r in found), default=0)
    settled = [day.isoformat() for day in days if day >= prereg.FORWARD_FROM and _settled(day, delay, now)]
    store = None
    if bar_store and bar_store.is_file():
        stat = bar_store.stat()
        store = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if not settled and not store:
        return None
    # Current capture changes continually. Restrict polling to recordings that can
    # contribute to a settled forward day or its earlier context.
    if settled:
        last = date.fromisoformat(settled[-1])
        close = datetime.combine(last, time(16), NEW_YORK).timestamp() * NS
        found = [r for r in found if r.start_ns - r.delay_ns <= close]
    inputs = [sorted(recording_versions(found).values()) if settled else [], settled, store, evaluator_identity()]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def update(raw_root: Path, ledger_path: Path, *, bar_store: Path | None = None,
           approved: Sequence[str] = (), now: datetime | None = None,
           cache_path: Path | None = None) -> list[dict[str, object]]:
    """Append every settled forward day not yet in the ledger; return the new rows.

    A forward day comes from the bought Databento one-minute bars when they hold it (bars are
    bought only up to yesterday, so such a day is always settled), otherwise from the day's own
    recording once its delayed close has arrived.
    """
    now = now or datetime.now(UTC)
    local = LocalDays(Path(raw_root), cache_path, now_ns=int(now.timestamp() * NS))
    ledger = _ledger_index(read_ledger(ledger_path))
    recorded = local.days()
    delay = max((recording.delay_ns for recording in local.found), default=0)
    due_local = {day for day in recorded if day >= prereg.FORWARD_FROM and _settled(day, delay, now)}
    bought = bought_sessions(bar_store)
    bought_by_day = {session.day: session for session in bought}
    due_bought = {day for day in bought_by_day if day >= prereg.FORWARD_FROM and _settled(day, 0, now)}
    due = sorted(due_local | due_bought)
    if not due:
        return []
    new_rows: list[dict[str, object]] = []
    hashes: dict[tuple[date, str], str] = {}
    evaluator = hashlib.sha256(json.dumps(evaluator_identity(), sort_keys=True).encode()).hexdigest()
    for day in due:
        if day in bought_by_day:
            session, source = bought_by_day[day], "databento one-minute bars"
        else:
            session, source = local.get(day)
        minutes = session.minutes_present if session is not None else 0
        earlier_days = [previous for previous in recorded if previous < day and previous not in prereg.HOLDOUT_DATES]
        earlier = [] if day in bought_by_day else [
            item for item in (local.get(previous)[0] for previous in earlier_days[-HISTORY_SESSIONS:]) if item is not None]
        history = history_sessions(bought, earlier, day, prefer_bought=day in bought_by_day)
        inputs = hashlib.sha256((evaluator + prereg.PINNED_SHA256 + source).encode())
        for item in [*history, *([session] if session is not None else [])]:
            key = (item.day, "bought" if bought_by_day.get(item.day) is item else "local")
            if key not in hashes:
                hashes[key] = _session_hash(item)
            inputs.update(hashes[key].encode())
        revision = inputs.hexdigest()
        prior = ledger.get(day.isoformat(), {})
        if prior and next(iter(prior.values())).get("revision") == revision:
            if set(prior) == set(prereg.RULES) or set(prior) == {"*"}:
                continue
        issue = check_session(session, expected_minutes(day), allow_missing=True) if session is not None else "no bars"
        if session is None or minutes < prereg.FORWARD_MIN_MINUTES or issue:
            rows = [{
                "day": day.isoformat(), "rule": "*", "status": "incomplete_recording",
                "minutes": minutes, "needed": prereg.FORWARD_MIN_MINUTES, "source": source,
                "reason": issue or "too few regular-hours minutes",
                "prereg_sha256": prereg.PINNED_SHA256,
            }]
        else:
            rows = evaluate_day(session, history, approved, source)
        for row in rows:
            row.update({"revision": revision, "evaluator_sha256": evaluator})
        _append(Path(ledger_path), rows)
        new_rows.extend(rows)
    local.save()
    return new_rows


def due_days(raw_root: Path, ledger_path: Path, *, now: datetime | None = None) -> list[date]:
    """Settled forward days not yet in the ledger (manifests only: cheap)."""
    now = now or datetime.now(UTC)
    found = recordings(Path(raw_root))
    done = {day for day, rows in _ledger_index(read_ledger(ledger_path)).items()
            if set(rows) == set(prereg.RULES) or set(rows) == {"*"}}
    delay = max((recording.delay_ns for recording in found), default=0)
    return [day for day in recorded_days(found, int(now.timestamp() * NS))
            if day >= prereg.FORWARD_FROM and day.isoformat() not in done and _settled(day, delay, now)]


def summary(ledger_path: Path, *, certified_after: date | None = None,
            evaluator_sha256: str | None = None) -> dict[str, dict[str, object]]:
    """Per rule: forward days recorded, days traded, total net points and dollars per MNQ."""
    out: dict[str, dict[str, object]] = {
        rule: {"days": 0, "traded": 0, "net_points": 0.0, "net_usd_per_mnq": 0.0, "approved": False}
        for rule in prereg.RULES
    }
    indexed = _ledger_index(read_ledger(ledger_path))
    days = []
    for day, rows in indexed.items():
        if day < prereg.FORWARD_FROM.isoformat():
            continue
        if certified_after is not None:
            if day <= certified_after.isoformat() or set(rows) != set(prereg.RULES):
                continue
            if any(not row.get("revision") or row.get("evaluator_sha256") != evaluator_sha256 for row in rows.values()):
                continue
        days.extend(rows.values())
    for row in days:
        rule = str(row.get("rule"))
        if rule not in out:
            continue
        entry = out[rule]
        entry["days"] = int(entry["days"]) + 1  # type: ignore[call-overload]
        if row.get("status") == "traded":
            entry["traded"] = int(entry["traded"]) + 1  # type: ignore[call-overload]
        entry["net_points"] = round(float(entry["net_points"]) + float(row.get("net_points", 0.0)), 4)  # type: ignore[arg-type]
        entry["net_usd_per_mnq"] = round(float(entry["net_usd_per_mnq"]) + float(row.get("net_usd_per_mnq", 0.0)), 2)  # type: ignore[arg-type]
        entry["approved"] = bool(row.get("approved"))
    return out
