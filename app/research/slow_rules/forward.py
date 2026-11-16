"""The forward record: every rule, every day from the pre-registration on, paper only.

After a trading date's regular hours are over (and its delayed recording has arrived),
the day is evaluated with exactly the code the strict test uses (:func:`.evaluate.run_rules`)
on that day plus the sessions before it, and one line per rule is appended to an
append-only JSONL ledger. These are the true out-of-sample days. A rule marked
``approved`` is one the official verdict passed; the others are recorded all the same,
so a rule that failed the test keeps being watched. Nothing here can place an order.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from app.research.slow_rules import prereg
from app.research.slow_rules.bars import NEW_YORK, NS, Session, read_store, sessions, with_front_contracts
from app.research.slow_rules.evaluate import run_rules
from app.research.slow_rules.local_bars import LocalDays, recorded_days, recordings

HISTORY_SESSIONS = prereg.R1T_HISTORY + 10
# A day is evaluated once its 16:00 close is this long past (plus the feed delay).
SETTLE_SECONDS = 20 * 60
NQ_POINT_VALUE_MNQ = 2.0     # US dollars per index point, one MNQ contract


def read_ledger(path: Path) -> list[dict[str, object]]:
    if not Path(path).is_file():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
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
    from the same kind of data. ``bought`` is already labelled by front contract
    (:func:`bought_sessions`), like the recordings.
    """
    first, second = (local, bought) if prefer_bought else (bought, local)
    by_day: dict[date, Session] = {session.day: session for session in first if session.day < before}
    by_day.update({session.day: session for session in second if session.day < before})
    for holdout in prereg.HOLDOUT_DATES:
        by_day.pop(holdout, None)
    return [by_day[day] for day in sorted(by_day)][-HISTORY_SESSIONS:]


def bought_sessions(bar_store: Path | None) -> list[Session]:
    """The bought NQ bars as sessions labelled by front contract (held-back days removed), or []."""
    if bar_store is None or not Path(bar_store).is_file():
        return []
    return [with_front_contracts(session) for session in sessions(read_store(bar_store), exclude=prereg.HOLDOUT_DATES)]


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
        net_points = sum(float(item["net_points"]) for item in listed)  # type: ignore[arg-type]
        rows.append({
            "day": day_session.day.isoformat(),
            "rule": rule,
            "status": "traded" if listed else "no_trade",
            "trades": listed,
            "net_points": round(net_points, 4),
            "net_usd_per_mnq": round(net_points * NQ_POINT_VALUE_MNQ, 2),
            "approved": rule in approved,
            "source": source,
            "history_sessions": len(history),
            "prereg_sha256": prereg.PINNED_SHA256,
        })
    return rows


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
    done = {str(row.get("day")) for row in read_ledger(ledger_path)}
    recorded = local.days()
    delay = max((recording.delay_ns for recording in local.found), default=0)
    due_local = {day for day in recorded if day >= prereg.FORWARD_FROM and day.isoformat() not in done
                 and _settled(day, delay, now)}
    bought = bought_sessions(bar_store)
    bought_by_day = {session.day: session for session in bought}
    due_bought = {day for day in bought_by_day if day >= prereg.FORWARD_FROM and day.isoformat() not in done}
    due = sorted(due_local | due_bought)
    if not due:
        return []
    new_rows: list[dict[str, object]] = []
    for day in due:
        if day in bought_by_day:
            session, source = bought_by_day[day], "databento one-minute bars"
        else:
            session, source = local.get(day)
        minutes = session.minutes_present if session is not None else 0
        if session is None or minutes < prereg.FORWARD_MIN_MINUTES:
            new_rows.append({
                "day": day.isoformat(), "rule": "*", "status": "incomplete_recording",
                "minutes": minutes, "needed": prereg.FORWARD_MIN_MINUTES, "source": source,
                "prereg_sha256": prereg.PINNED_SHA256,
            })
            continue
        if day in bought_by_day:
            earlier = []          # the bars hold every earlier day; the recordings are not read at all
        else:
            earlier_days = [previous for previous in recorded
                            if previous < day and previous not in prereg.HOLDOUT_DATES][-HISTORY_SESSIONS:]
            earlier = [item for item in (local.get(previous)[0] for previous in earlier_days) if item is not None]
        history = history_sessions(bought, earlier, day, prefer_bought=day in bought_by_day)
        new_rows.extend(evaluate_day(session, history, approved, source))
    local.save()
    if new_rows:
        ledger_path = Path(ledger_path)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as handle:
            for row in new_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    return new_rows


def due_days(raw_root: Path, ledger_path: Path, *, now: datetime | None = None) -> list[date]:
    """Settled forward days not yet in the ledger (manifests only: cheap)."""
    now = now or datetime.now(UTC)
    found = recordings(Path(raw_root))
    done = {str(row.get("day")) for row in read_ledger(ledger_path)}
    delay = max((recording.delay_ns for recording in found), default=0)
    return [day for day in recorded_days(found, int(now.timestamp() * NS))
            if day >= prereg.FORWARD_FROM and day.isoformat() not in done and _settled(day, delay, now)]


def summary(ledger_path: Path) -> dict[str, dict[str, object]]:
    """Per rule: forward days recorded, days traded, total net points and dollars per MNQ."""
    out: dict[str, dict[str, object]] = {
        rule: {"days": 0, "traded": 0, "net_points": 0.0, "net_usd_per_mnq": 0.0, "approved": False}
        for rule in prereg.RULES
    }
    for row in read_ledger(ledger_path):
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
