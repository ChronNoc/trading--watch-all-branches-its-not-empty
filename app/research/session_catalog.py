"""Non-destructive catalog over recorded sessions in ``data/raw/``.

Reads only ``session_manifest.json`` from each session directory. It never
opens, rewrites, renames, or repairs raw event files, and it never opens the
Parquet of an actively-recording session. Historical manifests that predate
the provenance fix (e.g. a delayed session mislabeled ``source_mode=live``)
are re-classified correctly at read time from ``data_delay_minutes`` - the
raw file on disk is left untouched.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import cast

from app.research.slow_rules.prereg import HOLDOUT_DATES

RESERVED_RESEARCH_DAYS = frozenset(day.isoformat() for day in HOLDOUT_DATES)
_SESSION_CLOCK = re.compile(r"^session_(\d{8}T\d{6})Z(?:_|$)")


@lru_cache(maxsize=4096)
def reserved_session_id(session_id: str) -> bool:
    """Recognize a reserved market day in a recorder ID, including archived variants."""
    match = _SESSION_CLOCK.match(session_id)
    if not match:
        return False
    try:
        started = datetime.strptime(match[1], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return False
    return _reserved_interval(started.isoformat(), None, 0)


def _reserved_interval(start: str | None, end: str | None, delay_minutes: int) -> bool:
    from app.research.causal_context import trading_day_for_timestamp

    market_days = []
    for timestamp in (start, end):
        if timestamp:
            try:
                clock = datetime.fromisoformat(timestamp)
                if clock.tzinfo is None:
                    clock = clock.replace(tzinfo=UTC)
                market_days.append(trading_day_for_timestamp(int(clock.timestamp()) * 10**9,
                                                            delay_minutes * 60 * 10**9))
            except (ValueError, OSError, OverflowError):
                continue
    return bool(market_days and any(min(market_days) <= day <= max(market_days) for day in RESERVED_RESEARCH_DAYS))

PROVENANCE_SYNTHETIC = "SYNTHETIC"
PROVENANCE_REAL_DELAYED = "REAL_DELAYED"
PROVENANCE_REAL_REPLAY = "REAL_REPLAY"
PROVENANCE_REAL_REALTIME = "REAL_REALTIME"
PROVENANCE_UNKNOWN = "UNKNOWN"
_REAL_PROVENANCES = frozenset(
    {PROVENANCE_REAL_DELAYED, PROVENANCE_REAL_REPLAY, PROVENANCE_REAL_REALTIME},
)


@dataclass(frozen=True, slots=True)
class SessionEntry:
    """Classification of one recorded session, derived from its manifest only."""

    session_id: str
    manifest_path: Path
    provenance: str
    is_delayed: bool
    finalized: bool
    active: bool
    continuity_status: str
    depth_updates: int
    trades: int
    dropped_message_count: int
    malformed_event_count: int
    rejected_event_count: int
    missed_trade_event_count: int
    utc_start: str | None
    utc_end: str | None
    eligible_for_analysis: bool
    eligible_for_order_flow_replay: bool
    eligible_for_model_training: bool
    valid_for_live_decisions: bool
    reasons: tuple[str, ...]
    model_training_reasons: tuple[str, ...]
    # How far this session's timestamps run behind the market (0 = exchange time).
    feed_delay_minutes: int = 0
    # Read-time corrections applied to the manifest's own labels (never exclusion reasons).
    notes: tuple[str, ...] = ()
    reserved_for_research: bool = False


def _apply_research_reservation(entry: SessionEntry) -> SessionEntry:
    if not (_reserved_interval(entry.utc_start, entry.utc_end, entry.feed_delay_minutes)
            or reserved_session_id(entry.session_id)):
        return entry
    reason = "reserved trading day for the final independent check"
    return replace(entry, reserved_for_research=True, eligible_for_analysis=False,
                   eligible_for_order_flow_replay=False, eligible_for_model_training=False,
                   reasons=tuple(dict.fromkeys((*entry.reasons, reason))),
                   model_training_reasons=tuple(dict.fromkeys((*entry.model_training_reasons, reason))))


def classify_manifest(manifest: dict[str, object], manifest_path: Path) -> SessionEntry:
    """Classify one session for analysis and stricter model-training use."""
    synthetic = bool(manifest.get("synthetic", False))
    delay = _as_int(manifest.get("data_delay_minutes"))
    is_delayed = bool(manifest.get("is_delayed", False)) or (delay is not None and delay > 0)
    source_mode = str(manifest.get("source_mode", "unknown"))
    provenance = str(manifest.get("provenance") or _derive_provenance(synthetic, is_delayed, source_mode))

    clean = bool(manifest.get("clean_shutdown", False))
    utc_end = manifest.get("utc_end")
    finalized = utc_end is not None
    active = utc_end is None
    continuity = str(manifest.get("continuity_status", "unknown"))
    counts = cast(dict[str, object], manifest.get("event_counts", {})) \
        if isinstance(manifest.get("event_counts"), dict) else {}
    depth_updates = _as_int(counts.get("depth_updates")) or 0
    trades = _as_int(counts.get("trades")) or 0
    lifetime_dropped = _as_int(manifest.get("dropped_message_count")) or 0
    quality = cast(dict[str, object], manifest.get("data_quality", {})) \
        if isinstance(manifest.get("data_quality"), dict) else {}
    session_dropped = _as_int(quality.get("session_dropped_messages"))
    if session_dropped is None:
        session_dropped = _as_int(quality.get("bridge_dropped_messages"))
    if session_dropped is None:
        session_dropped = lifetime_dropped
    dropped = session_dropped
    receiver_intake_lost = _as_int(quality.get("receiver_intake_lost")) or 0
    queue_overflow = (
        (_as_int(quality.get("receiver_queue_overflow")) or 0)
        + (_as_int(quality.get("recorder_queue_overflow")) or 0)
        + receiver_intake_lost
    )
    malformed = _as_int(quality.get("malformed_events")) or 0
    rejected = _as_int(quality.get("rejected_events")) or 0
    out_of_order = _as_int(quality.get("out_of_order_events")) or 0
    duplicate = _as_int(quality.get("duplicate_stream_events")) or 0
    missed_trades = _as_int(quality.get("missed_trade_events")) or 0
    sequence_gaps = _as_int(quality.get("trade_sequence_gaps")) or 0

    reasons: list[str] = []
    if synthetic:
        reasons.append("synthetic: excluded from all real metrics")
    if active:
        reasons.append("active recording: skip until finalized")
    if not clean and finalized:
        reasons.append("unclean shutdown")
    if continuity != "continuous":
        reasons.append(f"continuity: {continuity}")
    if depth_updates == 0:
        reasons.append("no depth updates")
    if trades == 0:
        reasons.append("no trades recorded (depth-only)")
    if dropped > 0:
        reasons.append(f"bridge dropped {dropped} messages during this session")
    if lifetime_dropped != dropped:
        reasons.append(f"(bridge lifetime drop total: {lifetime_dropped})")
    if receiver_intake_lost > 0:
        reasons.append(f"receiver intake lost {receiver_intake_lost} events")
    if queue_overflow > receiver_intake_lost:
        reasons.append(f"capture queues overflowed {queue_overflow - receiver_intake_lost} times")
    if malformed > 0:
        reasons.append(f"receiver rejected {malformed} malformed messages")
    if rejected > 0:
        reasons.append(f"feed guard rejected {rejected} market events")
    if missed_trades > 0:
        reasons.append(f"trade sequence indicates {missed_trades} missing events")
    if sequence_gaps > 0:
        reasons.append(f"{sequence_gaps} trade-sequence gap(s)")
    if not synthetic and provenance not in _REAL_PROVENANCES:
        reasons.append(
            f"provenance {provenance}: source mode was never declared "
            "(missing delayed_mode/realtime_started control event)"
        )
    vendor_import = _vendor_import_block(manifest)
    import_unverified = vendor_import is not None and vendor_import.get("quality_verified") is not True
    if import_unverified:
        reasons.append("imported session: the importer found quality problems with this data")

    eligible = (
        finalized
        and clean
        and not synthetic
        and provenance in _REAL_PROVENANCES
        and continuity == "continuous"
        and depth_updates > 0
    )
    order_flow_eligible = (
        eligible
        and trades > 0
        and dropped == 0
        and queue_overflow == 0
        and malformed == 0
        and rejected == 0
        and out_of_order == 0
        and duplicate == 0
        and missed_trades == 0
        and sequence_gaps == 0
        and not import_unverified
    )

    model_reasons = list(reasons)
    if not order_flow_eligible and not model_reasons:
        model_reasons.append("session did not pass the order-flow quality gate")
    if vendor_import is None:
        model_reasons.extend(_bridge_training_reasons(manifest, trades))
    else:
        model_reasons.extend(_vendor_import_training_reasons(vendor_import, trades))
    storage_value = manifest.get("storage", {})
    storage = cast(dict[str, object], storage_value) if isinstance(storage_value, dict) else {}
    if not finalized or not storage:
        model_reasons.append("closed storage provenance is missing")

    model_eligible = order_flow_eligible and not model_reasons
    valid_live = provenance == PROVENANCE_REAL_REALTIME and eligible and not is_delayed

    return _apply_research_reservation(SessionEntry(
        session_id=str(manifest.get("session_id") or manifest_path.parent.name),
        manifest_path=manifest_path,
        provenance=provenance,
        is_delayed=is_delayed,
        finalized=finalized,
        active=active,
        continuity_status=continuity,
        depth_updates=depth_updates,
        trades=trades,
        dropped_message_count=dropped,
        malformed_event_count=malformed,
        rejected_event_count=rejected,
        missed_trade_event_count=missed_trades,
        utc_start=_as_str(manifest.get("utc_start")),
        utc_end=_as_str(utc_end),
        eligible_for_analysis=eligible,
        eligible_for_order_flow_replay=order_flow_eligible,
        eligible_for_model_training=model_eligible,
        valid_for_live_decisions=valid_live,
        reasons=tuple(reasons),
        model_training_reasons=tuple(dict.fromkeys(model_reasons)),
        feed_delay_minutes=delay if is_delayed and delay is not None and delay > 0 else 0,
    ))


def _bridge_training_reasons(manifest: dict[str, object], trades: int) -> list[str]:
    """Why a LIVE-recorded session is not yet trusted for model training (bridge provenance)."""
    bridge_value = manifest.get("bridge_provenance", {})
    bridge = cast(dict[str, object], bridge_value) if isinstance(bridge_value, dict) else {}
    protocol_version = str(bridge.get("protocol_version") or "")
    provider = str(bridge.get("provider") or "").strip()
    declared_raw = bridge.get("declared_capabilities", [])
    declared = {
        str(capability).strip()
        for capability in declared_raw
        if str(capability).strip()
    } if isinstance(declared_raw, list) else set()
    observed_value = bridge.get("observed", {})
    observed = cast(dict[str, object], observed_value) if isinstance(observed_value, dict) else {}
    observed_aggressor = _as_int(observed.get("trades_with_aggressor_side")) or 0
    required_capabilities = {"aggregated_depth", "trades", "aggressor_side", "source_timestamps"}

    reasons: list[str] = []
    version_parts = protocol_version.split(".")
    protocol_ok = (
        len(version_parts) >= 2
        and version_parts[0].isdigit()
        and version_parts[1].isdigit()
        and int(version_parts[0]) == 1
        and int(version_parts[1]) >= 2
    )
    if not protocol_ok:
        reasons.append("model training requires accepted bridge protocol 1.2 or newer")
    if not bool(bridge.get("handshake_accepted", False)):
        reasons.append("accepted bridge handshake provenance is missing")
    if not provider:
        reasons.append("bridge provider is missing")
    missing_capabilities = sorted(required_capabilities - declared)
    if missing_capabilities:
        reasons.append(
            "bridge did not declare required capabilities: " + ", ".join(missing_capabilities)
        )
    if trades > 0 and observed_aggressor != trades:
        reasons.append(
            f"aggressor-side coverage incomplete: {observed_aggressor}/{trades} trades"
        )
    return reasons


VENDOR_IMPORT_VENDORS = frozenset({"databento"})
# An imported day may still train when at most one trade in this many carried no aggressor side
# (those trades are left out at import; every kept trade must have one). Databento marks a few
# trades a day that way: 2 of 1,340,741 on 2026-11-02. A larger share means the day's order flow
# is not trusted for training. User decision, 2026-11-09; it was zero before.
IMPORT_UNSIDED_TRADES_PER_ALLOWED = 10_000


def _vendor_import_block(manifest: dict[str, object]) -> dict[str, object] | None:
    """The ``import_source`` block of a session made by an offline vendor-file importer, else None.

    Only a manifest that names a known vendor takes the import path below; every other
    manifest (every live recording) keeps the bridge-provenance rules unchanged.
    """
    value = manifest.get("import_source")
    if not isinstance(value, dict):
        return None
    block = cast(dict[str, object], value)
    return block if str(block.get("vendor") or "") in VENDOR_IMPORT_VENDORS else None


def _vendor_import_training_reasons(block: dict[str, object], trades: int) -> list[str]:
    """Why an IMPORTED session is not trusted for model training.

    An import has no live bridge, so the bridge rules cannot apply and are not faked. They are
    replaced by evidence the importer measured (its quality verdict already blocks replay above,
    so it blocks training too), and training additionally needs an explicit opt-in made when
    the files were imported (the default is off).
    """
    reasons: list[str] = []
    if block.get("allow_model_training") is not True:
        reasons.append("imported session: model training was not enabled for this import (opt-in)")
    covered = _as_int(block.get("trades_with_aggressor_side")) or 0
    left_out = _as_int(block.get("trades_left_out_no_aggressor")) or 0
    too_many_unsided = left_out * IMPORT_UNSIDED_TRADES_PER_ALLOWED > covered + left_out
    if trades > 0 and (covered != trades or too_many_unsided):
        reasons.append(
            f"imported session: aggressor-side coverage incomplete ({covered}/{trades} trades, {left_out} left out)"
        )
    return reasons


def _invalid_manifest_entry(manifest_path: Path, reason: str) -> SessionEntry:
    """Return an auditable fail-closed entry for unreadable or invalid JSON."""
    return SessionEntry(
        session_id=manifest_path.parent.name,
        manifest_path=manifest_path,
        provenance=PROVENANCE_UNKNOWN,
        is_delayed=False,
        finalized=False,
        active=True,
        continuity_status="unreadable",
        depth_updates=0,
        trades=0,
        dropped_message_count=0,
        malformed_event_count=0,
        rejected_event_count=0,
        missed_trade_event_count=0,
        utc_start=None,
        utc_end=None,
        eligible_for_analysis=False,
        eligible_for_order_flow_replay=False,
        eligible_for_model_training=False,
        valid_for_live_decisions=False,
        reasons=(reason,),
        model_training_reasons=(reason,),
    )


def build_catalog(raw_root: Path) -> tuple[SessionEntry, ...]:
    """Scan ``raw_root`` for session manifests and classify each (read-only)."""
    if not raw_root.is_dir():
        return ()
    entries: list[SessionEntry] = []
    streams: dict[Path, dict[str, object]] = {}
    for manifest_path in sorted(raw_root.glob("*/*/session_manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # An actively-writing or truncated manifest remains visible and
            # fails closed instead of aborting discovery.
            entries.append(_invalid_manifest_entry(
                manifest_path,
                "manifest unreadable: active or truncated",
            ))
            continue
        if not isinstance(manifest, dict):
            # Valid JSON with the wrong top-level shape is malformed, not an
            # absent session. Keep it in the catalog so exclusion counts and
            # provenance audits account for every discovered manifest.
            entries.append(_invalid_manifest_entry(
                manifest_path,
                "manifest invalid: top-level JSON value must be an object",
            ))
            continue
        entries.append(classify_manifest(manifest, manifest_path))
        streams[manifest_path] = manifest
    return _carry_delay_along_streams(tuple(entries), streams)


# A bridge session whose stream numbering continues a delayed session's (within this many
# events, starting within this many seconds of its end) is the same feed connection: a
# session opened by rotation after data loss. Before the rotation fix such a session never
# saw the connection's ``delayed_mode`` event and was labelled REAL_REALTIME, although the
# CME halt sits 900 s late in it too (2026-08-06 x3, 08-07, 08-12).
_STREAM_JOIN_MAX_EVENTS = 100_000
_STREAM_JOIN_MAX_SECONDS = 120.0


def _carry_delay_along_streams(
    entries: tuple[SessionEntry, ...], manifests: dict[Path, dict[str, object]],
) -> tuple[SessionEntry, ...]:
    """Relabel, at read time, live-labelled sessions that continue a delayed stream."""
    bridge = [
        entry for entry in entries
        if entry.manifest_path in manifests
        and _vendor_import_block(manifests[entry.manifest_path]) is None
        and entry.utc_start is not None
    ]
    bridge.sort(key=lambda entry: (str(entry.utc_start), str(entry.manifest_path)))
    fixed: dict[Path, SessionEntry] = {}
    previous: SessionEntry | None = None
    for entry in bridge:
        current = entry
        if (
            previous is not None
            and previous.is_delayed
            and current.provenance == PROVENANCE_REAL_REALTIME
            and _continues_stream(manifests[previous.manifest_path], previous,
                                  manifests[current.manifest_path], current)
        ):
            current = replace(
                current,
                provenance=PROVENANCE_REAL_DELAYED,
                is_delayed=True,
                valid_for_live_decisions=False,
                feed_delay_minutes=previous.feed_delay_minutes,
                notes=current.notes + (
                    f"labelled REAL_REALTIME, but it continues the stream of delayed session "
                    f"{previous.session_id}: treated as delayed by {previous.feed_delay_minutes} min",
                ),
            )
            fixed[current.manifest_path] = _apply_research_reservation(current)
        previous = current
    if not fixed:
        return entries
    return tuple(fixed.get(entry.manifest_path, entry) for entry in entries)


def _continues_stream(
    before: dict[str, object], first: SessionEntry, after: dict[str, object], second: SessionEntry,
) -> bool:
    last = _as_int(_bridge_value(before, "last_stream_sequence"))
    start = _as_int(_bridge_value(after, "first_stream_sequence"))
    if last is None or start is None or not 0 < start - last <= _STREAM_JOIN_MAX_EVENTS:
        return False
    try:
        ended = datetime.fromisoformat(str(first.utc_end))
        began = datetime.fromisoformat(str(second.utc_start))
    except (TypeError, ValueError):
        return False
    return abs((began - ended).total_seconds()) <= _STREAM_JOIN_MAX_SECONDS


def _bridge_value(manifest: dict[str, object], key: str) -> object:
    bridge = manifest.get("bridge_provenance")
    return bridge.get(key) if isinstance(bridge, dict) else None


def eligibility_report(entries: Iterable[SessionEntry]) -> dict[str, object]:
    """Summarize a catalog for the smoke test / daily coverage view."""
    items = tuple(entries)
    eligible = [entry for entry in items if entry.eligible_for_analysis]
    model_training_exclusion_reasons = Counter(
        reason
        for entry in items
        if not entry.eligible_for_model_training
        for reason in entry.model_training_reasons
    )
    return {
        "total_sessions": len(items),
        "finalized": sum(1 for entry in items if entry.finalized),
        "active_skipped": sum(1 for entry in items if entry.active),
        "synthetic": sum(1 for entry in items if entry.provenance == PROVENANCE_SYNTHETIC),
        "real_delayed": sum(1 for entry in items if entry.provenance == PROVENANCE_REAL_DELAYED),
        "eligible_for_analysis": len(eligible),
        "eligible_for_order_flow_replay": sum(
            1 for entry in items if entry.eligible_for_order_flow_replay
        ),
        "eligible_for_model_training": sum(
            1 for entry in items if entry.eligible_for_model_training
        ),
        "model_training_exclusion_reasons": dict(
            sorted(model_training_exclusion_reasons.items())
        ),
        "valid_for_live_decisions": sum(1 for entry in items if entry.valid_for_live_decisions),
    }


def _derive_provenance(synthetic: bool, is_delayed: bool, source_mode: str) -> str:
    if synthetic:
        return PROVENANCE_SYNTHETIC
    if is_delayed:
        return PROVENANCE_REAL_DELAYED
    if source_mode in {"replay", "historical"}:
        return PROVENANCE_REAL_REPLAY
    if source_mode == "live":
        return PROVENANCE_REAL_REALTIME
    return PROVENANCE_UNKNOWN


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None
