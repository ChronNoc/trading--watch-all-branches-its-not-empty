"""Automatic, idempotent post-finalization episode builds (STAGE 4).

When a session finalizes cleanly, its episodes should be built automatically in
the background - but never for an active recording, and never twice for the same
inputs. A build is keyed by the session, source hashes, code versions, entry mode,
and replay policy; if the persisted build summary already matches that key, the
session is skipped. Build status and any error are persisted so a failure is
visible and does not silently vanish.

This module is deliberately thread-agnostic at its core: :func:`run_pending_builds`
is a plain function, and :func:`schedule_pending_builds` is the thin wrapper that
runs it on a daemon thread so the GUI stays responsive.
"""

from __future__ import annotations

import json
import sys
import threading
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.paper.options import (
    read_entry_settings,
    read_scalping_cadence,
    read_stop_settings,
    read_strategy_profile,
    read_target_reward_risk,
)
from app.research.episode_builder import (
    BUILDER_VERSION,
    STRATEGY_VERSION,
    BuildResult,
    EpisodeConfig,
    _source_hashes,
    build_episodes,
    entry_mode_tag,
    replay_policy_tag,
    write_episode_artifacts,
)
from app.research.session_catalog import SessionEntry, build_catalog

# The offline build matches PAPER's strategy profile, entry mode, and exit policy
# so training labels use the same deterministic rules. Account/governor gates are
# intentionally separate: episodes measure each accepted signal independently.
PRODUCTION_CONFIG = Path("config/production_config.yaml")


def _episode_config() -> EpisodeConfig:
    """Return replay settings that match PAPER's profile and exit policy."""
    settings: dict[str, object] = {
        **read_entry_settings(PRODUCTION_CONFIG),
        **read_stop_settings(PRODUCTION_CONFIG),
    }
    cadence = read_scalping_cadence(PRODUCTION_CONFIG)
    settings["strategy_profile"] = read_strategy_profile(PRODUCTION_CONFIG)
    settings["target_reward_risk"] = read_target_reward_risk(PRODUCTION_CONFIG)
    settings["timeout_seconds"] = int(cadence["time_stop_seconds"])
    settings.update(cadence)
    return EpisodeConfig(**settings)  # type: ignore[arg-type]

OUTCOME_BUILT = "built"
OUTCOME_SKIPPED_UP_TO_DATE = "skipped_up_to_date"
OUTCOME_SKIPPED_ACTIVE = "skipped_active"
OUTCOME_SKIPPED_INELIGIBLE = "skipped_ineligible"
OUTCOME_SKIPPED_BUSY = "skipped_busy"
OUTCOME_FAILED = "failed"


@dataclass(frozen=True, slots=True)
class BuildStatus:
    """Outcome of considering one session for an automatic build."""

    session_id: str
    outcome: str
    reason: str
    completed: int = 0
    accepted: int = 0
    error: str = ""


def build_signature(session_dir: Path) -> dict[str, object]:
    """Return the idempotency signature for a session's current inputs."""
    config = _episode_config()
    return {
        "source_file_hashes": _source_hashes(session_dir),
        "builder_version": BUILDER_VERSION,
        "strategy_version": STRATEGY_VERSION,
        "entry_mode": entry_mode_tag(config),
        "replay_policy": replay_policy_tag(config),
    }


def build_outputs(session_id: str, processed_root: Path, labels_root: Path) -> tuple[Path, ...]:
    """Return the expected artifacts, including empty ledgers for valid zero-trade sessions."""
    return (processed_root / f"{session_id}.build.json", processed_root / f"{session_id}.decisions.jsonl",
            processed_root / f"{session_id}.episodes.jsonl", labels_root / f"{session_id}.labels.jsonl")


def needs_build(session_id: str, session_dir: Path, processed_root: Path, labels_root: Path | None = None) -> tuple[bool, str]:
    """Return (needs_build, reason) by comparing current inputs to the last build.

    A rebuild is required when there is no prior summary or any source, code,
    entry, profile, or exit-policy input changed. Unchanged inputs are skipped.
    """
    summary_path = processed_root / f"{session_id}.build.json"
    if not summary_path.is_file():
        return True, "no prior build summary"
    try:
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return True, "prior build summary unreadable"
    if not isinstance(prior, dict):
        return True, "prior build summary malformed"
    signature = build_signature(session_dir)
    if prior.get("builder_version") != signature["builder_version"]:
        return True, "builder version changed"
    if prior.get("strategy_version") != signature["strategy_version"]:
        return True, "strategy version changed"
    if prior.get("source_file_hashes") != signature["source_file_hashes"]:
        return True, "source data changed"
    if prior.get("entry_mode") != signature["entry_mode"]:
        return True, "entry mode changed"
    if prior.get("replay_policy") != signature["replay_policy"]:
        return True, "replay policy changed"
    if any(not path.is_file() for path in build_outputs(session_id, processed_root, labels_root or processed_root.parent / "labels")):
        return True, "missing episode, decision or label output"
    return False, "up to date"


def build_finalized_session(
    entry: SessionEntry,
    *,
    processed_root: Path,
    labels_root: Path,
) -> BuildStatus:
    """Build one session's episodes if needed; never touch an active recording."""
    with session_build(entry, processed_root, labels_root) as plan:
        if isinstance(plan, BuildStatus):
            return plan
        try:
            result = build_episodes(entry.manifest_path.parent, session_id=entry.session_id,
                                    provenance=entry.provenance, config=_episode_config())
            return record_build(result, plan, processed_root=processed_root, labels_root=labels_root)
        except Exception as exc:  # noqa: BLE001 - persist any failure, do not crash the worker
            return record_build_failure(entry.session_id, plan, exc, processed_root=processed_root)


@contextmanager
def session_build(entry: SessionEntry, processed_root: Path, labels_root: Path | None = None):
    """Decide whether a session needs its episodes built, holding its build lock meanwhile.

    Yields a final :class:`BuildStatus` when there is nothing to build (an active recording, an
    ineligible session, another builder at work, or an up-to-date build), otherwise the reason a
    build is required: the caller then replays the session with ``_episode_config()`` and hands
    the result to :func:`record_build` (or the error to :func:`record_build_failure`) before
    leaving the block.
    """
    if entry.active or not entry.finalized:
        yield BuildStatus(entry.session_id, OUTCOME_SKIPPED_ACTIVE, "session is active/not finalized")
        return
    if not entry.eligible_for_analysis:
        yield BuildStatus(entry.session_id, OUTCOME_SKIPPED_INELIGIBLE, "not analysis-eligible")
        return
    session_dir = entry.manifest_path.parent
    with _session_build_lock(processed_root, entry.session_id) as acquired:
        if not acquired:
            yield BuildStatus(entry.session_id, OUTCOME_SKIPPED_BUSY, "another automatic builder owns this session")
            return
        required, reason = needs_build(entry.session_id, session_dir, processed_root, labels_root)
        if required:
            yield reason
            return
        # Idempotent does not mean empty: surface the already-built evidence
        # in import progress/reports instead of replacing its counts with 0.
        summary_path = processed_root / f"{entry.session_id}.build.json"
        try:
            prior = json.loads(summary_path.read_text(encoding="utf-8"))
            completed = int(prior.get("completed", 0) or 0)
            accepted = int(prior.get("accepted_candidates", 0) or 0)
        except (OSError, json.JSONDecodeError, AttributeError, TypeError, ValueError):
            completed = accepted = 0
        yield BuildStatus(
            entry.session_id,
            OUTCOME_SKIPPED_UP_TO_DATE,
            reason,
            completed=completed,
            accepted=accepted,
        )


def record_build(result: "BuildResult", reason: str, *, processed_root: Path, labels_root: Path) -> BuildStatus:
    """Write a finished build's artifacts and status (inside the session's ``session_build`` block)."""
    write_episode_artifacts(result, processed_root=processed_root, labels_root=labels_root)
    _write_status(processed_root, result.session_id, OUTCOME_BUILT, reason, error="")
    return BuildStatus(
        result.session_id, OUTCOME_BUILT, reason,
        completed=result.completed, accepted=result.accepted_candidates,
    )


def record_build_failure(session_id: str, reason: str, error: BaseException, *, processed_root: Path) -> BuildStatus:
    """Persist a failed build so it is visible and does not silently vanish."""
    detail = f"{type(error).__name__}: {error}"
    trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    _write_status(processed_root, session_id, OUTCOME_FAILED, reason, error=detail, tb=trace)
    return BuildStatus(session_id, OUTCOME_FAILED, reason, error=detail)


@contextmanager
def _session_build_lock(processed_root: Path, session_id: str):
    """Hold a crash-safe OS lock so importer and backend never rebuild together."""
    processed_root.mkdir(parents=True, exist_ok=True)
    path = processed_root / f"{session_id}.build.lock"
    handle = path.open("a+b")
    acquired = False
    try:
        if path.stat().st_size == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except (OSError, BlockingIOError):
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                handle.seek(0)
                if sys.platform == "win32":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def run_pending_builds(
    raw_root: Path,
    processed_root: Path,
    labels_root: Path,
) -> list[BuildStatus]:
    """Build every finalized, eligible session whose inputs changed. Idempotent."""
    from app.runtime.heavy_work import heavy_work

    with heavy_work(raw_root):
        return _build_pending(raw_root, processed_root, labels_root)


def _build_pending(raw_root: Path, processed_root: Path, labels_root: Path) -> list[BuildStatus]:
    catalog = build_catalog(raw_root)
    statuses: list[BuildStatus] = []
    for entry in catalog:
        statuses.append(build_finalized_session(entry, processed_root=processed_root, labels_root=labels_root))
    return statuses


def schedule_pending_builds(
    raw_root: Path,
    processed_root: Path,
    labels_root: Path,
    *,
    on_complete: "Sequence[object] | None" = None,
    done_callback=None,
) -> threading.Thread:
    """Run :func:`run_pending_builds` in ONE separate low-priority process; return the waiting thread.

    Keeps the GUI responsive: the caller can join or poll ``done_callback``. The builds themselves
    run in a child process with one compute thread at below-normal priority (they used to run on
    a thread inside the recording backend, sharing its interpreter lock with the live receiver for
    hours after a strategy change), so a rebuild can neither slow capture nor overload the PC.
    """
    def _worker() -> None:
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool

        from app.runtime.background_limits import research_worker_initializer

        try:
            with ProcessPoolExecutor(max_workers=1, initializer=research_worker_initializer) as pool:
                statuses = pool.submit(run_pending_builds, raw_root, processed_root, labels_root).result()
        except (BrokenProcessPool, OSError):
            # A later maintenance cycle retries. Never fall back to computing in the recorder.
            statuses = []
        if done_callback is not None:
            done_callback(statuses)

    thread = threading.Thread(target=_worker, name="episode-build-worker", daemon=True)
    thread.start()
    return thread


def _write_status(processed_root: Path, session_id: str, outcome: str, reason: str, *, error: str, tb: str = "") -> None:
    processed_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "session_id": session_id,
        "outcome": outcome,
        "reason": reason,
        "error": error,
        "traceback": tb,
        "recorded_utc": datetime.now(UTC).isoformat(),
        "builder_version": BUILDER_VERSION,
        "strategy_version": STRATEGY_VERSION,
    }
    path = processed_root / f"{session_id}.buildstatus.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
