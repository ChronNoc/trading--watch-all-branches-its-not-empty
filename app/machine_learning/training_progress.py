"""How far an offline training run has got, for a progress bar.

The run writes one small JSON file (``runtime/training_progress.json`` by default), atomically and
at most about once a second; the GUI reads it. Progress is measured in market events replayed,
the bulk of the work: every training size rebuilds its dataset from the eligible sessions, so the
whole run is ``sizes x events``. Fitting and validating the model afterwards is quick and is shown
as its own stage. Nothing here influences the training itself.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

DEFAULT_PROGRESS_PATH = Path("runtime/training_progress.json")
# A run's state -> the theme's semantic badge state: ONE table for every place that shows a run.
BADGE_STATES = {"queued": "neutral", "running": "neutral", "finished": "ok", "stopped": "warn", "failed": "fail"}
_WRITE_EVERY_SECONDS = 1.0
# A running run rewrites the file at least this often; older means it stopped without saying so
# (closed, crashed, the PC restarted).
STALE_AFTER_SECONDS = 180.0
_REPLACE_ATTEMPTS = 5            # a file being read is usually free again within milliseconds
_REPLACE_RETRY_SECONDS = 0.05


class TrainingProgress:
    """Written by a training run: sizes (candidates) -> sessions -> events."""

    def __init__(
        self,
        path: Path = DEFAULT_PROGRESS_PATH,
        *,
        clock: Callable[[], float] = time.time,
        mirror_path: Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.mirror_path = Path(mirror_path) if mirror_path is not None else None
        self._clock = clock
        self._started = clock()
        self._last_write = 0.0
        self._state: dict[str, object] = {
            "status": "running", "started_at": self._started, "updated_at": self._started,
            "candidates_total": 0, "candidate_index": 0, "candidate_label": "",
            "stage": "starting", "sessions_total": 0, "session_index": 0, "session_id": "",
            "events_total": 0, "events_before_session": 0, "events_done": 0,
            "candidates_done_fraction": 0.0, "message": "", "results": [],
        }

    # -- the run reports ------------------------------------------------------------------------

    def plan(self, candidates: int) -> None:
        """How many training sizes this run will train."""
        self._state["candidates_total"] = max(0, int(candidates))
        self._write(force=True)

    def begin_candidate(self, label: str) -> None:
        """A new size starts (its dataset is built, or reused when identical)."""
        self._state["candidate_index"] = int(self._state["candidate_index"]) + 1
        # More than planned (a size that failed does not count against the run's limit): the
        # total grows rather than showing "size 4 of 3".
        self._state["candidates_total"] = max(int(self._state["candidates_total"]),
                                              int(self._state["candidate_index"]))
        self._state.update(candidate_label=label, stage="building data", sessions_total=0, session_index=0,
                           session_id="", events_total=0, events_before_session=0, events_done=0)
        self._write(force=True)

    def plan_sessions(self, events_by_session: list[tuple[str, int]]) -> None:
        """The sessions this size reads, with their event counts (from the catalog)."""
        self._state["sessions_total"] = len(events_by_session)
        self._state["events_total"] = sum(max(0, count) for _, count in events_by_session)
        self._write(force=True)

    def begin_session(self, session_id: str, events_before: int) -> None:
        self._state["session_index"] = int(self._state["session_index"]) + 1
        self._state.update(session_id=session_id, events_before_session=events_before, events_done=events_before)
        self._write(force=True)

    def events(self, done_in_session: int) -> None:
        """Events replayed so far in the current session (cheap to call often)."""
        self._state["events_done"] = int(self._state["events_before_session"]) + max(0, done_in_session)
        self._write()

    def heartbeat(self) -> None:
        """Prove that a long-running stage is alive without changing its progress."""
        self._write(force=True)

    def overall(self, headline: str, fraction: float) -> None:
        """State the headline and the share of the WHOLE run that is done.

        For a run that is not "sizes x events" (the import pipeline replays many sessions side by
        side, then trains): it knows its own progress better than the size/session counters do.
        The classic counters are set to say the same, so a window still running older code (which
        reads only those) shows the same share and the headline as its label.
        """
        share = min(1.0, max(0.0, float(fraction)))
        self._state.update(
            headline=str(headline), fraction=share,
            candidates_total=1, candidate_index=1, candidate_label=str(headline), stage="building data",
            sessions_total=0, session_index=0, events_total=1000, events_before_session=0,
            events_done=round(min(1.0, share / 0.97) * 1000),
        )
        self._write(force=True)

    def note_result(self, label: str, result: str) -> None:
        """Add one finished piece of work to the results list without moving the size counters."""
        results = list(self._state["results"])  # type: ignore[arg-type]
        results.append({"size": label, "result": result})
        self._state["results"] = results
        self._write(force=True)

    def stage(self, name: str) -> None:
        """A later stage of the current size: "training", "validating"."""
        self._state["stage"] = name
        if name != "building data":
            self._state["events_done"] = self._state["events_total"]
        self._write(force=True)

    def end_candidate(self, result: str) -> None:
        results = list(self._state["results"])  # type: ignore[arg-type]
        results.append({"size": self._state["candidate_label"], "result": result})
        total = max(1, int(self._state["candidates_total"]))
        self._state.update(results=results, candidates_done_fraction=min(1.0, len(results) / total))
        self._write(force=True)

    def finish(self, message: str) -> None:
        self._state.update(status="finished", stage="done", message=message, candidates_done_fraction=1.0)
        self._write(force=True)

    def fail(self, message: str) -> None:
        self._state.update(status="failed", message=message)
        self._write(force=True)

    def queued(self, message: str) -> None:
        """Report that a durable request is waiting for resource admission."""
        self._state.update(status="queued", stage="waiting", message=message)
        self._write(force=True)

    def resume_published_progress(self) -> None:
        """Continue the same run after its child wrote progress under the shared slot."""
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(state, dict) and state.get("started_at") == self._started:
            self._state.update(state)

    # -- writing --------------------------------------------------------------------------------

    def _write(self, *, force: bool = False) -> None:
        """Write the file; NEVER raise. Reporting must not be able to stop a training run.

        On Windows, replacing a file another process is reading at that instant (the GUI reads it
        every second) is refused with "Access is denied"; on 2026-11-10 that error escaped and
        failed two training sizes. A refused write is retried briefly, then skipped: the next
        report writes the newer state anyway.
        """
        now = self._clock()
        if not force and now - self._last_write < _WRITE_EVERY_SECONDS:
            return
        self._last_write = now
        self._state["updated_at"] = now
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(self._state), encoding="utf-8")
        except OSError:
            return
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, self.path)
                self._write_mirror()
                return
            except OSError:
                if attempt + 1 < _REPLACE_ATTEMPTS:
                    time.sleep(_REPLACE_RETRY_SECONDS)

    def _write_mirror(self) -> None:
        """Publish incremental human-readable results to the Reports tab."""
        if self.mirror_path is None:
            return
        total = max(1, int(self._state["candidates_total"]))
        index = int(self._state["candidate_index"])
        results = tuple(self._state.get("results") or ())
        headline = str(self._state.get("headline") or "")
        lines = [
            "# Automatic import pipeline — current progress",
            "",
            "Provenance: REAL_REPLAY. Offline/shadow-only; LIVE trading remains locked.",
            "",
            f"- Status: {self._state['status']}",
            *((f"- Now: {headline}", f"- Done: {float(self._state.get('fraction') or 0.0):.0%}") if headline else (
                f"- Stage: {self._state['stage']}",
                f"- Current step: {index} of {total}",
                f"- Current work: {self._state['candidate_label']}",
            )),
            f"- Message: {self._state['message'] or 'working'}",
            "",
            "## Completed results",
            "",
        ]
        lines.extend(
            f"- {item.get('size')}: {item.get('result')}"
            for item in results
            if isinstance(item, dict)
        )
        if not results:
            lines.append("- None yet.")
        temporary = self.mirror_path.with_name(self.mirror_path.name + ".tmp")
        try:
            self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(temporary, self.mirror_path)
        except OSError:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class TrainingProgressView:
    """What a progress bar shows."""

    state: str            # running | finished | failed | stopped
    fraction: float       # 0..1 over the whole run
    headline: str         # e.g. "Model 2 of 9 (random forest, 8-tick target / 8-tick stop) - building data: session 3 of 6"
    detail: str           # e.g. "41% - about 25 min left"
    results: tuple[str, ...]


def read_training_progress(
    path: Path = DEFAULT_PROGRESS_PATH, *, now: float | None = None,
) -> TrainingProgressView | None:
    """The latest run's progress, or None when no run has written any (or it cannot be read)."""
    from app.runtime.heavy_work import exclusive_file

    view = _published_progress(path, now=now)
    waiting = Path(path).with_suffix(".queue.lock")
    if (view is None or view.state != "running") and waiting.is_file():
        with exclusive_file(waiting) as free:
            if not free:
                return TrainingProgressView("queued", 0.0, "Imported data is queued",
                                            "Waiting for the offline worker", view.results if view else ())
    return view


@lru_cache(maxsize=16)
def _saved_model_outcomes(report: Path, mtime_ns: int, size: int) -> str:
    """Summarize the immutable validation attempts behind a completed import report."""
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
        states = Counter(str(item["validation_state"]).lower() for item in payload["model_attempts"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    return "Model validation: " + ", ".join(f"{count} {name}" for name, count in sorted(states.items())) if states else ""


def _completed_model_summary(path: Path, message: str) -> str:
    _, marker, ref = message.rpartition("Report: ")
    if not marker:
        return ""
    report = Path(ref).with_suffix(".json")
    root = path.resolve().parent.parent
    if report.name != "import_pipeline.json" or report.parent.parent not in (
        root / "reports" / "import_pipeline", root / "data" / "reports" / "import_pipeline",
    ):
        return ""
    try:
        stat = report.stat()
    except OSError:
        return ""
    return _saved_model_outcomes(report, stat.st_mtime_ns, stat.st_size)


def _published_progress(path: Path, *, now: float | None) -> TrainingProgressView | None:
    try:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    now = time.time() if now is None else now
    try:
        index = max(0, int(state.get("candidate_index") or 0))
        total = max(1, int(state.get("candidates_total") or 0), index)
        events_total = max(0, int(state.get("events_total") or 0))
        events_done = min(events_total, max(0, int(state.get("events_done") or 0)))
        updated = float(state.get("updated_at") or 0.0)
        started = float(state.get("started_at") or updated)
    except (TypeError, ValueError):
        return None
    status = str(state.get("status") or "running")
    stage = str(state.get("stage") or "")
    within = events_done / events_total if events_total else 0.0
    if stage in ("training", "validating"):
        within = 1.0
    fraction = 1.0 if status == "finished" else min(1.0, max(0.0, ((max(index, 1) - 1) + within * 0.97) / total))
    stated_headline = state.get("headline")
    stated_fraction = state.get("fraction")
    if isinstance(stated_fraction, (int, float)) and not isinstance(stated_fraction, bool) and status != "finished":
        fraction = min(1.0, max(0.0, float(stated_fraction)))     # the run stated its own overall progress
    results = tuple(f"{item.get('size')}: {item.get('result')}" for item in state.get("results") or []
                    if isinstance(item, dict))
    if status == "running" and now - updated > STALE_AFTER_SECONDS:
        status = "stopped"
    if status == "finished":
        message = str(state.get("message") or "")
        summary = _completed_model_summary(path, message)
        return TrainingProgressView("finished", 1.0, "Training finished", message, (*results, summary) if summary else results)
    if status == "queued":
        return TrainingProgressView(status, 0.0, "Waiting for the offline worker", str(state.get("message") or ""), results)
    if status in ("failed", "stopped"):
        why = str(state.get("message") or "") if status == "failed" else (
            f"no update for {int((now - updated) // 60)} min: the run was closed or the PC restarted")
        return TrainingProgressView(status, fraction, f"Training {status} at {fraction:.0%}", why, results)
    label = str(state.get("candidate_label") or "")
    sessions = int(state.get("sessions_total") or 0)
    session = int(state.get("session_index") or 0)
    where = (f"building data: session {session} of {sessions}" if stage == "building data" and sessions
             else stage or "starting")
    headline = f"Model {max(index, 1)} of {total}" + (f" ({label})" if label else "") + f" - {where}"
    if isinstance(stated_headline, str) and stated_headline:
        headline = stated_headline
    elapsed = max(0.0, now - started)
    if fraction >= 0.02 and elapsed > 0:
        left = elapsed / fraction * (1 - fraction)
        eta = f"about {int(left // 3600)} h {int(left % 3600 // 60)} min left" if left >= 3600 else \
            f"about {max(1, int(left // 60))} min left"
        # Adding to an aware epoch also works for synthetic near-1970 clocks on
        # Windows, where ``datetime.fromtimestamp`` rejects negative local time.
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        local_now = (epoch + timedelta(seconds=now)).astimezone()
        finish_at = (epoch + timedelta(seconds=now + left)).astimezone()
        finish_label = (
            finish_at.strftime("%H:%M")
            if finish_at.date() == local_now.date()
            else finish_at.strftime("%a %d %b %H:%M")
        )
        eta = f"{eta} · ETA {finish_label}"
    else:
        eta = "working out the time left"
    return TrainingProgressView("running", fraction, headline, f"{fraction:.0%} - {eta}", results)
