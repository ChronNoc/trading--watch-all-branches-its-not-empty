"""Automatic processing of imported historical sessions: replay, research, training, report.

A finished import leaves a small request file and starts this pipeline in a detached,
low-priority process. The process survives the window closing, drains the requests that
arrived while it was busy, and reports through the progress file that the importer and the
main dashboard both read.

For the requested sessions it runs two steps:

1. **Replay.** Each session is read ONCE (``app.research.session_pass``), and that one pass
   produces everything that needs its events: the episode labels, the entry-signal research of
   every candidate, and the training rows of every label size. Sessions are independent of
   each other, so they run side by side in one worker pool, largest first. Training-eligible
   sessions that were not requested but have no stored rows yet get their rows the same way.

2. **Models.** Datasets are assembled from the stored rows, the challenger models are
   trained and validated, a report is written and a notification shown.

Nobody has to push it along. ``ensure_import_pipeline`` (called when the backend starts,
every few minutes while it runs, and when the import window opens) restarts the runner
while requests are waiting, and queues imported sessions whose results are missing or were
produced by different code or settings. What each session went through is recorded beside
the queue, so finished work is never repeated and a session that keeps failing is retried
only a few times.

Only offline evidence is produced: replay labels, experimental entry-candidate research,
governed challenger validation, and a report. Nothing in this module can enable LIVE
trading or submit an order.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from decimal import Decimal
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Sequence

from app.machine_learning.training_progress import DEFAULT_PROGRESS_PATH, TrainingProgress
from app.runtime.background_limits import (
    BACKGROUND_CPU_PERCENT,
    background_worker_cap,
    research_worker_initializer,
)

if TYPE_CHECKING:
    from app.machine_learning.challenger_pipeline import DatasetBuildConfig, SessionRowsStatus
    from app.research.auto_research import ResearchResult
    from app.research.build_orchestrator import BuildStatus
    from app.research.research_service import ResearchJob
    from app.research.session_catalog import SessionEntry

# Raise when the pipeline itself changes what it produces for a session, so sessions processed
# by the older pipeline are queued again by themselves.
PIPELINE_VERSION = 2
# Sessions brought in from history files carry this provenance; live recordings are processed by
# the recording backend's own builders.
IMPORTED_PROVENANCE = "REAL_REPLAY"
# A session whose processing keeps failing is retried this many times, then left alone (and shown
# as failed) until its inputs, the code or the settings change.
MAX_ATTEMPTS = 3
# Share of the progress bar given to the replay step when models are trained afterwards.
_REPLAY_SHARE = 0.9
# Rough relative cost per event of a session's pass: only used to start the longest work first
# and to weigh the progress bar. A pass that only stores training rows evaluates no strategy.
_FULL_PASS_COST = 1.0
_ROWS_ONLY_COST = 0.4


@contextmanager
def _progress_heartbeat(progress: TrainingProgress, *, interval_seconds: float = 30.0) -> Iterator[None]:
    """Keep a long synchronous stage visibly alive while it runs."""
    stopped = threading.Event()

    def beat() -> None:
        while not stopped.wait(interval_seconds):
            progress.heartbeat()

    thread = threading.Thread(target=beat, name="import-progress-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join(timeout=max(1.0, interval_seconds))


# --- Requests: a small persistent queue -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImportPipelineRequest:
    """One idempotent request to process newly imported session IDs."""

    raw_root: str
    session_ids: tuple[str, ...]
    allow_training: bool
    requested_at_utc: str


def progress_path_for(raw_root: Path) -> Path:
    """Return the shared progress file for a recording root."""
    root = Path(raw_root).resolve()
    if root.name == "raw" and root.parent.name == "data":
        return root.parent.parent / DEFAULT_PROGRESS_PATH
    return root.parent / "runtime" / "training_progress.json"


def state_root_for(raw_root: Path) -> Path:
    """Return the persistent research-state directory beside ``raw_root``."""
    return Path(raw_root).resolve().parent / "research_state"


def enqueue_import_pipeline(
    raw_root: Path,
    session_ids: Sequence[str],
    *,
    allow_training: bool,
    launch: bool = True,
) -> Path | None:
    """Persist a post-import request and optionally start its detached runner.

    Duplicate/empty IDs are removed; a request with no sessions but ``allow_training`` asks for
    the models alone to be brought up to date.  The queue file is written atomically, so a
    power loss can leave either the complete request or no request, never a
    partial JSON document.
    """
    ids = tuple(sorted({str(item) for item in session_ids if str(item)}))
    if not ids and not allow_training:
        return None                 # no sessions and no training: nothing to ask for
    raw_root = Path(raw_root).resolve()
    queue = state_root_for(raw_root) / "import_pipeline_queue"
    queue.mkdir(parents=True, exist_ok=True)
    request = ImportPipelineRequest(
        raw_root=str(raw_root),
        session_ids=ids,
        allow_training=bool(allow_training),
        requested_at_utc=datetime.now(UTC).isoformat(),
    )
    path = queue / f"request_{time.time_ns()}_{uuid.uuid4().hex[:8]}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(asdict(request), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    if launch:
        _launch_runner(raw_root)
    return path


# A request file is ``request_<time>_<8 hex>.json``. A request that failed is renamed
# ``….failed.json`` (an unreadable one ``….invalid.json``) and kept for inspection; the pattern
# ``request_*.json`` alone would match those too and run a failing request again and again.
_REQUEST_NAME = re.compile(r"^request_\d+_[0-9a-f]{8}\.json$")


def is_request_file(path: Path) -> bool:
    """Whether ``path`` is a waiting or running request (not a failed or invalid one kept aside)."""
    return bool(_REQUEST_NAME.match(path.name))


def _request_files(folder: Path) -> list[Path]:
    return [path for path in sorted(folder.glob("request_*.json")) if is_request_file(path)]


def _pending_request_files(raw_root: Path) -> list[Path]:
    state_root = state_root_for(raw_root)
    return [
        path
        for folder in ("import_pipeline_queue", "import_pipeline_inflight")
        for path in _request_files(state_root / folder)
    ]


def resume_pending_import_pipeline(raw_root: Path) -> bool:
    """Restart the detached runner when a saved request survived an interruption."""
    raw_root = Path(raw_root).resolve()
    pending = bool(_pending_request_files(raw_root))
    if pending:
        _launch_runner(raw_root)
    return pending


def runner_is_alive(raw_root: Path) -> bool:
    """Whether a pipeline runner currently holds this recording root's lock."""
    with _exclusive_runner(state_root_for(raw_root) / "import_pipeline.lock") as acquired:
        return not acquired


def ensure_import_pipeline(raw_root: Path) -> bool:
    """Make sure everything imported is processed or being processed; True if a runner was started.

    Safe to call as often as wanted, from any process: with a runner at work it does nothing;
    otherwise it queues imported sessions that still need processing and starts the runner if
    anything is waiting. This is what lets the pipeline carry on by itself after the PC restarts,
    a crash, or a change of strategy settings.
    """
    raw_root = Path(raw_root).resolve()
    if runner_is_alive(raw_root):
        return False
    enqueue_unprocessed_sessions(raw_root, launch=False)
    if (not _pending_request_files(raw_root) and models_out_of_date(raw_root)
            and not purchased_days_still_arriving(raw_root)):
        enqueue_import_pipeline(raw_root, (), allow_training=True, launch=False)
    return resume_pending_import_pipeline(raw_root)


# A purchase records each day in the download ledger when it is bought; the importer then downloads
# and imports it before buying the next. Days bought but not imported, or a purchase this recent,
# mean more days are on the way (unless the ledger has not moved for hours: a stopped purchase).
_PURCHASE_STALE_SECONDS = 6 * 3600.0
_PURCHASE_RECENT_SECONDS = 15 * 60.0


def _day_imported(raw_root: Path, day: str) -> bool:
    for manifest in (Path(raw_root) / day).glob("session_*__databento/session_manifest.json"):
        try:
            if json.loads(manifest.read_text(encoding="utf-8")).get("utc_end"):
                return True
        except (OSError, ValueError, AttributeError):
            continue
    return False


def purchased_days_still_arriving(raw_root: Path) -> int:
    """How many bought Databento days are still downloading or importing (0: none on the way).

    While a buy/download run is going (it records itself), at least 1; once it has ended, 0, even if
    a bought day never arrived (Databento still preparing it: the next run fetches it). Without that
    record (an importer from before 2026-11-16), the ledger's age decides.
    """
    from app.importers.databento_download import download_folder, download_run_active, read_ledger

    folder = download_folder(Path(raw_root).resolve())
    active = download_run_active(folder)
    if active is not None:
        if not active:
            return 0
        return max(1, sum(1 for day in read_ledger(folder) if not _day_imported(raw_root, day)))
    try:
        age = time.time() - (folder / "jobs.json").stat().st_mtime
    except OSError:
        return 0
    if age > _PURCHASE_STALE_SECONDS:
        return 0
    missing = sum(1 for day in read_ledger(folder) if not _day_imported(raw_root, day))
    if missing:
        return missing
    return 1 if age < _PURCHASE_RECENT_SECONDS else 0      # the next day is probably being bought


def _models_record_path(raw_root: Path) -> Path:
    return state_root_for(raw_root) / "import_pipeline_models.json"


def models_out_of_date(raw_root: Path) -> bool:
    """Whether the models were not yet trained for the current training data and code.

    The data revision names the code (Git revision, label builder) and every session fit for
    training, so a new trainable session, a commit or a label change all make it new. A revision
    whose training keeps failing is tried ``MAX_ATTEMPTS`` times, then left until it changes.
    """
    from app.research.session_catalog import build_catalog

    raw_root = Path(raw_root).resolve()
    if not any(entry.eligible_for_model_training for entry in build_catalog(raw_root)):
        return False
    try:
        record = json.loads(_models_record_path(raw_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    if not isinstance(record, dict) or record.get("revision") != _data_revision(raw_root):
        return True
    return record.get("status") != "done" and int(str(record.get("attempts", 0) or 0)) < MAX_ATTEMPTS


def _record_models(raw_root: Path, revision: str, problem: str) -> None:
    path = _models_record_path(raw_root)
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = {}
    same = isinstance(previous, dict) and previous.get("revision") == revision
    record = {
        "revision": revision,
        "status": "failed" if problem else "done",
        "attempts": (int(str(previous.get("attempts", 0) or 0)) if same else 0) + 1,
        "problem": problem,
        "finished_at_utc": datetime.now(UTC).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _launch_runner(raw_root: Path) -> None:
    """Start the queue runner detached and hidden; another runner safely exits."""
    repo_root = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        "-m",
        "tools.run_import_pipeline",
        "--raw-root",
        str(Path(raw_root).resolve()),
    ]
    kwargs: dict[str, object] = {
        "cwd": str(repo_root),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
            | int(getattr(subprocess, "DETACHED_PROCESS", 0))
        )
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(command, **kwargs)  # noqa: S603 - fixed local module, no shell


@contextmanager
def _exclusive_runner(lock_path: Path) -> Iterator[bool]:
    """Best-effort cross-platform single-runner lock released by the OS on crash."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    acquired = False
    try:
        handle.seek(0)
        if handle.tell() == 0:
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


def run_queued_import_pipelines(raw_root: Path) -> int:
    """Drain queued requests for ``raw_root``; return completed batch count."""
    raw_root = Path(raw_root).resolve()
    state_root = state_root_for(raw_root)
    with _exclusive_runner(state_root / "import_pipeline.lock") as acquired:
        if not acquired:
            return 0
        completed = 0
        while True:
            requests, files = _claim_requests(raw_root)
            if not requests:
                # Close the enqueue-vs-release race: a request arriving while we
                # were checking sees the lock, then this second check consumes it.
                time.sleep(1.0)
                requests, files = _claim_requests(raw_root)
                if not requests:
                    return completed
            ids = tuple(sorted({sid for request in requests for sid in request.session_ids}))
            allow_training = any(request.allow_training for request in requests)
            try:
                run_import_pipeline(raw_root, ids, allow_training=allow_training)
            except Exception as error:
                TrainingProgress(progress_path_for(raw_root)).fail(
                    f"Automatic import pipeline failed: {type(error).__name__}: {error}"
                )
                for path in files:
                    path.replace(path.with_suffix(".failed.json"))
                raise
            else:
                for path in files:
                    path.unlink(missing_ok=True)
                completed += 1


def _read_request(path: Path) -> ImportPipelineRequest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ImportPipelineRequest(
        raw_root=str(payload["raw_root"]),
        session_ids=tuple(str(item) for item in payload["session_ids"]),
        allow_training=bool(payload.get("allow_training", False)),
        requested_at_utc=str(payload.get("requested_at_utc", "")),
    )


def _claim_requests(raw_root: Path) -> tuple[list[ImportPipelineRequest], list[Path]]:
    state_root = state_root_for(raw_root)
    queue = state_root / "import_pipeline_queue"
    inflight = state_root / "import_pipeline_inflight"
    queue.mkdir(parents=True, exist_ok=True)
    inflight.mkdir(parents=True, exist_ok=True)
    for path in _request_files(queue):
        try:
            path.replace(inflight / path.name)
        except OSError:
            continue
    requests: list[ImportPipelineRequest] = []
    files: list[Path] = []
    for path in _request_files(inflight):
        try:
            request = _read_request(path)
        except (OSError, ValueError, KeyError, TypeError):
            path.replace(path.with_suffix(".invalid.json"))
            continue
        if Path(request.raw_root).resolve() != raw_root:
            continue
        requests.append(request)
        files.append(path)
    return requests, files


# --- What each session went through ---------------------------------------------------------------


def _record_path(raw_root: Path, session_id: str) -> Path:
    return state_root_for(raw_root) / "import_pipeline_done" / f"{session_id}.json"


def _read_record(raw_root: Path, session_id: str) -> dict[str, object]:
    try:
        record = json.loads(_record_path(raw_root, session_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _write_record(raw_root: Path, session_id: str, record: dict[str, object]) -> None:
    path = _record_path(raw_root, session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _rows_marker_path(raw_root: Path, session_id: str) -> Path:
    return state_root_for(raw_root) / "session_rows_done" / f"{session_id}.json"


def _rows_known_stored(raw_root: Path, entry: "SessionEntry", settings: dict[str, object]) -> bool:
    """Whether this session's training rows were stored for its current files and settings.

    Lets a run skip, without reading them, the sessions it was not asked to process: checking the
    stored rows properly means hashing the session's files, gigabytes for a Databento day, on every
    run. The marker is only a shortcut; a requested session is always checked properly.
    """
    try:
        marker = json.loads(_rows_marker_path(raw_root, entry.session_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(marker, dict) and marker.get("fingerprint") == session_fingerprint(entry, settings)


def _remember_rows_stored(raw_root: Path, entry: "SessionEntry", settings: dict[str, object]) -> None:
    path = _rows_marker_path(raw_root, entry.session_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"fingerprint": session_fingerprint(entry, settings)}), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        pass                # only a shortcut: without it the next run checks the session properly


def _record_attempt(raw_root: Path, session_id: str, fingerprint: str, problems: list[str]) -> None:
    """Save how processing ``session_id`` ended; attempts count up while its inputs stay the same."""
    previous = _read_record(raw_root, session_id)
    same_inputs = previous.get("fingerprint") == fingerprint
    _write_record(raw_root, session_id, {
        "session_id": session_id,
        "fingerprint": fingerprint,
        "status": "failed" if problems else "done",
        "attempts": (int(str(previous.get("attempts", 0) or 0)) if same_inputs else 0) + 1,
        "problems": problems,
        "finished_at_utc": datetime.now(UTC).isoformat(),
    })


def _settings_fingerprint() -> dict[str, object]:
    """Everything besides a session's own files that decides what processing it yields."""
    from app.machine_learning.challenger_pipeline import LABEL_CONTRACT_VERSION, SESSION_ROWS_VERSION
    from app.machine_learning.feature_contract import FEATURE_CONTRACT_VERSION
    from app.machine_learning.pooled_training import MODEL_KINDS
    from app.research.autonomous_proposer import RESEARCH_GRID
    from app.research.build_orchestrator import _episode_config
    from app.research.episode_builder import (
        BUILDER_VERSION,
        STRATEGY_VERSION,
        entry_mode_tag,
        replay_policy_tag,
    )
    from app.research.research_service import DEFAULT_CANDIDATES, current_paper_candidates

    config = _episode_config()
    return {
        "pipeline_version": PIPELINE_VERSION,
        "builder_version": BUILDER_VERSION,
        "strategy_version": STRATEGY_VERSION,
        "entry_mode": entry_mode_tag(config),
        "replay_policy": replay_policy_tag(config),
        "research_candidates": sorted(candidate.config_hash for candidate in current_paper_candidates()),
        "legacy_research_candidates": sorted(candidate.config_hash for candidate in DEFAULT_CANDIDATES),
        "training_grid": [list(size) for size in RESEARCH_GRID],
        "model_kinds": list(MODEL_KINDS),
        "feature_contract": FEATURE_CONTRACT_VERSION,
        "label_contract": LABEL_CONTRACT_VERSION,
        "session_rows_version": SESSION_ROWS_VERSION,
    }


def session_fingerprint(entry: "SessionEntry", settings: dict[str, object] | None = None) -> str:
    """A cheap identity of "this session, processed this way": no file is read, only listed."""
    from app.research.replay_loader import session_stream_paths

    files = []
    for path in session_stream_paths(entry.manifest_path.parent):
        try:
            stat = path.stat()
        except OSError:
            continue
        files.append([path.name, stat.st_size, stat.st_mtime_ns])
    core = {
        "session_id": entry.session_id,
        "files": files,
        "trainable": bool(entry.eligible_for_model_training),
        "settings": settings if settings is not None else _settings_fingerprint(),
    }
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def pipeline_sessions(catalog: Sequence["SessionEntry"]) -> list["SessionEntry"]:
    """The finished sessions this pipeline is responsible for.

    Every imported day that can be analysed, and every session - imported or recorded live - that
    is fit for model training: those feed the models, so the pipeline gives them labels, both
    research grids and stored training rows. Other live recordings are handled by the recording
    backend's own builders.
    """
    return [
        entry for entry in catalog
        if entry.finalized and not entry.active and (
            (entry.provenance == IMPORTED_PROVENANCE and entry.eligible_for_analysis)
            or entry.eligible_for_model_training
        )
    ]


def unprocessed_sessions(raw_root: Path) -> list["SessionEntry"]:
    """Sessions the pipeline has not finished for their current files, code and settings."""
    from app.research.session_catalog import build_catalog

    raw_root = Path(raw_root).resolve()
    owned = pipeline_sessions(build_catalog(raw_root))
    if not owned:
        return []
    settings = _settings_fingerprint()
    waiting: list[SessionEntry] = []
    for entry in owned:
        record = _read_record(raw_root, entry.session_id)
        if record.get("fingerprint") != session_fingerprint(entry, settings):
            waiting.append(entry)
        elif record.get("status") != "done" and int(str(record.get("attempts", 0) or 0)) < MAX_ATTEMPTS:
            waiting.append(entry)
    return waiting


def enqueue_unprocessed_sessions(raw_root: Path, *, launch: bool = True) -> Path | None:
    """Queue every session the pipeline owns that still needs processing and is not queued already."""
    raw_root = Path(raw_root).resolve()
    queued: set[str] = set()
    for path in _pending_request_files(raw_root):
        try:
            queued.update(_read_request(path).session_ids)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    waiting = [entry for entry in unprocessed_sessions(raw_root) if entry.session_id not in queued]
    if not waiting:
        return None
    return enqueue_import_pipeline(
        raw_root,
        [entry.session_id for entry in waiting],
        allow_training=any(entry.eligible_for_model_training for entry in waiting),
        launch=launch,
    )


# --- Step 1: replay -------------------------------------------------------------------------------


@dataclass(slots=True)
class _ReplayJob:
    """One session's pass: everything that session still needs, from one replay in a worker."""

    entry: "SessionEntry"
    weight: float
    build_labels: bool
    batch: tuple["ResearchJob", ...]                # the research jobs this pass answers
    row_configs: tuple["DatasetBuildConfig", ...]   # the training sizes whose rows it stores

    @property
    def session_id(self) -> str:
        return self.entry.session_id


@dataclass(slots=True)
class _ReplayOutcome:
    builds: dict[str, "BuildStatus"] = field(default_factory=dict)
    rows: dict[str, "SessionRowsStatus"] = field(default_factory=dict)
    research_jobs: int = 0
    research_completed: int = 0
    failed: dict[str, list[str]] = field(default_factory=dict)      # session -> what went wrong
    workers: int = 0
    research: "ResearchResult | None" = None
    scoreboard: list[dict[str, object]] = field(default_factory=list)
    checked: int = 0                       # sessions the self-check looked at

    def fail(self, session_id: str, detail: str) -> None:
        self.failed.setdefault(session_id, []).append(detail)


class _ReplayPace:
    """How long replay work takes on this PC, so the bar moves while the long jobs are running.

    Jobs finish many minutes apart; without an estimate the bar would stand still in between.
    The pace is seconds per unit of job weight, measured from the jobs that finished in this run
    (before the first one finishes: from the previous run, remembered on disk). A running job is
    never shown as more than 95% done, and what is shown never moves backwards.
    """

    _MEASURABLE_SECONDS = 20.0      # a job that was already up to date says nothing about the pace

    def __init__(self, path: Path) -> None:
        self._path = path
        self._seconds = 0.0
        self._weight = 0.0
        self._remembered: float | None = None
        try:
            remembered = float(json.loads(path.read_text(encoding="utf-8"))["seconds_per_weight"])
            self._remembered = remembered if remembered > 0 else None
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def note(self, weight: float, seconds: float) -> None:
        if seconds >= self._MEASURABLE_SECONDS and weight > 0:
            self._seconds += seconds
            self._weight += weight

    def share_done(self, weight: float, running_seconds: float) -> float:
        pace = self._seconds / self._weight if self._weight else self._remembered
        if not pace or weight <= 0:
            return 0.0
        return max(0.0, min(0.95, running_seconds / (pace * weight)))

    def save(self) -> None:
        if not self._weight:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps({"seconds_per_weight": self._seconds / self._weight}), encoding="utf-8")
            os.replace(temporary, self._path)
        except OSError:
            pass


# The recording backend rewrites its status file about once a second; older than this, it is not running.
_STATUS_FRESH_SECONDS = 30.0


def live_recording_active(raw_root: Path) -> bool:
    """Whether the recording backend beside this data folder is recording a live session right now."""
    status_path = progress_path_for(raw_root).with_name("status.json")
    try:
        document = json.loads(status_path.read_text(encoding="utf-8"))
        if time.time() - float(document.get("heartbeat_unix", 0.0)) > _STATUS_FRESH_SECONDS:
            return False
        snapshot = json.loads(str(document["snapshot"]))
        return bool(snapshot.get("snapshot", snapshot).get("capture", {}).get("recording"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def training_grid_configs() -> tuple["DatasetBuildConfig", ...]:
    """The label configurations the research grid trains on, one per stop/target size."""
    from app.research.autonomous_proposer import RESEARCH_GRID, dataset_config_for

    return tuple(dataset_config_for(target, stop) for target, stop in RESEARCH_GRID)


def _run_replay_step(
    raw_root: Path,
    entries: Sequence["SessionEntry"],
    *,
    allow_training: bool,
    progress: TrainingProgress,
    replay_share: float,
) -> _ReplayOutcome:
    """Replay every session that needs it, once each, in one worker pool; collect what each produced."""
    from app.machine_learning.challenger_pipeline import SessionRowsStatus
    from app.research.build_orchestrator import (
        OUTCOME_BUILT,
        OUTCOME_FAILED,
        OUTCOME_SKIPPED_INELIGIBLE,
        OUTCOME_SKIPPED_UP_TO_DATE,
        BuildStatus,
    )
    from app.research.research_service import DEFAULT_CANDIDATES, ResearchService, current_paper_candidates
    from app.research.session_catalog import build_catalog
    from app.research.session_pass import SessionPassResult, run_session_pass

    data_root = raw_root.parent
    outcome = _ReplayOutcome()
    catalog = build_catalog(raw_root)
    requested = {entry.session_id for entry in entries}

    progress.overall("Step 1 - checking what each imported day still needs", 0.0)
    # Two research grids read every imported day: the PAPER-parity entry variants, and the older
    # canonical grid the recording backend's research loop evaluates on every session. Both ride
    # in the day's one pass; the backend then finds that work done instead of replaying the day.
    service = ResearchService(raw_root, data_root / "processed", state_dir=data_root / "research_state",
                              candidates=current_paper_candidates())
    legacy = ResearchService(raw_root, data_root / "processed", state_dir=data_root / "research_state",
                             candidates=DEFAULT_CANDIDATES)
    with _progress_heartbeat(progress):     # claiming hashes each session's files once
        checkpoint, batches = service.claim_session_batches(frozenset(requested))
        _legacy_checkpoint, legacy_batches = legacy.claim_session_batches(frozenset(requested))
    batch_of: dict[str, tuple["ResearchJob", ...]] = {}
    for batch in (*batches, *legacy_batches):
        batch_of[batch[0].session_id] = batch_of.get(batch[0].session_id, ()) + batch
    outcome.research_jobs = sum(len(batch) for batch in batch_of.values())

    configs = training_grid_configs() if allow_training else ()
    settings = _settings_fingerprint()
    jobs: list[_ReplayJob] = []
    for entry in (*entries, *(entry for entry in catalog if entry.session_id not in requested)):
        build_labels = entry.session_id in requested
        row_configs = configs if entry.eligible_for_model_training else ()
        if not build_labels and not row_configs:
            continue
        if not build_labels and _rows_known_stored(raw_root, entry, settings):
            continue        # a session not asked for whose rows were stored for these files and settings
        events = max(1, entry.depth_updates + entry.trades)
        jobs.append(_ReplayJob(
            entry, events * (_FULL_PASS_COST if build_labels else _ROWS_ONLY_COST), build_labels,
            batch_of.get(entry.session_id, ()), tuple(row_configs)))

    jobs.sort(key=lambda job: -job.weight)              # the longest replay starts first
    total_weight = sum(job.weight for job in jobs) or 1.0
    done_weight = 0.0
    finished = 0
    shown = 0.0
    cap = background_worker_cap(os.cpu_count())
    if live_recording_active(raw_root):
        cap = max(1, cap // 2)          # the live recording comes first: half the workers while it runs
    outcome.workers = max(1, min(cap, len(jobs)))
    pace = _ReplayPace(data_root / "research_state" / "import_pipeline_pace.json")
    futures: dict[Future[object], _ReplayJob] = {}
    started: dict[Future[object], float] = {}

    def show(running: Sequence[Future[object]] = ()) -> None:
        nonlocal shown
        now = time.time()
        under_way = sum(
            pace.share_done(futures[future].weight, now - started[future]) * futures[future].weight
            for future in running if future in started
        )
        shown = max(shown, (done_weight + under_way) / total_weight)
        progress.overall(
            f"Step 1 - replaying {len(jobs)} session(s), each read once: {finished} done, "
            f"{outcome.workers} at a time",
            replay_share * shown,
        )

    def settle(job: _ReplayJob, result: object, error: BaseException | None) -> str:
        """Record what one session's pass produced; return the line shown for it."""
        sid = job.session_id
        if not isinstance(result, SessionPassResult):       # the worker itself was lost
            detail = f"{type(error).__name__}: {error}"[:200]
            result = SessionPassResult(
                sid,
                BuildStatus(sid, OUTCOME_FAILED, "worker failed", error=detail) if job.build_labels else None,
                None,
                SessionRowsStatus(sid, "failed", detail=detail) if job.row_configs else None,
                replays=0, note=detail)
        said: list[str] = []
        if result.build is not None:
            status = result.build
            outcome.builds[sid] = status
            if status.outcome not in (OUTCOME_BUILT, OUTCOME_SKIPPED_UP_TO_DATE, OUTCOME_SKIPPED_INELIGIBLE):
                outcome.fail(sid, f"labels {status.outcome}: {status.error or status.reason}")
            said.append(f"labels {status.outcome} ({status.accepted} accepted, {status.completed} completed)")
        if job.batch:
            completed = service.commit_session_batch(checkpoint, job.batch, result.research)
            outcome.research_completed += completed
            if completed != len(job.batch):
                outcome.fail(sid, f"research finished {completed} of {len(job.batch)} variant(s): "
                                  f"{result.note or 'see job_errors.json'}")
            said.append(f"research {completed} of {len(job.batch)} variant(s)")
        if result.rows is not None:
            rows = result.rows
            outcome.rows[sid] = rows
            if rows.outcome == "failed":
                outcome.fail(sid, f"training rows failed: {rows.detail}")
            else:
                _remember_rows_stored(raw_root, job.entry, settings)
            said.append(f"training rows built for {rows.sizes} size(s), {rows.rows} rows" if rows.outcome == "built"
                        else f"training rows {'already stored' if rows.outcome == 'stored' else 'failed'}")
        if result.replays > 1:
            said.append(f"read {result.replays} times ({result.note})")
        return "; ".join(said) or "nothing to do"

    show()
    if jobs:
        processed_root, labels_root = data_root / "processed", data_root / "labels"
        with ProcessPoolExecutor(max_workers=outcome.workers, initializer=research_worker_initializer) as pool:
            for job in jobs:
                futures[pool.submit(
                    run_session_pass, job.entry, raw_root=raw_root, processed_root=processed_root,
                    labels_root=labels_root, models_root=data_root / "models", build_labels=job.build_labels,
                    research_jobs=job.batch, row_configs=job.row_configs)] = job
            pending = set(futures)
            claims_refreshed = time.time()
            while pending:
                done, pending = wait(pending, timeout=10.0, return_when=FIRST_COMPLETED)
                now = time.time()
                for future in (*pending, *done):
                    if future not in started and (future.running() or future.done()):
                        started[future] = now
                if now - claims_refreshed >= 30.0:      # a day replays for longer than a claim's lease
                    claims_refreshed = now
                    for future in pending:
                        if futures[future].batch:
                            service.keep_claims_alive(futures[future].batch)
                for future in done:
                    job = futures[future]
                    error = future.exception()
                    line = settle(job, None if error is not None else future.result(), error)
                    pace.note(job.weight, now - started[future])
                    done_weight += job.weight
                    finished += 1
                    progress.note_result(job.session_id, line)
                show(tuple(pending))
        pace.save()
    with _progress_heartbeat(progress):     # ledgers are rebuilt from every persisted result
        outcome.research = service.aggregate_persisted(checkpoint)
        _self_check(entries, service, legacy, processed_root=data_root / "processed", outcome=outcome)
        outcome.scoreboard = _scoreboard(service, (("paper exit rule", current_paper_candidates()),
                                                   ("older canonical grid", DEFAULT_CANDIDATES)))
    return outcome


def _self_check(entries, service, legacy, *, processed_root: Path, outcome: _ReplayOutcome) -> None:  # noqa: ANN001
    """Check what the run was supposed to leave behind, so nobody has to.

    Every requested session must have labels written by this code's builder, and no research job
    of either grid may still be waiting for it. Anything missing is a problem of that session: it
    is reported and the session is tried again on a later run.
    """
    from app.research.build_orchestrator import OUTCOME_SKIPPED_INELIGIBLE
    from app.research.episode_builder import BUILDER_VERSION

    requested = frozenset(entry.session_id for entry in entries)
    outcome.checked = len(requested)
    for entry in entries:
        build = outcome.builds.get(entry.session_id)
        if build is not None and build.outcome == OUTCOME_SKIPPED_INELIGIBLE:
            continue
        try:
            summary = json.loads((processed_root / f"{entry.session_id}.build.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = {}
        if not isinstance(summary, dict) or summary.get("builder_version") != BUILDER_VERSION:
            outcome.fail(entry.session_id, "self-check: no labels from the current label builder")
    if not requested:
        return
    waiting: dict[str, int] = {}
    for grid in (service, legacy):
        for job in grid.discover_jobs(grid._load_checkpoint(), session_ids=requested):
            waiting[job.session_id] = waiting.get(job.session_id, 0) + 1
    for session_id, count in sorted(waiting.items()):
        outcome.fail(session_id, f"self-check: {count} research variant(s) still not done")


def _scoreboard(service, grids) -> list[dict[str, object]]:  # noqa: ANN001
    """Every strategy variant's result over all sessions with results, after costs, per contract."""
    results = service.load_persisted_results()
    rows: list[dict[str, object]] = []
    for grid_name, candidates in grids:
        for candidate in candidates:
            mine = [result for result in results if result.config_hash == candidate.config_hash]
            setups = [setup for result in mine for setup in result.setups]
            rows.append({
                "grid": grid_name,
                "variant": candidate.label,
                "sessions": len({result.session_id for result in mine}),
                "trades": len(setups),
                "wins": sum(1 for setup in setups if setup.net_pnl_per_contract > 0),
                "net_usd_per_contract": str(sum((setup.net_pnl_per_contract for setup in setups), Decimal("0"))),
                "total_r": str(sum((setup.r_multiple for setup in setups), Decimal("0"))),
            })
    return rows


# --- Step 2: models -------------------------------------------------------------------------------


class _ModelStepProgress:
    """What the training cycle reports, shown as the second step of the pipeline's one bar."""

    def __init__(self, progress: TrainingProgress, start_fraction: float) -> None:
        self._progress = progress
        self._start = start_fraction
        self._total = 0
        self._done = 0
        self._label = ""
        self.failures = 0
        self.verdicts: list[str] = []

    def _show(self, doing: str) -> None:
        share = self._done / self._total if self._total else 0.0
        number = min(self._total, self._done + 1) if self._total else 0
        self._progress.overall(
            f"Step 2 - model {number} of {self._total}" + (f" ({self._label})" if self._label else "") + f": {doing}",
            self._start + (1.0 - self._start) * share,
        )

    def plan(self, candidates: int) -> None:
        self._total = max(0, int(candidates))
        self._show("starting")

    def begin_candidate(self, label: str) -> None:
        self._label = label
        self._total = max(self._total, self._done + 1)
        self._show("reading the stored rows")

    def plan_sessions(self, events_by_session: list[tuple[str, int]]) -> None:
        del events_by_session

    def begin_session(self, session_id: str, events_before: int) -> None:
        del session_id, events_before
        self._progress.heartbeat()

    def events(self, done_in_session: int) -> None:
        del done_in_session
        self._progress.heartbeat()

    def heartbeat(self) -> None:
        self._progress.heartbeat()

    def stage(self, name: str) -> None:
        self._show(name)

    def end_candidate(self, result: str) -> None:
        self._progress.note_result(self._label, result)
        self.verdicts.append(f"{self._label}: {result}")
        if result.startswith("failed"):
            self.failures += 1
        self._done += 1
        self._show("done")

    def finish(self, message: str) -> None:     # the pipeline finishes after its report, not here
        del message

    def fail(self, message: str) -> None:
        self._progress.note_result(self._label or "models", f"failed: {message}")


def _run_model_step(
    raw_root: Path, progress: TrainingProgress, start_fraction: float, verdicts: list[str] | None = None,
) -> dict[str, int]:
    # A fresh data fingerprint creates a governed new evidence generation;
    # importing a new day therefore revalidates rather than silently reusing
    # a verdict produced before that day existed.
    from app.research.autonomous_proposer import run_autonomous_cycle

    data_root = raw_root.parent
    revision = _data_revision(raw_root)
    step = _ModelStepProgress(progress, start_fraction)
    result = run_autonomous_cycle(
        store_root=data_root / "autonomous",
        raw_root=raw_root,
        models_root=data_root / "models",
        now_ns=time.time_ns(),
        software_revision=revision,
        train=True,
        train_limit=None,
        progress=step,
        train_revision=revision,
    )
    if verdicts is not None:
        verdicts.extend(step.verdicts)
    if step.failures:
        raise RuntimeError(f"{step.failures} model(s) could not be trained; see the results list")
    return result


# --- One request ----------------------------------------------------------------------------------


def run_import_pipeline(raw_root: Path, session_ids: Sequence[str], *, allow_training: bool) -> dict[str, object]:
    """Run replay, signal research, offline validation, and reporting."""
    from app.research.session_catalog import build_catalog

    started = time.time()
    raw_root = Path(raw_root).resolve()
    reports_root = raw_root.parent / "reports"
    progress = TrainingProgress(
        progress_path_for(raw_root), mirror_path=reports_root / "import_pipeline" / "current.md")
    selected = set(session_ids)
    entries = [entry for entry in build_catalog(raw_root) if entry.session_id in selected]
    settings = _settings_fingerprint()
    fingerprints = {entry.session_id: session_fingerprint(entry, settings) for entry in entries}

    try:
        replay = _run_replay_step(
            raw_root, entries, allow_training=allow_training, progress=progress,
            replay_share=_REPLAY_SHARE if allow_training else 1.0)
    except Exception as error:
        # Without a record the keeper would queue these sessions again every few minutes for ever.
        for entry in entries:
            _record_attempt(raw_root, entry.session_id, fingerprints[entry.session_id],
                            [f"run failed: {type(error).__name__}: {error}"[:300]])
        raise

    autonomous: dict[str, int] = {}
    model_error = ""
    models_deferred = ""
    verdicts: list[str] = []
    rows_failed = sorted(sid for sid, status in replay.rows.items() if status.outcome == "failed")
    if allow_training and rows_failed:
        # Training would replay those sessions again, one after another, inside this process.
        model_error = f"skipped: training rows are missing for {len(rows_failed)} session(s)"
        progress.note_result("models", model_error)
    elif allow_training and (arriving := purchased_days_still_arriving(raw_root)):
        # A purchase is still landing day by day: train once, when the last day is in.
        models_deferred = f"waiting for {arriving} more purchased day(s) to finish downloading"
        progress.note_result("models", models_deferred)
    elif allow_training:
        revision = _data_revision(raw_root)
        try:
            with _progress_heartbeat(progress):
                autonomous = _run_model_step(raw_root, progress, _REPLAY_SHARE, verdicts)
        except Exception as error:  # noqa: BLE001 - the replay results above are still worth reporting
            model_error = f"{type(error).__name__}: {error}"[:300]
            progress.note_result("models", f"failed: {model_error}")
        _record_models(raw_root, revision, model_error)

    seconds = time.time() - started
    for entry in entries:
        problems = list(replay.failed.get(entry.session_id, ()))
        if model_error:
            problems.append(f"models: {model_error}")
        _record_attempt(raw_root, entry.session_id, fingerprints[entry.session_id], problems)

    report_paths = _write_report(
        reports_root,
        entries=entries,
        replay=replay,
        autonomous=autonomous,
        allow_training=allow_training,
        model_error=model_error,
        seconds=seconds,
        verdicts=verdicts,
        models_deferred=models_deferred,
    )
    failures = sum(1 for entry in entries if replay.failed.get(entry.session_id)) + (1 if model_error else 0)
    took = f"{int(seconds // 3600)} h {int(seconds % 3600 // 60)} min" if seconds >= 3600 else \
        f"{max(1, int(seconds // 60))} min"
    what = f"Processed {len(entries)} session(s)" if entries else "Brought the models up to date"
    if models_deferred:
        what += f" (models {models_deferred})"
    summary = (
        f"{what} in {took}"
        + (f"; {failures} problem(s), see the report" if failures else "; self-check passed")
    )
    progress.finish(f"{summary}. Report: {report_paths[0]}")
    from app.runtime.desktop_notification import notify_pipeline_finished

    notify_pipeline_finished(f"{summary}. Open Reports to review the evidence.")
    return {
        "sessions": len(entries),
        "built": sum(status.outcome == "built" for status in replay.builds.values()),
        "research_jobs": replay.research_jobs,
        "training_enabled": allow_training,
        "failed_sessions": sorted(replay.failed),
        "seconds": round(seconds, 1),
        "reports": tuple(str(path) for path in report_paths),
    }


def _data_revision(raw_root: Path) -> str:
    from app.research.episode_builder import BUILDER_VERSION
    from app.research.session_catalog import build_catalog

    trainable = sorted(
        entry.session_id for entry in build_catalog(raw_root)
        if entry.eligible_for_model_training
    )
    digest = hashlib.sha256("\n".join(trainable).encode("utf-8")).hexdigest()[:12]
    try:
        git_revision = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        git_revision = "unknown"
    # Label semantics are part of the model input. A builder-version change
    # must produce a fresh governed evidence generation even when raw files and
    # the last committed Git revision are unchanged.
    return f"{git_revision}-{BUILDER_VERSION}-data-{digest}"


# A result over fewer trades than this is not evidence of anything.
MEANINGFUL_TRADES = 100


def _scoreboard_lines(scoreboard: Sequence[dict[str, object]], verdicts: Sequence[str]) -> list[str]:
    """The strategy scoreboard, the model verdicts and one plain sentence about both."""
    lines = ["", "## Strategy scoreboard (all sessions so far, after costs, per contract)", "",
             "| Grid | Variant | Sessions | Trades | Wins | Net $ | Total R |", "|---|---|---|---|---|---|---|"]
    for row in scoreboard:
        lines.append(f"| {row['grid']} | {row['variant']} | {row['sessions']} | {row['trades']} | {row['wins']} | "
                     f"{Decimal(str(row['net_usd_per_contract'])):.2f} | {Decimal(str(row['total_r'])):.2f} |")
    profitable = [row for row in scoreboard if Decimal(str(row["net_usd_per_contract"])) > 0]
    trusted = [row for row in profitable if int(row["trades"]) >= MEANINGFUL_TRADES]  # type: ignore[call-overload]
    if trusted:
        sentence = "Profitable after costs over enough trades: " + ", ".join(
            f"{row['variant']} ({row['trades']} trades)" for row in trusted) + "."
    elif profitable:
        sentence = (f"Some variants are ahead after costs, but on fewer than {MEANINGFUL_TRADES} trades each - "
                    "not enough to trust yet.")
    else:
        sentence = "No variant is profitable after costs yet."
    lines += ["", f"Verdict: {sentence}"]
    if verdicts:
        beat = [line for line in verdicts if ": beats" in line]
        lines += ["", "## Models (current data and code)", ""] + [f"- {line}" for line in verdicts]
        lines += ["", f"Verdict: {len(beat)} of {len(verdicts)} model(s) beat taking every trade after costs."]
    return lines


def _write_report(
    reports_root: Path,
    *,
    entries: Sequence["SessionEntry"],
    replay: _ReplayOutcome,
    autonomous: dict[str, int],
    allow_training: bool,
    model_error: str,
    seconds: float,
    verdicts: Sequence[str] = (),
    models_deferred: str = "",
) -> tuple[Path, Path]:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = reports_root / "import_pipeline" / stamp
    folder.mkdir(parents=True, exist_ok=True)
    research = replay.research
    research_counts = {
        "raw_candidate_trades": int(getattr(research, "raw_candidate_trades", 0)),
        "unique_underlying_setups": int(getattr(research, "unique_underlying_setups", 0)),
        "independent_days": int(getattr(research, "independent_trading_days", 0)),
        "jobs_run": replay.research_jobs,
        "jobs_completed": replay.research_completed,
    }
    session_ids = [entry.session_id for entry in entries]
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "provenance": "REAL_REPLAY",
        "mode": "offline_shadow_only",
        "pipeline_version": PIPELINE_VERSION,
        "cpu_ceiling_percent": BACKGROUND_CPU_PERCENT,
        "workers": replay.workers,
        "duration_seconds": round(seconds, 1),
        "session_ids": session_ids,
        "builds": [asdict(replay.builds[sid]) for sid in session_ids if sid in replay.builds],
        "training_rows": [asdict(status) for _sid, status in sorted(replay.rows.items())],
        "research": research_counts,
        "problems": {sid: list(problems) for sid, problems in sorted(replay.failed.items())},
        "offline_training_requested": allow_training,
        "autonomous_cycle": autonomous,
        "model_error": model_error,
        "self_check": {"sessions_checked": replay.checked, "problems": sum(len(v) for v in replay.failed.values())},
        "scoreboard": replay.scoreboard,
        "model_verdicts": list(verdicts),
        "models_deferred": models_deferred,
        "live_trading_enabled": False,
    }
    json_path = folder / "import_pipeline.json"
    md_path = folder / "import_pipeline.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    minutes = max(1, round(seconds / 60))
    lines = [
        "# Automatic import pipeline",
        "",
        "Provenance: REAL_REPLAY. Offline/shadow-only; LIVE trading remains locked.",
        "",
        f"- Sessions processed: {len(session_ids)}",
        f"- Time taken: {minutes} min, {replay.workers} worker process(es) "
        f"(CPU ceiling {BACKGROUND_CPU_PERCENT}%, one thread each, below-normal priority)",
        f"- Accepted research candidates: {research_counts['raw_candidate_trades']}",
        f"- Unique underlying setups: {research_counts['unique_underlying_setups']}",
        f"- Offline model training requested: {'yes' if allow_training else 'no'}",
        f"- Models trained in this run: {int(autonomous.get('offline_trained', 0))}",
        "",
        "## Each session",
        "",
    ]
    for sid in session_ids:
        build = replay.builds.get(sid)
        rows = replay.rows.get(sid)
        problems = replay.failed.get(sid)
        lines.append(
            f"- {sid}: labels {build.outcome if build is not None else 'not run'}"
            + (f", {build.accepted} accepted, {build.completed} completed" if build is not None else "")
            + (f"; training rows {rows.outcome}" if rows is not None else "")
            + (f"; PROBLEM: {'; '.join(problems)}" if problems else "")
        )
    if model_error:
        lines += ["", f"Model training did not finish: {model_error}"]
    if models_deferred:
        lines += ["", f"Models not trained in this run: {models_deferred}; they train once the purchase is in."]
    problems = sum(len(found) for found in replay.failed.values()) + (1 if model_error else 0)
    lines += ["", "## Self-check", "",
              f"- {replay.checked} session(s) checked: " + ("everything expected is there."
                                                          if not problems else f"{problems} problem(s), listed above; "
                                                          "those sessions are tried again automatically.")]
    lines += _scoreboard_lines(replay.scoreboard, verdicts)
    lines += ["", "No candidate is automatically promoted into PAPER, DEMO, or LIVE execution.", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path
