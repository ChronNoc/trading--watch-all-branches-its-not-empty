"""Automatic processing of imported historical sessions: replay, research, training, report.

A finished import leaves a small request file and starts this pipeline in a detached,
low-priority process. The process survives the window closing, drains the requests that
arrived while it was busy, and reports through the progress file that the importer and the
main dashboard both read.

For the requested sessions it runs two steps:

1. **Replay.** Each session is read ONCE (``app.research.session_pass``), and that one pass
   produces everything that needs its events: the episode labels, the entry-signal research of
   every candidate, and the training rows of every label size. A single worker processes
   sessions one at a time, largest first. Training-eligible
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

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Sequence

from app.machine_learning.training_progress import DEFAULT_PROGRESS_PATH, TrainingProgress
from app.runtime.heavy_work import exclusive_file as _exclusive_runner, heavy_work
from app.runtime.background_limits import BACKGROUND_CPU_PERCENT
from app.runtime.offline_supervisor import WorkerStalled, supervised_call, work_advanced

if TYPE_CHECKING:
    from app.machine_learning.challenger_pipeline import DatasetBuildConfig, SessionRowsStatus
    from app.research.auto_research import AcceptedSetup, ResearchResult
    from app.research.build_orchestrator import BuildStatus
    from app.research.research_service import ResearchJob
    from app.research.session_catalog import SessionEntry

# Raise when the pipeline itself changes what it produces for a session, so sessions processed
# by the older pipeline are queued again by themselves.
PIPELINE_VERSION = 3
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
    if not isinstance(record, dict) or record.get("schedule_key") != _model_schedule_key(raw_root):
        return True
    if record.get("status") == "done":
        return not _evidence_present(raw_root, record.get("evidence", {}))
    return int(str(record.get("attempts", 0) or 0)) < MAX_ATTEMPTS


def _record_models(raw_root: Path, revision: str, problem: str, schedule_key: str | None = None,
                   report_files: dict[str, int] | None = None) -> None:
    from app.research.model_evidence import records
    path = _models_record_path(raw_root)
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = {}
    same = isinstance(previous, dict) and previous.get("revision") == revision
    record = {
        "revision": revision,
        "schedule_key": schedule_key or _model_schedule_key(raw_root),
        "evidence": {f"models/{name}": size for receipt in records(raw_root.parent / "models", revision)
                     for name, size in receipt["files"].items()} | (report_files or {}),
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



def run_queued_import_pipelines(raw_root: Path) -> int:
    """Drain queued requests for ``raw_root``; return completed batch count."""
    raw_root = Path(raw_root).resolve()
    state_root = state_root_for(raw_root)
    with _exclusive_runner(state_root / "import_pipeline.lock") as acquired:
        if not acquired:
            return 0
        with ExitStack() as waiting:
            def mark_waiting() -> None:
                # Independent of the active job's progress. The OS clears the indicator after a crash.
                waiting.enter_context(_exclusive_runner(progress_path_for(raw_root).with_suffix(".queue.lock")))

            with heavy_work(raw_root, on_wait=mark_waiting):
                waiting.close()
                return _drain_requests(raw_root)


def _drain_requests(raw_root: Path) -> int:
    """Claim and retire durable requests only after this worker holds the compute slot."""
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
            due, train = _remaining_request(raw_root, ids, allow_training)
            if due or train:
                run_import_pipeline(raw_root, due, allow_training=train)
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


def _remaining_request(raw_root: Path, ids: tuple[str, ...], allow_training: bool) -> tuple[tuple[str, ...], bool]:
    """Recheck durable results under the worker lease, including requests from an older scheduler."""
    from app.research.session_catalog import build_catalog

    entries = {entry.session_id: entry for entry in build_catalog(raw_root)}
    settings = _settings_fingerprint()
    due: list[str] = []
    for sid in ids:
        entry = entries.get(sid)
        if entry is None:
            due.append(sid)
            continue
        record = _read_record(raw_root, sid)
        if entry.reserved_for_research:
            if record.get("status") != "reserved" or not _evidence_present(raw_root, record.get("evidence")):
                due.append(sid)
            continue
        if _session_needs_processing(raw_root, entry, settings, record):
            due.append(sid)
        elif (allow_training and entry.eligible_for_model_training and record.get("status") == "done"
              and not _rows_known_stored(raw_root, entry, settings)):
            due.append(sid)
    return tuple(due), allow_training and (bool(due) or models_out_of_date(raw_root))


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
    return (isinstance(marker, dict) and marker.get("fingerprint") == session_fingerprint(entry, settings)
            and bool(marker.get("evidence")) and _evidence_present(raw_root, marker["evidence"]))


def _remember_rows_stored(raw_root: Path, entry: "SessionEntry", settings: dict[str, object],
                          evidence: dict[str, int]) -> None:
    path = _rows_marker_path(raw_root, entry.session_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"fingerprint": session_fingerprint(entry, settings), "evidence": evidence}),
                             encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        pass                # only a shortcut: without it the next run checks the session properly


def _record_attempt(raw_root: Path, session_id: str, fingerprint: str, problems: list[str],
                    evidence: dict[str, int] | None = None) -> None:
    """Save how processing ``session_id`` ended; attempts count up while its inputs stay the same."""
    previous = _read_record(raw_root, session_id)
    same_inputs = previous.get("fingerprint") == fingerprint
    _write_record(raw_root, session_id, {
        "session_id": session_id,
        "fingerprint": fingerprint,
        "status": "failed" if problems else "done",
        "attempts": (int(str(previous.get("attempts", 0) or 0)) if same_inputs else 0) + 1,
        "problems": problems,
        "evidence": evidence or {},
        "finished_at_utc": datetime.now(UTC).isoformat(),
    })


@lru_cache(maxsize=1)
def _model_library_versions() -> dict[str, str]:
    versions = {}
    for package in ("numpy", "scikit-learn", "scipy", "pyarrow"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def _settings_fingerprint() -> dict[str, object]:
    """Everything besides a session's own files that decides what processing it yields."""
    from app.machine_learning.challenger_pipeline import LABEL_CONTRACT_VERSION, SESSION_ROWS_VERSION, row_builder_sha256
    from app.machine_learning.feature_contract import FEATURE_CONTRACT_VERSION
    from app.machine_learning.pooled_training import MODEL_KINDS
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
        "training_grid": [cfg.to_json_dict() for cfg in training_grid_configs()],
        "evaluation_sha256": _model_code_sha256(),
        "row_builder_sha256": row_builder_sha256(),
        "model_libraries": _model_library_versions(),
        "model_kinds": list(MODEL_KINDS),
        "feature_contract": FEATURE_CONTRACT_VERSION,
        "label_contract": LABEL_CONTRACT_VERSION,
        "session_rows_version": SESSION_ROWS_VERSION,
    }


def session_fingerprint(entry: "SessionEntry", settings: dict[str, object] | None = None) -> str:
    """Identify session inputs using metadata without reading their event contents."""
    from app.research.replay_loader import session_stream_paths
    from app.runtime.file_identity import change_stamp

    files = []
    for path in (entry.manifest_path, *session_stream_paths(entry.manifest_path.parent)):
        try:
            stat = path.stat()
        except OSError:
            continue
        files.append([path.relative_to(entry.manifest_path.parent).as_posix(), stat.st_size,
                      stat.st_mtime_ns, change_stamp(path, stat), stat.st_dev, stat.st_ino])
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
    return [entry for entry in owned
            if _session_needs_processing(raw_root, entry, settings, _read_record(raw_root, entry.session_id))]


def _session_needs_processing(raw_root: Path, entry: "SessionEntry", settings: dict[str, object],
                              record: dict[str, object]) -> bool:
    if record.get("fingerprint") != session_fingerprint(entry, settings):
        return True
    if record.get("status") == "done":
        return not _evidence_present(raw_root, record.get("evidence", {}))
    return int(str(record.get("attempts", 0) or 0)) < MAX_ATTEMPTS


def _evidence_present(raw_root: Path, evidence: object) -> bool:
    if not isinstance(evidence, dict):
        return False
    try:
        return all((raw_root.parent / name).stat().st_size == size for name, size in evidence.items())
    except OSError:
        return False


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
    evidence: dict[str, dict[str, int]] = field(default_factory=dict)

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


def _replay_one(raw_root: Path, job: _ReplayJob) -> object:
    from app.research.session_pass import run_session_pass

    data = raw_root.parent
    return run_session_pass(
        job.entry, raw_root=raw_root, processed_root=data / "processed", labels_root=data / "labels",
        models_root=data / "models", build_labels=job.build_labels, research_jobs=job.batch, row_configs=job.row_configs)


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
    from app.research.session_pass import SessionPassResult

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
    outcome.workers = 1
    pace = _ReplayPace(data_root / "research_state" / "import_pipeline_pace.json")

    def show(under_way: float = 0.0) -> None:
        nonlocal shown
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
                evidence = {Path(name).relative_to(raw_root.parent).as_posix(): Path(name).stat().st_size
                            for name in rows.artifacts}
                _remember_rows_stored(raw_root, job.entry, settings, evidence)
                outcome.evidence.setdefault(sid, {}).update(evidence)
            said.append(f"training rows built for {rows.sizes} size(s), {rows.rows} rows" if rows.outcome == "built"
                        else f"training rows {'already stored' if rows.outcome == 'stored' else 'failed'}")
        if result.replays > 1:
            said.append(f"read {result.replays} times ({result.note})")
        return "; ".join(said) or "nothing to do"

    show()
    for job in jobs:
        started = time.monotonic()

        def refresh() -> None:
            service.keep_claims_alive(job.batch)
            elapsed = time.monotonic() - started
            show(job.weight * pace.share_done(job.weight, elapsed))

        try:
            result = supervised_call(_replay_one, raw_root, job, on_tick=refresh)
        except (RuntimeError, WorkerStalled) as error:
            line = settle(job, None, error)
        else:
            line = settle(job, result, None)
        pace.note(job.weight, time.monotonic() - started)
        done_weight += job.weight
        finished += 1
        progress.note_result(job.session_id, line)
        show()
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
    from app.research.build_orchestrator import OUTCOME_SKIPPED_INELIGIBLE, build_outputs
    from app.research.auto_research import SessionRef, research_pair_key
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
            continue
        files = list(build_outputs(entry.session_id, processed_root, processed_root.parent / "labels"))
        if entry.eligible_for_order_flow_replay:
            ref = SessionRef(entry.session_id, entry.manifest_path.parent, entry.provenance)
            for grid in (service, legacy):
                signature = grid._signature_fn(ref)
                for candidate in grid.candidates:
                    key = research_pair_key(entry.session_id, candidate.config_hash, signature)
                    files.append(grid.state_dir / "job_results" / f"{key}.json")
        for path in files:
            if not path.is_file():
                outcome.fail(entry.session_id, f"self-check: missing {path.name}")
                continue
            outcome.evidence.setdefault(entry.session_id, {})[path.relative_to(processed_root.parent).as_posix()] = path.stat().st_size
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
    ids = [{result.session_id for result in results if result.config_hash == candidate.config_hash}
           for _, candidates in grids for candidate in candidates]
    common = set.intersection(*ids) if ids else set()
    for grid_name, candidates in grids:
        for candidate in candidates:
            mine = [result for result in results if result.config_hash == candidate.config_hash]
            setups = [setup for result in mine for setup in result.setups]
            matched = [setup for result in mine if result.session_id in common for setup in result.setups]
            account = _one_position_summary(matched) if common else None
            rows.append({
                "grid": grid_name,
                "variant": candidate.label,
                "sessions": len({result.session_id for result in mine}),
                "trades": len(setups),
                "common_sessions": sorted(common), "account": account,
                "wins": sum(1 for setup in setups if setup.net_pnl_per_contract > 0),
                "net_usd_per_contract": str(sum((setup.net_pnl_per_contract for setup in setups), Decimal("0"))),
                "total_r": str(sum((setup.r_multiple for setup in setups), Decimal("0"))),
            })
    return rows


def _one_position_summary(setups: Sequence["AcceptedSetup"]) -> dict[str, object] | None:
    """Compute one-contract realized equity from fills with known entry and exit times."""
    if any(s.entry_ts_ns is None or s.exit_ts_ns is None or s.exit_ts_ns < s.entry_ts_ns for s in setups):
        return None
    equity = peak = drawdown = Decimal(0)
    daily: dict[str, Decimal] = {}
    taken = 0
    available = prior_entry = -1
    for setup in sorted(setups, key=lambda s: (s.entry_ts_ns, s.decision_ts_ns, s.session_id, s.direction)):
        if setup.entry_ts_ns < available or setup.entry_ts_ns == prior_entry:
            continue
        prior_entry, available = setup.entry_ts_ns, setup.exit_ts_ns
        taken += 1
        equity += setup.net_pnl_per_contract
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
        daily[setup.trading_day] = daily.get(setup.trading_day, Decimal(0)) + setup.net_pnl_per_contract
    return {"trades": taken, "overlapping_skipped": len(setups) - taken, "net_usd": str(equity),
            "max_closed_drawdown_usd": str(drawdown), "traded_days": len(daily),
            "daily_net_usd": {day: str(net) for day, net in sorted(daily.items())},
            "net_usd_extra_two_ticks": str(equity - Decimal("1.00") * taken)}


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
        work_advanced(force=True)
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
        work_advanced()
        self._progress.heartbeat()

    def events(self, done_in_session: int) -> None:
        del done_in_session
        work_advanced()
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
    raw_root: Path, progress: TrainingProgress, start_fraction: float,
) -> tuple[dict[str, int], list[str], str]:
    try:
        return supervised_call(_model_cycle, raw_root, progress, start_fraction)
    finally:
        progress.resume_published_progress()


def _model_cycle(raw_root: Path, progress: TrainingProgress, start_fraction: float) -> tuple[dict[str, int], list[str], str]:
    # A fresh data fingerprint creates a governed new evidence generation;
    # importing a new day therefore revalidates rather than silently reusing
    # a verdict produced before that day existed.
    from app.research.autonomous_proposer import run_autonomous_cycle
    from app.research.model_evidence import restore_missing

    data_root = raw_root.parent
    revision = _data_revision(raw_root)
    step = _ModelStepProgress(progress, start_fraction)
    restore_missing(raw_root, data_root / "models", revision, step)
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
    if step.failures:
        raise RuntimeError(f"{step.failures} model(s) could not be trained; see the results list")
    return result, step.verdicts, revision


# --- One request ----------------------------------------------------------------------------------


def run_import_pipeline(raw_root: Path, session_ids: Sequence[str], *, allow_training: bool) -> dict[str, object]:
    """Run replay, signal research, offline validation, and reporting."""
    with heavy_work(raw_root):
        return _process_imported_sessions(raw_root, session_ids, allow_training=allow_training)


def _process_imported_sessions(raw_root: Path, session_ids: Sequence[str], *, allow_training: bool) -> dict[str, object]:
    from app.research.session_catalog import build_catalog

    started = time.time()
    raw_root = Path(raw_root).resolve()
    reports_root = raw_root.parent / "reports"
    progress = TrainingProgress(
        progress_path_for(raw_root), mirror_path=reports_root / "import_pipeline" / "current.md")
    selected = set(session_ids)
    requested = [entry for entry in build_catalog(raw_root) if entry.session_id in selected]
    reserved = sorted(entry.session_id for entry in requested if entry.reserved_for_research)
    entries = [entry for entry in requested if not entry.reserved_for_research]
    only_reserved = bool(reserved) and not entries
    settings = _settings_fingerprint()
    fingerprints = {entry.session_id: session_fingerprint(entry, settings) for entry in entries}

    try:
        replay = _ReplayOutcome() if only_reserved else _run_replay_step(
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
    revision = ""
    schedule_key = ""
    models_deferred = ""
    verdicts: list[str] = []
    rows_failed = sorted(sid for sid, status in replay.rows.items() if status.outcome == "failed")
    if only_reserved:
        progress.note_result("research", "Reserved sessions kept for the final independent check")
    elif allow_training and rows_failed:
        # Training would replay those sessions again, one after another, inside this process.
        model_error = f"skipped: training rows are missing for {len(rows_failed)} session(s)"
        progress.note_result("models", model_error)
    elif allow_training and (arriving := purchased_days_still_arriving(raw_root)):
        # A purchase is still landing day by day: train once, when the last day is in.
        models_deferred = f"waiting for {arriving} more purchased day(s) to finish downloading"
        progress.note_result("models", models_deferred)
    elif allow_training:
        schedule_key = _model_schedule_key(raw_root)
        try:
            autonomous, verdicts, revision = _run_model_step(raw_root, progress, _REPLAY_SHARE)
        except Exception as error:  # noqa: BLE001 - the replay results above are still worth reporting
            model_error = f"{type(error).__name__}: {error}"[:300]
            progress.note_result("models", f"failed: {model_error}")
    seconds = time.time() - started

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
        model_revision=revision,
        reserved=reserved,
    )
    failures = sum(1 for entry in entries if replay.failed.get(entry.session_id)) + (1 if model_error else 0)
    report_files = {p.relative_to(raw_root.parent).as_posix(): p.stat().st_size for p in report_paths}
    if schedule_key:
        _record_models(raw_root, revision or f"incomplete-{schedule_key}", model_error, schedule_key, report_files)
    for entry in entries:
        problems = list(replay.failed.get(entry.session_id, ()))
        if model_error:
            problems.append(f"models: {model_error}")
        _record_attempt(raw_root, entry.session_id, fingerprints[entry.session_id], problems,
                        replay.evidence.get(entry.session_id, {}) | report_files)
    for sid in reserved:
        _write_record(raw_root, sid, {"session_id": sid, "status": "reserved", "evidence": report_files})
    took = f"{int(seconds // 3600)} h {int(seconds % 3600 // 60)} min" if seconds >= 3600 else \
        f"{max(1, int(seconds // 60))} min"
    what = f"Processed {len(entries)} session(s)" if entries else "Brought the models up to date"
    if reserved:
        what = f"Processed {len(entries)} session(s), {len(reserved)} reserved for the final check"
    if models_deferred:
        what += f" (models {models_deferred})"
    summary = (
        f"{what} in {took}"
        + (f"; {failures} problem(s), see the report" if failures else "; self-check passed")
    )
    if failures:
        progress.fail(f"{summary}. Report: {report_paths[0]}")
    elif models_deferred:
        progress.queued(f"{summary}. Report: {report_paths[0]}")
    else:
        progress.finish(f"{summary}. Report: {report_paths[0]}")
    from app.runtime.desktop_notification import notify_pipeline_finished

    notify_pipeline_finished(f"{summary}. Open Reports to review the evidence.")
    return {
        "sessions": len(entries),
        "reserved_sessions": reserved,
        "built": sum(status.outcome == "built" for status in replay.builds.values()),
        "research_jobs": replay.research_jobs,
        "training_enabled": allow_training,
        "failed_sessions": sorted(replay.failed),
        "seconds": round(seconds, 1),
        "reports": tuple(str(path) for path in report_paths),
    }


def _model_code_sha256() -> str:
    """Identify the code which produces features, labels, selections and scores, including local edits."""
    app = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in ("machine_learning/feature_contract", "machine_learning/triple_barrier",
                 "machine_learning/session_training", "machine_learning/challenger_pipeline",
                 "machine_learning/pooled_training", "machine_learning/train",
                 "research/causal_context", "research/replay_loader", "research/session_catalog",
                 "research/slow_rules/prereg", "research/autonomous_proposer"):
        digest.update(name.encode())
        digest.update((app / (name + ".py")).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _model_schedule_key(raw_root: Path) -> str:
    """Detect input changes cheaply on the recording backend. Hash raw bytes only inside a worker."""
    from app.research.session_catalog import build_catalog
    settings = _settings_fingerprint()
    stamps = sorted(session_fingerprint(entry, settings) for entry in build_catalog(raw_root)
                    if entry.eligible_for_model_training)
    return hashlib.sha256(json.dumps(stamps).encode()).hexdigest()


def _data_revision(raw_root: Path) -> str:
    """Identify the exact trainable inputs and behavioral settings behind the model generation."""
    from app.machine_learning.challenger_pipeline import _hash_paths, _source_paths
    from app.research.episode_builder import BUILDER_VERSION
    from app.research.session_catalog import build_catalog

    inputs = {entry.session_id: _hash_paths(_source_paths(entry.manifest_path.parent, entry.manifest_path),
                                            base=raw_root, remember=True)
              for entry in build_catalog(raw_root) if entry.eligible_for_model_training}
    core = {"inputs": inputs, "settings": _settings_fingerprint()}
    digest = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    return f"{BUILDER_VERSION}-data-{digest}"


def _scoreboard_lines(scoreboard: Sequence[dict[str, object]], verdicts: Sequence[str]) -> list[str]:
    """The strategy scoreboard, the model verdicts and one plain sentence about both."""
    lines = ["", "## Strategy scoreboard (all sessions so far, after costs, per contract)", "",
             "| Grid | Variant | Sessions | Trades | Wins | Net $ | Total R |", "|---|---|---|---|---|---|---|"]
    for row in scoreboard:
        lines.append(f"| {row['grid']} | {row['variant']} | {row['sessions']} | {row['trades']} | {row['wins']} | "
                     f"{Decimal(str(row['net_usd_per_contract'])):.2f} | {Decimal(str(row['total_r'])):.2f} |")
    lines += ["", "## One-position comparison", "",
              "Each variant has one MNQ contract on the sessions available for every variant. "
              "Drawdown uses closed trades. Stress adds two ticks ($1) per round trip.", "",
              "| Variant | Shared sessions | Traded days | Trades | Net $ | Drawdown $ | Stressed net $ |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in scoreboard:
        account = row.get("account")
        shared = len(row.get("common_sessions", []))
        if isinstance(account, dict):
            lines.append(f"| {row['variant']} | {shared} | {account['traded_days']} | {account['trades']} | "
                         f"{account['net_usd']} | {account['max_closed_drawdown_usd']} | {account['net_usd_extra_two_ticks']} |")
        else:
            lines.append(f"| {row['variant']} | {shared} | unavailable | | | | |")
    if verdicts:
        beat = [line for line in verdicts if ": beats" in line]
        lines += ["", "## Models (current data and code)", ""] + [f"- {line}" for line in verdicts]
        evaluated = sum(": beats " in line or ": does not beat " in line for line in verdicts)
        lines += ["", f"{len(beat)} of {evaluated} evaluated model(s) beat the one-position baseline after costs."]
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
    model_revision: str = "",
    reserved: Sequence[str] = (),
) -> tuple[Path, Path]:
    from app.research.model_evidence import records
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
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
    attempts = records(reports_root.parent / "models", model_revision) if model_revision else []
    if not verdicts and attempts:
        verdicts = [f"{a['model_kind'].replace('_', ' ')}, {a['target_ticks']:g}-tick target / "
                    f"{a['stop_ticks']:g}-tick stop — {a['validation_state']} (saved evaluation)" for a in attempts]
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "provenance": "REAL_REPLAY",
        "mode": "offline_shadow_only",
        "pipeline_version": PIPELINE_VERSION,
        "cpu_ceiling_percent": BACKGROUND_CPU_PERCENT,
        "workers": replay.workers,
        "duration_seconds": round(seconds, 1),
        "session_ids": session_ids,
        "reserved_session_ids": list(reserved),
        "builds": [asdict(replay.builds[sid]) for sid in session_ids if sid in replay.builds],
        "training_rows": [asdict(status) for _sid, status in sorted(replay.rows.items())],
        "research": research_counts,
        "problems": {sid: list(problems) for sid, problems in sorted(replay.failed.items())},
        "artifacts_bytes": replay.evidence,
        "offline_training_requested": allow_training,
        "autonomous_cycle": autonomous,
        "model_error": model_error,
        "self_check": {"sessions_checked": replay.checked, "problems": sum(len(v) for v in replay.failed.values())},
        "scoreboard": replay.scoreboard,
        "model_verdicts": list(verdicts),
        "model_revision": model_revision,
        "model_attempts": attempts,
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
    lines.extend(f"- {sid}: reserved for the final independent check" for sid in reserved)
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
