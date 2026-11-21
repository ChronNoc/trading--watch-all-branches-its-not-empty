"""Automatic post-import queue: persistence, coalescing, and shared progress."""

from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

import app.research.import_pipeline as pipeline


def test_enqueue_is_persistent_and_deduplicates_session_ids(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    request = pipeline.enqueue_import_pipeline(
        raw,
        ["session_b", "session_a", "session_a", ""],
        allow_training=True,
        launch=False,
    )
    assert request is not None and request.is_file()
    claimed, files = pipeline._claim_requests(raw.resolve())
    assert len(claimed) == 1 and files == [request.parent.parent / "import_pipeline_inflight" / request.name]
    assert claimed[0].session_ids == ("session_a", "session_b")
    assert claimed[0].allow_training is True


def test_queue_runner_merges_requests_and_runs_once(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "data" / "raw"
    pipeline.enqueue_import_pipeline(raw, ["session_a"], allow_training=False, launch=False)
    pipeline.enqueue_import_pipeline(raw, ["session_b"], allow_training=True, launch=False)
    calls: list[tuple[tuple[str, ...], bool]] = []

    def fake_run(root: Path, session_ids, *, allow_training: bool):  # noqa: ANN001, ANN202
        assert root == raw.resolve()
        calls.append((tuple(session_ids), allow_training))
        return {}

    monkeypatch.setattr(pipeline, "run_import_pipeline", fake_run)
    monkeypatch.setattr(pipeline.time, "sleep", lambda _seconds: None)
    assert pipeline.run_queued_import_pipelines(raw) == 1
    assert calls == [(('session_a', 'session_b'), True)]
    assert not list((tmp_path / "data" / "research_state" / "import_pipeline_inflight").glob("request_*.json"))


def test_production_progress_path_is_shared_with_the_main_dashboard(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    assert pipeline.progress_path_for(repo / "data" / "raw") == repo / "runtime" / "training_progress.json"


def test_pending_request_is_resumed_after_an_interruption(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "data" / "raw"
    pipeline.enqueue_import_pipeline(raw, ["session_a"], allow_training=True, launch=False)
    launched: list[Path] = []
    monkeypatch.setattr(pipeline, "_launch_runner", lambda root: launched.append(Path(root)))

    assert pipeline.resume_pending_import_pipeline(raw) is True
    assert launched == [raw.resolve()]


def test_no_runner_is_started_without_pending_work(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "data" / "raw"
    launched: list[Path] = []
    monkeypatch.setattr(pipeline, "_launch_runner", lambda root: launched.append(Path(root)))

    assert pipeline.resume_pending_import_pipeline(raw) is False
    assert launched == []


def test_model_evidence_revision_includes_label_builder_semantics(tmp_path: Path) -> None:
    from app.research.episode_builder import BUILDER_VERSION

    revision = pipeline._data_revision(tmp_path / "data" / "raw")

    assert BUILDER_VERSION in revision


def test_long_replay_stage_emits_heartbeats() -> None:
    class ProgressProbe:
        def __init__(self) -> None:
            self.beats = 0

        def heartbeat(self) -> None:
            self.beats += 1

    progress = ProgressProbe()
    with pipeline._progress_heartbeat(progress, interval_seconds=0.01):  # type: ignore[arg-type]
        time.sleep(0.3)   # long enough to stay reliable while the machine is busy

    assert progress.beats >= 2



# --- the whole pipeline on small recorded sessions --------------------------------------------------


def _imported_session(raw: Path, day: int) -> str:
    """Record a small eligible session and mark it as imported history; return its id."""
    from tests.test_challenger_pipeline import _session

    session_dir = _session(raw, day)
    manifest_path = session_dir / "session_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["provenance"] = pipeline.IMPORTED_PROVENANCE
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return session_dir.name


@pytest.fixture
def quiet(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No desktop notification, and no detached runner, may ever come out of a test."""
    import app.runtime.desktop_notification as notification

    notices: list[str] = []
    monkeypatch.setattr(notification, "notify_pipeline_finished", lambda message, **_: notices.append(message))
    monkeypatch.setattr(pipeline, "_launch_runner", lambda root: notices.append(f"launch {root}"))
    return notices


def test_one_request_replays_everything_side_by_side_and_repeating_it_does_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    """Labels, research and training rows for a session all come out of one worker pool."""
    from tests.test_challenger_pipeline import _config

    from app.research.research_service import DEFAULT_CANDIDATES, ResearchService, current_paper_candidates

    raw = tmp_path / "data" / "raw"
    session_id = _imported_session(raw, 15)
    data = raw.parent
    monkeypatch.setattr(pipeline, "training_grid_configs", lambda: (_config(),))
    monkeypatch.setattr(pipeline, "_run_model_step", lambda *args: ({"offline_trained": 0}, [], "test-revision"))

    first = pipeline.run_import_pipeline(raw, [session_id], allow_training=True)

    assert first["failed_sessions"] == [] and first["built"] == 1
    assert (data / "processed" / f"{session_id}.build.json").is_file()
    assert (data / "labels" / f"{session_id}.labels.jsonl").is_file()
    checkpoint = json.loads((data / "research_state" / "research_checkpoint.json").read_text(encoding="utf-8"))
    grids = len(current_paper_candidates()) + len(DEFAULT_CANDIDATES)
    assert len(checkpoint["completed"]) == grids
    # The recording backend's research loop (the older grid) finds nothing left to replay.
    backend = ResearchService(raw, data / "processed", state_dir=data / "research_state")
    assert backend.discover_jobs(backend._load_checkpoint()) == []
    assert not list((data / "research_state" / "claims").glob("*.claim"))
    assert len(list((data / "models" / "session_rows" / session_id).glob("*.json"))) == 1
    record = json.loads((data / "research_state" / "import_pipeline_done" / f"{session_id}.json").read_text("utf-8"))
    assert (record["status"], record["attempts"], record["problems"]) == ("done", 1, [])
    report = Path(first["reports"][0]).read_text(encoding="utf-8")  # type: ignore[index]
    assert f"- {session_id}: labels built" in report and "training rows built" in report
    mirror = (data / "reports" / "import_pipeline" / "current.md").read_text(encoding="utf-8")
    assert "Status: finished" in mirror
    line = next(text for text in mirror.splitlines() if text.startswith(f"- {session_id}: "))
    assert "labels built" in line and f"research {grids} of {grids} variant(s)" in line
    assert "training rows built for 1 size(s)" in line and "read " not in line     # ONE replay did it all
    assert len(quiet) == 1 and quiet[0].startswith("Processed 1 session(s)")
    assert pipeline.unprocessed_sessions(raw) == []

    again = pipeline.run_import_pipeline(raw, [session_id], allow_training=True)

    assert again["failed_sessions"] == [] and again["built"] == 0
    report = Path(again["reports"][0]).read_text(encoding="utf-8")  # type: ignore[index]
    assert f"- {session_id}: labels skipped_up_to_date" in report and "training rows stored" in report


def test_sessions_that_need_processing_are_found_and_queued_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    from tests.test_challenger_pipeline import _session

    from app.research.session_catalog import build_catalog

    raw = tmp_path / "data" / "raw"
    imported = _imported_session(raw, 15)
    _session(raw, 16, protocol="1.1")                   # a live recording unfit for training: the backend's
    entry = next(item for item in build_catalog(raw) if item.session_id == imported)

    assert [item.session_id for item in pipeline.unprocessed_sessions(raw)] == [imported]
    request = pipeline.enqueue_unprocessed_sessions(raw, launch=False)
    assert request is not None and json.loads(request.read_text(encoding="utf-8"))["session_ids"] == [imported]
    assert pipeline.enqueue_unprocessed_sessions(raw, launch=False) is None      # already waiting
    request.unlink()

    def record(status: str, attempts: int) -> None:
        pipeline._write_record(raw, imported, {
            "fingerprint": pipeline.session_fingerprint(entry), "status": status, "attempts": attempts})

    record("done", 1)
    assert pipeline.unprocessed_sessions(raw) == []
    record("failed", pipeline.MAX_ATTEMPTS - 1)
    assert len(pipeline.unprocessed_sessions(raw)) == 1                 # a failure is tried again
    record("failed", pipeline.MAX_ATTEMPTS)
    assert pipeline.unprocessed_sessions(raw) == []                     # ...but not for ever

    # Different code or settings make finished work out of date, and it is queued again by itself.
    real = pipeline._settings_fingerprint()
    monkeypatch.setattr(pipeline, "_settings_fingerprint", lambda: {**real, "replay_policy": "another policy"})
    assert len(pipeline.unprocessed_sessions(raw)) == 1
    assert quiet == []


def test_keeping_the_pipeline_going_starts_a_runner_only_when_none_is_at_work(
    tmp_path: Path, quiet: list[str],
) -> None:
    raw = tmp_path / "data" / "raw"
    _imported_session(raw, 15)
    lock = pipeline.state_root_for(raw) / "import_pipeline.lock"

    with pipeline._exclusive_runner(lock) as held:
        assert held and pipeline.runner_is_alive(raw)
        assert pipeline.ensure_import_pipeline(raw) is False
        assert quiet == [] and not pipeline._pending_request_files(raw)          # left to the runner at work

    assert not pipeline.runner_is_alive(raw)
    assert pipeline.ensure_import_pipeline(raw) is True
    assert quiet == [f"launch {raw.resolve()}"] and len(pipeline._pending_request_files(raw)) == 1
    assert pipeline.ensure_import_pipeline(raw) is True                          # still waiting: start it again
    assert len(pipeline._pending_request_files(raw)) == 1                        # ...without queueing it twice


def test_a_session_whose_replay_failed_is_recorded_and_models_are_not_trained_without_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    from app.machine_learning.challenger_pipeline import SessionRowsStatus

    raw = tmp_path / "data" / "raw"
    session_id = _imported_session(raw, 15)

    def failing_replay(raw_root, entries, **kwargs):  # noqa: ANN001, ANN202
        outcome = pipeline._ReplayOutcome(workers=1)
        outcome.rows[session_id] = SessionRowsStatus(session_id, "failed", detail="MemoryError: out of memory")
        outcome.fail(session_id, "training rows failed: MemoryError: out of memory")
        return outcome

    trained: list[object] = []
    monkeypatch.setattr(pipeline, "_run_replay_step", failing_replay)
    monkeypatch.setattr(pipeline, "_run_model_step", lambda *args: trained.append(args) or ({}, [], "test-revision"))

    for attempt in (1, 2):
        result = pipeline.run_import_pipeline(raw, [session_id], allow_training=True)
        record = pipeline._read_record(raw, session_id)
        assert result["failed_sessions"] == [session_id]
        assert (record["status"], record["attempts"]) == ("failed", attempt)
        assert any("out of memory" in problem for problem in record["problems"])  # type: ignore[union-attr]
    assert trained == []                    # never a slow one-by-one replay inside the model step
    assert "PROBLEM" in Path(result["reports"][0]).read_text(encoding="utf-8")  # type: ignore[index]
    assert "problem(s), see the report" in quiet[-1]


def test_failed_and_invalid_requests_are_kept_aside_and_never_run_again(tmp_path: Path, quiet: list[str]) -> None:
    raw = tmp_path / "data" / "raw"
    state = pipeline.state_root_for(raw)
    for folder in ("import_pipeline_queue", "import_pipeline_inflight"):
        (state / folder).mkdir(parents=True)
        (state / folder / "request_1794649385678260600_3419ebdb.failed.json").write_text(
            '{"raw_root": "x", "session_ids": ["a"], "allow_training": true}', encoding="utf-8")
        (state / folder / "request_1794649385678260601_3419ebdc.invalid.json").write_text("{", encoding="utf-8")

    assert pipeline._pending_request_files(raw) == []
    assert pipeline.resume_pending_import_pipeline(raw) is False
    assert pipeline._claim_requests(raw.resolve()) == ([], [])
    assert quiet == []

    request = pipeline.enqueue_import_pipeline(raw, ["session_a"], allow_training=False, launch=False)
    assert request is not None and pipeline.is_request_file(request)
    assert pipeline._pending_request_files(raw) == [request]


def test_a_run_that_crashes_counts_as_an_attempt_so_it_is_not_retried_for_ever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    raw = tmp_path / "data" / "raw"
    session_id = _imported_session(raw, 15)

    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(pipeline, "_run_replay_step", crash)
    for attempt in range(1, pipeline.MAX_ATTEMPTS + 1):
        assert [entry.session_id for entry in pipeline.unprocessed_sessions(raw)] == [session_id]
        with pytest.raises(RuntimeError, match="disk full"):
            pipeline.run_import_pipeline(raw, [session_id], allow_training=False)
        record = pipeline._read_record(raw, session_id)
        assert (record["status"], record["attempts"]) == ("failed", attempt)
        assert record["problems"] == ["run failed: RuntimeError: disk full"]
    assert pipeline.unprocessed_sessions(raw) == []        # three strikes: left alone
    assert pipeline.enqueue_unprocessed_sessions(raw, launch=False) is None


def test_a_session_not_asked_for_is_read_once_for_its_rows_and_then_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    from tests.test_challenger_pipeline import _config, _session

    raw = tmp_path / "data" / "raw"
    imported = _imported_session(raw, 15)
    live = _session(raw, 16).name                     # trainable, recorded live, never requested
    monkeypatch.setattr(pipeline, "training_grid_configs", lambda: (_config(),))
    monkeypatch.setattr(pipeline, "_run_model_step", lambda *args: ({"offline_trained": 0}, [], "test-revision"))
    mirror = raw.parent / "reports" / "import_pipeline" / "current.md"

    def lines_for(session_id: str) -> list[str]:
        return [line for line in mirror.read_text(encoding="utf-8").splitlines() if line.startswith(f"- {session_id}: ")]

    pipeline.run_import_pipeline(raw, [imported], allow_training=True)
    (line,) = lines_for(live)
    assert "training rows built for 1 size(s)" in line and "labels" not in line and "research" not in line

    pipeline.run_import_pipeline(raw, [imported], allow_training=True)
    assert lines_for(live) == []                      # its rows are known stored: not read again
    assert lines_for(imported) and "training rows already stored" in lines_for(imported)[0]


def test_the_backend_keeps_the_pipeline_going_and_never_lets_it_break_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.start_backend as backend

    class Stop(Exception):
        pass

    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) > 3:
            raise Stop

    class Log:
        def __init__(self) -> None:
            self.lines: list[str] = []

        def info(self, message: str, *args: object) -> None:
            self.lines.append("info " + message % args)

        def warning(self, message: str, *args: object) -> None:
            self.lines.append("warning " + message % args)

    answers = iter([True, RuntimeError("catalog unreadable"), False])

    def fake_ensure(root: Path) -> bool:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(backend.time, "sleep", fake_sleep)
    monkeypatch.setattr(pipeline, "ensure_import_pipeline", fake_ensure)
    log = Log()
    with pytest.raises(Stop):
        backend._keep_import_pipeline_going(tmp_path / "raw", log, first_check_after=5.0)

    assert sleeps == [5.0] + [backend.IMPORT_PIPELINE_CHECK_SECONDS] * 3
    assert log.lines == [
        "info import pipeline: runner started for imported sessions that need processing",
        "warning import pipeline check skipped: catalog unreadable",
    ]


def test_a_live_recording_fit_for_training_is_processed_like_an_imported_day(tmp_path: Path) -> None:
    from tests.test_challenger_pipeline import _session

    raw = tmp_path / "data" / "raw"
    live = _session(raw, 16).name                       # recorded live and fit for training
    _session(raw, 17, protocol="1.1")                   # recorded live, not fit for training

    assert [entry.session_id for entry in pipeline.unprocessed_sessions(raw)] == [live]


def test_the_models_are_retrained_by_themselves_when_the_data_or_the_code_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    from tests.test_challenger_pipeline import _config

    raw = tmp_path / "data" / "raw"
    session_id = _imported_session(raw, 15)
    revision = ["abc1234-builder-data-1"]
    monkeypatch.setattr(pipeline, "_data_revision", lambda root: revision[0])
    monkeypatch.setattr(pipeline, "_model_schedule_key", lambda root: revision[0])
    monkeypatch.setattr(pipeline, "training_grid_configs", lambda: (_config(),))
    trained: list[str] = []
    monkeypatch.setattr(pipeline, "_run_model_step",
                        lambda *args: trained.append(revision[0]) or ({}, [], revision[0]))

    assert pipeline.models_out_of_date(raw)
    pipeline.run_import_pipeline(raw, [session_id], allow_training=True)
    assert trained == ["abc1234-builder-data-1"] and not pipeline.models_out_of_date(raw)
    assert pipeline.ensure_import_pipeline(raw) is False          # nothing to do: no runner, no request

    revision[0] = "def5678-builder-data-1"                        # a commit (or a new trainable session)
    assert pipeline.models_out_of_date(raw)
    assert pipeline.ensure_import_pipeline(raw) is True
    (request,) = pipeline._pending_request_files(raw)
    payload = json.loads(request.read_text(encoding="utf-8"))
    assert payload["session_ids"] == [] and payload["allow_training"] is True     # the models alone

    report = pipeline.run_import_pipeline(raw, [], allow_training=True)
    assert trained[-1] == "def5678-builder-data-1" and not pipeline.models_out_of_date(raw)
    assert report["sessions"] == 0 and "Brought the models up to date" in quiet[-1]


def test_the_report_audits_itself_and_scores_every_strategy_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    from tests.test_challenger_pipeline import _config

    raw = tmp_path / "data" / "raw"
    session_id = _imported_session(raw, 15)
    monkeypatch.setattr(pipeline, "training_grid_configs", lambda: (_config(),))
    monkeypatch.setattr(pipeline, "_run_model_step", lambda *args: (
        {}, ["random forest, 12-tick target / 8-tick stop: does not beat take-everything after costs"], "test-revision"))

    result = pipeline.run_import_pipeline(raw, [session_id], allow_training=True)
    report = Path(result["reports"][0]).read_text(encoding="utf-8")  # type: ignore[index]
    data = json.loads(Path(result["reports"][1]).read_text(encoding="utf-8"))  # type: ignore[index]

    assert "## Self-check" in report and "1 session(s) checked: everything expected is there." in report
    assert data["self_check"] == {"sessions_checked": 1, "problems": 0}
    assert "## Strategy scoreboard" in report and "| paper exit rule | paper_parity |" in report
    assert len(data["scoreboard"]) == 10                           # both grids, every variant
    assert "## One-position comparison" in report
    assert "0 of 1 evaluated model(s) beat the one-position baseline after costs." in report
    assert "self-check passed" in quiet[-1]


def test_a_missing_result_is_caught_by_the_self_check_and_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    raw = tmp_path / "data" / "raw"
    session_id = _imported_session(raw, 15)
    pipeline.run_import_pipeline(raw, [session_id], allow_training=False)
    (raw.parent / "processed" / f"{session_id}.build.json").unlink()      # labels lost after the fact
    record_before = pipeline._read_record(raw, session_id)

    from app.research.research_service import DEFAULT_CANDIDATES, ResearchService, current_paper_candidates
    from app.research.session_catalog import build_catalog

    entries = [entry for entry in build_catalog(raw) if entry.session_id == session_id]

    data = raw.parent
    paper = ResearchService(raw, data / "processed", state_dir=data / "research_state", candidates=current_paper_candidates())
    legacy = ResearchService(raw, data / "processed", state_dir=data / "research_state", candidates=DEFAULT_CANDIDATES)
    outcome = pipeline._ReplayOutcome()
    pipeline._self_check(entries, paper, legacy, processed_root=data / "processed", outcome=outcome)

    assert outcome.failed == {session_id: ["self-check: no labels from the current label builder"]}
    assert record_before["status"] == "done"


def test_the_pipeline_uses_half_the_workers_while_the_backend_records_live(tmp_path: Path) -> None:
    import time as clock

    raw = tmp_path / "data" / "raw"
    status = tmp_path / "runtime" / "status.json"
    status.parent.mkdir(parents=True)

    def write(recording: bool, age: float) -> None:
        snapshot = json.dumps({"schema_version": 8, "snapshot": {"capture": {"recording": recording}}})
        status.write_text(json.dumps({"heartbeat_unix": clock.time() - age, "snapshot": snapshot}), encoding="utf-8")

    assert pipeline.live_recording_active(raw) is False             # no backend at all
    write(True, 1.0)
    assert pipeline.live_recording_active(raw) is True
    write(False, 1.0)
    assert pipeline.live_recording_active(raw) is False             # running, not recording
    write(True, 600.0)
    assert pipeline.live_recording_active(raw) is False             # a stale file: the backend is gone
    status.write_text("{ not json", encoding="utf-8")
    assert pipeline.live_recording_active(raw) is False



def test_models_train_once_when_a_purchase_has_finished_landing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet: list[str],
) -> None:
    import os
    import time as clock

    from tests.test_challenger_pipeline import _config

    raw = tmp_path / "data" / "raw"
    session_id = _imported_session(raw, 15)
    monkeypatch.setattr(pipeline, "training_grid_configs", lambda: (_config(),))
    trained: list[int] = []
    monkeypatch.setattr(pipeline, "_run_model_step", lambda *args: trained.append(1) or ({}, [], "test-revision"))
    ledger = raw.parent / ".databento_downloads" / "jobs.json"
    ledger.parent.mkdir(parents=True)

    def bought(days: list[str], *, minutes_ago: float) -> None:
        ledger.write_text(json.dumps({"version": 2, "days": {day: "GLBX-JOB" for day in days},
                                      "hours": {day: "rth" for day in days}}), encoding="utf-8")
        when = clock.time() - minutes_ago * 60
        os.utime(ledger, (when, when))

    bought(["2026-10-19"], minutes_ago=5)                 # bought, not imported yet
    assert pipeline.purchased_days_still_arriving(raw) == 1
    result = pipeline.run_import_pipeline(raw, [session_id], allow_training=True)
    assert trained == [] and "waiting for 1 more purchased day(s)" in quiet[-1]
    assert "Models not trained in this run" in Path(result["reports"][0]).read_text(encoding="utf-8")  # type: ignore[index]
    assert pipeline.models_out_of_date(raw)
    assert pipeline.ensure_import_pipeline(raw) is False   # no models-only request while days land

    bought(["2026-10-19"], minutes_ago=7 * 60)            # a purchase that stopped hours ago
    assert pipeline.purchased_days_still_arriving(raw) == 0
    pipeline.run_import_pipeline(raw, [session_id], allow_training=True)
    assert trained == [1] and not pipeline.models_out_of_date(raw)


def test_a_recorded_download_run_decides_when_purchased_days_stop_arriving(tmp_path: Path) -> None:
    """Once the importer says its run is over, training need not wait for the ledger to grow old."""
    from app.importers import databento_download as downloads

    raw = tmp_path / "data" / "raw"
    folder = raw.parent / ".databento_downloads"
    downloads.write_ledger(folder, {"2026-10-26": "GLBX-STUCK"}, {"2026-10-26": "rth"})   # bought a minute ago
    assert pipeline.purchased_days_still_arriving(raw) == 1            # no run recorded: the ledger decides
    downloads._write_run_state(folder, running=True)
    assert pipeline.purchased_days_still_arriving(raw) == 1            # the run is going
    downloads.write_ledger(folder, {}, {})
    assert pipeline.purchased_days_still_arriving(raw) == 1            # going, nothing bought yet: still wait
    downloads.write_ledger(folder, {"2026-10-26": "GLBX-STUCK"}, {"2026-10-26": "rth"})
    downloads._write_run_state(folder, running=False)
    assert pipeline.purchased_days_still_arriving(raw) == 0            # over, a day still at Databento: train
    (folder / downloads.RUN_STATE_FILE).write_text(json.dumps({"running": True, "pid": 0}), encoding="utf-8")
    assert pipeline.purchased_days_still_arriving(raw) == 0            # its process is gone
