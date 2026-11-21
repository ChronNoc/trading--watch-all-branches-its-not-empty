"""Reserved sessions stay visible in inventory and cannot enter automatic research."""
import json
from datetime import date
from pathlib import Path

from app.research import import_pipeline
from app.research.session_catalog import build_catalog, reserved_session_id
from app.research.slow_rules import local_bars


def test_explicit_reserved_request_stops_before_any_replay_or_training(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "data" / "raw"
    sid = "renamed-recording"
    folder = raw / "2026-11-03" / sid
    folder.mkdir(parents=True)
    # Starts on an open market date, then passes through all three reserved days.
    (folder / "session_manifest.json").write_text(json.dumps({
        "session_id": sid, "utc_start": "2026-11-03T16:00:00Z", "utc_end": "2026-11-09T16:00:00Z",
        "provenance": "REAL_REPLAY", "clean_shutdown": True, "continuity_status": "continuous",
        "event_counts": {"depth_updates": 80, "trades": 30},
    }), encoding="utf-8")
    (entry,) = build_catalog(raw)
    assert entry.reserved_for_research and not entry.eligible_for_analysis
    assert import_pipeline.pipeline_sessions([entry]) == []
    def forbidden(*args, **kwargs):
        raise AssertionError("reserved request reached an offline worker")
    monkeypatch.setattr(import_pipeline, "_run_replay_step", forbidden)
    monkeypatch.setattr(import_pipeline, "_run_model_step", forbidden)
    monkeypatch.setattr("app.runtime.desktop_notification.notify_pipeline_finished", lambda message: None)
    result = import_pipeline.run_import_pipeline(raw, [sid], allow_training=True)
    assert result["sessions"] == 0 and result["reserved_sessions"] == [sid]
    md, receipt = map(Path, result["reports"])
    assert sid in md.read_text(encoding="utf-8")
    assert json.loads(receipt.read_text(encoding="utf-8"))["reserved_session_ids"] == [sid]


def test_overnight_id_and_direct_bar_request_respect_reservations(tmp_path: Path, monkeypatch) -> None:
    assert reserved_session_id("session_20261103T230000Z__databento")
    assert not reserved_session_id("session_20261103T225959Z")
    def forbidden(*args, **kwargs):
        raise AssertionError("reserved date reached the recording catalog")
    monkeypatch.setattr(local_bars, "recordings", forbidden)
    day, reason = local_bars.local_session(tmp_path, date(2026, 11, 6))
    assert day is None and "reserved" in reason


def test_duplicate_queue_request_keeps_the_last_report_and_a_deleted_report_is_rebuilt(tmp_path: Path, monkeypatch) -> None:
    from tests.test_import_pipeline import _imported_session

    raw = tmp_path / "data" / "raw"
    sid = _imported_session(raw, 15)
    monkeypatch.setattr("app.runtime.desktop_notification.notify_pipeline_finished", lambda message: None)
    first = import_pipeline.run_import_pipeline(raw, [sid], allow_training=False)
    report = Path(first["reports"][0])
    progress_file = import_pipeline.progress_path_for(raw)
    before = progress_file.read_bytes()
    monkeypatch.setattr(import_pipeline.time, "sleep", lambda _: None)
    import_pipeline.enqueue_import_pipeline(raw, [sid], allow_training=False, launch=False)
    assert import_pipeline.run_queued_import_pipelines(raw) == 1
    assert progress_file.read_bytes() == before
    assert list(report.parent.parent.glob("*/import_pipeline.md")) == [report]
    report.unlink()
    import_pipeline.enqueue_import_pipeline(raw, [sid], allow_training=False, launch=False)
    assert import_pipeline.run_queued_import_pipelines(raw) == 1
    assert any(report.parent.parent.glob("*/import_pipeline.md"))
    assert not import_pipeline.unprocessed_sessions(raw)


def test_finished_dashboard_restores_model_verdicts_from_prior_report(tmp_path: Path) -> None:
    from app.machine_learning.training_progress import TrainingProgress, read_training_progress

    path = tmp_path / "runtime" / "training_progress.json"
    folder = tmp_path / "data" / "reports" / "import_pipeline" / "run"
    folder.mkdir(parents=True)
    (folder / "import_pipeline.json").write_text(json.dumps({
        "model_attempts": [{"validation_state": "REJECTED"}, {"validation_state": "REJECTED"}],
    }), encoding="utf-8")
    TrainingProgress(path).finish(f"Processed 12 sessions. Report: {folder / 'import_pipeline.md'}")
    assert read_training_progress(path).results == ("Model validation: 2 rejected",)
