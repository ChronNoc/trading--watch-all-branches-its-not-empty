"""Behavioral checks for global admission, dead workers, and queued work surviving both."""

from __future__ import annotations

import multiprocessing as mp
import os
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

from app.runtime.heavy_work import heavy_work
from app.runtime.offline_supervisor import WorkerStalled, supervised_call, work_advanced


def _hold(raw_root: Path, channel: Connection) -> None:
    with heavy_work(raw_root):
        channel.send("admitted")
        channel.recv()


def _stop_after_checkpoint(directory: Path) -> None:
    import threading

    with heavy_work(directory / "raw"):
        (directory / "checkpoint").write_text("session-one", encoding="utf-8")
        (directory / "worker.pid").write_text(str(os.getpid()), encoding="ascii")
        work_advanced(force=True)
        threading.Event().wait()


def test_separate_process_excludes_other_data_root_and_crash_releases_slot(tmp_path: Path) -> None:
    from app.research.import_pipeline import _claim_requests, enqueue_import_pipeline
    from app.research.slow_rules.service import Paths, run

    context = mp.get_context("spawn")
    ours, theirs = context.Pipe()
    child = context.Process(target=_hold, args=(tmp_path / "other-data" / "raw", theirs))
    child.start()
    theirs.close()
    raw = tmp_path / "data" / "raw"
    try:
        assert ours.poll(30) and ours.recv() == "admitted"
        with heavy_work(raw, wait=False) as admitted:
            assert not admitted
        assert "queued" in run(Paths(raw))
        request = enqueue_import_pipeline(raw, ["session-one"], allow_training=False, launch=False)
        assert request is not None and request.exists()
    finally:
        child.kill()
        child.join(10)
        ours.close()
        assert not child.is_alive()
        child.close()
    with heavy_work(raw, wait=False) as admitted:
        assert admitted
        requests, _ = _claim_requests(raw.resolve())
        assert [item.session_ids for item in requests] == [("session-one",)]


def test_stalled_compute_child_is_killed_before_resume(tmp_path: Path) -> None:
    from tests.test_background_limits import _process_is_running

    with pytest.raises(WorkerStalled):
        supervised_call(_stop_after_checkpoint, tmp_path, stall_seconds=1)
    pid = int((tmp_path / "worker.pid").read_text(encoding="ascii"))
    assert not _process_is_running(pid)
    with heavy_work(tmp_path / "raw", wait=False) as admitted:
        assert admitted
        assert (tmp_path / "checkpoint").read_text(encoding="utf-8") == "session-one"


def test_queue_wait_is_distinct_from_heartbeat(tmp_path: Path) -> None:
    from app.machine_learning.training_progress import TrainingProgress, read_training_progress

    path = tmp_path / "progress.json"
    TrainingProgress(path).queued("Import is waiting for the offline worker")
    view = read_training_progress(path)
    assert view is not None and view.state == "queued" and view.fraction == 0
