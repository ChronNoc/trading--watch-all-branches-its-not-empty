"""Completion notification is optional and never breaks non-Windows runs."""

from __future__ import annotations

import app.runtime.desktop_notification as notification


def test_notification_is_a_safe_noop_off_windows(monkeypatch) -> None:
    monkeypatch.setattr(notification.sys, "platform", "linux")
    assert notification.notify_pipeline_finished("finished") is False


def test_the_pipeline_itself_announces_that_it_finished() -> None:
    """No separate watcher process is needed: the run notifies when it is done."""
    import inspect

    from app.research import import_pipeline

    assert "notify_pipeline_finished(" in inspect.getsource(import_pipeline._process_imported_sessions)
