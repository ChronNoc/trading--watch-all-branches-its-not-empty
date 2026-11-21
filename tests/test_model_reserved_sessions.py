"""Offline research keeps the final-check dates out of direct replay and stored datasets."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.machine_learning import challenger_pipeline, session_training
from app.machine_learning.pooled_training import load_pooled_rows, walk_forward_evaluate
from app.research.session_catalog import classify_manifest


def _clock(day: int, hour: int = 15) -> int:
    return int(datetime(2026, 11, day, hour, tzinfo=UTC).timestamp()) * 10**9


@pytest.mark.parametrize("folder, date", [
    ("session_20261104T143000Z__databento", "2026-11-02"),
    ("renamed_recording", "2026-11-05"),
])
def test_direct_training_skips_before_opening_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, date: str,
) -> None:
    session = tmp_path / folder
    session.mkdir()
    manifest = {"session_id": folder, "utc_start": f"{date}T14:00:00Z", "utc_end": f"{date}T16:00:00Z"}
    path = session / "session_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(session_training, "stream_session_events_with_stats",
                        lambda *_: pytest.fail("opened a reserved event stream"))
    monkeypatch.setattr(challenger_pipeline, "_source_paths", lambda *_: pytest.fail("opened reserved raw files"))
    summary, report = session_training.train_session_model(session, tmp_path / "models")
    assert summary.rows == 0 and "reserved" in summary.note
    assert report["trained"] is False
    entry = classify_manifest(manifest, path)
    with pytest.raises(ValueError, match="reserved"):
        challenger_pipeline.plan_session_rows(entry, raw_root=tmp_path, output_root=tmp_path / "models", configs=[])


def test_old_pooled_files_and_walk_forward_drop_reserved_sources_and_labels(tmp_path: Path) -> None:
    hidden = tmp_path / "session_20261105T150000Z"
    hidden.mkdir()
    (hidden / "dataset.jsonl").write_bytes(b"this file must never be decoded")
    valid = {"timestamp_ns": _clock(9), "label_resolved_timestamp_ns": _clock(9) + 1, "gross_ticks": "2"}
    reserved = [
        {**valid, "source_session_id": hidden.name},
        {"timestamp_ns": _clock(3, 23)},  # 18:00 New York belongs to the November 4 session
        {"timestamp_ns": _clock(3), "label_resolved_timestamp_ns": _clock(7)},
        {"timestamp_ns": _clock(3), "label_resolved_timestamp_ns": _clock(5)},
    ]
    mixed = tmp_path / "older_pooled_dataset"
    mixed.mkdir()
    (mixed / "dataset.jsonl").write_text("\n".join(json.dumps(row) for row in [valid, *reserved]), encoding="utf-8")
    assert load_pooled_rows(tmp_path) == [valid]
    result = walk_forward_evaluate([valid, *reserved])
    assert result.total_rows == result.trading_days == 1


def test_reserved_rows_inside_an_older_session_cache_cannot_be_reused(tmp_path: Path) -> None:
    path = tmp_path / "session_rows" / "old-cache.json"
    rows = [{"timestamp_ns": _clock(6), "label_resolved_timestamp_ns": _clock(6) + 1}]
    summary = session_training.SessionDatasetSummary("renamed_session", rows=1)
    challenger_pipeline._store_session_rows(path, rows, summary)
    assert challenger_pipeline._load_session_rows(path) is None
