"""File metadata and digest-cache regression tests on a scratch filesystem."""

import hashlib
import os
import time
from pathlib import Path

import pytest

from app.machine_learning.challenger_pipeline import _hash_paths
from app.research.import_pipeline import session_fingerprint
from app.research.session_catalog import classify_manifest
from app.runtime import file_identity


def test_preserved_size_and_mtime_do_not_hide_a_corrected_recording(tmp_path: Path) -> None:
    manifest = tmp_path / "session_manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    session = classify_manifest({}, manifest)
    trades = tmp_path / "trades.parquet"
    trades.write_bytes(b"first")
    prior = trades.stat()
    digest = _hash_paths((trades,), base=tmp_path, remember=True)
    scheduled = session_fingerprint(session, settings={})
    assert session_fingerprint(session, settings={}) == scheduled

    # NTFS can use the clock's tick interval for multiple adjacent filesystem writes.
    time.sleep(0.05)
    trades.write_bytes(b"other")
    os.utime(trades, ns=(prior.st_atime_ns, prior.st_mtime_ns))
    assert trades.stat().st_mtime_ns == prior.st_mtime_ns
    assert session_fingerprint(session, settings={}) != scheduled
    revised = _hash_paths((trades,), base=tmp_path, remember=True)
    assert revised != digest
    assert revised[0]["sha256"] == hashlib.sha256(b"other").hexdigest()


def test_unavailable_change_stamp_disables_digest_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_identity, "change_stamp", lambda path, stat: None)
    path = tmp_path / "input"
    path.write_bytes(b"first")
    prior = path.stat()
    first = _hash_paths((path,), base=tmp_path, remember=True)
    path.write_bytes(b"other")
    os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns))
    assert _hash_paths((path,), base=tmp_path, remember=True) != first
