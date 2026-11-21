"""Regressions for simulated returns, revision identity and missing artifacts."""

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from app.machine_learning.session_training import _LabelRun, _Pending, SessionTrainingConfig
from app.research import import_pipeline as pipeline
from tests.test_import_pipeline import _imported_session


def test_timeout_marks_the_observed_exit_and_stop_can_gap() -> None:
    run = _LabelRun(SessionTrainingConfig(), None, "sample")
    def pending() -> _Pending:
        return _Pending({}, "long", Decimal(100), Decimal(103), Decimal(98), 10)
    run.pendings.append(pending())
    run.resolve(Decimal("100.25"), 11)
    assert (run.rows[0]["label"], run.rows[0]["exit_reason"], run.rows[0]["gross_ticks"]) == (0, "timeout", "1")
    run.pendings.append(pending())
    run.resolve(Decimal("97.5"), 9)
    assert (run.rows[1]["exit_reason"], Decimal(run.rows[1]["gross_ticks"])) == ("stop", -10)


def test_overlap_and_stress_are_scored_on_same_single_contract() -> None:
    def setup(start: int, end: int, net: str) -> SimpleNamespace:
        return SimpleNamespace(entry_ts_ns=start, exit_ts_ns=end, decision_ts_ns=start, session_id="fixture",
                               direction="long", trading_day="2030-01-02", net_pnl_per_contract=Decimal(net))
    result = pipeline._one_position_summary([setup(4, 8, "-5"), setup(2, 3, "500"), setup(1, 4, "3")])
    assert result["trades"] == 2 and result["overlapping_skipped"] == 1
    assert result["net_usd"] == "-2" and result["max_closed_drawdown_usd"] == "5"
    assert Decimal(result["net_usd_extra_two_ticks"]) == -4


def test_revised_bytes_change_governed_revision_under_same_session_id(tmp_path: Path) -> None:
    from app.research.session_catalog import build_catalog
    from app.research.replay_loader import session_stream_paths
    raw = tmp_path / "data" / "raw"
    _imported_session(raw, 15)
    (entry,) = build_catalog(raw)
    prior = pipeline._data_revision(raw)
    path = next(iter(session_stream_paths(entry.manifest_path.parent)))
    content = bytearray(path.read_bytes())
    content[10] ^= 1
    path.write_bytes(content)
    assert pipeline._data_revision(raw) != prior


def test_deleted_output_is_automatically_queued_again(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "data" / "raw"
    sid = _imported_session(raw, 15)
    monkeypatch.setattr("app.runtime.desktop_notification.notify_pipeline_finished", lambda *args: None)
    pipeline.run_import_pipeline(raw, [sid], allow_training=False)
    assert not pipeline.unprocessed_sessions(raw)
    (raw.parent / "labels" / f"{sid}.labels.jsonl").unlink()
    assert [entry.session_id for entry in pipeline.unprocessed_sessions(raw)] == [sid]
    pipeline.run_import_pipeline(raw, [sid], allow_training=False)
    assert (raw.parent / "labels" / f"{sid}.labels.jsonl").exists()
    assert not pipeline.unprocessed_sessions(raw)


def test_changed_row_builder_replaces_both_dataset_and_session_caches(tmp_path: Path, monkeypatch) -> None:
    from app.machine_learning import challenger_pipeline as challenger
    from tests.test_challenger_pipeline import _config

    raw, models = tmp_path / "data" / "raw", tmp_path / "data" / "models"
    sid = _imported_session(raw, 15)
    before = challenger.build_challenger_dataset(raw, output_root=models, config=_config())
    keys_before = set((models / "session_rows" / sid).glob("*.json"))
    monkeypatch.setattr(challenger, "row_builder_sha256", lambda: "revised-test-builder")
    after = challenger.build_challenger_dataset(raw, output_root=models, config=_config())
    assert before.dataset_id != after.dataset_id
    assert after.manifest["row_builder_sha256"] == "revised-test-builder"
    assert set((models / "session_rows" / sid).glob("*.json")) > keys_before


def test_missing_validation_attempt_restores_same_id_without_state_transition(tmp_path: Path) -> None:
    from app.machine_learning.challenger_pipeline import build_validated_challenger
    from app.research.autonomous_proposer import dataset_config_for
    from app.research.model_evidence import record_attempt, restore_missing
    raw, models = tmp_path / "data" / "raw", tmp_path / "data" / "models"
    _imported_session(raw, 15)
    result = build_validated_challenger(raw, models, config=dataset_config_for(12, 8))
    rev = pipeline._data_revision(raw)
    record_attempt(models, rev, "sample", "logistic_regression", 12, 8, result)
    pipeline._record_models(raw, rev, "")
    attempt = Path(result["attempt_path"])
    expected = attempt.read_bytes()
    assert not pipeline.models_out_of_date(raw)
    attempt.unlink()
    assert pipeline.models_out_of_date(raw)
    restore_missing(raw, models, rev, None)
    assert attempt.read_bytes() == expected and not pipeline.models_out_of_date(raw)


def test_new_report_remains_visible_when_report_directory_is_full(tmp_path: Path) -> None:
    import os
    from app.gui.autonomous_view import _read_reports
    for i in range(4):
        path = tmp_path / f"report-{i}.md"
        path.write_text(f"report {i}", encoding="utf-8")
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))
    assert [Path(row.path).name for row in _read_reports(tmp_path, limit=2)] == ["report-3.md", "report-2.md"]
