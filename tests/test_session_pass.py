"""One replay of a session gives exactly what the separate label, research and row functions give."""

from __future__ import annotations

import dataclasses
import hashlib
from decimal import Decimal
from pathlib import Path

import pytest

from app.research.episode_builder import EpisodeConfig
from app.research.session_pass import run_session_pass

# Small sessions need a policy that evaluates on every trade from the start.
_FAST = dict(warmup_events=1, decision_stride=1, warmup_span_seconds=0, evaluation_interval_ms=0,
             depth_sample_interval_ms=0)


@pytest.fixture
def fast_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    """The label policy and every research candidate evaluate small test sessions densely.

    The label policy equals the paper-parity candidate, as it does in production, so the pass
    must replay that policy once and serve both from it.
    """
    from app.research import build_orchestrator
    from app.research.auto_research import CandidateConfig

    real = CandidateConfig.to_episode_config
    monkeypatch.setattr(CandidateConfig, "to_episode_config", lambda self: dataclasses.replace(real(self), **_FAST))
    monkeypatch.setattr(build_orchestrator, "_episode_config", lambda: dataclasses.replace(EpisodeConfig(), **_FAST))


def _entry(raw: Path, session_id: str):  # noqa: ANN202
    from app.research.session_catalog import build_catalog

    return next(entry for entry in build_catalog(raw) if entry.session_id == session_id)


def _research_batch(raw: Path, data: Path, session_id: str):  # noqa: ANN202
    from app.research.research_service import ResearchService, current_paper_candidates

    service = ResearchService(raw, data / "processed", state_dir=data / "research_state",
                              candidates=current_paper_candidates())
    _, (batch,) = service.claim_session_batches(frozenset({session_id}))
    return batch


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).digest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.name.endswith((".buildstatus.json", ".build.lock"))
    }


def _research(results) -> list[tuple[object, ...]]:  # noqa: ANN001
    return [(r.key, r.session_id, r.config_hash, r.is_canonical, r.setups, r.error) for r in results]


def _row_configs():  # noqa: ANN202
    from tests.test_challenger_pipeline import _config

    from app.machine_learning.challenger_pipeline import DatasetBuildConfig
    from app.machine_learning.session_training import SessionTrainingConfig

    other = DatasetBuildConfig(SessionTrainingConfig(
        target_ticks=Decimal("12"), stop_ticks=Decimal("8"),
        horizon_seconds=20.0, sample_interval_seconds=5.0, window_span_seconds=20.0, warmup_seconds=10.0))
    return (_config(), other)


def _separately(entry, raw: Path, out: Path, batch, configs):  # noqa: ANN001, ANN202
    from app.machine_learning.challenger_pipeline import prepare_session_rows
    from app.research.build_orchestrator import build_finalized_session
    from app.research.research_service import run_research_session_jobs

    build = build_finalized_session(entry, processed_root=out / "processed", labels_root=out / "labels")
    research = run_research_session_jobs(batch)
    rows = prepare_session_rows(entry, raw_root=raw, output_root=out / "models", configs=configs)
    return build, research, rows


def _in_one_pass(entry, raw: Path, out: Path, batch, configs):  # noqa: ANN001, ANN202
    return run_session_pass(entry, raw_root=raw, processed_root=out / "processed", labels_root=out / "labels",
                            models_root=out / "models", research_jobs=batch, row_configs=configs)


def test_one_pass_writes_the_same_labels_research_and_rows_as_three_replays(
    tmp_path: Path, fast_policies: None,
) -> None:
    from tests.test_challenger_pipeline import _session

    raw = tmp_path / "raw"
    session_id = _session(raw, 15).name
    entry = _entry(raw, session_id)
    batch = _research_batch(raw, tmp_path / "claims", session_id)
    configs = _row_configs()

    build, research, rows = _separately(entry, raw, tmp_path / "separate", batch, configs)
    result = _in_one_pass(entry, raw, tmp_path / "together", batch, configs)

    assert result.replays == 1 and result.note == ""
    assert (result.build.outcome, result.build.accepted, result.build.completed) == \
        (build.outcome, build.accepted, build.completed) == ("built", build.accepted, build.completed)
    assert _research(result.research) == _research(research)
    assert (result.rows.outcome, result.rows.sizes, result.rows.rows) == (rows.outcome, rows.sizes, rows.rows)
    separate, together = _files(tmp_path / "separate"), _files(tmp_path / "together")
    assert together == separate
    assert any(name.endswith(".decisions.jsonl") for name in separate)
    assert sum(name.startswith("models/session_rows/") for name in separate) == 2


def test_accepted_setups_reach_both_the_labels_and_the_research(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast_policies: None,
) -> None:
    from tests.test_episode_builder import _force_direction, _simple_session

    _force_direction(monkeypatch, "long")
    raw = tmp_path / "raw"
    session_id = _simple_session(raw, direction="long", outcome="target").name
    entry = _entry(raw, session_id)
    batch = _research_batch(raw, tmp_path / "claims", session_id)

    build, research, _rows = _separately(entry, raw, tmp_path / "separate", batch, ())
    result = _in_one_pass(entry, raw, tmp_path / "together", batch, ())

    assert result.replays == 1 and result.rows is None
    assert build.accepted >= 1 and result.build.accepted == build.accepted
    assert any(job_result.setups for job_result in research)
    assert _research(result.research) == _research(research)
    assert _files(tmp_path / "together") == _files(tmp_path / "separate")


def test_if_the_shared_replay_fails_each_kind_of_work_still_runs_on_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast_policies: None,
) -> None:
    import app.research.episode_builder as builder
    from tests.test_challenger_pipeline import _session

    raw = tmp_path / "raw"
    session_id = _session(raw, 15).name
    entry = _entry(raw, session_id)
    batch = _research_batch(raw, tmp_path / "claims", session_id)
    configs = _row_configs()
    build, research, _rows = _separately(entry, raw, tmp_path / "separate", batch, configs)

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("shared replay broke")

    monkeypatch.setattr(builder, "build_episodes_many", broken)
    result = _in_one_pass(entry, raw, tmp_path / "together", batch, configs)

    assert result.replays == 3 and "shared replay broke" in result.note
    assert result.build.outcome == build.outcome and _research(result.research) == _research(research)
    assert _files(tmp_path / "together") == _files(tmp_path / "separate")


def test_only_missing_rows_cost_a_replay_and_finished_work_costs_none(tmp_path: Path, fast_policies: None) -> None:
    from tests.test_challenger_pipeline import _session

    raw = tmp_path / "raw"
    session_id = _session(raw, 15).name
    entry = _entry(raw, session_id)
    out = tmp_path / "out"
    configs = _row_configs()

    def run(**kwargs: object):  # noqa: ANN202
        return run_session_pass(entry, raw_root=raw, processed_root=out / "processed", labels_root=out / "labels",
                                models_root=out / "models", **kwargs)

    rows_only = run(build_labels=False, row_configs=configs)
    assert (rows_only.replays, rows_only.build, rows_only.research, rows_only.rows.outcome) == (1, None, None, "built")
    assert not (out / "processed").exists()

    labels = run(row_configs=configs)            # the rows are stored: only the labels need a replay
    assert (labels.replays, labels.build.outcome, labels.rows.outcome) == (1, "built", "stored")

    nothing = run(row_configs=configs)
    assert (nothing.replays, nothing.build.outcome, nothing.rows.outcome) == (0, "skipped_up_to_date", "stored")


def test_a_job_of_another_session_is_refused(tmp_path: Path, fast_policies: None) -> None:
    from tests.test_challenger_pipeline import _session

    raw = tmp_path / "raw"
    first, second = _session(raw, 15).name, _session(raw, 16).name
    batch = _research_batch(raw, tmp_path / "claims", second)

    result = run_session_pass(_entry(raw, first), raw_root=raw, processed_root=tmp_path / "processed",
                              labels_root=tmp_path / "labels", models_root=tmp_path / "models",
                              build_labels=False, research_jobs=batch)

    assert "another session" in result.note
