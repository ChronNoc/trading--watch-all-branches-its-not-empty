"""One replay of a recorded session for everything that needs its events.

Episode labels, entry-signal research and training rows each read a session's events in order,
with the market state after every event. Done separately that is three replays of a file with
tens of millions of rows - and the label replay and the research's paper-parity policy are the
very same replay, done twice. :func:`run_session_pass` works out what the session still needs
and does all of it in ONE replay: every policy shares the decoded events, their hash, the market
state and the sampled window; a policy that both the labels and the research ask for runs once;
and the training-row labeling rides along on the same events.

Every result is exactly what the separate functions produce (``build_finalized_session``,
``run_research_session_jobs``, ``prepare_session_rows``). If the shared replay cannot be
completed, those functions are what runs instead, each on its own, so one kind of work failing
never costs the others. Nothing here can place an order or enable LIVE trading.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from app.machine_learning.challenger_pipeline import DatasetBuildConfig, SessionRowsStatus
    from app.research.build_orchestrator import BuildStatus
    from app.research.episode_builder import BuildResult, EpisodeConfig
    from app.research.research_service import JobResult, ResearchJob
    from app.research.session_catalog import SessionEntry


@dataclass(frozen=True, slots=True)
class SessionPassResult:
    """What one session's pass produced; ``None`` for a kind of work that was not asked for."""

    session_id: str
    build: "BuildStatus | None"
    research: "tuple[JobResult, ...] | None"
    rows: "SessionRowsStatus | None"
    replays: int            # times the session's events were read: 0 nothing was needed, 1 the shared pass
    note: str = ""          # why separate replays were used, when they were


def run_session_pass(
    entry: "SessionEntry",
    *,
    raw_root: Path,
    processed_root: Path,
    labels_root: Path,
    models_root: Path,
    build_labels: bool = True,
    research_jobs: Sequence["ResearchJob"] = (),
    row_configs: Sequence["DatasetBuildConfig"] = (),
) -> SessionPassResult:
    """Do everything ``entry`` still needs in one replay (module-level: runs in a worker process).

    ``research_jobs`` are this session's claimed (session, candidate) jobs; ``row_configs`` the
    training configurations whose rows should be stored (those already stored are skipped).
    """
    if entry.reserved_for_research:
        return SessionPassResult(entry.session_id, None, None, None, 0, "reserved for the final independent check")
    jobs = tuple(research_jobs)
    configs = tuple(row_configs)
    try:
        return _shared_pass(entry, raw_root, processed_root, labels_root, models_root, build_labels, jobs, configs)
    except Exception as error:  # noqa: BLE001 - whatever failed, each kind of work still gets its own attempt
        return _separate_replays(
            entry, raw_root, processed_root, labels_root, models_root, build_labels, jobs, configs,
            note=f"shared replay failed ({type(error).__name__}: {error})"[:300])


def _shared_pass(
    entry: "SessionEntry",
    raw_root: Path,
    processed_root: Path,
    labels_root: Path,
    models_root: Path,
    build_labels: bool,
    jobs: tuple["ResearchJob", ...],
    configs: tuple["DatasetBuildConfig", ...],
) -> SessionPassResult:
    from app.machine_learning.challenger_pipeline import SessionRowsStatus, plan_session_rows, store_session_rows
    from app.machine_learning.session_training import LabelReplay, SessionDatasetSummary, build_session_training_rows_many
    from app.research.auto_research import _accepted_setups
    from app.research.build_orchestrator import BuildStatus, _episode_config, record_build, session_build
    from app.research.episode_builder import build_episodes_many
    from app.research.research_service import JobResult

    session_dir = entry.manifest_path.parent
    for job in jobs:
        if (job.session_id, Path(job.session_dir), job.provenance) != (entry.session_id, session_dir, entry.provenance):
            raise ValueError("a research job of another session was given to this session's pass")

    rows_plan = plan_session_rows(entry, raw_root=raw_root, output_root=models_root, configs=configs) \
        if configs else None
    needs_rows = rows_plan is not None and bool(rows_plan.missing)

    with _LabelPlan(entry, processed_root, labels_root, build_labels) as label_plan:
        build = label_plan if isinstance(label_plan, BuildStatus) else None
        # The policies to replay: the label policy first (its audit trail is kept), then every
        # research candidate that is not that very policy (only its episodes are read).
        policies: list["EpisodeConfig"] = []
        keep_audits: list[bool] = []
        index_of: dict[str, int] = {}

        def policy_index(config: "EpisodeConfig", *, keep: bool) -> int:
            key = repr(config)          # the same policy only when every setting is written the same
            index = index_of.get(key)
            if index is None:
                index = index_of[key] = len(policies)
                policies.append(config)
                keep_audits.append(keep)
            elif keep:
                keep_audits[index] = True
            return index

        label_index = policy_index(_episode_config(), keep=True) if isinstance(label_plan, str) else None
        job_indexes = [policy_index(job.candidate.to_episode_config(), keep=False) for job in jobs]

        results: tuple["BuildResult", ...] = ()
        built_rows = None
        replays = 0
        if policies:
            labeling = LabelReplay(session_dir.name, rows_plan.training_configs) if needs_rows else None  # type: ignore[union-attr]
            results = build_episodes_many(
                session_dir,
                session_id=entry.session_id,
                provenance=entry.provenance,
                configs=policies,
                keep_rejected_decisions=keep_audits,
                also=labeling.observe if labeling is not None else None,
            )
            built_rows = labeling.finish() if labeling is not None else None
            if built_rows is not None and (not results[0].data_quality_ok or results[0].ordering_ambiguous):
                built_rows = [([], SessionDatasetSummary(entry.session_id, note="excluded by replay continuity or ordering"))
                              for _ in built_rows]
            replays = 1
        elif needs_rows:                # only the training rows are missing: nothing to share with
            built_rows = build_session_training_rows_many(session_dir, rows_plan.training_configs)  # type: ignore[union-attr]
            replays = 1

        if label_index is not None:
            build = record_build(results[label_index], label_plan, processed_root=processed_root,  # type: ignore[arg-type]
                                 labels_root=labels_root)

    research = None
    if jobs:
        research = tuple(
            JobResult(job.key, job.session_id, job.candidate.config_hash, job.candidate.is_canonical,
                      tuple(_accepted_setups(results[index], job.candidate)), os.getpid())
            for job, index in zip(jobs, job_indexes)
        )
    rows: SessionRowsStatus | None = None
    if rows_plan is not None:
        rows = store_session_rows(rows_plan, built_rows) if needs_rows else \
            SessionRowsStatus(entry.session_id, "stored", artifacts=rows_plan.artifacts)
    return SessionPassResult(entry.session_id, build, research, rows, replays)


class _LabelPlan:
    """``session_build`` when labels were asked for; otherwise nothing to hold and nothing to build."""

    def __init__(self, entry: "SessionEntry", processed_root: Path, labels_root: Path, build_labels: bool) -> None:
        self._manager = None
        if build_labels:
            from app.research.build_orchestrator import session_build

            self._manager = session_build(entry, processed_root, labels_root)

    def __enter__(self) -> "BuildStatus | str | None":
        return self._manager.__enter__() if self._manager is not None else None

    def __exit__(self, *exc_info: object) -> bool | None:
        return self._manager.__exit__(*exc_info) if self._manager is not None else None  # type: ignore[arg-type]


def _separate_replays(
    entry: "SessionEntry",
    raw_root: Path,
    processed_root: Path,
    labels_root: Path,
    models_root: Path,
    build_labels: bool,
    jobs: tuple["ResearchJob", ...],
    configs: tuple["DatasetBuildConfig", ...],
    *,
    note: str,
) -> SessionPassResult:
    """The same work as three independent replays; each records or returns its own failure."""
    from app.machine_learning.challenger_pipeline import prepare_session_rows
    from app.research.build_orchestrator import build_finalized_session
    from app.research.research_service import run_research_session_jobs

    build = build_finalized_session(entry, processed_root=processed_root, labels_root=labels_root) \
        if build_labels else None
    research = run_research_session_jobs(jobs) if jobs else None
    rows = prepare_session_rows(entry, raw_root=raw_root, output_root=models_root, configs=configs) \
        if configs else None
    return SessionPassResult(entry.session_id, build, research, rows,
                             replays=int(build_labels) + int(bool(jobs)) + int(bool(configs)), note=note)
