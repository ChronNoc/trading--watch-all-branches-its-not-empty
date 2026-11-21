"""Per-session supervised training data via causal triple-barrier labeling.

The discretionary order-flow setup rarely fires on MNQ's thin book, so it
produces almost no labels and the ML never trains. This module builds training
data a different, standard way that works on EVERY session:

* walk the session once, in event order;
* every ``sample_interval_seconds`` of market time, snapshot a feature vector
  computed ONLY from past data (causal) for each modeled direction;
* label that snapshot by what price ACTUALLY did next - 1 if it reached
  +``target_ticks`` before -``stop_ticks`` within ``horizon_seconds``, else 0
  (the "triple-barrier" method).

Features are causal (no look-ahead); the label deliberately uses forward data,
which is exactly what supervised training needs. A sample whose horizon has not
completed by session end is DROPPED, never guessed - no fabricated outcomes.

Each session is trained on its own rows and produces its own model. That is
descriptive, per-session research: a session's model is not claimed to predict
any other session, and no profitability is asserted anywhere.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from app.machine_learning.feature_contract import (
    FEATURE_COLUMNS,  # re-exported: consumers import it from this module
    FEATURE_CONTRACT_VERSION,
    CausalFeaturePipeline,
    FeatureVector,
    feature_contract_sha256,
)
from app.machine_learning.triple_barrier import barrier_prices, resolve_barrier_detail
from app.market.state import MarketState
from app.research.causal_context import trading_day_for_timestamp
from app.research.replay_loader import stream_session_events_with_stats
from app.research.session_catalog import RESERVED_RESEARCH_DAYS, classify_manifest, reserved_session_id
from app.strategy.order_flow import _reference_price

_NS_PER_SECOND = 1_000_000_000
_PROGRESS_EVERY = 100_000   # events between progress reports (reporting only)


@dataclass(frozen=True, slots=True)
class SessionTrainingConfig:
    """Visible, deterministic triple-barrier labeling assumptions."""

    target_ticks: Decimal = Decimal("12")
    stop_ticks: Decimal = Decimal("8")
    horizon_seconds: float = 300.0
    sample_interval_seconds: float = 30.0
    window_span_seconds: float = 180.0
    sample_interval_ms: float = 250.0
    warmup_seconds: float = 60.0
    tick_size: Decimal = Decimal("0.25")
    directions: tuple[str, ...] = ("long", "short")

    def validate(self) -> None:
        """Reject impossible configurations before any work begins."""
        if self.target_ticks <= 0 or self.stop_ticks <= 0:
            raise ValueError("target_ticks and stop_ticks must be positive")
        if self.horizon_seconds <= 0 or self.sample_interval_seconds <= 0:
            raise ValueError("horizon and sample interval must be positive")
        if self.tick_size <= 0:
            raise ValueError("tick_size must be positive")
        if not self.directions:
            raise ValueError("at least one direction is required")


@dataclass(slots=True)
class _Pending:
    features: dict[str, object]
    direction: str
    entry: Decimal
    target: Decimal
    stop: Decimal
    deadline_ns: int


@dataclass(slots=True)
class SessionDatasetSummary:
    """Honest per-session labeling outcome."""

    session_id: str
    rows: int = 0
    wins: int = 0
    losses: int = 0
    dropped_incomplete: int = 0
    dropped_invalid_features: int = 0
    trainable: bool = False
    note: str = ""


def row_uses_reserved_history(row: dict[str, object]) -> bool:
    """Check the source and the entire label interval before using a stored training row."""
    if (reserved_session_id(str(row.get("source_session_id", "")))
            or reserved_session_id(str(row.get("session_id", "")))
            or str(row.get("trading_day", "")) in RESERVED_RESEARCH_DAYS):
        return True
    entry = row.get("timestamp_ns")
    if entry is None:
        return False
    first_day = trading_day_for_timestamp(int(str(entry)))
    if first_day in RESERVED_RESEARCH_DAYS:
        return True
    exit_clock = row.get("label_resolved_timestamp_ns")
    if exit_clock is None:
        return False
    try:
        last_day = trading_day_for_timestamp(int(str(exit_clock)))
    except ValueError as error:
        raise ValueError("dataset label_resolved_timestamp_ns must be an integer") from error
    return any(first_day <= day <= last_day for day in RESERVED_RESEARCH_DAYS)


def build_session_training_rows(
    session_dir: Path,
    *,
    config: SessionTrainingConfig | None = None,
    level_tracker: object | None = None,
    progress: Callable[[int], None] | None = None,
) -> tuple[list[dict[str, object]], SessionDatasetSummary]:
    """Return (rows, summary) of causal-feature/forward-label training rows.

    ``progress(events_replayed)`` is called every ``_PROGRESS_EVERY`` events and at the end; it
    only reports, and never changes a row.
    """
    cfg = config or SessionTrainingConfig()
    return _replay_label_runs(session_dir, (cfg,), level_tracker=level_tracker, progress=progress)[0]


def build_session_training_rows_many(
    session_dir: Path,
    configs: Sequence[SessionTrainingConfig],
    *,
    progress: Callable[[int], None] | None = None,
) -> list[tuple[list[dict[str, object]], SessionDatasetSummary]]:
    """Rows and summary for several labeling configurations from ONE replay of the session.

    Each configuration's rows are exactly what ``build_session_training_rows`` returns for it
    alone. The replay itself (decoding, market state, the causal feature window) does not depend
    on a configuration's stop/target size, so it is done once and shared; a day of Databento
    history is tens of millions of events, and the research grid labels it at three sizes.
    """
    return _replay_label_runs(session_dir, tuple(configs), level_tracker=None, progress=progress)


_NEVER_NS = 1 << 62


class _LabelRun:
    """One configuration's open samples, finished rows and summary during a shared replay."""

    __slots__ = ("cfg", "features", "pendings", "rows", "summary", "last_sample_ns", "sample_ns",
                 "horizon_ns", "checked_price", "earliest_deadline_ns")

    def __init__(self, cfg: SessionTrainingConfig, features: CausalFeaturePipeline, session_id: str) -> None:
        self.cfg = cfg
        self.features = features
        self.pendings: list[_Pending] = []
        self.rows: list[dict[str, object]] = []
        self.summary = SessionDatasetSummary(session_id=session_id)
        self.last_sample_ns = 0
        self.sample_ns = int(cfg.sample_interval_seconds * _NS_PER_SECOND)
        self.horizon_ns = int(cfg.horizon_seconds * _NS_PER_SECOND)
        # The price every open sample was last judged against, and the first moment one of them
        # can time out. The same price again before that moment cannot resolve anything, so the
        # open samples are not walked again for it (most events leave the price unchanged).
        self.checked_price: Decimal | None = None
        self.earliest_deadline_ns = _NEVER_NS

    def resolve(self, price: Decimal, timestamp_ns: int) -> None:
        """Label every open sample this price or this moment decides."""
        if timestamp_ns < self.earliest_deadline_ns and (price is self.checked_price or price == self.checked_price):
            return
        survivors: list[_Pending] = []
        rows, summary = self.rows, self.summary
        for pending in self.pendings:
            outcome = resolve_barrier_detail(
                pending.direction, target=pending.target, stop=pending.stop, price=price,
                timestamp_ns=timestamp_ns, deadline_ns=pending.deadline_ns)
            if outcome is None:
                survivors.append(pending)
                continue
            label, reason = outcome
            # Limit exits fill at the target. Market stops and timed exits take the first
            # observed resolving price, including adverse gaps. Costs are applied at scoring.
            exit_price = pending.target if reason == "target" else price
            signed_move = (exit_price - pending.entry) if pending.direction == "long" else (pending.entry - exit_price)
            row = dict(pending.features)
            row["label"] = label
            row["label_resolved_timestamp_ns"] = timestamp_ns
            row["exit_reason"] = reason
            row["entry_reference"] = str(pending.entry)
            row["exit_reference"] = str(exit_price)
            row["gross_ticks"] = str(signed_move / self.cfg.tick_size)
            rows.append(row)
            summary.wins += label
            summary.losses += 1 - label
        self.pendings = survivors
        self.checked_price = price
        self.earliest_deadline_ns = min((pending.deadline_ns for pending in survivors), default=_NEVER_NS)

    def sample(
        self,
        reference: Decimal,
        timestamp_ns: int,
        vectors: dict[tuple[int, str], FeatureVector | ValueError],
    ) -> None:
        """Open one sample per direction from the current causal prefix."""
        cfg = self.cfg
        self.last_sample_ns = timestamp_ns
        for direction in cfg.directions:
            key = (id(self.features), direction)
            observed = vectors.get(key)
            if observed is None:        # the market features are the same for every size: build once
                try:
                    observed = self.features.feature_vector(
                        direction=direction,
                        stop_distance=cfg.stop_ticks,
                        target_distance=cfg.target_ticks,
                    )
                except ValueError as error:
                    observed = error
                vectors[key] = observed
            if isinstance(observed, ValueError):
                # Unknown spread/depth/causal levels are not numeric zero.
                # The row is incomplete and must never enter a dataset.
                self.summary.dropped_invalid_features += 1
                continue
            row: dict[str, object] = {**observed.with_distances(
                stop_distance=cfg.stop_ticks, target_distance=cfg.target_ticks).as_record()}
            row["timestamp_ns"] = timestamp_ns
            target, stop = _barriers(reference, direction, cfg)
            deadline_ns = timestamp_ns + self.horizon_ns
            self.pendings.append(_Pending(row, direction, reference, target, stop, deadline_ns))
            self.checked_price = None   # a new sample has not been judged against any price yet
            if deadline_ns < self.earliest_deadline_ns:
                self.earliest_deadline_ns = deadline_ns

    def finish(self) -> tuple[list[dict[str, object]], SessionDatasetSummary]:
        rows, summary = self.rows, self.summary
        if any(row_uses_reserved_history(row) for row in rows):
            return [], SessionDatasetSummary(session_id=summary.session_id, note="reserved trading day")
        summary.dropped_incomplete = len(self.pendings)  # horizon never completed - dropped, never guessed
        summary.rows = len(rows)
        labels = {int(row["label"]) for row in rows}  # type: ignore[call-overload]
        summary.trainable = len(rows) >= 2 and labels == {0, 1}
        if not rows:
            summary.note = "no completed labels in this session"
        elif labels != {0, 1}:
            summary.note = f"only one label class present ({labels}); need both 0 and 1"
        else:
            summary.note = "trainable"
        return rows, summary


class LabelReplay:
    """Labeling runs fed one event at a time by whoever is replaying the session.

    ``observe`` takes each event with the market state right after it. The episode replay can
    therefore carry the labeling along (see ``app.research.session_pass``) instead of the session
    being decoded and its book rebuilt a second time; the rows are the same either way.
    """

    def __init__(
        self,
        session_id: str,
        configs: Sequence[SessionTrainingConfig],
        *,
        level_tracker: object | None = None,
    ) -> None:
        for cfg in configs:
            cfg.validate()
        # Configurations that size the causal window alike share one feature pipeline.
        pipelines: dict[tuple[float, float, Decimal], CausalFeaturePipeline] = {}
        self._runs: list[_LabelRun] = []
        for cfg in configs:
            sizing = (cfg.window_span_seconds, cfg.sample_interval_ms, cfg.tick_size)
            features = pipelines.get(sizing)
            if features is None:
                features = pipelines[sizing] = CausalFeaturePipeline(
                    window_span_seconds=cfg.window_span_seconds,
                    sample_interval_ms=cfg.sample_interval_ms,
                    tick_size=cfg.tick_size,
                    level_tracker=level_tracker,
                )
            self._runs.append(_LabelRun(cfg, features, session_id))
        self._pipelines = tuple(pipelines.values())
        self._event_index = 0

    def observe(self, event: object, state: MarketState) -> None:
        """Take one replayed event and the market state it produced."""
        self._event_index += 1
        for features in self._pipelines:
            features.observe(state, event_index=self._event_index)
        ref = _reference_price(state)

        price = _trade_price(event) if event.kind == "trade" else None      # type: ignore[attr-defined]
        resolve_price = price if price is not None else ref
        timestamp_ns = event.timestamp_ns                                   # type: ignore[attr-defined]
        vectors: dict[tuple[int, str], FeatureVector | ValueError] | None = None
        for run in self._runs:
            if resolve_price is not None and run.pendings:
                run.resolve(resolve_price, timestamp_ns)
            if (timestamp_ns - run.last_sample_ns >= run.sample_ns and ref is not None
                    and run.features.span_seconds >= run.cfg.warmup_seconds):
                if vectors is None:
                    vectors = {}
                run.sample(ref, timestamp_ns, vectors)

    def finish(self) -> list[tuple[list[dict[str, object]], SessionDatasetSummary]]:
        """Rows and summary of every configuration, in the order they were given."""
        return [run.finish() for run in self._runs]


def _replay_label_runs(
    session_dir: Path,
    configs: tuple[SessionTrainingConfig, ...],
    *,
    level_tracker: object | None,
    progress: Callable[[int], None] | None,
) -> list[tuple[list[dict[str, object]], SessionDatasetSummary]]:
    reserved = reserved_session_id(session_dir.name)
    manifest_path = session_dir / "session_manifest.json"
    if not reserved and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        reserved = classify_manifest(manifest, manifest_path).reserved_for_research
    if reserved:
        return [([], SessionDatasetSummary(session_id=session_dir.name, note="reserved trading day")) for _ in configs]
    labeling = LabelReplay(session_dir.name, configs, level_tracker=level_tracker)
    state = MarketState()
    replayed = 0
    events, stats = stream_session_events_with_stats(session_dir)
    for event in events:
        replayed += 1
        if progress is not None and replayed % _PROGRESS_EVERY == 0:
            progress(replayed)
        try:
            state = state.update(event.payload)
        except Exception:  # noqa: BLE001 - a malformed event must not kill the build
            continue
        labeling.observe(event, state)

    if progress is not None:
        progress(replayed)
    return labeling.finish() if stats.continuity_ok and not stats.ordering_ambiguous else [
        ([], SessionDatasetSummary(session_id=session_dir.name, note="excluded by replay continuity or ordering"))
        for _ in configs]


def train_session_model(
    session_dir: Path,
    output_root: Path,
    *,
    config: SessionTrainingConfig | None = None,
    version: str = "0.1.0",
) -> tuple[SessionDatasetSummary, dict[str, object]]:
    """Build one session's dataset and train its own model, or report honestly why not.

    Writes, under ``output_root/<session_id>/``: a report.json always; and when
    the session yields >=2 rows with both label classes, the dataset plus the
    versioned per-session model artifacts. Returns (summary, report).
    """
    cfg = config or SessionTrainingConfig()
    rows, summary = build_session_training_rows(session_dir, config=cfg)
    session_out = Path(output_root) / summary.session_id
    session_out.mkdir(parents=True, exist_ok=True)

    contract_hash = feature_contract_sha256(
        window_span_seconds=cfg.window_span_seconds,
        sample_interval_ms=cfg.sample_interval_ms,
        tick_size=cfg.tick_size,
    )
    report: dict[str, object] = {
        "session_id": summary.session_id,
        "labeling": "causal-feature triple-barrier",
        "target_ticks": str(cfg.target_ticks),
        "stop_ticks": str(cfg.stop_ticks),
        "horizon_seconds": cfg.horizon_seconds,
        "sample_interval_seconds": cfg.sample_interval_seconds,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "feature_contract_sha256": contract_hash,
        "rows": summary.rows,
        "wins": summary.wins,
        "losses": summary.losses,
        "dropped_incomplete_horizon": summary.dropped_incomplete,
        "trainable": summary.trainable,
        "note": summary.note,
        "scope": "per-session, in-sample only; not validated out-of-sample; "
                 "describes THIS session only and makes no profitability claim",
        "trained": False,
    }

    if not summary.trainable:
        _write_json(session_out / "report.json", report)
        return summary, report

    from app.machine_learning.train import train_models

    dataset_path = session_out / "dataset.jsonl"
    with dataset_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    result = train_models(
        dataset_path,
        session_out,
        version=version,
        feature_contract_sha256=contract_hash,
    )
    report["trained"] = True
    report["dataset"] = dataset_path.name
    report["models"] = {
        "logistic_regression": result.logistic_regression.model_path.name,
        "xgboost": result.xgboost.model_path.name,
    }
    # HONEST out-of-sample estimate: the delivered models above are trained
    # in-sample; a model that only memorises its own session is worthless. Split
    # the session by TIME (first 70% train, last 30% test), train on the past,
    # and report accuracy on the unseen future vs the naive majority-class base
    # rate. A model that does not beat the base rate has learned nothing here.
    report["holdout"] = _temporal_holdout(rows)
    _write_json(session_out / "report.json", report)
    return summary, report


def _temporal_holdout(rows: list[dict[str, object]]) -> dict[str, object]:
    """Train on causally available session history and score its later rows."""
    from app.machine_learning.train import build_feature_matrix, build_label_array

    ordered = sorted(rows, key=lambda row: int(str(row["timestamp_ns"])))
    split = int(len(ordered) * 0.7)
    candidate_train_rows, test_rows = ordered[:split], ordered[split:]
    validation_start_ns = int(str(test_rows[0]["timestamp_ns"])) if test_rows else 0
    train_rows = [
        row for row in candidate_train_rows
        if int(str(row["label_resolved_timestamp_ns"])) < validation_start_ns
    ]
    purged_rows = len(candidate_train_rows) - len(train_rows)
    train_labels = {int(str(row["label"])) for row in train_rows}
    if len(train_rows) < 2 or train_labels != {0, 1} or not test_rows:
        return {
            "evaluated": False,
            "train_rows": len(train_rows),
            "purged_train_rows": purged_rows,
            "test_rows": len(test_rows),
            "note": "insufficient or one-class purged temporal split; no out-of-sample estimate",
        }

    from sklearn.linear_model import LogisticRegression

    x_train = build_feature_matrix(train_rows)
    y_train = build_label_array(train_rows)
    x_test = build_feature_matrix(test_rows)
    y_test = build_label_array(test_rows)
    model = LogisticRegression(max_iter=1_000, solver="liblinear", random_state=7)
    model.fit(x_train, y_train)
    accuracy = float((model.predict(x_test) == y_test).mean())
    positive_rate = float(y_test.mean())
    base_rate = max(positive_rate, 1.0 - positive_rate)
    return {
        "evaluated": True,
        "train_rows": len(train_rows),
        "purged_train_rows": purged_rows,
        "test_rows": len(test_rows),
        "accuracy": round(accuracy, 3),
        "base_rate": round(base_rate, 3),
        "beats_base_rate": bool(accuracy > base_rate),
        "note": "logistic-regression purged temporal holdout (first 70% candidates / last 30% test); "
                "small samples make this noisy - not a profitability claim",
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    import json

    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _barriers(entry: Decimal, direction: str, cfg: SessionTrainingConfig) -> tuple[Decimal, Decimal]:
    return barrier_prices(
        entry, direction,
        target_ticks=cfg.target_ticks, stop_ticks=cfg.stop_ticks, tick_size=cfg.tick_size,
    )


def _trade_price(event: object) -> Decimal | None:
    # Offline twin of app.market.state.trade_print_price: both resolve a triple
    # barrier against the executed trade print (with a book-mid fallback for
    # non-trade events) so offline labels and online shadow outcomes never
    # resolve against different prices. Replay carries the event kind
    # explicitly, so gate on it here rather than re-sniffing the raw schema.
    kind = getattr(event, "kind", "")
    if kind != "trade":
        return None
    payload = getattr(event, "payload", {})
    raw = payload.get("price")
    if raw is None:
        return None
    try:
        return Decimal(str(raw))
    except Exception:  # noqa: BLE001
        return None
