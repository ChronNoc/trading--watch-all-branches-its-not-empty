"""Pooled walk-forward learning across ALL sessions - the honest edge test.

Per-session models train on ~20-90 in-sample rows and cannot find a signal even
if one exists. This pools every session's triple-barrier rows, sorts by time,
and runs WALK-FORWARD: for each trading day, train only on strictly-earlier days
and predict that day (data the model has never seen). It then asks the only
question that matters: among the trades the model would actually TAKE, is the
net expectancy after costs better than taking every trade?

No look-ahead: training always precedes the tested day. A positive result here
is necessary-but-not-sufficient for the evidence gates; a non-positive result is
honest proof that this feature set has found no edge yet.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, asdict
from decimal import Decimal
from itertools import groupby
from pathlib import Path
from app.machine_learning.session_training import row_uses_reserved_history
from app.research.causal_context import trading_day_for_timestamp
from app.research.session_catalog import reserved_session_id


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Honest out-of-sample summary of pooled walk-forward learning."""

    total_rows: int
    trading_days: int
    evaluated_days: int
    oos_predictions: int
    base_rate: float
    model_accuracy: float
    brier_score: float
    taken_trades: int
    taken_win_rate: float
    expectancy_ticks: float
    baseline_expectancy_ticks: float
    beats_baseline: bool
    fold_boundaries: tuple[dict[str, object], ...]
    note: str
    stable_fold_fraction: float = 0.0
    baseline_trades: int = 0
    net_ticks: str = "0"
    baseline_net_ticks: str = "0"
    max_closed_drawdown_ticks: str = "0"
    stressed_net_ticks: str = "0"

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def load_pooled_rows(models_root: Path) -> list[dict[str, object]]:
    """Read causally complete per-session rows and reject legacy schemas.

    ``label_resolved_timestamp_ns`` cannot be reconstructed safely from the
    feature timestamp: doing so would allow labels resolved in a validation
    period to leak into an earlier training fold. Legacy datasets must be
    rebuilt from raw events with the current session builder instead.
    """
    rows: list[dict[str, object]] = []
    for path in sorted(models_root.rglob("dataset.jsonl")):
        if any(reserved_session_id(part) for part in path.parent.parts):
            continue
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(
                    f"dataset row must be a JSON object: {path}:{line_number}"
                )
            if row_uses_reserved_history(row):
                continue
            resolved = row.get("label_resolved_timestamp_ns")
            if resolved is None or isinstance(resolved, bool):
                raise ValueError(
                    "legacy dataset row lacks causal label resolution timestamp: "
                    f"{path}:{line_number}; rebuild from raw session events"
                )
            try:
                resolved_ns = int(str(resolved))
            except ValueError as error:
                raise ValueError(
                    "dataset label_resolved_timestamp_ns must be an integer: "
                    f"{path}:{line_number}"
                ) from error
            if resolved_ns < int(str(row.get("timestamp_ns", ""))):
                raise ValueError(
                    "dataset label resolves before its feature timestamp: "
                    f"{path}:{line_number}"
                )
            rows.append(row)
    return rows


def _trading_day(timestamp_ns: int) -> str:
    """Return the CME-style futures trading day for a feature timestamp."""
    return trading_day_for_timestamp(timestamp_ns)


# The kinds of model the offline pipeline can train and test, all from scikit-learn, every one on a
# single thread (background work must stay gentle; see app/runtime/background_limits.py). The
# logistic regression keeps exactly its earlier settings, so its results are unchanged.
MODEL_KINDS: tuple[str, ...] = ("logistic_regression", "gradient_boosting", "random_forest")
MODEL_LABELS: dict[str, str] = {
    "logistic_regression": "logistic regression",
    "gradient_boosting": "gradient-boosted trees",
    "random_forest": "random forest",
}


def make_classifier(kind: str = "logistic_regression") -> object:
    """A fresh, deterministic (fixed seed) classifier of ``kind``."""
    if kind == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=1_000, solver="liblinear", random_state=7)
    if kind == "gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        # Small, regularised trees and no early stopping (which would hold out a random split).
        return HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, early_stopping=False, random_state=7)
    if kind == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=20, n_jobs=1, random_state=7)
    raise ValueError(f"unknown model kind {kind!r}; choose one of {', '.join(MODEL_KINDS)}")


def walk_forward_evaluate(
    rows: list[dict[str, object]],
    *,
    target_ticks: float = 12.0,
    stop_ticks: float = 8.0,
    cost_ticks: float = 4.48,
    min_train_days: int = 3,
    model_kind: str = "logistic_regression",
) -> WalkForwardResult:
    """Train on strictly earlier days, score each later day, and retain folds."""
    make_classifier(model_kind)   # an unknown kind fails before any work
    from app.machine_learning.train import build_feature_matrix, build_label_array

    rows = [row for row in rows if not row_uses_reserved_history(row)]
    ordered = sorted(
        rows,
        key=lambda row: (
            int(str(row["timestamp_ns"])),
            str(row.get("source_session_id", "")),
            int(str(row.get("source_row_index", 0))),
        ),
    )
    by_day: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in ordered:
        by_day[_trading_day(int(str(row["timestamp_ns"])))].append(row)
    days = sorted(by_day)

    cost = Decimal(str(cost_ticks))
    if not cost.is_finite() or cost < 0 or min(target_ticks, stop_ticks) <= 0:
        raise ValueError("invalid cost or barrier distance")
    if any("gross_ticks" not in row for row in rows):
        raise ValueError("missing simulated exit mark (gross_ticks); rebuild the dataset from raw events")
    taken_marks: list[Decimal] = []
    baseline_marks: list[Decimal] = []
    model_available = baseline_available = -1

    oos_pred: list[int] = []
    oos_probability: list[float] = []
    oos_actual: list[int] = []
    folds: list[dict[str, object]] = []
    for index, day in enumerate(days):
        if index < min_train_days:
            continue
        train_days = days[:index]
        test_rows = by_day[day]
        candidate_train_rows = [row for earlier in train_days for row in by_day[earlier]]
        train_rows = [
            row for row in candidate_train_rows
            if _trading_day(int(str(row["label_resolved_timestamp_ns"]))) < day
        ]
        purged_rows = len(candidate_train_rows) - len(train_rows)
        train_labels = {int(str(row["label"])) for row in train_rows}
        if len(train_rows) < 2 or train_labels != {0, 1}:
            continue
        x_train = build_feature_matrix(train_rows)
        y_train = build_label_array(train_rows)
        x_test = build_feature_matrix(test_rows)
        y_test = build_label_array(test_rows)
        model = make_classifier(model_kind)
        model.fit(x_train, y_train)  # type: ignore[attr-defined]
        probabilities = [float(value) for value in model.predict_proba(x_test)[:, 1]]
        predictions = [int(value >= 0.5) for value in probabilities]
        actual = [int(value) for value in y_test]
        oos_pred.extend(predictions)
        oos_probability.extend(probabilities)
        oos_actual.extend(actual)
        # Per-fold outcome so STABILITY can check the edge is consistent across
        # independent out-of-sample days, not carried by one lucky day.
        # Estimate the payoff conditional on each class using only resolved training rows.
        # This includes actual timeout marks and gapped stops.
        means = []
        for label in (0, 1):
            marks = [Decimal(str(row["gross_ticks"])) for row in train_rows if int(str(row["label"])) == label]
            means.append(sum(marks, Decimal(0)) / len(marks))
        opportunities = zip(test_rows, probabilities)
        fold_taken: list[Decimal] = []
        fold_base: list[Decimal] = []
        for timestamp, group in groupby(opportunities, key=lambda item: int(str(item[0]["timestamp_ns"]))):
            # The tie-break uses only information available at entry. Row order can reflect exit order.
            choices = sorted(group, key=lambda item: (str(item[0].get("direction")), str(item[0].get("source_session_id"))))
            if timestamp >= baseline_available:
                row = choices[0][0]
                baseline_available = int(str(row["label_resolved_timestamp_ns"]))
                fold_base.append(Decimal(str(row["gross_ticks"])) - cost)
            if timestamp >= model_available:
                def expected(item: tuple[dict[str, object], float]) -> Decimal:
                    return means[0] + Decimal(str(item[1])) * (means[1] - means[0]) - cost

                choice = max(choices, key=expected)
                if expected(choice) > 0:
                    row = choice[0]
                    model_available = int(str(row["label_resolved_timestamp_ns"]))
                    fold_taken.append(Decimal(str(row["gross_ticks"])) - cost)
        taken_marks.extend(fold_taken)
        baseline_marks.extend(fold_base)
        fold_win_rate = sum(mark > 0 for mark in fold_taken) / len(fold_taken) if fold_taken else 0.0
        fold_expectancy = float(sum(fold_taken) / len(fold_taken)) if fold_taken else 0.0
        baseline_expectancy = float(sum(fold_base) / len(fold_base)) if fold_base else 0.0
        folds.append({
            "test_day": day,
            "train_start_day": train_days[0],
            "train_end_day": train_days[-1],
            "train_days": len(train_days),
            "train_rows": len(train_rows),
            "purged_train_rows": purged_rows,
            "test_rows": len(test_rows),
            "taken_trades": len(fold_taken),
            "taken_win_rate": round(fold_win_rate, 6),
            "net_ticks": str(sum(fold_taken, Decimal(0))),
            "baseline_net_ticks": str(sum(fold_base, Decimal(0))),
            "baseline_trades": len(fold_base),
            "expectancy_ticks": round(fold_expectancy, 6),
            "beats_baseline": bool(
                fold_taken
                and fold_expectancy > baseline_expectancy
                and sum(fold_taken) > max(0, sum(fold_base))
            ),
        })

    if not oos_pred:
        return WalkForwardResult(
            total_rows=len(rows), trading_days=len(days), evaluated_days=0,
            oos_predictions=0, base_rate=0.0, model_accuracy=0.0, brier_score=0.0,
            taken_trades=0, taken_win_rate=0.0, expectancy_ticks=0.0,
            baseline_expectancy_ticks=0.0, beats_baseline=False, fold_boundaries=(),
            note=f"insufficient walk-forward data (need >= {min_train_days + 1} trading days "
                 "with both label classes)")

    n = len(oos_actual)
    base_rate = sum(oos_actual) / n
    accuracy = sum(int(predicted == actual) for predicted, actual in zip(oos_pred, oos_actual)) / n
    brier = sum((probability - actual) ** 2
                for probability, actual in zip(oos_probability, oos_actual)) / n
    taken_win_rate = sum(mark > 0 for mark in taken_marks) / len(taken_marks) if taken_marks else 0.0
    net = sum(taken_marks, Decimal(0))
    base_net = sum(baseline_marks, Decimal(0))
    exp_taken = float(net / len(taken_marks)) if taken_marks else 0.0
    exp_baseline = float(base_net / len(baseline_marks)) if baseline_marks else 0.0
    beats = bool(taken_marks and baseline_marks and exp_taken > exp_baseline and net > max(0, base_net))
    equity = peak = drawdown = Decimal(0)
    for mark in taken_marks:
        equity += mark
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    # Fraction of independent out-of-sample days on which the model individually
    # beat the baseline: the STABILITY signal (consistency, not one lucky day).
    stable_fold_fraction = round(
        sum(1 for fold in folds if fold["beats_baseline"]) / len(folds), 6)
    return WalkForwardResult(
        total_rows=len(rows), trading_days=len(days), evaluated_days=len(folds),
        oos_predictions=n, base_rate=round(base_rate, 6), model_accuracy=round(accuracy, 6),
        brier_score=round(brier, 6), taken_trades=len(taken_marks), baseline_trades=len(baseline_marks),
        net_ticks=str(net), baseline_net_ticks=str(base_net), max_closed_drawdown_ticks=str(drawdown),
        stressed_net_ticks=str(net - Decimal(2) * len(taken_marks)),
        taken_win_rate=round(taken_win_rate, 6), expectancy_ticks=round(exp_taken, 6),
        baseline_expectancy_ticks=round(exp_baseline, 6), beats_baseline=beats,
        fold_boundaries=tuple(folds), stable_fold_fraction=stable_fold_fraction,
        note=("model beats the always-enter one-position baseline after costs"
              if beats else
              "no out-of-sample edge demonstrated over the always-enter one-position baseline after costs"))
